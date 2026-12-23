"""Plan-derived sim inputs and the plant half of the episodic SHM protocol."""

from __future__ import annotations

import ast
import copy
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TextIO
from unittest.mock import patch

import isaaclab.app
import numpy as np
import pytest
import torch

from dextrah.deployment.checkpoint_metadata import CheckpointMetadata
from dextrah.deployment.program import sim_worker
from dextrah.deployment.program.episodes import EpisodeSuccessCounter, success_key
from dextrah.deployment.program.ports import PortSpec, input_specs, output_specs
from dextrah.deployment.sim_shm import (
    ShmClient,
    SimCameraSharedMemory,
    SimRobotSharedMemory,
    robot_type_for_profile,
)
from dextrah.deployment.utils import parse_zmq_frame
from dextrah.envs.rizon_sharpa.clutter_lift.program_env_cfg import (
    DextrahRizonSharpaInstructedClutterLiftProgramEnvCfg,
)
from dextrah.nodes.scene.adr_stepper import ADRStepperNode
from dextrah.program.contract import NODE, OBJECT_POSE_KEYS, PORT, PROCESS, ADRHandle
from tests.conftest import stand_in_run_tree_pins, write_pinned_run
from tests.ports import free_ports
from tests.program.test_program_deploy_schema import (
    DEPLOY_CASES,
    KA_LIFT,
    PORT_NAMES,
    Head,
    _export,
    _string_literals,
)


@pytest.fixture(scope="module", params=DEPLOY_CASES, ids=[case.id for case in DEPLOY_CASES])
def head(request: pytest.FixtureRequest) -> Head:
    return _export(request.param)


@pytest.fixture(scope="module")
def ka_head() -> Head:
    (case,) = (case for case in DEPLOY_CASES if case.id == KA_LIFT)
    return _export(case)


class FakeEnv:
    """Advance recognizable joint values and expose post-reset state on a done step; the
    success truncation a step computes is the raw buffer's, and a resolving read of it after a
    done re-runs it from the reset dwell (False), as the program env's would."""

    def __init__(self, head: Head, events: list[str]) -> None:
        self.events = events
        self.ports = sim_worker.plant_ports(head.plan)
        self.values = {
            head.plan["processes"][PROCESS.SIM]["outputs"][port]: torch.zeros(
                spec.shape, dtype=spec.dtype
            )
            for port, spec in output_specs(head.plan, PROCESS.SIM).items()
        }
        q = self.values[self.ports.joints[0]]
        q.copy_(torch.linspace(0.1, 0.8, q.numel()).reshape_as(q))
        self.target = q.clone()
        self.velocity = torch.zeros_like(q)
        self.commands: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.done = False
        self.success_key = success_key(head.plan, "the head's plan")
        self.success = False

    def read(self, key: str) -> torch.Tensor:
        if key == self.success_key and self.done:
            return torch.zeros_like(self.values[key])
        return self.values[key]

    def read_raw(self, key: str) -> torch.Tensor:
        return self.values[key]

    def command(self, pos: torch.Tensor, vel: torch.Tensor) -> None:
        self.events.append("command")
        self.target.copy_(pos)
        self.velocity.copy_(vel)
        self.commands.append((pos.clone(), vel.clone()))

    def step(self) -> torch.Tensor:
        self.events.append("physics")
        q = self.values[self.ports.joints[0]]
        q.add_(0.25 if self.done else 0.01)
        self.values[self.success_key].fill_(self.success)
        return torch.tensor([self.done])


@dataclass
class Snapshot:
    q: np.ndarray
    qd: np.ndarray
    target: np.ndarray
    velocity: np.ndarray
    reset_seq: int
    done_mask: int
    reset_wall_ns: int


@dataclass
class FakeRegion:
    events: list[str]
    pos: np.ndarray
    vel: np.ndarray
    py_cmd_seq: int = 0
    cmd_reset_seq: int = 0
    cmd_read_seq: int = 0
    cpp_seq: int = 0
    has_velocity: bool = True
    reads: int = 0
    writes: list[Snapshot] = field(default_factory=list)

    def send(self, read_seq: int, *, reset_seq: int = 0, shift: float = 0.0) -> None:
        """The robot's one locked write: the command, its provenance and the py_cmd_seq bump."""
        self.pos = self.pos + shift
        self.cmd_read_seq = read_seq
        self.cmd_reset_seq = reset_seq
        self.py_cmd_seq += 1

    def read_py_cmd_seq(self) -> int:
        return self.py_cmd_seq

    def read_cmd_reset_seq(self) -> int:
        return self.cmd_reset_seq

    def read_cmd_read_seq(self) -> int:
        return self.cmd_read_seq

    def read_cmd_position(self) -> tuple[np.ndarray, np.ndarray, bool]:
        self.reads += 1
        return self.pos.copy(), self.vel.copy(), self.has_velocity

    def write_all_episodic(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        adm_pos: np.ndarray,
        adm_vel: np.ndarray,
        reset_seq: int,
        done_mask: int,
        reset_wall_ns: int,
    ) -> None:
        self.events.append("state")
        self.writes.append(
            Snapshot(
                *(np.asarray(value).copy() for value in (position, velocity, adm_pos, adm_vel)),
                reset_seq,
                done_mask,
                reset_wall_ns,
            )
        )
        self.cpp_seq += 1

    def close(self) -> None:
        self.events.append("close region")


@dataclass
class FakeCamera:
    port: str
    events: list[str]
    frames: list[np.ndarray] = field(default_factory=list)
    stamps: list[int] = field(default_factory=list)

    def write_color_frame(self, value: np.ndarray, stamp_ns: int) -> None:
        self.events.append(self.port)
        self.frames.append(value.copy())
        self.stamps.append(stamp_ns)

    def close(self) -> None:
        self.events.append(f"close {self.port}")


@dataclass
class FakeStream:
    """A stream region: the plant's writes of a device stream."""

    port: str
    events: list[str]
    values: list[np.ndarray] = field(default_factory=list)
    stamps: list[int] = field(default_factory=list)

    def write(self, value: np.ndarray, stamp_ns: int) -> None:
        self.events.append(self.port)
        self.values.append(value.copy())
        self.stamps.append(stamp_ns)

    def close(self) -> None:
        self.events.append(f"close {self.port}")


def make_plant(
    head: Head,
    *,
    decimation: int = 2,
    timeout: float = 0.01,
    lockstep: str = "step",
    events: list[str] | None = None,
    truth: sim_worker.ObjectTruth | None = None,
    streams: dict[str, FakeStream] | None = None,
) -> tuple[sim_worker.ProgramSimPlant, FakeEnv, FakeRegion, dict[str, FakeCamera], list[str]]:
    """A plant over fakes, booted; ``streams`` are the plan's regions when a test reads them,
    and made here otherwise."""
    events = [] if events is None else events
    env = FakeEnv(head, events)
    width = env.target.numel()
    region = FakeRegion(events, np.linspace(-0.6, 0.3, width), np.full(width, 0.2))
    cameras = {port: FakeCamera(port, events) for port in env.ports.cameras}
    if streams is None:
        streams = {port: FakeStream(port, events) for port in env.ports.streams}
    plant = sim_worker.ProgramSimPlant(
        env,
        region,
        ports=env.ports,
        cameras=cameras,
        streams=streams,
        tactile=None,
        truth=truth,
        control_decimation=decimation,
        lockstep=lockstep,
        stall_timeout_s=timeout,
        success=env.success_key,
    )
    plant.publish()
    events.clear()
    env.commands.clear()
    region.writes.clear()
    region.cpp_seq = 0
    return plant, env, region, cameras, events


def robot_answers(monkeypatch: pytest.MonkeyPatch, *writes: Callable[[], None]) -> None:
    """Each poll of a waiting plant runs the next robot write, as a robot answering it would."""
    pending = list(writes)

    def poll(seconds: float) -> None:
        if pending:
            pending.pop(0)()

    clock = SimpleNamespace(
        monotonic=time.monotonic,
        time_ns=time.time_ns,
        sleep=poll,
        clock_gettime_ns=time.clock_gettime_ns,
        CLOCK_MONOTONIC=time.CLOCK_MONOTONIC,
    )
    monkeypatch.setattr(sim_worker, "time", clock)


def test_step_adopts_a_moved_current_command_once_at_the_boundary(ka_head: Head) -> None:
    plant, env, region, _, events = make_plant(ka_head)
    region.py_cmd_seq = 1
    plant.step()
    np.testing.assert_allclose(env.target.flatten(), region.pos)
    np.testing.assert_allclose(env.velocity.flatten(), region.vel)
    assert events.index("command") < events.index("physics") < events.index("state")
    assert region.reads == 1
    assert region.cpp_seq == len(region.writes) == plant.counts.steps == 1

    region.send(read_seq=2, shift=0.3)
    plant.step()
    assert region.reads == 1, "mid-period commands must wait for the control boundary"
    plant.step()
    np.testing.assert_allclose(env.target.flatten(), region.pos)
    assert region.reads == plant.counts.adopted == 2
    assert region.cpp_seq == len(region.writes) == plant.counts.steps == 3


def test_step_before_first_command_holds_the_reset_state(ka_head: Head) -> None:
    plant, env, region, _, _ = make_plant(ka_head)
    initial = env.target.clone()
    for _ in range(5):
        plant.step()
    assert region.reads == plant.counts.adopted == 0
    torch.testing.assert_close(env.target, initial)
    assert region.cpp_seq == len(region.writes) == 5


@pytest.mark.parametrize("provenance", [-1, 1])
def test_step_drops_a_moved_command_from_another_reset(ka_head: Head, provenance: int) -> None:
    plant, env, region, _, _ = make_plant(ka_head)
    initial = env.target.clone()
    region.py_cmd_seq = 1
    region.cmd_reset_seq = provenance
    plant.step()
    torch.testing.assert_close(env.target, initial)
    assert plant.counts.dropped == 1
    assert plant.counts.adopted == 0
    assert region.cpp_seq == 1


def test_step_without_velocity_zeros_the_previous_velocity(ka_head: Head) -> None:
    plant, env, region, _, _ = make_plant(ka_head, decimation=1)
    region.py_cmd_seq = 1
    plant.step()
    assert torch.count_nonzero(env.velocity)
    region.send(read_seq=1)
    region.has_velocity = False
    plant.step()
    assert torch.count_nonzero(env.velocity) == 0


def test_step_stalls_if_command_sequence_does_not_advance(ka_head: Head) -> None:
    plant, _, region, _, events = make_plant(ka_head, decimation=1)
    region.py_cmd_seq = 1
    plant.step()
    events.clear()
    with pytest.raises(TimeoutError, match="(command|seq|stall)"):
        plant.step()
    assert "physics" not in events
    assert region.cpp_seq == 1


def test_step_does_not_adopt_a_command_twice_when_its_read_races_a_write(
    ka_head: Head, monkeypatch: pytest.MonkeyPatch
) -> None:
    plant, env, region, _, _ = make_plant(ka_head, decimation=1)
    region.py_cmd_seq = 1
    plant.step()
    region.send(read_seq=0, shift=0.3)
    read = region.read_cmd_position

    def concurrent_write() -> tuple[np.ndarray, np.ndarray, bool]:
        # the paired command lands between the plant's read of the stale echo and its target
        if region.py_cmd_seq == 2:
            region.send(read_seq=1, shift=0.4)
        return read()

    monkeypatch.setattr(region, "read_cmd_position", concurrent_write)
    plant.step()
    np.testing.assert_allclose(env.target.flatten(), region.pos)
    assert (plant.counts.adopted, plant.counts.stale) == (2, 0)
    # No newer command exists: the next boundary must wait, not replay py_cmd_seq 3.
    with pytest.raises(TimeoutError, match="(command|seq|stall)"):
        plant.step()
    assert plant.counts.adopted == 2


def test_reset_publishes_the_new_state_and_holds_it_until_the_paired_command(
    ka_head: Head, monkeypatch: pytest.MonkeyPatch
) -> None:
    plant, env, region, _, events = make_plant(ka_head, decimation=1)
    region.py_cmd_seq = 1
    env.done = True
    robot_answers(monkeypatch)
    monkeypatch.setattr(sim_worker.time, "time_ns", lambda: 123456789)
    plant.step()
    state = region.writes[-1]
    assert (state.reset_seq, state.done_mask, state.reset_wall_ns) == (1, 1, 123456789)
    assert plant.counts.resets == 1
    np.testing.assert_array_equal(state.q, state.target)
    assert not np.count_nonzero(state.velocity)

    # The robot's pre-reset command lands first; the one it computes from the published
    # post-reset state answers the waiting boundary.
    env.done = False
    region.send(read_seq=0, shift=0.3)
    robot_answers(monkeypatch, lambda: region.send(read_seq=1, reset_seq=1, shift=0.5))
    events.clear()
    plant.step()
    assert events[0] == "command"
    np.testing.assert_allclose(env.target.flatten(), region.pos)
    assert (plant.counts.stale, plant.counts.adopted, plant.counts.dropped) == (1, 2, 0)
    assert plant.counts.waits == 1
    assert region.writes[-1].reset_wall_ns == state.reset_wall_ns
    assert region.writes[-1].done_mask == 1
    assert region.writes[-1].reset_seq == 1
    assert region.cpp_seq == len(region.writes) == 2


def test_boundary_counts_an_older_read_stale_and_waits_for_the_paired_command(
    ka_head: Head, monkeypatch: pytest.MonkeyPatch
) -> None:
    plant, env, region, _, events = make_plant(ka_head, decimation=1)
    region.py_cmd_seq = 1
    plant.step()
    region.send(read_seq=0, shift=0.3)
    robot_answers(monkeypatch, lambda: None, lambda: region.send(read_seq=1, shift=0.5))
    events.clear()
    plant.step()
    assert len(env.commands) == 2, "the stale command must never reach the env"
    np.testing.assert_allclose(env.target.flatten(), region.pos)
    assert events.index("command") < events.index("physics")
    assert (plant.counts.stale, plant.counts.adopted, plant.counts.waits) == (1, 2, 1)


@pytest.mark.parametrize("booted", [False, True])
def test_boundary_refuses_a_command_read_from_an_unpublished_count(
    ka_head: Head, booted: bool
) -> None:
    plant, _, region, _, events = make_plant(ka_head, decimation=1)
    if booted:
        region.py_cmd_seq = 1
        plant.step()
        events.clear()
    region.send(read_seq=region.cpp_seq + 1)
    with pytest.raises(RuntimeError, match="not published"):
        plant.step()
    assert "physics" not in events
    assert plant.counts.adopted == int(booted)


def test_boot_grace_ends_at_the_first_command_even_a_stale_one(
    ka_head: Head, monkeypatch: pytest.MonkeyPatch
) -> None:
    plant, env, region, _, _ = make_plant(ka_head, decimation=1)
    for _ in range(3):
        plant.step()
    assert (plant.counts.waits, plant.counts.adopted, plant.counts.stale) == (0, 0, 0)
    # computed from publish 2 and landing after publish 3: never adopted
    region.send(read_seq=2, shift=0.3)
    robot_answers(monkeypatch, lambda: region.send(read_seq=3, shift=0.5))
    plant.step()
    assert len(env.commands) == 1
    np.testing.assert_allclose(env.target.flatten(), region.pos)
    assert (plant.counts.stale, plant.counts.adopted, plant.counts.waits) == (1, 1, 1)
    with pytest.raises(TimeoutError, match="(command|seq|stall)"):
        plant.step()


def test_boundary_follows_a_robot_reading_between_publishes_the_plant_started_on(
    ka_head: Head, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The robot's gate takes its phase from the count it attached at; the plant takes it from
    the robot's reads, so no attach phase leaves the robot waiting on a count the plant holds."""
    plant, env, region, _, _ = make_plant(ka_head, decimation=2)
    plant.step()
    plant.step()
    region.send(read_seq=1, shift=0.3)
    plant.step()  # the robot is due at 3: step on to it, holding
    assert (plant.counts.stale, plant.counts.waits, len(env.commands)) == (1, 0, 0)
    assert region.cpp_seq == 3
    robot_answers(monkeypatch, lambda: region.send(read_seq=3, shift=0.5))
    plant.step()
    np.testing.assert_allclose(env.target.flatten(), region.pos)
    plant.step()  # mid-period: no read
    robot_answers(monkeypatch, lambda: region.send(read_seq=5, shift=0.5))
    plant.step()
    np.testing.assert_allclose(env.target.flatten(), region.pos)
    assert (plant.counts.stale, plant.counts.adopted, plant.counts.waits) == (1, 2, 2)


def test_boundary_waits_where_it_stands_for_a_robot_that_fell_behind_at_boot(
    ka_head: Head, monkeypatch: pytest.MonkeyPatch
) -> None:
    plant, env, region, _, _ = make_plant(ka_head, decimation=2)
    for _ in range(5):
        plant.step()
    # Read at 1, landing at 5: the robot is due already; it read 4 before the plant stopped,
    # so the plant steps on to 6, where the robot reads next.
    region.send(read_seq=1, shift=0.3)
    robot_answers(monkeypatch, lambda: region.send(read_seq=4, shift=0.3))
    plant.step()
    assert (plant.counts.stale, plant.counts.waits, len(env.commands)) == (2, 1, 0)
    assert region.cpp_seq == 6
    robot_answers(monkeypatch, lambda: region.send(read_seq=6, shift=0.5))
    plant.step()
    np.testing.assert_allclose(env.target.flatten(), region.pos)
    assert (plant.counts.stale, plant.counts.adopted, plant.counts.waits) == (2, 1, 2)


def test_step_adopts_every_command_at_lag_zero(ka_head: Head) -> None:
    plant, _, region, _, _ = make_plant(ka_head, decimation=1)
    region.py_cmd_seq = 1
    plant.step()
    region.send(read_seq=1, shift=0.3)
    plant.step()
    assert plant.counts.lags == {0: plant.counts.adopted} == {0: 2}


def never_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    """A free-running plant that polls the robot fails the test."""

    def sleep(seconds: float) -> None:
        raise AssertionError("the free-running plant waited")

    clock = SimpleNamespace(
        monotonic=time.monotonic,
        time_ns=time.time_ns,
        sleep=sleep,
        clock_gettime_ns=time.clock_gettime_ns,
        CLOCK_MONOTONIC=time.CLOCK_MONOTONIC,
    )
    monkeypatch.setattr(sim_worker, "time", clock)


def test_free_run_adopts_a_command_before_the_next_physics_step_at_any_count(
    ka_head: Head, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No boundary: a command acts on the first physics step after it lands, whatever the count;
    its lag is the steps from the publish the robot read to the plant's last."""
    plant, env, region, _, events = make_plant(ka_head, decimation=2, lockstep="off")
    never_waits(monkeypatch)
    for _ in range(3):
        plant.step()
    assert (plant.counts.adopted, region.reads) == (0, 0)
    region.send(read_seq=3, shift=0.3)  # read the last publish, an odd count
    events.clear()
    plant.step()
    assert events.index("command") < events.index("physics")
    np.testing.assert_allclose(env.target.flatten(), region.pos)
    plant.step()
    region.send(read_seq=4, shift=0.2)  # one publish ago
    plant.step()
    np.testing.assert_allclose(env.target.flatten(), region.pos)
    plant.step()
    plant.step()
    region.send(read_seq=5, shift=0.1)  # three publishes ago, an even count
    plant.step()
    np.testing.assert_allclose(env.target.flatten(), region.pos)
    assert plant.counts.lags == {0: 1, 1: 1, 3: 1}
    assert (plant.counts.adopted, plant.counts.stale, plant.counts.waits) == (3, 2, 0)
    assert region.reads == len(env.commands) == 3
    assert region.cpp_seq == plant.counts.steps == 9


def test_free_run_never_waits_for_a_silent_robot(
    ka_head: Head, monkeypatch: pytest.MonkeyPatch
) -> None:
    plant, env, region, _, _ = make_plant(ka_head, decimation=2, lockstep="off")
    never_waits(monkeypatch)
    region.send(read_seq=0, shift=0.3)
    for _ in range(20):
        plant.step()
    np.testing.assert_allclose(env.target.flatten(), region.pos)
    assert region.reads == len(env.commands) == plant.counts.adopted == 1
    assert (plant.counts.waits, plant.counts.steps, region.cpp_seq) == (0, 20, 20)


def test_free_run_drops_a_command_computed_before_the_reset_and_holds(
    ka_head: Head, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reset window: a command read before the reset and landing after it is
    dropped; the post-reset hold stays until the robot's first post-reset command."""
    plant, env, region, _, _ = make_plant(ka_head, decimation=2, lockstep="off")
    never_waits(monkeypatch)
    region.send(read_seq=0, shift=0.3)
    plant.step()
    env.done = True
    plant.step()
    env.done = False
    held = region.writes[-1]
    assert held.reset_seq == 1
    np.testing.assert_array_equal(held.q, held.target)
    commands = len(env.commands)
    region.send(read_seq=1, reset_seq=0, shift=0.3)
    plant.step()
    assert len(env.commands) == commands
    np.testing.assert_array_equal(region.writes[-1].target, held.q)
    assert (plant.counts.dropped, plant.counts.stale, plant.counts.adopted) == (1, 1, 1)
    region.send(read_seq=3, reset_seq=1, shift=0.5)
    plant.step()
    np.testing.assert_allclose(env.target.flatten(), region.pos)
    assert plant.counts.lags == {0: 2}
    assert (plant.counts.dropped, plant.counts.adopted, plant.counts.waits) == (1, 2, 0)


def test_free_run_reset_drops_two_commands_when_the_plant_outran_the_robot(
    ka_head: Head, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The documented bound: the command in flight across the reset and the one the robot then
    reads from the last pre-reset publish are both dropped; its next read is post-reset."""
    plant, env, region, _, _ = make_plant(ka_head, decimation=2, lockstep="off")
    never_waits(monkeypatch)
    for _ in range(5):
        plant.step()
    env.done = True
    plant.step()
    env.done = False
    region.send(read_seq=3, reset_seq=0, shift=0.3)
    plant.step()
    region.send(read_seq=5, reset_seq=0, shift=0.4)
    plant.step()
    assert (plant.counts.resets, plant.counts.dropped, plant.counts.adopted) == (1, 2, 0)
    region.send(read_seq=7, reset_seq=1, shift=0.5)
    plant.step()
    np.testing.assert_allclose(env.target.flatten(), region.pos)
    assert (plant.counts.dropped, plant.counts.adopted, plant.counts.lags) == (2, 1, {1: 1})


def test_free_run_adopts_the_newest_of_two_commands_between_steps(
    ka_head: Head, monkeypatch: pytest.MonkeyPatch
) -> None:
    plant, env, region, _, _ = make_plant(ka_head, decimation=2, lockstep="off")
    never_waits(monkeypatch)
    region.send(read_seq=0, shift=0.3)
    region.send(read_seq=0, shift=0.4)
    plant.step()
    assert len(env.commands) == plant.counts.adopted == 1
    np.testing.assert_allclose(env.target.flatten(), region.pos)


def test_free_run_refuses_a_command_read_from_an_unpublished_count(ka_head: Head) -> None:
    plant, _, region, _, events = make_plant(ka_head, decimation=2, lockstep="off")
    plant.step()
    events.clear()
    region.send(read_seq=region.cpp_seq + 1)
    with pytest.raises(RuntimeError, match="not published"):
        plant.step()
    assert "physics" not in events
    assert plant.counts.adopted == 0


def updates(counter: EpisodeSuccessCounter, success: list[bool], done: list[bool]) -> list[str]:
    return [record.line() for record in counter.update(torch.tensor(success), torch.tensor(done))]


def test_counter_counts_only_episodes_begun_after_start_latching_success_to_the_done() -> None:
    counter = EpisodeSuccessCounter(2, "cpu", physics_steps_per_update=1)
    assert updates(counter, [True, False], [True, False]) == []  # before start
    counter.start()
    # in progress at start: env 1's, and env 0's begun before it, are not counted
    assert updates(counter, [False, True], [False, True]) == []
    assert updates(counter, [True, False], [True, False]) == []
    # a success earlier in the episode latches; two dones in one step take successive indices
    assert updates(counter, [True, False], [False, False]) == []
    assert updates(counter, [False, False], [True, True]) == [
        "episode=1 env=0 steps=2 success=1 rate=1/1",
        "episode=2 env=1 steps=3 success=0 rate=1/2",
    ]
    # the latch clears at the done; a success on the done step alone counts
    assert updates(counter, [False, False], [True, False]) == [
        "episode=3 env=0 steps=1 success=0 rate=1/3",
    ]
    assert updates(counter, [False, True], [False, True]) == [
        "episode=4 env=1 steps=2 success=1 rate=2/4",
    ]
    assert (counter.episodes, counter.successes) == (4, 2)


def test_counter_reports_episode_length_in_physics_steps() -> None:
    counter = EpisodeSuccessCounter(1, "cpu", physics_steps_per_update=3)
    counter.start()
    assert updates(counter, [False], [True]) == []  # the episode in progress at start
    assert updates(counter, [False], [False]) == []
    assert updates(counter, [False], [True]) == ["episode=1 env=0 steps=6 success=0 rate=0/1"]
    with pytest.raises(ValueError, match="physics_steps_per_update must be positive, got 0"):
        EpisodeSuccessCounter(1, "cpu", physics_steps_per_update=0)


def test_success_key_is_the_plans_declared_success_truncation(head: Head) -> None:
    key = success_key(head.plan, "the head's plan")
    assert key.rpartition(".")[2] == "success_truncated"
    assert key in head.plan["processes"][PROCESS.SIM]["outputs"].values()


def without_success(plan: dict[str, Any]) -> dict[str, Any]:
    """The plan as exported before the sim process declared its success surface."""
    plan = copy.deepcopy(plan)
    sim = plan["processes"][PROCESS.SIM]
    for side in ("outputs", "output_shapes", "output_dtypes"):
        del sim[side][PORT.SUCCESS]
    return plan


def test_refuse_plan_without_a_success_surface_naming_it(ka_head: Head, tmp_path: Path) -> None:
    plan_path, sidecar = artifacts(ka_head, tmp_path)
    plan_path.write_text(json.dumps(without_success(ka_head.plan)))
    with pytest.raises(ValueError, match=f"declares no {PORT.SUCCESS!r} output") as caught:
        setup_plant(ka_head, plan_path, sidecar)
    assert str(plan_path) in str(caught.value) and "re-export" in str(caught.value)


def run_episodes(plant: sim_worker.ProgramSimPlant, env: FakeEnv, script: list[str]) -> None:
    """One plant step per character: ``.`` mid-episode, ``s`` a success truncation mid-episode,
    ``x`` a done, ``S`` a done whose step alone computed the success truncation."""
    for step in script:
        env.done = step in "xS"
        env.success = step in "sS"
        plant.step()


@pytest.mark.parametrize("lockstep", sim_worker.LOCKSTEP_MODES)
def test_plant_counts_the_raw_success_of_episodes_begun_after_the_first_command(
    ka_head: Head, lockstep: str, capsys: pytest.CaptureFixture[str]
) -> None:
    # one command: a control period longer than the run, so a lockstep plant never waits again
    plant, env, region, _, _ = make_plant(ka_head, decimation=1000, lockstep=lockstep)
    run_episodes(plant, env, "..S")  # boot grace: no command yet
    region.send(read_seq=region.cpp_seq, reset_seq=1)
    run_episodes(plant, env, "S")  # the episode in progress at the first command
    assert plant.counts.adopted == 1
    run_episodes(plant, env, "..S" + ".x" + "S" + ".s..x")
    assert (plant.counts.episodes, plant.counts.successes, plant.counts.resets) == (4, 3, 6)
    assert capsys.readouterr().out.splitlines() == [
        "episode=1 env=0 steps=3 success=1 rate=1/1",
        "episode=2 env=0 steps=2 success=0 rate=1/2",
        "episode=3 env=0 steps=1 success=1 rate=2/3",
        "episode=4 env=0 steps=5 success=1 rate=3/4",
    ]


def test_refuse_an_unsupported_lockstep_mode(ka_head: Head) -> None:
    with pytest.raises(ValueError, match="'off', 'step'"):
        make_plant(ka_head, lockstep="free")


@pytest.mark.parametrize("lockstep", sim_worker.LOCKSTEP_MODES)
def test_interrupt_swallowed_inside_a_kit_callback_still_stops_the_run(
    ka_head: Head, lockstep: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kit prints and swallows a KeyboardInterrupt raised in its callbacks (the launcher's stop
    reached a free-running plant inside env.step): the flag ends the run after that step, and
    outside Kit the interrupt still raises."""
    plant, env, _, _, _ = make_plant(ka_head, lockstep=lockstep)
    physics = env.step

    def kit_step() -> torch.Tensor:
        if plant.counts.steps == 3:
            try:
                signal.raise_signal(signal.SIGINT)
            except KeyboardInterrupt:
                pass  # omni.kit.async_engine's run_once callback
        return physics()

    monkeypatch.setattr(env, "step", kit_step)
    previous = signal.getsignal(signal.SIGINT)
    try:
        stopped = sim_worker.stop_on_interrupt()
        assert plant.run(lambda steps: stopped.is_set()).steps == 4
        with pytest.raises(KeyboardInterrupt):
            signal.raise_signal(signal.SIGINT)
    finally:
        signal.signal(signal.SIGINT, previous)


def test_camera_frames_precede_the_single_atomic_state_publication(ka_head: Head) -> None:
    plant, env, region, cameras, events = make_plant(ka_head)
    for index, (port, key) in enumerate(env.ports.cameras.items(), start=1):
        env.values[key].fill_(index)
    plant.step()
    assert events == ["physics", *cameras, "state"]
    for port, camera in cameras.items():
        np.testing.assert_array_equal(
            camera.frames[-1], env.values[env.ports.cameras[port]].numpy()[0]
        )
    assert len({camera.stamps[-1] for camera in cameras.values()}) == 1
    assert region.cpp_seq == len(region.writes) == 1


# The gazed plan that streams no TacMap: ``make_plant`` hands its plant no TacMap socket.
@pytest.fixture(
    scope="module",
    params=[case for case in DEPLOY_CASES if "Foveated" in case.id and "Tactile" not in case.id],
    ids=lambda case: case.id,
)
def gazed_head(request: pytest.FixtureRequest) -> Head:
    return _export(request.param)


def test_foveated_plan_crosses_the_lens_frame_and_the_instruction(gazed_head: Head) -> None:
    ports = sim_worker.plant_ports(gazed_head.plan)
    assert set(ports.cameras) == {PORT.IMG_LEFT_RAW}
    assert set(ports.streams) == set(ports.stream_specs) == {PORT.INSTRUCTION_INDEX}
    assert ports.stream_specs[PORT.INSTRUCTION_INDEX].dtype == torch.int64
    # The sim reads the policy's gaze as one more seeded input, which the plant never writes.
    gaze = gazed_head.plan["processes"][PROCESS.POLICY]["outputs"][PORT.GAZE_ANGLES_DEG]
    assert ports.seeds[gaze].shape == (1, 2)
    assert gaze not in ports.joint_targets


def test_plan_without_an_instruction_names_no_stream(ka_head: Head) -> None:
    assert sim_worker.plant_ports(ka_head.plan).streams == {}


def test_other_streams_publish_with_the_cameras_stamp_before_the_state(gazed_head: Head) -> None:
    events: list[str] = []
    ports = sim_worker.plant_ports(gazed_head.plan)
    streams = {port: FakeStream(port, events) for port in ports.streams}
    plant, env, _, _, _ = make_plant(gazed_head, decimation=1, events=events, streams=streams)
    key = env.ports.streams[PORT.INSTRUCTION_INDEX]
    env.values[key].fill_(7)
    plant.step()
    assert events == ["physics", *env.ports.cameras, *streams, "state"]
    stream = streams[PORT.INSTRUCTION_INDEX]
    np.testing.assert_array_equal(stream.values[-1], env.values[key].numpy())
    assert stream.values[-1].dtype == np.int64
    assert stream.stamps[-1] > 0


def test_refuse_a_plant_without_the_plans_stream_region(gazed_head: Head) -> None:
    env = FakeEnv(gazed_head, [])
    region = FakeRegion([], np.zeros(env.target.numel()), np.zeros(env.target.numel()))
    with pytest.raises(ValueError, match="stream regions"):
        sim_worker.ProgramSimPlant(
            env,
            region,
            ports=env.ports,
            cameras={port: FakeCamera(port, []) for port in env.ports.cameras},
            streams={},
            tactile=None,
            truth=None,
            control_decimation=2,
            lockstep="step",
            stall_timeout_s=1,
            success=env.success_key,
        )


@dataclass
class FakeView:
    """A truth stream that logs when the plant drives it."""

    name: str
    events: list[str]
    envs: list[Any] = field(default_factory=list)

    def publish(self, env: Any) -> None:
        self.events.append(self.name)
        self.envs.append(env)

    def close(self) -> None:
        self.events.append(f"close {self.name}")


def test_the_truth_follows_the_single_atomic_state_publication(ka_head: Head) -> None:
    events: list[str] = []
    truth = FakeView("truth", events)
    plant, env, region, cameras, _ = make_plant(ka_head, events=events, truth=truth)
    plant.step()
    assert events == ["physics", *cameras, "state", "truth"]
    assert truth.envs == [env, env]  # the boot publish's, then the step's


def test_close_closes_the_regions_then_the_truth(ka_head: Head) -> None:
    events: list[str] = []
    truth = FakeView("truth", events)
    plant, _, _, cameras, _ = make_plant(ka_head, events=events, truth=truth)
    plant.close()
    closed = ["close region", *(f"close {port}" for port in cameras)]
    assert events == [*closed, "close truth"]


def test_truth_stream_publishes_the_object_pose_at_most_at_its_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dex_tensors.network_transport import NetworkTensorBuffer

    from dextrah.deployment.viser_streams import TRUTH_FRAME, TRUTH_FRAME_SPEC

    position_key, rotation_key = OBJECT_POSE_KEYS
    pose = {
        position_key: torch.tensor([[0.1, -0.2, 0.3]]),
        rotation_key: torch.tensor([[0.0, 0.0, 0.6, 0.8]]),
    }
    reads: list[str] = []

    def read(key: str) -> torch.Tensor:
        reads.append(key)
        return pose[key]

    (port,) = free_ports(1)
    stream = sim_worker.TruthStream("127.0.0.1", port, rate_hz=1.0)
    viewer = NetworkTensorBuffer(
        tensor_name=TRUTH_FRAME,
        shape=(1,),
        dtype=torch.float32,
        is_producer=False,
        bind=False,
        host="localhost",
        port=port,
        is_dict=True,
        dict_spec=TRUTH_FRAME_SPEC,
    )
    clock = [100.0]
    monkeypatch.setattr("dextrah.deployment.viser_streams.time.monotonic", lambda: clock[0])
    try:
        env = SimpleNamespace(read=read)
        stream.publish(env)
        stream.publish(env)  # within the period: no frame, no read
        assert reads == [position_key, rotation_key]
        frame = None
        for _ in range(200):  # PUB/SUB drops the frames sent before the subscription joins
            clock[0] += 1.0
            stream.publish(env)
            _, frame, _ = viewer.consumer_acquire(timeout=0.01)
            if frame is not None:
                break
        assert frame is not None
        torch.testing.assert_close(frame["position"], pose[position_key])
        torch.testing.assert_close(frame["rotation_xyzw"], pose[rotation_key])
    finally:
        viewer.close()
        stream.close()


def _worker_main(argv: list[str]) -> None:
    with patch.object(sys, "argv", ["sim_worker", *argv]):
        sim_worker.main()


@pytest.mark.parametrize(
    ("tail", "error"),
    [
        (["--truth_port", "5591"], "--truth_port and --truth_hz go together"),
        (["--truth_hz", "10"], "--truth_port and --truth_hz go together"),
        (
            ["--truth_port", "5591", "--truth_hz", "0"],
            "--truth_hz: Publish rate must be positive, got 0.0",
        ),
    ],
    ids=["truth-without-rate", "rate-without-truth", "nonpositive-rate"],
)
def test_worker_refuses_a_view_without_its_meaning(
    ka_head: Head, tmp_path: Path, tail: list[str], error: str, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = tmp_path / "deployment_plan.json"
    plan.write_text(json.dumps(ka_head.plan))
    with pytest.raises(SystemExit) as caught:
        _worker_main([*_worker_argv(plan), *tail])
    assert caught.value.code == 2
    assert error in capsys.readouterr().err


def test_worker_refuses_a_truth_the_sim_does_not_compute(
    ka_head: Head, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stripped = copy.deepcopy(ka_head.plan)
    sim = stripped["processes"][PROCESS.SIM]
    sim["members"] = [member for member in sim["members"] if member != NODE.OBJECT_STATE]
    assert sim_worker.serves_object_pose(ka_head.plan)
    assert not sim_worker.serves_object_pose(stripped)
    plan = tmp_path / "deployment_plan.json"
    plan.write_text(json.dumps(stripped))
    with pytest.raises(SystemExit):
        _worker_main([*_worker_argv(plan), "--truth_port", "5591", "--truth_hz", "10"])
    assert f"no {NODE.OBJECT_STATE!r} node" in capsys.readouterr().err


def _worker_argv(plan: Path) -> list[str]:
    return [
        "--task", KA_LIFT, "--plan", str(plan), "--sidecar", "meta.pkl", "--env_hydra_args",
        "args.txt", "--shm_name", "unused", "--device", "cpu", "--seed", "0", "--lockstep", "off",
        "--bind_address", "127.0.0.1",
    ]  # fmt: skip


def test_camera_cycle_stamp_follows_all_host_copies(
    ka_head: Head, monkeypatch: pytest.MonkeyPatch
) -> None:
    plant, _, _, cameras, events = make_plant(ka_head)
    cpu = torch.Tensor.cpu

    def copy_to_host(value: torch.Tensor) -> torch.Tensor:
        copied = cpu(value)
        if value.ndim == 4 and value.dtype == torch.uint8:
            events.append("host copy complete")
        return copied

    def stamp(clock_id: int) -> int:
        assert clock_id == time.CLOCK_MONOTONIC
        events.append("stamp")
        return 123456789

    monkeypatch.setattr(torch.Tensor, "cpu", copy_to_host)
    monkeypatch.setattr(sim_worker.time, "clock_gettime_ns", stamp)
    plant.publish()
    assert events == [
        "command",
        "host copy complete",
        "host copy complete",
        "stamp",
        *cameras,
        "state",
    ]
    assert all(camera.stamps[-1] == 123456789 for camera in cameras.values())


def test_seed_every_sim_input_from_its_recorded_shape_and_dtype(head: Head) -> None:
    ports = sim_worker.plant_ports(head.plan)
    home = head.env.profile.cfg.home_position
    seeds = sim_worker.plant_seeds(head.plan, ports, home, "cpu")
    proc = head.plan["processes"][PROCESS.SIM]
    specs = input_specs(head.plan, PROCESS.SIM)
    assert set(seeds) == set(proc["inputs"].values())
    assert len(seeds) > 1
    for port, ref in proc["inputs"].items():
        value = seeds[ref]
        assert tuple(value.shape) == specs[port].shape, port
        assert value.dtype == specs[port].dtype, port
        if ref == ports.joint_targets[0]:
            expected = torch.as_tensor(home, dtype=value.dtype).reshape(value.shape)
            torch.testing.assert_close(value, expected)
            assert torch.count_nonzero(value) > 0, "zero joint targets are unsafe at boot"
        else:
            assert torch.count_nonzero(value) == 0, port


def test_seed_boundary_covers_every_robot_output_read_by_sim_members(head: Head) -> None:
    """A sim complement must declare all robot reads, including teacher-only observations."""
    processes = head.plan["processes"]
    robot_members = {
        member
        for process in processes.values()
        if not process["privileged"]
        for member in process["members"]
    }
    sim = processes[PROCESS.SIM]
    seeds = set(sim["inputs"].values())
    missing = {
        (member, key)
        for member in sim["members"]
        for key in head.program.graph.reads(member)
        if key.rpartition(".")[0] in robot_members and key not in seeds
    }
    assert not missing, f"sim members read robot outputs with no declared seed: {sorted(missing)}"


@pytest.mark.parametrize("dtype,shape", [("torch.bool", [3]), ("torch.int64", [2, 5])])
def test_seed_new_plan_input_needs_no_dtype_or_width_table(
    ka_head: Head, dtype: str, shape: list[int]
) -> None:
    plan = copy.deepcopy(ka_head.plan)
    proc = plan["processes"][PROCESS.SIM]
    proc["inputs"]["diagnostic"] = "new_source.diagnostic"
    proc["input_shapes"]["diagnostic"] = shape
    proc["input_dtypes"]["diagnostic"] = dtype
    ports = sim_worker.plant_ports(plan)
    seeds = sim_worker.plant_seeds(plan, ports, ka_head.env.profile.cfg.home_position, "cpu")
    value = seeds["new_source.diagnostic"]
    assert tuple(value.shape) == (1, *shape)
    assert str(value.dtype) == dtype
    assert torch.count_nonzero(value) == 0


@pytest.mark.parametrize("broken", ["width", "arm"])
def test_refuse_seed_home_that_disagrees_with_plan(head: Head, broken: str) -> None:
    ports = sim_worker.plant_ports(head.plan)
    home = list(head.env.profile.cfg.home_position)
    if broken == "width":
        home.pop()
    else:
        home[0] += 0.25
    with pytest.raises(ValueError) as caught:
        sim_worker.plant_seeds(head.plan, ports, home, "cpu")
    assert "home_position" in str(caught.value)
    assert PORT.HOME_TARGET in str(caught.value)
    assert ports.joint_targets[0] in str(caught.value)


def artifacts(head: Head, directory: Path, level: float | None = 0) -> tuple[Path, Path]:
    plan = directory / "deployment_plan.json"
    plan.write_text(json.dumps(head.plan))
    sidecar = directory / "checkpoint_meta.pkl"
    meta = CheckpointMetadata.from_program(head.program, task=head.case.id)
    meta.adr_level = level
    meta.save(str(sidecar))
    return plan, sidecar


def setup_plant(
    head: Head,
    plan: Path,
    sidecar: Path,
    tokens: tuple[str, ...] = (),
) -> sim_worker.PlantSetup:
    tactile_port = 19567 if sim_worker.plant_ports(head.plan).tactile is not None else None
    checkpoint, policy_config = write_pinned_run(head.case.id, plan.parent, stand_in_run_tree_pins)
    return sim_worker.plant_setup(
        task=head.case.id,
        plan_path=plan,
        sidecar=sidecar,
        env_hydra_args=tokens,
        device="cpu",
        seed=137,
        tactile_port=tactile_port,
        checkpoint=str(checkpoint),
        policy_config=str(policy_config),
    )


def test_plant_env_refuses_a_built_env_off_one_physics_step() -> None:
    env = SimpleNamespace(cfg=SimpleNamespace(decimation=2))
    with pytest.raises(ValueError, match="env.decimation=1, not decimation 2"):
        sim_worker._ProgramPlantEnv(env, ("q_target", "qd_target"))


@pytest.mark.parametrize("level", [0, 3, 50])
def test_adr_pin_preserves_the_sidecar_level_and_disables_advancement(
    head: Head, tmp_path: Path, level: int
) -> None:
    plan, sidecar = artifacts(head, tmp_path, level)
    setup = setup_plant(head, plan, sidecar)
    assert setup.adr_level == level
    assert setup.cfg.starting_adr_increments == level
    assert setup.cfg.enable_adr_advancement is False
    assert setup.cfg.decimation == 1
    assert setup.control_decimation == head.env.cfg.decimation
    assert setup.cfg.seed == 137
    assert setup.robot_type == robot_type_for_profile(head.env.profile.cfg.name)
    table = head.plan["processes"][PROCESS.FABRIC]["frozen_nominals"][PORT.TABLE_TRANSFORMS]
    np.testing.assert_array_equal(setup.cfg.table_pose_override, table)
    # The real sim builder repeats ADR resolution on the frozen cfg and must keep the plan.
    from dextrah.deployment.checkpoint_metadata import plan_declaration_digest

    env = copy.copy(head.env)
    env.cfg = setup.cfg
    env.profile = setup.profile
    env.num_envs = 1
    env.episode_length_buf = torch.zeros(1, dtype=torch.long)
    program = env.cfg.build_program(env)
    assert (
        plan_declaration_digest(program.graph, program.deployment_plan) == head.plan["plan_digest"]
    )
    assert setup.cfg.starting_adr_increments == level
    assert setup.cfg.enable_adr_advancement is False
    # The exported SIM process keeps the stepper, which pins the first reset's ranges.
    assert NODE.ADR_STEPPER in setup.plan["processes"][PROCESS.SIM]["members"]
    stepper = ADRHandle(program).stepper
    assert isinstance(stepper, ADRStepperNode)
    assert stepper.cfg.starting_adr_increments == level
    assert stepper.cfg.enable_adr_advancement is False


def test_adr_start_sidecar_overrides_a_recorded_max_flag_only_on_the_plant(
    ka_head: Head, tmp_path: Path
) -> None:
    tokens = ("env.start_at_max_adr=True", "env.starting_adr_increments=7")
    run = sim_worker.program_scaffold(ka_head.case.id, "cpu", tokens)
    assert run.cfg.starting_adr_increments == run.cfg.num_adr_increments
    plan, sidecar = artifacts(ka_head, tmp_path, 3)
    setup = setup_plant(ka_head, plan, sidecar, tokens)
    assert setup.cfg.starting_adr_increments == 3
    assert setup.cfg.enable_adr_advancement is False
    assert run.cfg.starting_adr_increments == run.cfg.num_adr_increments


def test_adr_start_plant_adapts_only_its_declared_fields(head: Head, tmp_path: Path) -> None:
    run = sim_worker.program_scaffold(head.case.id, "cpu", [])
    plan, sidecar = artifacts(head, tmp_path, 3)
    setup = setup_plant(head, plan, sidecar)
    adapted = {
        "decimation",
        "min_steps_for_dr_change",
        "physics_reset_dwell",
        "seed",
        "starting_adr_increments",
        "enable_adr_advancement",
        "start_at_max_adr",
        "deploy_build",
        "table_pose_override",
    }
    plant_cfg, run_cfg = setup.cfg.to_dict(), run.cfg.to_dict()
    # The instructed clutter lifts re-derive their render interval from the decimation once
    # the overrides are in, so their plants render on every physics step; every other cfg's
    # plant keeps the run's interval.
    run_interval = run_cfg["sim"].pop("render_interval")
    plant_interval = plant_cfg["sim"].pop("render_interval")
    if isinstance(run.cfg, DextrahRizonSharpaInstructedClutterLiftProgramEnvCfg):
        assert (run_interval, plant_interval) == (run.cfg.decimation, setup.cfg.decimation)
    else:
        assert plant_interval == run_interval
    assert {key: value for key, value in plant_cfg.items() if key not in adapted} == {
        key: value for key, value in run_cfg.items() if key not in adapted
    }


def test_plant_of_the_foveated_plan_sends_the_lens_frame_the_plan_states(
    gazed_head: Head, tmp_path: Path
) -> None:
    """A plant's foveated camera sends its lens's whole frame, as a robot's does, and that is
    the frame the run's plan states: the plant's ports are the plan's, and the plant's program
    serves the run's declaration."""
    from dextrah.deployment.checkpoint_metadata import plan_declaration_digest

    plan, sidecar = artifacts(gazed_head, tmp_path, 3)
    setup = setup_plant(gazed_head, plan, sidecar)
    planned = sim_worker.plant_ports(gazed_head.plan)
    assert planned.camera_specs[PORT.IMG_LEFT_RAW] == PortSpec((1, 1200, 1920, 3), torch.uint8)
    assert setup.ports == planned

    env = copy.copy(gazed_head.env)
    env.cfg = setup.cfg
    env.profile = setup.profile
    env.num_envs = 1
    env.episode_length_buf = torch.zeros(1, dtype=torch.long)
    program = env.cfg.build_program(env)
    assert (
        plan_declaration_digest(program.graph, program.deployment_plan)
        == gazed_head.plan["plan_digest"]
    )


def test_plant_of_a_plan_without_a_foveated_camera_keeps_the_plans_camera_specs(
    ka_head: Head, tmp_path: Path
) -> None:
    plan, sidecar = artifacts(ka_head, tmp_path, 3)
    assert setup_plant(ka_head, plan, sidecar).ports == sim_worker.plant_ports(ka_head.plan)


def test_plant_states_the_adr_patience_in_physics_steps(ka_head: Head, tmp_path: Path) -> None:
    run = sim_worker.program_scaffold(ka_head.case.id, "cpu", [])
    assert (run.cfg.decimation, run.cfg.min_steps_for_dr_change) == (2, 3000)
    plan, sidecar = artifacts(ka_head, tmp_path, 3)
    setup = setup_plant(ka_head, plan, sidecar)
    assert (setup.cfg.decimation, setup.cfg.min_steps_for_dr_change) == (1, 6000)


def test_plant_states_the_reset_dwell_in_physics_steps(ka_head: Head, tmp_path: Path) -> None:
    tokens = ("env.physics_reset_dwell=1200",)
    run = sim_worker.program_scaffold(ka_head.case.id, "cpu", tokens)
    assert (run.cfg.decimation, run.cfg.physics_reset_dwell) == (2, 1200)
    plan, sidecar = artifacts(ka_head, tmp_path, 3)
    setup = setup_plant(ka_head, plan, sidecar, tokens)
    assert (setup.cfg.decimation, setup.cfg.physics_reset_dwell) == (1, 2400)


def test_seed_builder_creates_the_declared_episodic_region(
    head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real builder and SHM transport, replacing only the simulator env."""
    plan, sidecar = artifacts(head, tmp_path)
    setup = setup_plant(head, plan, sidecar)
    fake = FakeEnv(head, [])
    construction = {}

    def fake_env(cfg: Any, seeds: dict[str, torch.Tensor]) -> SimpleNamespace:
        assert cfg.deploy_build == setup.cfg.deploy_build
        home = torch.as_tensor(head.env.profile.cfg.home_position)
        torch.testing.assert_close(seeds[setup.ports.joint_targets[0]].flatten(), home)
        return SimpleNamespace(program=head.program, reset=lambda: None)

    def region_factory(name: str, **kwargs: Any) -> SimRobotSharedMemory:
        construction.update(kwargs)
        return SimRobotSharedMemory(name, **kwargs)

    monkeypatch.setattr(sim_worker, "_plant_env", fake_env)
    monkeypatch.setattr(sim_worker, "_ProgramPlantEnv", lambda env, targets: fake)
    monkeypatch.setattr(sim_worker, "SimRobotSharedMemory", region_factory)
    name = f"program_seed_{uuid.uuid4().hex}"
    plant = sim_worker.build_plant(setup, name, "off", truth=None, bind_address="127.0.0.1")
    try:
        assert construction == {
            "num_joints": len(head.env.profile.cfg.joint_names),
            "robot_type": robot_type_for_profile(head.env.profile.cfg.name),
            "joint_names": head.env.profile.cfg.joint_names,
            "episodic": True,
        }
        client = ShmClient(name, fake.target.numel())
        try:
            q, qd, seq, reset, mask, wall = client.read_state_episodic()
            np.testing.assert_array_equal(q, fake.values[fake.ports.joints[0]].flatten())
            np.testing.assert_array_equal(qd, fake.values[fake.ports.joints[1]].flatten())
            assert (seq, reset, mask, wall) == (1, 0, 0, 0)
            for port in (*setup.ports.cameras, *setup.ports.streams):
                assert Path(f"/dev/shm/shm_{name}_{port}").exists()
            # The robot's gaze stays in its own process: the plant makes it no region.
            assert not Path(f"/dev/shm/shm_{name}_{PORT.GAZE_ANGLES_DEG}").exists()
        finally:
            client.close()
    finally:
        plant.close()


def test_builder_takes_the_simulators_first_step_before_a_robot_can_read_its_clock(
    ka_head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A simulator's first step can take seconds (Newton captures its solver's graph), which a
    robot reading the region would see as a stalled clock. The builder takes that step before
    the region exists, and the state it publishes is a reset's."""
    plan, sidecar = artifacts(ka_head, tmp_path)
    setup = setup_plant(ka_head, plan, sidecar)
    events: list[str] = []
    fake = FakeEnv(ka_head, events)
    env = SimpleNamespace(program=ka_head.program, reset=lambda: events.append("reset"))

    def region_factory(name: str, **kwargs: Any) -> SimRobotSharedMemory:
        events.append("region")
        return SimRobotSharedMemory(name, **kwargs)

    monkeypatch.setattr(sim_worker, "_plant_env", lambda cfg, seeds: env)
    monkeypatch.setattr(sim_worker, "_ProgramPlantEnv", lambda env, targets: fake)
    monkeypatch.setattr(sim_worker, "SimRobotSharedMemory", region_factory)
    plant = sim_worker.build_plant(
        setup,
        f"program_first_step_{uuid.uuid4().hex}",
        "off",
        truth=None,
        bind_address="127.0.0.1",
    )
    try:
        # "command" is the boot publish holding the post-reset joints as the target.
        assert events == ["reset", "physics", "reset", "region", "command"]
        # The step is the builder's: the plant has counted none.
        assert plant.counts.steps == 0
    finally:
        plant.close()


def test_a_truth_that_fails_to_build_leaves_no_region(
    ka_head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan, sidecar = artifacts(ka_head, tmp_path)
    setup = setup_plant(ka_head, plan, sidecar)
    env = SimpleNamespace(
        program=ka_head.program,
        reset=lambda: None,
        scene=SimpleNamespace(env_origins=torch.zeros(1, 3)),
    )
    created: list[str] = []

    def region(name: str, **kwargs: Any) -> None:
        created.append(name)

    monkeypatch.setattr(sim_worker, "_plant_env", lambda cfg, seeds: env)
    # The builder takes the env's first step before it builds a view.
    fake = FakeEnv(ka_head, [])
    monkeypatch.setattr(sim_worker, "_ProgramPlantEnv", lambda env, targets: fake)
    monkeypatch.setattr(sim_worker, "SimRobotSharedMemory", region)
    monkeypatch.setattr(sim_worker, "SimCameraSharedMemory", region)
    # the gate refuses a rate the worker's parser would have
    with pytest.raises(ValueError):
        sim_worker.build_plant(
            setup,
            f"program_view_{uuid.uuid4().hex}",
            "off",
            truth=(free_ports(1)[0], 0.0),
            bind_address="127.0.0.1",
        )
    assert created == []


def test_busy_truth_port_closes_regions_before_build_plant_raises(
    ka_head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zmq

    plan, sidecar = artifacts(ka_head, tmp_path)
    setup = setup_plant(ka_head, plan, sidecar)
    fake = FakeEnv(ka_head, [])
    position, rotation = OBJECT_POSE_KEYS
    fake.values[position] = torch.zeros(1, 3)
    fake.values[rotation] = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    env = SimpleNamespace(program=ka_head.program, reset=lambda: None)
    regions: list[SimRobotSharedMemory | SimCameraSharedMemory] = []

    def region_factory(
        name: str, *, num_joints: int, robot_type: int, joint_names: list[str], episodic: bool
    ) -> SimRobotSharedMemory:
        region = SimRobotSharedMemory(name, num_joints, robot_type, joint_names, episodic)
        regions.append(region)
        return region

    def camera_factory(name: str, *, color_width: int, color_height: int) -> SimCameraSharedMemory:
        region = SimCameraSharedMemory(name, color_width=color_width, color_height=color_height)
        regions.append(region)
        return region

    monkeypatch.setattr(sim_worker, "_plant_env", lambda cfg, seeds: env)
    monkeypatch.setattr(sim_worker, "_ProgramPlantEnv", lambda env, targets: fake)
    monkeypatch.setattr(sim_worker, "SimRobotSharedMemory", region_factory)
    monkeypatch.setattr(sim_worker, "SimCameraSharedMemory", camera_factory)
    name = f"program_busy_truth_{uuid.uuid4().hex}"
    occupied = zmq.Context.instance().socket(zmq.PUB)
    port = occupied.bind_to_random_port("tcp://127.0.0.1")
    try:
        with pytest.raises(zmq.ZMQError, match="Address already in use"):
            sim_worker.build_plant(setup, name, "off", truth=(port, 30.0), bind_address="127.0.0.1")
        assert not Path(f"/dev/shm/shm_{name}").exists()
        for camera in setup.ports.cameras:
            assert not Path(f"/dev/shm/shm_{name}_{camera}").exists()
    finally:
        occupied.close(linger=0)
        for region in regions:
            region.close()


def test_refuse_missing_sidecar(ka_head: Head, tmp_path: Path) -> None:
    plan, sidecar = artifacts(ka_head, tmp_path)
    sidecar.unlink()
    with pytest.raises(
        FileNotFoundError, match="checkpoint_meta.pkl: the plant pins its ADR level from"
    ):
        setup_plant(ka_head, plan, sidecar)


@pytest.mark.parametrize("level", [None, -1, 0.25, float("nan"), float("inf"), 100000])
def test_refuse_invalid_adr_sidecar_level(
    ka_head: Head, tmp_path: Path, level: float | None
) -> None:
    plan, sidecar = artifacts(ka_head, tmp_path, level)
    with pytest.raises(ValueError) as caught:
        setup_plant(ka_head, plan, sidecar)
    assert "adr" in str(caught.value).lower()
    assert sidecar.name in str(caught.value)


@pytest.mark.parametrize("past_the_end", [False, True])
def test_refuse_adr_level_outside_the_curriculum(
    ka_head: Head, tmp_path: Path, past_the_end: bool
) -> None:
    """An ADR level outside 0..num_adr_increments is refused."""
    top = sim_worker.program_scaffold(ka_head.case.id, "cpu", []).cfg.num_adr_increments
    plan, sidecar = artifacts(ka_head, tmp_path, top + 1 if past_the_end else -1)
    with pytest.raises(ValueError, match=f"starting_adr_increments=.*must lie in 0..{top}"):
        setup_plant(ka_head, plan, sidecar)


def test_refuse_plan_without_sim_process(ka_head: Head, tmp_path: Path) -> None:
    plan_path, sidecar = artifacts(ka_head, tmp_path)
    plan = copy.deepcopy(ka_head.plan)
    del plan["processes"][PROCESS.SIM]
    plan_path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="sim"):
        setup_plant(ka_head, plan_path, sidecar)


def test_refuse_profile_without_robot_type(
    ka_head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan, sidecar = artifacts(ka_head, tmp_path)
    scaffold = sim_worker.program_scaffold

    def unknown_profile(*args: Any, **kwargs: Any) -> Any:
        env = scaffold(*args, **kwargs)
        env.profile.cfg.name = "unknown_robot_profile"
        return env

    monkeypatch.setattr(sim_worker, "program_scaffold", unknown_profile)
    with pytest.raises(ValueError, match="unknown_robot_profile"):
        setup_plant(ka_head, plan, sidecar)


def test_refuse_camera_port_without_a_region(ka_head: Head) -> None:
    env = FakeEnv(ka_head, [])
    region = FakeRegion([], np.zeros(env.target.numel()), np.zeros(env.target.numel()))
    with pytest.raises(ValueError) as caught:
        sim_worker.ProgramSimPlant(
            env,
            region,
            ports=env.ports,
            cameras={},
            streams={},
            tactile=None,
            truth=None,
            control_decimation=2,
            lockstep="step",
            stall_timeout_s=1,
            success=env.success_key,
        )
    assert any(port in str(caught.value) for port in env.ports.cameras)
    assert "region" in str(caught.value).lower()


class FakeApp:
    """Kit's app: running until its window closes."""

    def __init__(self) -> None:
        self.running = True

    def is_running(self) -> bool:
        return self.running


class FakeKit:
    """Kit as the runtime starts it: closing it ends the process with the status it is given,
    as Kit's fast shutdown does."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type: type[SystemExit], exc: SystemExit, traceback: None) -> None:
        raise SystemExit(exc.code)


def worker_argv(head: Head, directory: Path, monkeypatch: pytest.MonkeyPatch, *extra: str) -> None:
    """``main``'s argv for ``head``'s artifacts in ``directory``."""
    plan, sidecar = artifacts(head, directory)
    checkpoint, policy_config = write_pinned_run(head.case.id, directory, stand_in_run_tree_pins)
    args = directory / "env_hydra_args.txt"
    args.write_text("")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sim_worker",
            "--task",
            head.case.id,
            "--plan",
            str(plan),
            "--sidecar",
            str(sidecar),
            "--env_hydra_args",
            str(args),
            "--shm_name",
            "never_created",
            "--device",
            "cpu",
            "--seed",
            "137",
            "--lockstep",
            "off",
            "--bind_address",
            "127.0.0.1",
            "--checkpoint",
            str(checkpoint),
            "--policy_config",
            str(policy_config),
            *extra,
        ],
    )


def worker_main_without_kit(
    head: Head, directory: Path, monkeypatch: pytest.MonkeyPatch, *extra: str
) -> FakeApp:
    """``main``'s argv for ``head``'s artifacts in ``directory``, in the process a Kit plant
    restarts into, past the returned Kit stand-in."""
    worker_argv(head, directory, monkeypatch, *extra)
    app = FakeApp()
    monkeypatch.setenv("DEXTRAH_RESOLVED_KIT_LAUNCH", json.dumps({"kit_visualizer": False}))
    monkeypatch.setattr(isaaclab.app, "validate_launch", lambda cfg, args: ((), ("PhysX",)))
    monkeypatch.setattr(
        isaaclab.app,
        "launch_simulation",
        lambda cfg, args: FakeKit() if cfg is None else nullcontext(),
    )
    monkeypatch.setattr(sim_worker, "kit_app", lambda: app)
    return app


def test_refuse_worker_boot_failure_with_a_nonzero_exit(
    ka_head: Head,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Kit.close exits the process; it must not turn a construction error into success."""

    def broken_build(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("injected plant construction failure")

    worker_main_without_kit(ka_head, tmp_path, monkeypatch)
    monkeypatch.setattr(sim_worker, "build_plant", broken_build)
    with pytest.raises(SystemExit) as caught:
        sim_worker.main()
    assert caught.value.code != 0
    captured = capsys.readouterr()
    assert "injected plant construction failure" in captured.err + captured.out


def test_worker_stops_after_the_counted_episodes_and_reports_them(
    ka_head: Head,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--num_episodes`` stops the plant at the done of its last counted episode: a further
    step would exhaust the script and fail the run."""
    plant, env, region, _, _ = make_plant(ka_head, lockstep="off")
    region.py_cmd_seq = 1
    script = iter("..x" + "S" + ".x")  # the first command's episode, then two counted
    step = env.step

    def scripted() -> torch.Tensor:
        mark = next(script)
        env.done = mark in "xS"
        env.success = mark == "S"
        return step()

    monkeypatch.setattr(env, "step", scripted)
    monkeypatch.setattr(plant, "close", lambda: None)
    setup = SimpleNamespace(
        cfg=ka_head.env.cfg, control_decimation=2, adr_level=0, tactile_port=None
    )
    monkeypatch.setattr(sim_worker, "plant_setup", lambda *args, **kwargs: setup)
    monkeypatch.setattr(sim_worker, "build_plant", lambda *args, **kwargs: plant)
    worker_main_without_kit(ka_head, tmp_path, monkeypatch, "--num_episodes", "2")
    with pytest.raises(SystemExit) as caught:
        sim_worker.main()
    assert caught.value.code == 0
    out = capsys.readouterr().out.splitlines()
    assert out[1:3] == [
        "episode=1 env=0 steps=1 success=1 rate=1/1",
        "episode=2 env=0 steps=2 success=0 rate=1/2",
    ]
    counts = json.loads(out[3].removeprefix(f"{sim_worker.COUNTS_MARKER} "))
    assert (counts["steps"], counts["episodes"], counts["successes"]) == (6, 2, 1)


def test_worker_stops_when_the_kit_window_closes(
    ka_head: Head,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Closing the ``--gui`` window ends the run with its counts, before its step limit,
    instead of leaving the plant serving headless."""
    plant, env, _, _, _ = make_plant(ka_head, lockstep="off")
    app = worker_main_without_kit(ka_head, tmp_path, monkeypatch, "--steps", "10")
    step = env.step

    def closing() -> torch.Tensor:
        app.running = plant.counts.steps < 2  # the window closes during the third step
        return step()

    monkeypatch.setattr(env, "step", closing)
    monkeypatch.setattr(plant, "close", lambda: None)
    setup = SimpleNamespace(
        cfg=ka_head.env.cfg, control_decimation=2, adr_level=0, tactile_port=None
    )
    monkeypatch.setattr(sim_worker, "plant_setup", lambda *args, **kwargs: setup)
    monkeypatch.setattr(sim_worker, "build_plant", lambda *args, **kwargs: plant)
    with pytest.raises(SystemExit) as caught:
        sim_worker.main()
    assert caught.value.code == 0
    out = capsys.readouterr().out.splitlines()
    counts = json.loads(out[-1].removeprefix(f"{sim_worker.COUNTS_MARKER} "))
    assert counts["steps"] == 3


def test_kit_free_plant_serves_in_the_process_that_resolved_it(
    ka_head: Head,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A run whose cfg needs no Kit (Newton with the OVRTX or the Warp renderer) starts none:
    the worker launches the cfg's runtime in the process that resolved it, serves with no Kit
    app to watch, and closes the plant before that runtime."""
    plant, _, _, _, _ = make_plant(ka_head, lockstep="off")
    events: list[Any] = []

    @contextmanager
    def launch(cfg: Any, launcher_args: dict[str, Any]) -> Iterator[None]:
        events.append((cfg, launcher_args))
        try:
            yield
        finally:
            events.append("runtime closed")

    worker_argv(ka_head, tmp_path, monkeypatch, "--steps", "3")
    monkeypatch.setattr(isaaclab.app, "validate_launch", lambda cfg, args: ((), ()))
    monkeypatch.setattr(isaaclab.app, "launch_simulation", launch)
    monkeypatch.setattr(os, "execvpe", lambda *args: pytest.fail("restarted for Kit"))
    monkeypatch.setattr(plant, "close", lambda: events.append("plant closed"))
    cfg = SimpleNamespace(renderer_cfg=SimpleNamespace(renderer_type="ovrtx"))
    setup = SimpleNamespace(cfg=cfg, control_decimation=2, adr_level=0, tactile_port=None)
    monkeypatch.setattr(sim_worker, "plant_setup", lambda *args, **kwargs: setup)
    monkeypatch.setattr(sim_worker, "build_plant", lambda *args, **kwargs: plant)
    sim_worker.main()  # returns: no Kit ends the process
    assert events == [
        (cfg, {"enable_cameras": True, "device": "cpu", "headless": True}),
        "plant closed",
        "runtime closed",
    ]
    out = capsys.readouterr().out.splitlines()
    counts = json.loads(out[-1].removeprefix(f"{sim_worker.COUNTS_MARKER} "))
    assert counts["steps"] == 3


@pytest.mark.parametrize("viewport", [False, True], ids=["headless", "gui"])
def test_kit_plant_restarts_into_a_process_that_starts_kit_first(
    ka_head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, viewport: bool
) -> None:
    """A PhysX plant resolves its cfg without Kit, then restarts with the launch that cfg
    resolved to, ``--gui``'s viewport included, before any simulator is built."""

    class Restarted(Exception):
        pass

    restarts: list[tuple[list[str], dict[str, Any]]] = []

    def restart(executable: str, argv: list[str], environment: dict[str, str]) -> None:
        restarts.append((argv, json.loads(environment["DEXTRAH_RESOLVED_KIT_LAUNCH"])))
        raise Restarted

    worker_argv(ka_head, tmp_path, monkeypatch, *(["--gui"] if viewport else []))
    monkeypatch.setattr(os, "execvpe", restart)
    monkeypatch.setattr(
        sim_worker, "build_plant", lambda *args, **kwargs: pytest.fail("built without Kit")
    )
    with pytest.raises(Restarted):
        sim_worker.main()
    ((argv, launcher_args),) = restarts
    assert argv == [sys.executable, *sys.orig_argv[1:]]
    assert launcher_args["device"] == "cpu"
    assert launcher_args["enable_cameras"] is True
    assert launcher_args["kit_visualizer"] is viewport


def test_refuse_the_kit_viewport_on_an_ovrtx_run(
    ka_head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker_argv(ka_head, tmp_path, monkeypatch, "--gui")
    cfg = SimpleNamespace(renderer_cfg=SimpleNamespace(renderer_type="ovrtx"))
    monkeypatch.setattr(sim_worker, "plant_setup", lambda *args, **kwargs: SimpleNamespace(cfg=cfg))
    monkeypatch.setattr(
        isaaclab.app, "validate_launch", lambda cfg, args: pytest.fail("launched a runtime")
    )
    with pytest.raises(ValueError, match="--gui opens the Kit viewport.* ovrtx, cannot share"):
        sim_worker.main()


@pytest.mark.parametrize("episodes", ["0", "-3"])
def test_refuse_a_nonpositive_episode_count(
    ka_head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, episodes: str
) -> None:
    worker_argv(ka_head, tmp_path, monkeypatch, "--num_episodes", episodes)
    with pytest.raises(SystemExit) as caught:
        sim_worker.main()
    assert caught.value.code == 2


def test_camera_region_names_follow_the_robot_ports(head: Head) -> None:
    ports = sim_worker.plant_ports(head.plan)
    for port in ports.cameras:
        assert sim_worker.region_name("unique_plant", port) == f"unique_plant_{port}"
        spec = ports.camera_specs[port]
        assert len(spec.shape) == 4
        assert spec.shape[0] == 1
        assert spec.shape[-1] == 3
        assert spec.dtype == torch.uint8


@pytest.mark.parametrize("fault", ["dtype", "rank", "channels"])
def test_refuse_camera_without_a_supported_region_format(ka_head: Head, fault: str) -> None:
    plan = copy.deepcopy(ka_head.plan)
    proc = plan["processes"][PROCESS.POLICY]
    port = PORT.IMG_LEFT_RAW
    if fault == "dtype":
        proc["input_dtypes"][port] = "torch.float32"
    elif fault == "rank":
        proc["input_shapes"][port].pop()
    else:
        proc["input_shapes"][port][-1] = 4
    with pytest.raises(ValueError, match="no region") as caught:
        sim_worker.plant_ports(plan)
    assert port in str(caught.value)


@pytest.fixture(
    scope="module",
    params=[case for case in DEPLOY_CASES if "Visuotactile" in case.id],
    ids=lambda case: case.id,
)
def tactile_head(request: pytest.FixtureRequest) -> Head:
    return _export(request.param)


def _rename_stream_output(plan: dict, port: str) -> str:
    """Renames the attribute of the sim output a robot process reads as ``port``, on both sides."""
    ref = next(
        proc["inputs"][port]
        for proc in plan["processes"].values()
        if not proc["privileged"] and port in proc["inputs"]
    )
    renamed = f"{ref.rpartition('.')[0]}.renamed_output"
    for proc in plan["processes"].values():
        for side in ("inputs", "outputs"):
            proc[side] = {k: renamed if v == ref else v for k, v in proc[side].items()}
    return renamed


def _refuses_another_output_name(head: Head, port: str) -> None:
    """The plant publishes a camera's or the TacMap's source output; a plan whose ``port`` reads
    an output of another name is refused, naming the port and the output."""
    plan = copy.deepcopy(head.plan)
    renamed = _rename_stream_output(plan, port)
    with pytest.raises(ValueError, match="publishes the source output") as caught:
        sim_worker.plant_ports(plan)
    assert repr(port) in str(caught.value) and renamed in str(caught.value)


def test_refuse_camera_reading_another_output_name(ka_head: Head) -> None:
    _refuses_another_output_name(ka_head, PORT.IMG_LEFT_RAW)


def test_refuse_tactile_reading_another_output_name(tactile_head: Head) -> None:
    _refuses_another_output_name(tactile_head, PORT.TACTILE_DEFORM_RAW)


class FakeTactile:
    def __init__(self, events: list[str], *, full: bool) -> None:
        self.events = events
        self.full = full
        self.messages: list[tuple[list[bytes], int]] = []

    def send_multipart(self, parts: list[bytes], flags: int) -> None:
        import zmq

        self.events.append("tactile")
        if self.full:
            raise zmq.Again()
        self.messages.append((parts, flags))


@pytest.mark.parametrize("full", [False, True], ids=["receiving", "queue_full"])
def test_reset_step_publishes_tactile_in_the_existing_wire_format(
    tactile_head: Head, full: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zmq

    events: list[str] = []
    env = FakeEnv(tactile_head, events)
    region = FakeRegion(events, np.zeros(env.target.numel()), np.zeros(env.target.numel()))
    cameras = {port: FakeCamera(port, events) for port in env.ports.cameras}
    tactile = FakeTactile(events, full=full)
    plant = sim_worker.ProgramSimPlant(
        env,
        region,
        ports=env.ports,
        cameras=cameras,
        streams={},
        tactile=tactile,
        truth=None,
        control_decimation=2,
        lockstep="step",
        stall_timeout_s=1,
        success=env.success_key,
    )
    plant.publish()
    events.clear()
    tactile.messages.clear()
    frame = env.values[env.ports.tactile]
    frame.copy_(torch.arange(frame.numel()).reshape(frame.shape).to(frame.dtype))
    monkeypatch.setattr(sim_worker.time, "time_ns", lambda: 987654321)
    env.done = True
    plant.step()
    assert events == ["physics", "command", "tactile", *cameras, "state"]
    assert region.writes[-1].reset_seq == 1
    if full:
        assert tactile.messages == []
    else:
        ((parts, flags),) = tactile.messages
        assert flags == zmq.NOBLOCK
        shape = tuple(frame.shape[1:])
        stamp, received = parse_zmq_frame(parts, shape[1:], shape)
        assert stamp == region.writes[-1].reset_wall_ns
        # the maps go out in the robot driver's finger order, each matched by name
        record = tactile_head.plan["tactile_record"]
        fingers, driver = record["finger_order"], record["driver_finger_order"]
        assert driver != fingers
        wire = torch.stack([frame[0, fingers.index(name)] for name in driver])
        torch.testing.assert_close(torch.from_numpy(received.copy()), wire)


def test_literal_free_worker_names_and_widths() -> None:
    tree = ast.parse(Path(sim_worker.__file__).read_text())
    robots = ("kuka", "allegro", "rizon", "sharpa", "Dextrah-")
    named = [s for s in _string_literals(tree) if s in PORT_NAMES or any(r in s for r in robots)]
    assert named == []
    widths = {7, 16, 22, 23, 29, 46, 58, 64, 80, 120, 160}
    assert not [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and type(node.value) is int and node.value in widths
    ]
    # Dtypes for the fixed camera/tactile wire formats may be checked; seeds must
    # consume the plan's spec instead of selecting a dtype from a port-name table.
    seed_fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "plant_seeds"
    )
    dtypes = {name for name, value in vars(torch).items() if isinstance(value, torch.dtype)}
    assert not [
        node.attr
        for node in ast.walk(seed_fn)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "torch"
        and node.attr in dtypes
    ]


def test_smoke_worker_receives_published_run(
    ka_head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaml

    from dextrah.assets.trees import ASSET_PINS_KEY, pins_from_state
    from tests import program_shm_smoke
    from tests.conftest import published_run_tree_pins

    class WorkerCommandChecked(Exception):
        pass

    class WorkerArgsParsed(Exception):
        pass

    def check_worker(command: list[str], *, stdout: TextIO, stderr: int) -> None:
        # the production parser accepts the argv: its first step after parsing is never reached
        argv = command[command.index("--plant-worker") + 1 :]
        with (
            patch.object(sys, "argv", ["sim_worker", *argv]),
            patch.object(sim_worker, "load_plan", side_effect=WorkerArgsParsed),
            pytest.raises(WorkerArgsParsed),
        ):
            sim_worker.main()
        checkpoint = Path(command[command.index("--checkpoint") + 1])
        config = Path(command[command.index("--policy_config") + 1])
        exp = yaml.safe_load(config.read_text())
        assert exp["task"] == ka_head.case.id
        state = torch.load(checkpoint, weights_only=False)["extra_state"][ASSET_PINS_KEY]
        pins = pins_from_state(state, source=str(checkpoint))
        assert pins == published_run_tree_pins(ka_head.case.id, exp)
        raise WorkerCommandChecked

    monkeypatch.setattr(program_shm_smoke.subprocess, "Popen", check_worker)
    modes = {
        "policy": SimpleNamespace(runs_policy=True),
        "home": SimpleNamespace(runs_policy=False, arm_action_mode="cspace"),
        "cortex": SimpleNamespace(runs_policy=False, arm_action_mode="pose_pca"),
    }
    with (
        patch.object(
            program_shm_smoke, "ProgramRobotHost", return_value=SimpleNamespace(modes=modes)
        ),
        pytest.raises(WorkerCommandChecked),
    ):
        program_shm_smoke.run_head(ka_head, tmp_path, ticks=1, device="cpu", lockstep="step")


@pytest.mark.gpu
def test_gpu_plant_pairs_commands_from_an_even_read_phase(ka_head: Head, tmp_path: Path) -> None:
    from tests.program_shm_smoke import run_head

    counts = run_head(
        ka_head, tmp_path, ticks=200, device="cuda:0", lockstep="step", initial_read_phase=0
    )
    assert counts.read_phases == {"0": 600}
    assert counts.plant["dropped"] == 0
    assert counts.plant["stale"] <= 2


@pytest.mark.gpu
def test_gpu_plant_free_runs_adopting_the_newest_command_and_counting_its_lag(
    ka_head: Head, tmp_path: Path
) -> None:
    """The pairing test's twin under ``off``: the plant never waits, adopts each newest command
    (never an older one), and its lag histogram is the oracle's."""
    from tests.program_shm_smoke import run_head

    counts = run_head(ka_head, tmp_path, ticks=200, device="cuda:0", lockstep="off")
    print("FREE_RUN_COUNTS", json.dumps(counts.plant, sort_keys=True))
    assert counts.plant["waits"] == 0
    assert counts.plant["dropped"] <= 2 * counts.plant["resets"]
    assert sum(counts.plant["lags"].values()) == counts.plant["adopted"] > 0
    assert counts.free_run_checks == {
        "adopted": counts.plant["adopted"], "lags": counts.plant["lags"],
    }  # fmt: skip


@pytest.mark.gpu
def test_gpu_real_plant_drives_each_head_in_every_mode(head: Head, tmp_path: Path) -> None:
    from tests.program_shm_smoke import run_head

    counts = run_head(head, tmp_path, ticks=200, device="cuda:0", lockstep="step")
    assert counts.ticks_by_mode == {"policy": 200, "cortex": 200, "home": 200}
    assert counts.plant["dropped"] == 0
    assert counts.plant["stale"] <= 2


# The mean absolute difference [grey levels of 255] the image the retina sampler samples out of
# the lens frame may keep from the traced one at its gaze. The task's deployed sampler pools
# at 2 and its camera traces one ray per sample, its pooling off: first and settled steps
# across two jittered-mount episodes measured 2.98 to 5.10 on Isaac RTX, 2.91 to 5.87 on
# Newton Warp and 2.79 to 4.58 on OVRTX (sampled unpooled: 3.77 to 6.81, 0.80 to 1.61 and
# 3.56 to 6.66). A separate wrong-gaze control checks that this tolerance still distinguishes
# the gaze.
SAMPLED_IMAGE_TOLERANCE = 8.0
# What a Newton run of the foveated recipe states beside its backend.
NEWTON = ("physics=newton_mjwarp", "env.sim.physics.collision_cfg.max_triangle_pairs=1000000")


@pytest.mark.gpu
@pytest.mark.parametrize(
    "backend",
    [(), (*NEWTON, "renderer=newton_renderer"), (*NEWTON, "renderer=ovrtx")],
    ids=["physx-rtx", "newton-warp", "newton-ovrtx"],
)
def test_gpu_image_sampled_out_of_the_lens_frame_is_the_traced_one(
    gazed_head: Head, tmp_path: Path, backend: tuple[str, ...]
) -> None:
    """One scene through both cameras: at each gaze the image the policy's retina sampler
    samples out of the plant's lens frame is the one training's camera traces there, and not
    the one traced at another gaze. It holds on the first step after the gaze turns, once
    settled, and after a reset on the new jittered mount it draws."""
    from tests.foveated_lens_parity import EPISODES, GAZES_DEG, SETTLE_STEPS
    from tests.program_shm_smoke import write_run

    run = write_run(gazed_head, tmp_path, list(backend))
    out = tmp_path / "parity.npz"
    command = [
        sys.executable, "-m", "tests.foveated_lens_parity",
        "--task", gazed_head.case.id, "--plan", str(run.plan), "--sidecar", str(run.sidecar),
        "--checkpoint", str(run.checkpoint), "--policy_config", str(run.policy_config),
        "--env_hydra_args", str(run.env_hydra_args), "--device", "cuda:0", "--seed", "137",
        "--out", str(out),
    ]  # fmt: skip
    log = tmp_path / "parity.log"
    with log.open("w") as stream:
        code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=900)
    assert code.returncode == 0, log.read_text()[-8000:]
    captures = np.load(out)

    assert not np.allclose(captures["mount_0"], captures["mount_1"]), "the reset kept the mount"
    gazes = range(len(GAZES_DEG))
    for episode in range(EPISODES):
        for step in (0, SETTLE_STEPS - 1):

            def image(kind: str, gaze: int) -> np.ndarray:
                return captures[f"{kind}_{episode}_{gaze}_{step}"].astype(np.float64)

            differences = {
                (i, j): float(np.abs(image("traced", i) - image("sampled", j)).mean())
                for i in gazes
                for j in gazes
            }
            for i in gazes:
                assert image("traced", i).any(), f"the traced image at {GAZES_DEG[i]} is black"
                others = min(differences[i, j] for j in gazes if j != i)
                assert differences[i, i] < SAMPLED_IMAGE_TOLERANCE, (episode, step, differences)
                assert differences[i, i] < 0.5 * others, (episode, step, differences)
