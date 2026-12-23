"""The Kit-free program robot host and its plant-paced loop.

``ProgramRobotHost`` builds one deploy build of the plan's robot processes (policy ∪ fabric)
from the task's own builder and sizes every port buffer from the plan; ``robot_loop.run`` gates
on the plant clock and runs training's tick — one locked read, stage, observations, policy
forward, ``pre_physics_step``, one fabric wave, one plant write.

CPU tests run the hosts eagerly on fakes: a scripted plant, a mock policy driver that writes a
distinct action per call through the same ``policy_actions`` path, one fake feed per declared
device stream, and the CPU fabric adapter (``tests/program/cpu_boundary.py``) patched on
``FabricNode`` before construction. The plans are every deployable case's training exports
(``test_program_deploy_schema.py``). The ``gpu`` tests capture one CUDA graph per mode and hold
the host to the split processes and to its own eager tick.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import functools
import json
import math
import os
import re
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import pytest
import torch
import zmq
from dex_tensors.engine import Program

import dextrah.envs as dextrah_envs
from dextrah.compat.isaaclab_cfg import configclass
from dextrah.deployment import camera_feeds
from dextrah.deployment.checkpoint_metadata import CheckpointMetadata, plan_declaration_digest
from dextrah.deployment.program import launch as program_launch
from dextrah.deployment.program import robot_loop
from dextrah.deployment.program.ports import PortSpec, input_specs, output_specs
from dextrah.deployment.program.scaffold import (
    FrozenPortError,
    check_plan_nominals,
    check_plan_tactile,
    program_scaffold,
    resolve_frozen_statics,
)
from dextrah.deployment.program.schema import PlanSchemaError, load_plan, verify_plan_digest
from dextrah.deployment.program.sim_worker import plant_ports
from dextrah.deployment.utils import LoopTimer, pack_zmq_frame
from dextrah.envs.registration import TaskEntry, register_program_tasks
from dextrah.envs.rizon_sharpa.common import RS_STEREO_320X240_CAMERAS
from dextrah.envs.rizon_sharpa.insertion.fmb import gym_setup as rs_fmb_gym_setup
from dextrah.envs.rizon_sharpa.insertion.fmb.obs_layouts import (
    RS_FMB_VISION_STUDENT,
    RS_FMB_VISUOTACTILE_STUDENT,
)
from dextrah.envs.rizon_sharpa.insertion.fmb.program_env_cfg import (
    DextrahRizonSharpaCspaceFMBDistillVisionProgramEnvCfg,
    DextrahRizonSharpaCspaceFMBDistillVisuotactileProgramEnvCfg,
)
from dextrah.envs.rizon_sharpa.insertion.fmb.spec import RIZON_SHARPA_FMB_INSERTION
from dextrah.envs.rizon_sharpa.lift.program_env_cfg import RS_WRIST_CAMERA
from dextrah.nodes.fabric import FabricNode
from dextrah.nodes.keypoint import ObjectRot6dNodeCfg
from dextrah.program import registry
from dextrah.program.contract import NODE, PORT, PROCESS, SOURCE
from dextrah.program.obs_layout import ObsLayout, ObsPart, RoleObs, observation_catalog
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from dextrah.tasks import insertion as insertion_task
from dextrah.tasks.insertion import VisuotactileDistillInsertionTask
from dextrah.tasks.nodes.actions import LastActionsNode
from tests.ports import OTHER_LOOPBACK, bindable, free_ports
from tests.program.cases.rizon_sharpa_insertion import WORLD_YAML_NAME
from tests.program.conftest import TaskCase
from tests.program.cpu_boundary import _CPUFabricAdapter
from tests.program.fakes import insertion_student_cut_values
from tests.program.test_program_deploy_schema import (
    DEPLOY_CASES,
    KA_LIFT,
    PORT_NAMES,
    Head,
    _export,
    _string_literals,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    from dextrah.deployment.program.host import Feed, ProgramRobotHost
    from dextrah.envs.program_env_cfg import ProgramEnvCfg

ROBOT_PROCESSES = (PROCESS.POLICY, PROCESS.FABRIC)
SIDECAR = "m_meta.pkl"
# the fake plant's clock advances one count per cpp_seq read; two reads make a tick due
SEQ_PER_TICK = 2.0
# a frame older than this many control periods is stale (the loop counts plant time)
STALE_TICKS = 2.5
RESET_FEED_TIMEOUT_S = 1.0


# ── fakes ─────────────────────────────────────────────────────────────────────────────────


class Trace(list):
    """The ordered record every fake and wrapper appends ``(event, *payload)`` to."""

    def names(self) -> list[str]:
        return [event[0] for event in self]

    def ticks(self) -> list[Trace]:
        """The trace cut after each plant write: one segment per tick."""
        segments, current = [], Trace()
        for event in self:
            current.append(event)
            if event[0] == "write":
                segments.append(current)
                current = Trace()
        assert not current, f"events after the last write: {current.names()}"
        return segments

    def payloads(self, name: str) -> list[tuple[Any, ...]]:
        return [event[1:] for event in self if event[0] == name]


class RecordingFabric(_CPUFabricAdapter):
    """The CPU fabric adapter, recording each wave's targets, each re-seed and the arm
    attractor toggle the host flips between modes."""

    def __init__(self, node: FabricNode, trace: Trace) -> None:
        super().__init__(node)
        self.trace = trace
        self.arm_action_mode: str | None = None

    def reset(self, seed: torch.Tensor, env_ids: torch.Tensor | slice) -> None:
        self.trace.append(("fabric_reset", seed.clone()))
        super().reset(seed, env_ids)

    def __call__(
        self,
        q: torch.Tensor,
        qd: torch.Tensor,
        arm_targets: list[torch.Tensor],
        hand_targets: list[torch.Tensor],
        *,
        arm_home_targets: list[torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.trace.append(
            ("fabric_wave", [t.clone() for t in arm_targets], [t.clone() for t in hand_targets])
        )
        return super().__call__(q, qd, arm_targets, hand_targets, arm_home_targets=arm_home_targets)

    def set_arm_action_mode(self, mode: str) -> None:
        self.trace.append(("arm_action_mode", mode))
        self.arm_action_mode = mode


class MockDriver:
    """A ``DeploymentPolicyDriver`` that writes a distinct action per call into one fixed
    buffer, as the deployed driver writes its network's output."""

    def __init__(self, spec: PortSpec, trace: Trace, action_chunk_size: int = 1) -> None:
        self.action_chunk_size = action_chunk_size
        self.trace = trace
        self.action = torch.zeros(spec.shape, dtype=spec.dtype)
        self._pred_obj = torch.tensor([[0.1, -0.2, 0.3]])
        self.calls = 0

    @property
    def has_pred_obj(self) -> bool:
        return True

    @property
    def pred_obj(self) -> torch.Tensor:
        return self._pred_obj

    def forward(self, policy_obs: dict[str, torch.Tensor], chunk_step: int = 0) -> torch.Tensor:
        if chunk_step == 0:
            self.calls += 1
        width = self.action.shape[-1]
        self.action.copy_(0.05 * (self.calls + chunk_step) * torch.linspace(-1.0, 1.0, width))
        self.trace.append(
            (
                "forward" if chunk_step == 0 else "cached_action",
                list(policy_obs),
                self.action.clone(),
            )
        )
        return self.action

    def validate_capture_state_storage(self, policy_obs: dict[str, torch.Tensor]) -> None:
        self.trace.append(("validate_capture_state_storage",))

    def capture(self, policy_obs: dict[str, torch.Tensor]) -> None:
        raise AssertionError("the host captures the whole tick, never the driver alone")

    def replay(self) -> torch.Tensor:
        raise AssertionError("the host replays the whole tick, never the driver alone")

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self.trace.append(("driver_reset", env_ids))


class FakeFeed:
    """One declared device stream: a new frame of the plan's shape and dtype on every poll,
    stamped with a strictly advancing wall time, until ``frame_limit`` is reached."""

    def __init__(self, port: str, spec: PortSpec, trace: Trace, frames: int | None = None) -> None:
        self.port = port
        self.ports = (port,)
        self.spec = spec
        self.trace = trace
        self.frame_limit = frames
        self.frames = 0
        self.polls = 0
        self.stamp_ns = 0
        self.last: torch.Tensor | None = None

    def poll(self) -> tuple[dict[str, torch.Tensor], int] | None:
        self.polls += 1
        if self.frame_limit is not None and self.polls > self.frame_limit:
            return None
        self.stamp_ns = max(self.stamp_ns + 1, time.time_ns())
        self.last = torch.full(self.spec.shape, self.polls % 200, dtype=self.spec.dtype)
        self.frames += 1
        return {self.port: self.last}, self.stamp_ns

    @property
    def last_stamp_ns(self) -> int | None:
        return self.stamp_ns if self.frames else None

    def close(self) -> None:
        """No external transport is owned by this in-memory feed."""


class FakePlant:
    """The SHM client surface. The clock advances one count per ``cpp_seq`` read; a locked read
    returns the last count read, the joints of that read (distinct per read) and, when
    episodic, the reset events scheduled on that read."""

    def __init__(self, trace: Trace, num_joints: int, *, resets: tuple[int, ...] = ()) -> None:
        self.trace = trace
        self.num_joints = num_joints
        self.resets = resets
        self.seq = -1
        self.reads = 0
        self.reset_seq = 0
        self.reset_wall_ns = 0
        self.done_mask = 1
        self.observe: Callable[[], dict[str, Any]] = dict
        self.cmd_read_seqs: list[int | None] = []

    @property
    def cpp_seq(self) -> int:
        self.seq += 1
        self.trace.append(("clock", self.seq))
        return self.seq

    def _joints(self) -> tuple[np.ndarray, np.ndarray]:
        self.reads += 1
        q = 0.01 * self.reads * np.linspace(-1.0, 1.0, self.num_joints)
        return q, -0.5 * q

    def read_state(self) -> tuple[np.ndarray, np.ndarray, int]:
        q, qd = self._joints()
        self.trace.append(("read", q.copy(), qd.copy(), None))
        return q, qd, self.seq

    def read_state_episodic(self) -> tuple[np.ndarray, np.ndarray, int, int, int, int]:
        q, qd = self._joints()
        if self.reads in self.resets:
            self.reset_seq += 1
            self.reset_wall_ns = time.time_ns()
        self.trace.append(("read", q.copy(), qd.copy(), self.reset_seq))
        return q, qd, self.seq, self.reset_seq, self.done_mask, self.reset_wall_ns

    def write_cmd_position(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        *,
        rate_hz: float,
        cmd_reset_seq: int | None = None,
        cmd_read_seq: int | None = None,
    ) -> None:
        self.cmd_read_seqs.append(cmd_read_seq)
        self.trace.append(("write", pos.copy(), vel.copy(), cmd_reset_seq, rate_hz, self.observe()))


# ── the host on fakes ─────────────────────────────────────────────────────────────────────


def _feed_ports(plan: dict[str, Any]) -> list[str]:
    """The plan's device streams the caller feeds: every plain input of a robot process that
    is not frozen and that no robot process produces, minus the joints (the plant's read) and
    the policy network's output (the driver's)."""
    members = {m for p in ROBOT_PROCESSES for m in plan["processes"][p]["members"]}
    policy_inputs = plan["processes"][PROCESS.POLICY]["inputs"]
    joint_refs = {policy_inputs[PORT.Q], policy_inputs[PORT.QD]}
    ports = []
    for process in ROBOT_PROCESSES:
        proc = plan["processes"][process]
        for port, ref in proc["inputs"].items():
            if not isinstance(ref, str) or port in proc["frozen"] or ref in joint_refs:
                continue
            if port == PORT.POLICY_ACTIONS or ref.rpartition(".")[0] in members:
                continue
            ports.append(port)
    return ports


def _input_spec(plan: dict[str, Any], port: str) -> PortSpec:
    (spec,) = {
        input_specs(plan, p)[port]
        for p in ROBOT_PROCESSES
        if port in plan["processes"][p]["inputs"]
    }
    return spec


@dataclass
class Rig:
    """A host on fakes and everything a test reads back."""

    host: ProgramRobotHost
    plan: dict[str, Any]
    driver: MockDriver
    feeds: dict[str, FakeFeed]
    trace: Trace
    fabrics: list[RecordingFabric] = field(default_factory=list)

    @property
    def fabric(self) -> RecordingFabric:
        (fabric,) = self.fabrics
        return fabric


def _write_plan(plan: dict[str, Any], tmp_path: Path) -> Path:
    path = tmp_path / "deployment_plan.json"
    path.write_text(json.dumps(plan))
    return path


def _patch_cpu_seams(
    monkeypatch: pytest.MonkeyPatch, trace: Trace, fabrics: list[RecordingFabric]
) -> None:
    """Before construction: the recording CPU fabric adapter, and a trace of every
    ``last_actions`` step (the engine-wrapped stage still runs underneath)."""

    def create_fabric(node: FabricNode) -> RecordingFabric:
        fabrics.append(RecordingFabric(node, trace))
        return fabrics[-1]

    step = LastActionsNode.step

    @functools.wraps(step)
    def traced_step(self: LastActionsNode) -> None:
        trace.append(("last_actions_step",))
        step(self)

    monkeypatch.setattr(FabricNode, "_create_fabric", create_fabric)
    monkeypatch.setattr(LastActionsNode, "step", traced_step)


def _trace_host(host: ProgramRobotHost, monkeypatch: pytest.MonkeyPatch, trace: Trace) -> None:
    """After construction: every program entry, ``stage`` and ``reset`` append to the trace
    (the host calls them by attribute on every eager tick)."""
    program = host.program
    for name in program.entry_names:
        entry = getattr(program, name)

        def traced(*args: Any, _name: str = name, _entry: Any = entry, **kwargs: Any) -> Any:
            trace.append((_name, *(a.clone() for a in args if isinstance(a, torch.Tensor))))
            return _entry(*args, **kwargs)

        monkeypatch.setattr(program, name, traced)
    stage, reset = host.stage, host.reset

    def traced_stage(port: str, value: torch.Tensor) -> None:
        trace.append(("stage", port, value.clone()))
        stage(port, value)

    def traced_reset(env_ids: torch.Tensor | None = None) -> None:
        trace.append(("reset",))
        reset(env_ids)
        trace.append(("reset_end",))

    monkeypatch.setattr(host, "stage", traced_stage)
    monkeypatch.setattr(host, "reset", traced_reset)


def _meta(head: Head) -> CheckpointMetadata:
    """The sidecar training writes beside the checkpoint."""
    meta = CheckpointMetadata.from_program(head.program, task=head.case.id)
    meta.obs_contract = observation_catalog(
        head.env.cfg.observation_contract(head.program, head.env.profile)
    )
    return meta


def _feeds(plan: dict[str, Any], trace: Trace, frames: int | None = None) -> dict[str, FakeFeed]:
    return {
        port: FakeFeed(port, _input_spec(plan, port), trace, frames) for port in _feed_ports(plan)
    }


def _host(
    head: Head,
    tmp_path: Path,
    plan: dict[str, Any],
    trace: Trace,
    *,
    meta: CheckpointMetadata | None,
    feeds: Mapping[str, Feed],
    boot: str = SOURCE.CORTEX,
    action_chunk_size: int = 1,
) -> ProgramRobotHost:
    """The host of ``plan`` (written into ``tmp_path``) on ``head``'s CPU scaffold, fed by
    ``feeds``' values, booted in ``boot``; the driver is the network
    of ``head``'s own plan, whatever ``plan`` breaks."""
    from dextrah.deployment.program.host import ProgramRobotHost

    return ProgramRobotHost(
        _write_plan(plan, tmp_path),
        program_scaffold(head.case.id, "cpu", []),
        meta=meta,
        sidecar=SIDECAR,
        make_driver=lambda obs: MockDriver(
            _input_spec(head.plan, PORT.POLICY_ACTIONS), trace, action_chunk_size
        ),
        feeds=tuple(feeds.values()),
        boot=boot,
    )


def _rig(
    head: Head,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    frames: int | None = None,
    boot: str = SOURCE.CORTEX,
    action_chunk_size: int = 1,
) -> Rig:
    """The host of ``head`` on CPU fakes, booted in ``boot``, traced."""
    trace = Trace()
    fabrics: list[RecordingFabric] = []
    _patch_cpu_seams(monkeypatch, trace, fabrics)
    feeds = _feeds(head.plan, trace, frames)
    host = _host(
        head,
        tmp_path,
        head.plan,
        trace,
        meta=_meta(head),
        feeds=feeds,
        boot=boot,
        action_chunk_size=action_chunk_size,
    )
    _trace_host(host, monkeypatch, trace)
    trace.clear()
    return Rig(host, head.plan, host.driver, feeds, trace, fabrics)


def test_program_host_runs_the_launchers_mock_driver(
    ka_head: Head,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dextrah.deployment.program.host import ProgramRobotHost
    from dextrah.deployment.program.launch import MockDriver as LauncherMockDriver

    trace = Trace()
    _patch_cpu_seams(monkeypatch, trace, [])
    host = ProgramRobotHost(
        _write_plan(ka_head.plan, tmp_path),
        program_scaffold(ka_head.case.id, "cpu", []),
        meta=_meta(ka_head),
        sidecar=SIDECAR,
        make_driver=lambda obs: LauncherMockDriver(
            _input_spec(ka_head.plan, PORT.POLICY_ACTIONS), "cpu"
        ),
        feeds=tuple(_feeds(ka_head.plan, trace).values()),
        boot=SOURCE.CORTEX,
    )
    host.tick()
    assert host.driver.action_chunk_size == 1
    assert torch.count_nonzero(host.inputs[PORT.POLICY_ACTIONS]) == 0
    assert all(torch.isfinite(target).all() for target in host.joint_targets())


def _construct(
    head: Head,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plan: dict[str, Any],
    *,
    meta: CheckpointMetadata | None,
    feeds: Mapping[str, FakeFeed] | None = None,
    boot: str = SOURCE.CORTEX,
) -> ProgramRobotHost:
    """Construct the host of an edited plan on the CPU seams, untraced (for refusals)."""
    trace = Trace()
    _patch_cpu_seams(monkeypatch, trace, [])
    return _host(
        head,
        tmp_path,
        plan,
        trace,
        meta=meta,
        feeds=_feeds(plan, trace) if feeds is None else feeds,
        boot=boot,
    )


def _plant(rig: Rig, *, resets: tuple[int, ...] = ()) -> FakePlant:
    """A fake plant with the plan's joint count whose writes snapshot the host's buffers (the
    action memory where the plan outputs it)."""
    plant = FakePlant(rig.trace, _input_spec(rig.plan, PORT.Q).shape[-1], resets=resets)
    host = rig.host
    outputs = {port for p in ROBOT_PROCESSES for port in rig.plan["processes"][p]["outputs"]}
    memory = [PORT.LAST_ACTIONS] if PORT.LAST_ACTIONS in outputs else []

    def observe() -> dict[str, Any]:
        return {
            "joint_targets": tuple(t.clone() for t in host.joint_targets()),
            "actions": host.inputs[PORT.POLICY_ACTIONS].clone(),
            "q": host.inputs[PORT.Q].clone(),
            **{port: host.output(port).clone() for port in memory},
        }

    plant.observe = observe
    return plant


def _loop_kwargs(
    rig: Rig, ticks: int, *, episodic: bool = False, seq_per_tick: float = SEQ_PER_TICK
) -> dict[str, Any]:
    return {
        "until": lambda tick: tick >= ticks,
        "episodic": episodic,
        "seq_per_tick": seq_per_tick,
        "feed_stale_s": STALE_TICKS * rig.host.step_dt,
        "gate_stall_fatal": True,
        "reset_feed_timeout_s": RESET_FEED_TIMEOUT_S,
    }


def _run(
    rig: Rig,
    ticks: int,
    *,
    episodic: bool = False,
    resets: tuple[int, ...] = (),
    seq_per_tick: float = SEQ_PER_TICK,
    plant: FakePlant | None = None,
) -> FakePlant:
    """Drive ``ticks`` control ticks of the loop against a fake plant; return the plant."""
    plant = _plant(rig, resets=resets) if plant is None else plant
    robot_loop.run(
        rig.host, plant, **_loop_kwargs(rig, ticks, episodic=episodic, seq_per_tick=seq_per_tick)
    )
    return plant


@pytest.fixture(scope="module")
def ka_head() -> Head:
    (case,) = (case for case in DEPLOY_CASES if case.id == KA_LIFT)
    return _export(case)


def test_driver_factory_receives_observations_once_after_setup(
    ka_head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dextrah.deployment.program.host import ProgramRobotHost

    trace = Trace()
    _patch_cpu_seams(monkeypatch, trace, [])
    setup = Program.setup
    ready: list[Program] = []
    templates: list[dict[str, torch.Tensor]] = []

    def recorded_setup(program: Program, *args: Any, **kwargs: Any) -> None:
        setup(program, *args, **kwargs)
        ready.append(program)

    def make_driver(obs: dict[str, torch.Tensor]) -> MockDriver:
        assert len(ready) == 1, "driver needs the completed program setup"
        refs = ready[0].observation_refs()["policy"]
        assert obs.keys() == refs.keys()
        for name, ref in refs.items():
            assert obs[name] is ready[0].buffer(ready[0].graph.ref_key(ref))
        templates.append(obs)
        return MockDriver(_input_spec(ka_head.plan, PORT.POLICY_ACTIONS), trace)

    monkeypatch.setattr(Program, "setup", recorded_setup)
    host = ProgramRobotHost(
        _write_plan(ka_head.plan, tmp_path),
        program_scaffold(ka_head.case.id, "cpu", []),
        meta=_meta(ka_head),
        sidecar=SIDECAR,
        make_driver=make_driver,
        feeds=tuple(_feeds(ka_head.plan, trace).values()),
        boot=SOURCE.CORTEX,
    )
    for mode in host.modes:
        host.set_mode(mode)
        host.tick()
        host.reset()
    assert len(templates) == 1
    assert host.driver.calls > 0


def test_direct_host_refuses_name_only_metadata_before_driver_creation(
    ka_head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dextrah.deployment.program.host import ProgramRobotHost

    trace = Trace()
    _patch_cpu_seams(monkeypatch, trace, [])
    meta = _meta(ka_head)
    vars(meta)["obs_layouts"] = {"policy": "old_label"}
    meta.obs_contract = None

    def make_driver(obs: dict[str, torch.Tensor]) -> MockDriver:
        pytest.fail("name-only metadata reached the policy driver")

    with pytest.raises(ValueError, match="structural observation contract"):
        ProgramRobotHost(
            _write_plan(ka_head.plan, tmp_path),
            program_scaffold(ka_head.case.id, "cpu", []),
            meta=meta,
            sidecar=SIDECAR,
            make_driver=make_driver,
            feeds=tuple(_feeds(ka_head.plan, trace).values()),
            boot=SOURCE.CORTEX,
        )


@pytest.mark.parametrize("change", ["dtype", "basis", "order"])
def test_direct_host_refuses_a_different_contract_before_driver_creation(
    ka_head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    from dextrah.deployment.program.host import ProgramRobotHost

    trace = Trace()
    _patch_cpu_seams(monkeypatch, trace, [])
    meta = _meta(ka_head)
    record = ka_head.env.cfg.observation_contract(ka_head.program, ka_head.env.profile)
    tensors = record["policy"]["tensors"]
    if change == "dtype":
        tensors[0]["dtype"] = "float64"
    elif change == "basis":
        part = next(part for tensor in tensors for part in tensor["parts"] if part["basis"])
        key = next(iter(part["basis"]))
        part["basis"][key] = ["different_coordinate_order"]
    elif change == "order":
        tensors.reverse()
    else:
        raise AssertionError(change)
    meta.obs_contract = observation_catalog(record)

    def make_driver(obs: dict[str, torch.Tensor]) -> MockDriver:
        pytest.fail("incompatible observations reached the policy driver")

    with pytest.raises(ValueError, match="policy"):
        ProgramRobotHost(
            _write_plan(ka_head.plan, tmp_path),
            program_scaffold(ka_head.case.id, "cpu", []),
            meta=meta,
            sidecar=SIDECAR,
            make_driver=make_driver,
            feeds=tuple(_feeds(ka_head.plan, trace).values()),
            boot=SOURCE.CORTEX,
        )


def test_direct_host_accepts_renamed_layout_labels(
    ka_head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace = Trace()
    _patch_cpu_seams(monkeypatch, trace, [])
    meta = _meta(ka_head)
    relabelled = RoleObs(
        **{
            role: ObsLayout(f"{layout.name}_relabelled", layout.parts)
            for role, layout in ka_head.env.cfg.obs_layouts().roles.items()
        }
    )
    monkeypatch.setattr(type(ka_head.env.cfg), "obs_layouts", lambda self: relabelled)
    host = _host(
        ka_head,
        tmp_path,
        ka_head.plan,
        trace,
        meta=meta,
        feeds=_feeds(ka_head.plan, trace),
    )
    host.set_mode(SOURCE.POLICY)
    host.tick()
    assert host.driver.calls == 1


@pytest.fixture
def ka(ka_head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Rig:
    return _rig(ka_head, tmp_path, monkeypatch)


def _sourced(plan: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Each Sourced input port's declaration (the fabric's target mux), by port."""
    return {
        port: entry
        for process in ROBOT_PROCESSES
        for port, entry in plan["processes"][process]["inputs"].items()
        if isinstance(entry, dict)
    }


def _wired_sources(plan: dict[str, Any]) -> dict[str, bool]:
    """Each source name of the Sourced ports -> whether it names wired refs (the policy's
    outputs) rather than operator topics."""
    kinds: dict[str, set[bool]] = {}
    for entry in _sourced(plan).values():
        for name, source in entry["sources"].items():
            kinds.setdefault(name, set()).add("." in source)
    assert all(len(kind) == 1 for kind in kinds.values()), kinds
    return {name: kind == {True} for name, kind in kinds.items()}


def _policy_mode(rig: Rig) -> str:
    """The plan's policy source: the mode in which the network drives the fabric."""
    (mode,) = (name for name, wired in _wired_sources(rig.plan).items() if wired)
    return mode


def _operator_mode(rig: Rig) -> str:
    """The plan's operator source: the mode in which a client's targets drive the fabric."""
    (mode,) = (name for name, wired in _wired_sources(rig.plan).items() if not wired)
    return mode


def _stage_inputs(rig: Rig, scale: float) -> torch.Tensor:
    """Stage joints (``scale`` sets them apart) and one frame of every feed, as the loop does
    before a tick; returns the staged joints."""
    q = scale * torch.linspace(-1.0, 1.0, _input_spec(rig.plan, PORT.Q).shape[-1])[None]
    rig.host.stage(PORT.Q, q)
    rig.host.stage(PORT.QD, -0.5 * q)
    for port, feed in rig.feeds.items():
        rig.host.stage(port, feed.poll()[0][port])
    return q


# ── c1: the tick ──────────────────────────────────────────────────────────────────────────

POLICY_BODY = [
    "get_observations",
    "forward",
    "pre_physics_step",
    "last_actions_step",
    "fabric_wave",
]


def _tick_names(tick: Trace) -> list[str]:
    """A tick's event names, the staged port folded into each ``stage``."""
    return [f"stage:{e[1]}" if e[0] == "stage" else e[0] for e in tick]


@pytest.mark.parametrize("chunk_size", [1, 3])
def test_action_chunks_keep_one_fabric_step_per_control_and_lazy_policy_inputs(
    ka_head: Head,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    chunk_size: int,
) -> None:
    rig = _rig(ka_head, tmp_path, monkeypatch, action_chunk_size=chunk_size)
    rig.host.set_mode(SOURCE.POLICY)
    rig.trace.clear()
    _run(rig, 7)
    ticks = rig.trace.ticks()
    for index, tick in enumerate(ticks):
        decision = index % chunk_size == 0
        assert tick.names().count("get_observations") == int(decision)
        assert tick.names().count("forward") == int(decision)
        assert tick.names().count("cached_action") == int(not decision)
        assert tick.names().count("fabric_wave") == 1
        assert tick.names().count("pre_physics_step") == 1
        event = "forward" if decision else "cached_action"
        ((_, selected),) = tick.payloads(event)
        ((stepped,),) = tick.payloads("pre_physics_step")
        torch.testing.assert_close(stepped, selected)


def test_a_control_on_a_cached_action_resolves_no_policy_observation(
    ka_head: Head,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The policy's inputs are outputs of its process, and only a decision reads them: what
    computes one (an image encoder, on a camera task) must not run on the controls between."""
    rig = _rig(ka_head, tmp_path, monkeypatch, action_chunk_size=3)
    host, graph = rig.host, rig.host.program.graph
    channels = {graph.ref_key(ref) for ref in host.program.observation_refs()["policy"].values()}
    outputs = {
        port: key
        for process in ROBOT_PROCESSES
        for port, key in rig.plan["processes"][process]["outputs"].items()
    }
    observed = [port for port, key in outputs.items() if key in channels]
    host.set_mode(SOURCE.POLICY)
    after: list[dict[str, torch.Tensor]] = []
    targets: list[torch.Tensor] = []
    for tick in range(6):
        _stage_inputs(rig, 0.1 * (tick + 1))
        host.tick()
        after.append({port: host.output(port).clone() for port in observed})
        targets.append(host.joint_targets()[0].clone())

    # The joints move before every tick. A policy input that follows them is as its decision
    # (ticks 0 and 3) left it after the two controls that reuse the decision's action ...
    held = [
        port
        for port in observed
        if not torch.equal(after[0][port], after[3][port])
        and all(
            torch.equal(after[decision + offset][port], after[decision][port])
            for decision in (0, 3)
            for offset in (1, 2)
        )
    ]
    assert held, observed
    # ... while the joint targets, which every control must resolve, move on each of them.
    for earlier, later in zip(targets, targets[1:], strict=False):
        assert not torch.equal(earlier, later)


def test_action_chunk_restarts_after_reset_or_policy_mode_entry(
    ka_head: Head,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rig = _rig(ka_head, tmp_path, monkeypatch, action_chunk_size=3)
    rig.host.set_mode(SOURCE.POLICY)
    rig.host.tick()
    rig.host.reset()
    rig.trace.clear()
    rig.host.tick()
    assert rig.trace.names().count("forward") == 1
    rig.host.set_mode(SOURCE.CORTEX)
    rig.host.tick()
    rig.host.set_mode(SOURCE.POLICY)
    rig.trace.clear()
    rig.host.tick()
    assert rig.trace.names().count("forward") == 1
    assert rig.trace.names().count("fabric_wave") == 1


def test_trace_policy_tick_is_trainings_order(ka: Rig) -> None:
    """Gate on the clock alone, one locked read, stage the joints then the feeds, the
    observations, the forward, ``pre_physics_step`` (which steps the action memory and the
    fabric once) and one plant write — the startup episode start before the first tick."""
    ka.host.set_mode(_policy_mode(ka))
    ka.trace.clear()
    _run(ka, 3)
    feeds = [f"stage:{port}" for port in ka.feeds]
    ticks = ka.trace.ticks()
    assert len(ticks) == 3
    first = _tick_names(ticks[0])
    start = first.index("reset")
    end = first.index("reset_end")
    assert first[:start] == ["clock"] * 3 + ["read", f"stage:{PORT.Q}", f"stage:{PORT.QD}"]
    assert sorted(first[start + 1 : end]) == ["driver_reset", "fabric_reset"]
    assert first[end + 1 :] == [*feeds, *POLICY_BODY, "write"]
    for tick in ticks[1:]:
        assert _tick_names(tick) == [
            "clock",
            "clock",
            "read",
            f"stage:{PORT.Q}",
            f"stage:{PORT.QD}",
            *feeds,
            *POLICY_BODY,
            "write",
        ]


def test_trace_dones_rewards_and_apply_action_never_run(ka: Rig) -> None:
    ka.host.set_mode(_policy_mode(ka))
    _run(ka, 3)
    names = set(ka.trace.names())
    assert {"get_observations", "pre_physics_step"} <= names
    assert names.isdisjoint({"get_dones", "get_rewards", "apply_action"})


def test_trace_action_written_is_this_ticks(ka: Rig) -> None:
    """The action ``pre_physics_step`` integrates is the forward of the same tick (never the
    previous tick's), the action memory holds it at the write, and the write is the tick's
    own joint targets."""
    ka.host.set_mode(_policy_mode(ka))
    _run(ka, 3)
    for tick in ka.trace.ticks():
        ((_, forwarded),) = tick.payloads("forward")
        ((stepped,),) = tick.payloads("pre_physics_step")
        ((pos, vel, _, _, seen),) = tick.payloads("write")
        assert torch.equal(stepped, forwarded)
        assert torch.equal(seen["actions"], forwarded)
        assert torch.equal(seen["last_actions"], forwarded)
        target_pos, target_vel = seen["joint_targets"]
        np.testing.assert_array_equal(pos, target_pos.reshape(-1).double().numpy())
        np.testing.assert_array_equal(vel, target_vel.reshape(-1).double().numpy())
    actions = [payload[1] for payload in ka.trace.payloads("forward")]
    assert all(not torch.equal(a, b) for a, b in zip(actions, actions[1:], strict=False))


def test_trace_gate_reads_only_the_clock_until_a_tick_is_due(ka: Rig) -> None:
    """Three counts per tick: the gate polls the clock three times (four before the first
    tick, whose pacer starts from a read of its own), and exactly one locked read follows."""
    _run(ka, 3, seq_per_tick=3.0)
    for index, tick in enumerate(ka.trace.ticks()):
        names = tick.names()
        clocks = 4 if index == 0 else 3
        assert names[: clocks + 1] == ["clock"] * clocks + ["read"]
        assert names.count("read") == 1
        assert names.count("write") == 1


@pytest.mark.parametrize("attach_phase", range(4))
@pytest.mark.parametrize("compute_steps", [0, 7], ids=["immediate", "plant-overshoot"])
def test_free_running_plant_advances_at_every_attach_phase_and_recovers_after_reset(
    ka: Rig, ka_head: Head, attach_phase: int, compute_steps: int
) -> None:
    """Interleave the real loop and plant deterministically, including a reset while the
    robot computes. The plant advances without a command, even beyond the next robot tick."""
    from tests.program.test_program_sim_worker import make_plant

    decimation, ticks = 4, 4
    plant, env, region, _, _ = make_plant(ka_head, decimation=decimation, lockstep="off")
    for _ in range(attach_phase):
        plant.step()
    read_seqs: list[int] = []
    written_resets: list[int] = []
    targets: list[np.ndarray] = []

    class Client:
        @property
        def cpp_seq(self) -> int:
            # A scheduler quantum passes whenever the robot checks its gate.
            plant.step()
            return region.cpp_seq

        def read_state_episodic(self) -> tuple[np.ndarray, np.ndarray, int, int, int, int]:
            state = region.writes[-1]
            read_seqs.append(region.cpp_seq)
            return (
                state.q,
                state.qd,
                region.cpp_seq,
                state.reset_seq,
                state.done_mask,
                state.reset_wall_ns,
            )

        def write_cmd_position(
            self,
            pos: np.ndarray,
            vel: np.ndarray,
            *,
            rate_hz: float,
            cmd_reset_seq: int | None = None,
            cmd_read_seq: int | None = None,
        ) -> None:
            assert rate_hz == pytest.approx(1.0 / ka.host.step_dt)
            assert cmd_reset_seq is not None and cmd_read_seq == read_seqs[-1]
            for _ in range(compute_steps):
                plant.step()
            if len(written_resets) == 1:
                env.done = True
                plant.step()
                env.done = False
                held = env.target.clone()
            region.pos, region.vel = pos.copy(), vel.copy()
            region.send(cmd_read_seq, reset_seq=cmd_reset_seq)
            written_resets.append(cmd_reset_seq)
            targets.append(pos.copy())
            plant.step()
            if len(written_resets) == 2:
                torch.testing.assert_close(env.target, held)
                assert plant.counts.dropped == 1
            else:
                np.testing.assert_array_equal(env.target.flatten().numpy(), pos)

    ka.host.set_mode(_policy_mode(ka))
    ka.trace.clear()
    robot_loop.run(
        ka.host, Client(), **_loop_kwargs(ka, ticks, episodic=True, seq_per_tick=decimation)
    )
    assert read_seqs[0] == attach_phase + 1 + decimation
    assert all(b - a >= decimation for a, b in zip(read_seqs, read_seqs[1:], strict=False))
    assert written_resets == [0, 0, 1, 1]
    assert plant.counts.adopted == ticks - 1
    assert plant.counts.resets == plant.counts.dropped == 1
    assert plant.counts.waits == 0
    assert plant.counts.lags == {compute_steps: ticks - 1}
    assert plant.counts.stale == (ticks if compute_steps else 1)
    assert len(ka.trace.payloads("forward")) == ticks
    assert len(ka.trace.payloads("driver_reset")) == 2
    np.testing.assert_array_equal(env.target.flatten().numpy(), targets[-1])


def test_trace_staged_joints_are_the_locked_reads(ka: Rig) -> None:
    _run(ka, 3)
    for tick in ka.trace.ticks():
        ((q, qd, _),) = tick.payloads("read")
        staged = {e[1]: e[2] for e in tick if e[0] == "stage"}
        np.testing.assert_allclose(staged[PORT.Q].reshape(-1).numpy(), q, rtol=1e-6)
        np.testing.assert_allclose(staged[PORT.QD].reshape(-1).numpy(), qd, rtol=1e-6)


def test_trace_startup_reseeds_the_fabric_from_the_first_read(ka: Rig) -> None:
    _run(ka, 2)
    first = ka.trace.ticks()[0]
    ((q, _, _),) = first.payloads("read")
    ((seed,),) = first.payloads("fabric_reset")
    np.testing.assert_allclose(seed.reshape(-1).numpy(), q, rtol=1e-6)


def test_tick_write_carries_the_control_rate_and_no_reset_provenance(ka: Rig) -> None:
    plant = _run(ka, 2)
    assert plant.cmd_read_seqs == [None, None]
    for _, _, cmd_reset_seq, rate_hz, _ in ka.trace.payloads("write"):
        assert cmd_reset_seq is None
        assert rate_hz == pytest.approx(1.0 / ka.host.step_dt)


@pytest.mark.parametrize("publish_after_gate", [0, 1])
def test_episodic_commands_echo_the_locked_read_sequence(
    ka: Rig, monkeypatch: pytest.MonkeyPatch, publish_after_gate: int
) -> None:
    plant = _plant(ka, resets=(2,))
    read = plant.read_state_episodic
    read_seqs = []

    def read_after_publish() -> tuple[np.ndarray, np.ndarray, int, int, int, int]:
        # The plant may publish between the gate's clock sample and the locked read.
        plant.seq += publish_after_gate
        state = read()
        read_seqs.append(state[2])
        return state

    monkeypatch.setattr(plant, "read_state_episodic", read_after_publish)
    _run(ka, 3, episodic=True, plant=plant)
    assert len(read_seqs) == 3
    assert plant.cmd_read_seqs == read_seqs


def test_reset_event_resets_graph_and_driver_from_its_own_read(ka: Rig) -> None:
    """A plant reset on the third read: the host resets after staging that read's joints
    and before the feeds, the fabric re-seeds from those joints, the driver resets, the
    action memory starts the episode at zero, and every later write acknowledges the reset."""
    ka.host.set_mode(_policy_mode(ka))
    _run(ka, 4, episodic=True, resets=(3,))
    ticks = ka.trace.ticks()
    for index, tick in enumerate(ticks):
        ((_, _, cmd_reset_seq, _, _),) = tick.payloads("write")
        assert cmd_reset_seq == (1 if index >= 2 else 0), index
        assert ("reset",) in tick if index in (0, 2) else ("reset",) not in tick
    reset_tick = ticks[2]
    names = reset_tick.names()
    assert names.index("stage") < names.index("reset") < names.index("reset_end")
    assert names.index("reset_end") < names.index("get_observations")
    inside = names[names.index("reset") + 1 : names.index("reset_end")]
    assert sorted(inside) == ["driver_reset", "fabric_reset"]
    ((q, _, reset_seq),) = reset_tick.payloads("read")
    assert reset_seq == 1
    ((seed,),) = reset_tick.payloads("fabric_reset")
    np.testing.assert_allclose(seed.reshape(-1).numpy(), q, rtol=1e-6)
    ((obs_keys, forwarded),) = reset_tick.payloads("forward")
    ((_, _, _, _, seen),) = reset_tick.payloads("write")
    assert torch.equal(seen["last_actions"], forwarded)


def test_reset_event_frame_stamped_before_the_reset_does_not_count(
    ka_head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a reset the loop waits for a frame stamped at or after the reset's wall time:
    the pre-reset frame a feed still holds is polled and never staged."""
    rig = _rig(ka_head, tmp_path, monkeypatch)
    plant = _plant(rig, resets=(2,))
    feed = next(iter(rig.feeds.values()))
    poll = feed.poll
    returned: list[tuple[dict[str, torch.Tensor], int]] = []
    held: list[int] = []

    def held_once_after_the_reset() -> tuple[dict[str, torch.Tensor], int] | None:
        frame = poll()
        if plant.reset_seq and not held:
            held.append(len(returned))
            frame = (frame[0], plant.reset_wall_ns - 1)
        returned.append(frame)
        return frame

    monkeypatch.setattr(feed, "poll", held_once_after_the_reset)
    _run(rig, 3, episodic=True, plant=plant)
    reset_tick = rig.trace.ticks()[1]
    assert reset_tick.payloads("read")[0][2] == 1
    staged = [e[2] for e in reset_tick if e[0] == "stage" and e[1] == feed.port]
    assert len(staged) == 1
    assert torch.equal(staged[0], returned[held[0] + 1][0][feed.port])


@pytest.mark.parametrize("silent", range(2), ids=["first_feed", "second_feed"])
def test_tick_stale_feed_is_fatal_naming_the_port(
    ka_head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, silent: int
) -> None:
    """One staleness policy for every feed, in plant time: a feed that stops after its boot
    frame is fatal, naming it, on the tick its age passes the limit — whichever feed it is —
    and no command is written on that tick."""
    rig = _rig(ka_head, tmp_path, monkeypatch)
    port = list(rig.feeds)[silent]
    rig.feeds[port].frame_limit = 1
    with pytest.raises(RuntimeError, match=f"device feed {port!r} stale") as caught:
        _run(rig, 10)
    assert "plant time" in str(caught.value)
    # the boot frame ages one control period per tick: ticks 0 .. floor(limit) still write
    assert len(rig.trace.payloads("write")) == math.floor(STALE_TICKS) + 1


def test_tick_repeated_stamp_is_no_new_frame(
    ka_head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A feed re-sending its last stamp delivers nothing: it goes stale like a silent one."""
    rig = _rig(ka_head, tmp_path, monkeypatch)
    feed = next(iter(rig.feeds.values()))
    poll = feed.poll
    first: list[int] = []

    def same_stamp() -> tuple[dict[str, torch.Tensor], int] | None:
        frame, stamp = poll()
        first.append(first[0] if first else stamp)
        return frame, first[0]

    monkeypatch.setattr(feed, "poll", same_stamp)
    with pytest.raises(RuntimeError, match=f"device feed {feed.port!r} stale"):
        _run(rig, 10)
    assert len(rig.trace.payloads("write")) == math.floor(STALE_TICKS) + 1


@pytest.mark.parametrize("silent", range(2), ids=["first_feed", "second_feed"])
def test_tick_feed_silent_at_boot_is_fatal_naming_the_port(
    ka_head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, silent: int
) -> None:
    rig = _rig(ka_head, tmp_path, monkeypatch)
    port = list(rig.feeds)[silent]
    rig.feeds[port].frame_limit = 0
    with pytest.raises(RuntimeError, match=repr(port)):
        _run(rig, 2)
    assert rig.trace.payloads("write") == []


def test_tick_until_true_at_start_touches_nothing(ka: Rig) -> None:
    robot_loop.run(ka.host, _plant(ka), **{**_loop_kwargs(ka, 1), "until": lambda tick: True})
    assert ka.trace == []


def test_tick_until_true_inside_the_gate_reads_and_writes_nothing(ka: Rig) -> None:
    """Stopping while gated returns before the locked read: no state is staged, no command."""
    plant = _plant(ka)
    robot_loop.run(ka.host, plant, **{**_loop_kwargs(ka, 1), "until": lambda tick: plant.seq >= 1})
    assert ka.trace.names() == ["clock", "clock"]


def test_loop_timing_prints_each_sections_window_mean_in_tick_order(
    ka: Rig, capsys: pytest.CaptureFixture[str]
) -> None:
    timer = LoopTimer(window=2, label="robot-timing")
    robot_loop.run(ka.host, _plant(ka), **_loop_kwargs(ka, 5), timer=timer)
    lines = [line for line in capsys.readouterr().out.splitlines() if "[robot-timing]" in line]
    assert [line.split()[1] for line in lines] == ["step=2", "step=4"]
    assert "resets=1" in lines[0]
    assert "resets=0" in lines[1]
    for line in lines:
        sections = re.findall(r"(\w+)=[\d.]+ms", line)
        assert sections == ["gate", "read", "commands", "feeds", "tick", "write", "total"]


def test_loop_timer_window_means_are_the_recorded_wall_times(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clock = iter([0.0, 0.010, 0.013, 0.030, 0.034])
    monkeypatch.setattr(time, "monotonic", lambda: next(clock))
    timer = LoopTimer(window=2, label="t")
    timer.mark()  # 0.000
    for _ in range(2):
        timer.record("a")
        timer.record("b")
        timer.step(0)
    # Both sections and total end at the final recorded timestamp: 34 ms over two ticks.
    assert capsys.readouterr().out.split("|", 1)[1].split() == [
        "a=13.50ms", "|", "b=3.50ms", "|", "total=17.00ms"
    ]  # fmt: skip


def test_loop_timer_refuses_an_empty_window() -> None:
    with pytest.raises(ValueError, match="must be at least 1 tick, got 0"):
        LoopTimer(window=0, label="t")


@pytest.mark.parametrize("end", [1.0, 0.5], ids=["stopped-clock", "backward-clock"])
def test_loop_timer_refuses_nonpositive_elapsed_time(
    monkeypatch: pytest.MonkeyPatch, end: float
) -> None:
    clock = iter([1.0, end])
    monkeypatch.setattr(time, "monotonic", lambda: next(clock))
    timer = LoopTimer(window=1, label="t")
    timer.mark()
    timer.record("tick")
    with pytest.raises(RuntimeError, match=r"\[t\] timing window must have positive duration"):
        timer.step(1)


def test_loop_timing_counts_policy_entry_from_commands(
    ka: Rig, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = 0

    def commands() -> None:
        nonlocal calls
        calls += 1
        if calls == 3:
            ka.host.set_mode(_policy_mode(ka))

    robot_loop.run(
        ka.host,
        _plant(ka),
        **_loop_kwargs(ka, 4),
        commands=commands,
        timer=LoopTimer(window=2, label="robot-timing"),
    )
    lines = [line for line in capsys.readouterr().out.splitlines() if "[robot-timing]" in line]
    assert len(lines) == 2
    assert "resets=1" in lines[0]
    assert "resets=1" in lines[1]


def test_loop_timer_consecutive_windows_share_section_total_and_rate_boundaries(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    now = 0.0
    monkeypatch.setattr(time, "monotonic", lambda: now)
    timer = LoopTimer(window=1, label="t")
    timer.mark()
    for end in (0.010, 0.030):
        now = end
        timer.record("tick")
        now += 0.005
        timer.step(1)
    lines = capsys.readouterr().out.splitlines()
    assert "rate=100.0Hz" in lines[0]
    assert "tick=10.00ms | total=10.00ms" in lines[0]
    assert "rate=50.0Hz" in lines[1]
    assert "tick=20.00ms | total=20.00ms" in lines[1]


@pytest.mark.parametrize(
    "value", [0.0, -1.0, math.inf, math.nan], ids=["zero", "negative", "inf", "nan"]
)
@pytest.mark.parametrize("argument", ["seq_per_tick", "feed_stale_s", "reset_feed_timeout_s"])
def test_refuse_loop_argument_not_finite_and_positive(ka: Rig, argument: str, value: float) -> None:
    with pytest.raises(ValueError, match=f"{argument} must be finite and positive, got"):
        robot_loop.run(ka.host, _plant(ka), **{**_loop_kwargs(ka, 1), argument: value})
    assert ka.trace == []


def test_refuse_plant_slower_than_the_control_clock(ka: Rig) -> None:
    """Less than one plant count per tick cannot pace the loop (``TickPacer``)."""
    with pytest.raises(ValueError, match="seq_per_tick=0.500 < 1"):
        robot_loop.run(ka.host, _plant(ka), **{**_loop_kwargs(ka, 1), "seq_per_tick": 0.5})
    assert "read" not in ka.trace.names()


def test_refuse_reset_event_of_another_env_mask(ka: Rig) -> None:
    """The host runs one env: a reset naming another env is refused before it is applied."""
    plant = _plant(ka, resets=(2,))
    plant.done_mask = 0b10
    with pytest.raises(ValueError, match="done_mask=0x2"):
        _run(ka, 3, episodic=True, plant=plant)
    assert len(ka.trace.payloads("write")) == 1
    assert ka.trace.names().count("reset") == 1


# ── c4: the modes ─────────────────────────────────────────────────────────────────────


def test_mode_table_is_every_source_and_home(ka: Rig) -> None:
    """Every source name of the plan's Sourced ports is a mode, the one naming wired refs runs
    the policy; ``home`` exists because the fabric declares a home target; the host comes up
    in the mode its caller boots (the rig boots cortex)."""
    wired = _wired_sources(ka.plan)
    assert PORT.HOME_TARGET in ka.plan["processes"][PROCESS.FABRIC]["inputs"]
    assert set(ka.host.modes) == {*wired, "home"}
    for name, mode in ka.host.modes.items():
        assert mode.name == name
        assert mode.runs_policy == wired.get(name, False), name
    assert ka.host.mode == SOURCE.CORTEX


def test_policy_boot_runs_the_policy_from_the_first_tick_without_an_operator(
    ka_head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Policy boot keeps policy mode and calls the driver on each tick without a mode switch,
    though the plan's ports initially select cortex (no re-export)."""
    assert {entry["initial"] for entry in _sourced(ka_head.plan).values()} == {SOURCE.CORTEX}
    trace = Trace()
    _patch_cpu_seams(monkeypatch, trace, [])
    feeds = _feeds(ka_head.plan, trace)
    host = _host(
        ka_head, tmp_path, ka_head.plan, trace, meta=_meta(ka_head), feeds=feeds, boot=SOURCE.POLICY
    )
    assert host.mode == SOURCE.POLICY
    assert host.modes[host.mode].runs_policy
    calls = host.driver.calls
    _stage_inputs(SimpleNamespace(host=host, plan=ka_head.plan, feeds=feeds), 0.1)
    for _ in range(3):
        host.tick()
    assert host.driver.calls == calls + 3
    assert host.mode == SOURCE.POLICY


def test_policy_boot_seeds_the_fabric_from_the_first_read_through_the_loop(
    ka_head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A policy boot (the launcher's) driven by ``robot_loop.run`` seeds the fabric once
    on tick 0 from that tick's measured joints, and the first wave integrates the network's
    targets from that seed — never the operator buffers of the plan's initial source."""
    rig = _rig(ka_head, tmp_path, monkeypatch, boot=SOURCE.POLICY)
    calls = rig.driver.calls
    ticks = 3
    _run(rig, ticks)
    assert rig.host.mode == SOURCE.POLICY
    assert rig.driver.calls == calls + ticks
    assert [len(tick.payloads("forward")) for tick in rig.trace.ticks()] == [1] * ticks
    first = rig.trace.ticks()[0]
    ((q, _, _),) = first.payloads("read")
    ((seed,),) = rig.trace.payloads("fabric_reset")
    np.testing.assert_allclose(seed.reshape(-1).numpy(), q, rtol=1e-6)
    names = first.names()
    assert names.index("fabric_reset") < names.index("fabric_wave")
    ((arm, hand),) = first.payloads("fabric_wave")
    ((_, _, _, _, seen),) = first.payloads("write")
    velocity = torch.cat(arm + hand, dim=-1).mean(dim=-1, keepdim=True)
    torch.testing.assert_close(seen["joint_targets"][0], seed + rig.fabric.dt * velocity)
    assert not torch.equal(arm[0], rig.host.operator[PORT.ARM_TARGET])


@pytest.mark.parametrize("boot", ["home", "undeclared"])
def test_refuse_boot_in_other_than_a_source_mode(
    ka_head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boot: str
) -> None:
    """The host boots a plan source; ``home`` and an undeclared name are refused naming the
    boot and the sources."""
    with pytest.raises(ValueError) as caught:
        _construct(ka_head, tmp_path, monkeypatch, ka_head.plan, meta=_meta(ka_head), boot=boot)
    _refused(caught, boot, SOURCE.CORTEX, SOURCE.POLICY)


class _ViserViewer:
    """play_viser's two subscriptions to a ``ViserStreams`` on free loopback ports."""

    def __init__(self) -> None:
        from dex_tensors.network_transport import ZeroMQSubReceiver, ZeroMQTransport

        self.policy_port, self.collision_port = free_ports(2)
        self._transport = ZeroMQTransport()
        self.policy, self.collision = (
            ZeroMQSubReceiver("127.0.0.1", port, self._transport.context)
            for port in (self.policy_port, self.collision_port)
        )

    def drain(self) -> None:
        """Read until both streams have been quiet for 100 ms: the publisher has stopped, so
        every message still in flight has then arrived."""
        for receiver in (self.policy, self.collision):
            while receiver.receive(timeout_ms=100) is not None:
                pass

    def read(self, streams: program_launch.ViserStreams) -> tuple[Any, torch.Tensor]:
        """Publish until both streams deliver: a PUB drops what a SUB that has not joined yet
        never saw. Returns the decoded policy frame and collision frame of this call's
        publishes, never an earlier one's."""
        from dex_tensors.network_transport import deserialize_message

        self.drain()
        policy = collision = None
        deadline = time.monotonic() + 10.0
        while policy is None or collision is None:
            assert time.monotonic() < deadline, "the Viser streams delivered nothing"
            streams.publish()
            policy = self.policy.receive(timeout_ms=20) or policy
            collision = self.collision.receive(timeout_ms=20) or collision
        return deserialize_message(policy)[0], deserialize_message(collision)[0]

    def close(self) -> None:
        self.policy.close()
        self.collision.close()
        self._transport.close()


@pytest.fixture
def viewer() -> Iterator[_ViserViewer]:
    viewer = _ViserViewer()
    yield viewer
    viewer.close()


def test_viser_previews_are_the_staged_frames_live_before_any_policy_mode(
    ka: Rig, monkeypatch: pytest.MonkeyPatch, viewer: _ViserViewer
) -> None:
    """Under cortex, no policy wave ever runs, yet each published preview is the camera's
    frame staged this tick through its stream's conversion: BCHW float /255, rotated where the
    stream's mounting says (the KA rig has one camera of each flip); ``policy_active`` is off.
    The collision frame goes out as the transport's self-describing tensor message. Both
    arrive at a subscriber over the bound sockets."""
    from dextrah.deployment import viser_streams
    from dextrah.deployment.program.launch import ViserStreams
    from dextrah.program.contract import ImageStreamHandle, camera_stream

    # the collision state (the CPU fabric adapter keeps none)
    collision = torch.arange(30.0).reshape(3, 10)
    monkeypatch.setattr(FabricNode, "collision_debug_state", lambda self, obstacles: collision)
    monkeypatch.setattr(viser_streams, "pack_collision_debug_frame", lambda state: state)
    cameras = list(plant_ports(ka.plan).cameras)
    flips = [
        ImageStreamHandle.resolve(ka.host.program, camera_stream(port)).flip for port in cameras
    ]
    assert sorted(flips) == ["none", "rotate180"]
    assert ka.host.mode == SOURCE.CORTEX
    streams = ViserStreams(
        ka.host,
        policy_port=viewer.policy_port,
        collision_port=viewer.collision_port,
        publish_hz=1e9,
        bind_address="127.0.0.1",
    )
    calls = ka.driver.calls
    generator = torch.Generator().manual_seed(0)
    try:
        for _ in range(2):
            _stage_inputs(ka, 0.1)
            frames = []
            for port in cameras:
                raw = ka.host.inputs[port]
                frame = torch.randint(0, 256, raw.shape, dtype=raw.dtype, generator=generator)
                ka.host.stage(port, frame)
                frames.append(frame)
            ka.host.tick()
            policy, sent = viewer.read(streams)
            expected = []
            for frame, flip in zip(frames, flips):
                image = frame.permute(0, 3, 1, 2).float() / 255.0
                expected.append(image.flip(2, 3) if flip == "rotate180" else image)
            torch.testing.assert_close(policy["policy_stereo"], torch.cat(expected), rtol=0, atol=0)
            torch.testing.assert_close(policy["robot_q"], ka.host.inputs[PORT.Q])
            assert not policy["policy_active"].item()
            assert torch.equal(sent, collision)
    finally:
        streams.close()
    assert ka.driver.calls == calls


def test_viser_refuses_a_frame_unlike_its_spec_and_sends_nothing(
    ka: Rig, monkeypatch: pytest.MonkeyPatch, viewer: _ViserViewer
) -> None:
    """A policy frame unlike the spec the streams declared raises naming the entry, before
    either stream sends: the viewer never sees a partial frame or a frame's collision alone."""
    from dextrah.deployment import viser_streams
    from dextrah.deployment.program.launch import ViserStreams

    # the collision state (the CPU fabric adapter keeps none)
    collision = torch.arange(30.0).reshape(3, 10)
    monkeypatch.setattr(FabricNode, "collision_debug_state", lambda self, obstacles: collision)
    monkeypatch.setattr(viser_streams, "pack_collision_debug_frame", lambda state: state)
    _stage_inputs(ka, 0.1)
    ka.host.tick()
    streams = ViserStreams(
        ka.host,
        policy_port=viewer.policy_port,
        collision_port=viewer.collision_port,
        publish_hz=1e9,
        bind_address="127.0.0.1",
    )
    try:
        viewer.read(streams)
        viewer.drain()
        pack = viser_streams.pack_policy_viser_frame

        def one_preview(*args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
            frame = pack(*args, **kwargs)
            frame["policy_stereo"] = frame["policy_stereo"][:1]
            return frame

        monkeypatch.setattr(viser_streams, "pack_policy_viser_frame", one_preview)
        with pytest.raises(ValueError, match=r"'viser_policy_frame\['policy_stereo'\]' publishes"):
            streams.publish()
        assert viewer.policy.receive(timeout_ms=200) is None
        assert viewer.collision.receive(timeout_ms=200) is None
    finally:
        streams.close()


def test_viser_streams_bind_only_their_address(ka: Rig) -> None:
    from dextrah.deployment.program.launch import ViserStreams

    ports = free_ports(2)
    streams = ViserStreams(
        ka.host,
        bind_address=OTHER_LOOPBACK,
        policy_port=ports[0],
        collision_port=ports[1],
        publish_hz=1e9,
    )
    try:
        assert not any(bindable([port], OTHER_LOOPBACK) for port in ports)
        assert bindable(ports, "127.0.0.1")
    finally:
        streams.close()


def test_viser_streams_close_the_policy_stream_when_the_collision_bind_fails(ka: Rig) -> None:
    import zmq

    from dextrah.deployment.program.launch import ViserStreams

    policy_port, collision_port = free_ports(2)
    taken = zmq.Context.instance().socket(zmq.PUB)
    taken.bind(f"tcp://127.0.0.1:{collision_port}")
    try:
        with pytest.raises(zmq.ZMQError) as caught:
            ViserStreams(
                ka.host,
                bind_address="127.0.0.1",
                policy_port=policy_port,
                collision_port=collision_port,
                publish_hz=1e9,
            )
        assert caught.value.errno == zmq.EADDRINUSE
    finally:
        taken.close(linger=0)
    assert bindable([policy_port], "127.0.0.1")


def test_viser_streams_refuse_a_nonpositive_rate_before_binding(ka: Rig) -> None:
    """The ports are free while the refusal is still held: a half-built object reachable from
    its traceback must own no socket, whatever the collector does later."""
    from dextrah.deployment.program.launch import ViserStreams

    ports = free_ports(2)
    with pytest.raises(ValueError, match="Publish rate must be positive, got 0.0") as caught:
        ViserStreams(
            ka.host,
            bind_address="127.0.0.1",
            policy_port=ports[0],
            collision_port=ports[1],
            publish_hz=0.0,
        )
    assert bindable(ports, "127.0.0.1"), caught.value


@pytest.mark.parametrize("operator", ["source", "home"])
def test_manual_tick_runs_one_fabric_wave_and_never_the_policy(ka: Rig, operator: str) -> None:
    """An operator mode's tick is the fabric-only entry: one fabric wave, never the
    observations, the driver, ``pre_physics_step`` or the action memory."""
    ka.host.set_mode(_operator_mode(ka) if operator == "source" else "home")
    ka.trace.clear()
    _run(ka, 3)
    feeds = [f"stage:{port}" for port in ka.feeds]
    for index, tick in enumerate(ka.trace.ticks()):
        names = _tick_names(tick)
        if index == 0:
            names = names[: names.index("reset")] + names[names.index("reset_end") + 1 :]
        assert names[names.index(f"stage:{PORT.QD}") + 1 :] == [*feeds, "fabric_wave", "write"]
    assert ka.driver.calls == 0


def test_manual_operator_targets_start_at_the_plans_default(ka: Rig) -> None:
    _stage_inputs(ka, 0.1)
    ka.host.reset()
    ka.trace.clear()
    ka.host.tick()
    ((arm, hand),) = ka.trace.payloads("fabric_wave")
    sourced = _sourced(ka.plan)
    assert torch.equal(arm[0], torch.tensor(sourced[PORT.ARM_TARGET]["default"]))
    assert torch.equal(hand[0], torch.tensor(sourced[PORT.HAND_TARGET]["default"]))
    for port in sourced:
        assert torch.equal(ka.host.operator[port], torch.tensor(sourced[port]["default"]))


def test_operator_targets_drive_the_next_fabric_wave(ka: Rig) -> None:
    _stage_inputs(ka, 0.1)
    ka.host.reset()
    arm = ka.host.operator[PORT.ARM_TARGET] + 0.25
    hand = ka.host.operator[PORT.HAND_TARGET] - 0.5
    ka.host.operator[PORT.ARM_TARGET].copy_(arm)
    ka.host.operator[PORT.HAND_TARGET].copy_(hand)
    ka.trace.clear()
    ka.host.tick()
    ((waved_arm, waved_hand),) = ka.trace.payloads("fabric_wave")
    assert torch.equal(waved_arm[0], arm)
    assert torch.equal(waved_hand[0], hand)


def test_mode_policy_tick_drives_the_fabric_with_the_networks_targets(ka: Rig) -> None:
    """Under the policy the fabric integrates the policy process's own targets, never the
    operator buffers it held a tick before."""
    _stage_inputs(ka, 0.1)
    ka.host.set_mode(_policy_mode(ka))
    ka.trace.clear()
    ka.host.tick()
    ((arm, hand),) = ka.trace.payloads("fabric_wave")
    assert torch.equal(arm[0], ka.host.output(PORT.ARM_TARGET))
    assert torch.equal(hand[0], ka.host.output(PORT.HAND_TARGET))
    assert not torch.equal(arm[0], ka.host.operator[PORT.ARM_TARGET])


def test_mode_entering_policy_is_episode_start(ka: Rig) -> None:
    """Policy entry resets the driver, zeroes the action memory and re-seeds the fabric from
    the joints staged now — after the policy ran, an operator spell moved the joints."""
    policy = _policy_mode(ka)
    _stage_inputs(ka, 0.1)
    ka.host.set_mode(policy)
    ka.host.tick()
    ka.host.tick()
    assert ka.host.output(PORT.LAST_ACTIONS).abs().sum() > 0
    ka.host.set_mode(_operator_mode(ka))
    ka.host.tick()
    q = _stage_inputs(ka, 0.3)
    ka.trace.clear()
    ka.host.set_mode(policy)
    assert ka.host.mode == policy
    assert "driver_reset" in ka.trace.names()
    ((seed,),) = ka.trace.payloads("fabric_reset")
    assert torch.equal(seed, q)
    assert torch.equal(ka.host.output(PORT.FABRIC_Q), q)
    assert not ka.host.output(PORT.LAST_ACTIONS).any()


def test_mode_entering_policy_from_the_commands_hook_seeds_from_this_ticks_read(ka: Rig) -> None:
    """The loop's ``commands`` hook runs once per tick after the joints are staged and before
    the feeds and the tick. Entering policy there re-seeds the fabric from this tick's read — the joints the tick's
    first policy observation reads — never the read before it."""
    policy = _policy_mode(ka)
    plant = _plant(ka)
    entry_read = 3

    def commands() -> None:
        ka.trace.append(("commands",))
        if plant.reads == entry_read:
            ka.host.set_mode(policy)

    robot_loop.run(ka.host, plant, **_loop_kwargs(ka, entry_read + 1), commands=commands)
    feeds = [f"stage:{port}" for port in ka.feeds]
    staged = ["read", f"stage:{PORT.Q}", f"stage:{PORT.QD}", "commands"]
    ticks = ka.trace.ticks()
    entry = ticks[entry_read - 1]
    for index, tick in enumerate(ticks):
        names = _tick_names(tick)
        assert names.count("commands") == 1, index
        read = names.index("read")
        assert names[read : read + len(staged)] == staged, index
        after = names[read + len(staged) :]
        if tick is entry:
            # inside the hook: the arm attractor back on the pose, then the episode start
            assert after.pop(0) == "arm_action_mode"
        if index == 0 or tick is entry:
            end = after.index("reset_end")
            assert after[0] == "reset", index
            assert sorted(after[1:end]) == ["driver_reset", "fabric_reset"], index
            after = after[end + 1 :]
        body = POLICY_BODY if index >= entry_read - 1 else ["fabric_wave"]
        assert after == [*feeds, *body, "write"], index
    assert entry.payloads("arm_action_mode") == [("pose",)]
    ((q, _, _),) = entry.payloads("read")
    ((seed,),) = entry.payloads("fabric_reset")
    np.testing.assert_allclose(seed.reshape(-1).numpy(), q, rtol=1e-6)
    ((_, forwarded),) = entry.payloads("forward")
    ((_, _, _, _, seen),) = entry.payloads("write")
    assert torch.equal(seen["q"], seed)
    assert torch.equal(seen["last_actions"], forwarded)


def test_mode_leaving_policy_resets_nothing(ka: Rig) -> None:
    """The operator takes over from where the policy left the fabric: no re-seed, no driver
    reset."""
    _stage_inputs(ka, 0.1)
    ka.host.set_mode(_policy_mode(ka))
    ka.host.tick()
    fabric_q = ka.host.output(PORT.FABRIC_Q).clone()
    ka.trace.clear()
    ka.host.set_mode(_operator_mode(ka))
    assert {"driver_reset", "fabric_reset", "reset"}.isdisjoint(ka.trace.names())
    assert torch.equal(ka.host.output(PORT.FABRIC_Q), fabric_q)


@pytest.mark.parametrize("then", ["source", "policy"])
def test_home_selects_cspace_and_the_sources_restore_pose(ka: Rig, then: str) -> None:
    _stage_inputs(ka, 0.1)
    ka.host.set_mode("home")
    assert ka.fabric.arm_action_mode == "cspace"
    assert not ka.host.modes["home"].runs_policy
    ka.host.set_mode(_operator_mode(ka) if then == "source" else _policy_mode(ka))
    assert ka.fabric.arm_action_mode == "pose"


# ── c3: refusals ──────────────────────────────────────────────────────────────────────────


@pytest.fixture
def ka_plan(ka_head: Head) -> dict[str, Any]:
    """A fresh copy of the KA lift student's plan, for a test to break."""
    return copy.deepcopy(ka_head.plan)


def _refused(caught: pytest.ExceptionInfo[BaseException], *names: str) -> str:
    """A host refusal: a ``ValueError`` raised outside any handler, naming each of ``names``."""
    assert type(caught.value) is ValueError
    assert caught.value.__context__ is None
    message = str(caught.value)
    for name in names:
        assert repr(name) in message, (name, message)
    return message


def _same_refusal(
    caught: pytest.ExceptionInfo[BaseException], expected: pytest.ExceptionInfo[BaseException]
) -> None:
    """The construction refusal propagates with its original type and message."""
    assert type(caught.value) is type(expected.value)
    assert str(caught.value) == str(expected.value)
    assert caught.value.__context__ is None


@pytest.mark.parametrize("break_", ["camera_records", "port_dtype"])
def test_refuse_plan_the_schema_refuses(
    ka_head: Head,
    ka_plan: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    break_: str,
) -> None:
    if break_ == "camera_records":
        del ka_plan["camera_records"]
    else:
        del ka_plan["processes"][PROCESS.FABRIC]["input_dtypes"][PORT.DAMPING]
    with pytest.raises(PlanSchemaError) as expected:
        load_plan(_write_plan(ka_plan, tmp_path))
    with pytest.raises(PlanSchemaError) as caught:
        _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=_meta(ka_head))
    _same_refusal(caught, expected)


def test_refuse_plan_digest_drift(
    ka_head: Head, ka_plan: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plan exported from another declaration than the running task's."""
    running = plan_declaration_digest(ka_head.program.graph, ka_head.program.deployment_plan)
    assert ka_plan["plan_digest"] == running
    ka_plan["plan_digest"] = "v2:" + "0" * 16
    with pytest.raises(PlanSchemaError) as expected:
        verify_plan_digest(ka_plan, running)
    with pytest.raises(PlanSchemaError) as caught:
        _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=_meta(ka_head))
    _same_refusal(caught, expected)


@pytest.mark.parametrize("sidecar", ["missing", "stale"])
def test_refuse_frozen_port_no_source_pins(
    ka_head: Head,
    ka_plan: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sidecar: str,
) -> None:
    """A frozen port with no plan nominal and no sidecar value: no sidecar at all, or one that
    predates the port (it pins nothing)."""
    meta = None if sidecar == "missing" else dataclasses.replace(_meta(ka_head), frozen_ports={})
    expected = set()
    for process in ROBOT_PROCESSES:
        with pytest.raises(FrozenPortError) as refused:
            resolve_frozen_statics(ka_plan["processes"][process], process, meta, SIDECAR, "cpu")
        expected.add(str(refused.value))
    if sidecar == "missing":
        with pytest.raises(ValueError, match="structural observation contract"):
            _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=meta)
        return
    with pytest.raises(FrozenPortError) as caught:
        _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=meta)
    assert type(caught.value) is FrozenPortError
    assert str(caught.value) in expected
    assert caught.value.__context__ is None


@pytest.mark.parametrize("port", [PORT.ARM_SPEED_SCALE, PORT.HAND_SPEED_SCALE])
@pytest.mark.parametrize("bounds", [None, [0.3, 0.5]])
def test_direct_host_refuses_invalid_nominal_speed(
    ka_head: Head,
    ka_plan: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    port: str,
    bounds: list[float] | None,
) -> None:
    fabric = ka_plan["processes"][PROCESS.FABRIC]
    spec = _input_spec(ka_plan, port)
    fabric["frozen_nominals"][port] = torch.full(spec.shape, 0.65).tolist()
    if bounds is not None:
        fabric["frozen_ranges"] = {port: bounds}
    with pytest.raises(ValueError, match=rf"{PROCESS.FABRIC}\.{port}.*(range|outside)"):
        _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=_meta(ka_head))


@pytest.mark.parametrize("port", [PORT.ARM_SPEED_SCALE, PORT.HAND_SPEED_SCALE])
def test_direct_host_admits_fixed_nominal_speed(
    ka_head: Head,
    ka_plan: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    port: str,
) -> None:
    fabric = ka_plan["processes"][PROCESS.FABRIC]
    spec = _input_spec(ka_plan, port)
    fabric["frozen_nominals"][port] = torch.full(spec.shape, 0.65).tolist()
    fabric["frozen_ranges"] = {port: [0.65, 0.65]}
    host = _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=_meta(ka_head))
    torch.testing.assert_close(
        host.program.buffer(fabric["inputs"][port]), torch.full(spec.shape, 0.65)
    )


def test_refuse_stale_plan_without_a_declared_nominal(
    ka_head: Head, ka_plan: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The running task declares the home target's nominal; a plan carrying none is stale."""
    nominals = ka_plan["processes"][PROCESS.FABRIC]["frozen_nominals"]
    del nominals[PORT.HOME_TARGET]
    with pytest.raises(ValueError, match="STALE PLAN") as expected:
        check_plan_nominals(ka_head.program.deployment_plan, nominals, PROCESS.FABRIC)
    with pytest.raises(ValueError) as caught:
        _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=_meta(ka_head))
    _same_refusal(caught, expected)


@pytest.mark.parametrize("missing", range(2), ids=["first_feed", "second_feed"])
def test_refuse_declared_feed_not_supplied(
    ka_head: Head,
    ka_plan: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    missing: int,
) -> None:
    feeds = _feeds(ka_plan, Trace())
    port = list(feeds)[missing]
    del feeds[port]
    with pytest.raises(ValueError) as caught:
        _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=_meta(ka_head), feeds=feeds)
    _refused(caught, port)


def test_refuse_feed_the_plan_does_not_declare(
    ka_head: Head, ka_plan: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    feeds = _feeds(ka_plan, Trace())
    spec = next(iter(feeds.values())).spec
    feeds["undeclared_stream"] = FakeFeed("undeclared_stream", spec, Trace())
    with pytest.raises(ValueError) as caught:
        _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=_meta(ka_head), feeds=feeds)
    _refused(caught, "undeclared_stream")


def test_refuse_port_delivered_by_two_feeds(
    ka_head: Head, ka_plan: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Coverage is disjoint: a port two feeds deliver is refused, though no port is missing."""
    feeds = _feeds(ka_plan, Trace())
    port, feed = next(iter(feeds.items()))
    feeds["second"] = FakeFeed(port, feed.spec, Trace())
    with pytest.raises(ValueError, match="delivered by more than one feed") as caught:
        _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=_meta(ka_head), feeds=feeds)
    _refused(caught, port)


def test_refuse_sourced_ports_booting_in_two_modes(
    ka_head: Head, ka_plan: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One boot mode: Sourced ports whose ``initial`` disagree name no mode to boot in."""
    entry = ka_plan["processes"][PROCESS.FABRIC]["inputs"][PORT.HAND_TARGET]
    entry["initial"] = next(name for name in entry["sources"] if name != entry["initial"])
    with pytest.raises(ValueError) as caught:
        _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=_meta(ka_head))
    _refused(caught, PORT.HAND_TARGET)


@pytest.mark.parametrize("field_", ["input_shapes", "input_dtypes"])
def test_refuse_one_ref_with_unequal_port_specs(
    ka_head: Head,
    ka_plan: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field_: str,
) -> None:
    """The fabric's seed and the policy's joints are one ref, so one buffer: a plan recording
    them at two specs cannot size it."""
    fabric = ka_plan["processes"][PROCESS.FABRIC]
    assert fabric["inputs"][PORT.Q_SEED] == ka_plan["processes"][PROCESS.POLICY]["inputs"][PORT.Q]
    if field_ == "input_shapes":
        fabric[field_][PORT.Q_SEED] = [fabric[field_][PORT.Q_SEED][-1] + 1]
    else:
        fabric[field_][PORT.Q_SEED] = str(torch.float64)
    with pytest.raises(ValueError) as caught:
        _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=_meta(ka_head))
    _refused(caught, PORT.Q_SEED)


@pytest.mark.parametrize("field_", ["output_shapes", "output_dtypes"])
@pytest.mark.parametrize("process", ROBOT_PROCESSES)
def test_refuse_output_the_running_task_computes_at_another_spec(
    ka_head: Head,
    ka_plan: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    process: str,
    field_: str,
) -> None:
    """The digest hashes the declaration, not the output buffers: a plan recording an output
    at another shape or dtype than the running task computes passes the schema and the digest
    and is refused naming the port, the process and the plan's spec."""
    proc = ka_plan["processes"][process]
    port = next(iter(proc["outputs"]))
    if field_ == "output_shapes":
        proc[field_][port] = [*proc[field_][port][:-1], proc[field_][port][-1] + 1]
    else:
        proc[field_][port] = str(torch.float64)
    load_plan(_write_plan(ka_plan, tmp_path))
    with pytest.raises(ValueError) as caught:
        _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=_meta(ka_head))
    message = _refused(caught, port, process)
    assert str(output_specs(ka_plan, process)[port].shape) in message
    assert str(output_specs(ka_plan, process)[port].dtype) in message


def test_refuse_program_without_a_policy_observation_group(
    ka_head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The task's own build holds its hook to its layout table, so the group is dropped from
    the built program — what a task declaring no ``policy`` role would hand the host."""
    cfg_type = type(ka_head.env.cfg)
    build_program = cfg_type.build_program

    def build_without_policy(cfg: Any, *args: Any, **kwargs: Any) -> Program:
        program = build_program(cfg, *args, **kwargs)
        refs = {k: v for k, v in program.observation_refs().items() if k != "policy"}
        monkeypatch.setattr(program, "observation_refs", lambda: refs)
        return program

    monkeypatch.setattr(cfg_type, "build_program", build_without_policy)
    with pytest.raises(ValueError) as caught:
        _construct(ka_head, tmp_path, monkeypatch, ka_head.plan, meta=_meta(ka_head))
    assert "group" in _refused(caught, "policy")


def _privileged(plan: dict[str, Any]) -> dict[str, Any]:
    """The plan's one privileged process: the simulator side the robot never runs."""
    (proc,) = (proc for proc in plan["processes"].values() if proc["privileged"])
    return proc


def test_refuse_policy_channel_no_robot_process_feeds(
    ka_head: Head, ka_plan: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The training build's rule on the plan: a policy channel reads a robot-side member's
    output or a declared input. A channel on a privileged node's output that no robot process
    declares is refused, naming the channel and its ref."""
    declared = {
        entry
        for process in ROBOT_PROCESSES
        for entry in ka_plan["processes"][process]["inputs"].values()
        if isinstance(entry, str)
    }
    key = min(k for k in _privileged(ka_plan)["outputs"].values() if k not in declared)
    cfg_type = type(ka_head.env.cfg)
    build_program = cfg_type.build_program

    def build_with_a_privileged_channel(cfg: Any, *args: Any, **kwargs: Any) -> Program:
        program = build_program(cfg, *args, **kwargs)
        refs = program.observation_refs()
        policy = {**refs["policy"], "privileged_channel": program.graph.ref(key)}
        monkeypatch.setattr(program, "observation_refs", lambda: {**refs, "policy": policy})
        return program

    monkeypatch.setattr(cfg_type, "build_program", build_with_a_privileged_channel)
    with pytest.raises(ValueError, match="cannot feed the network") as caught:
        _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=_meta(ka_head))
    _refused(caught, "privileged_channel", key)


def _drop_port(proc: dict[str, Any], side: str, port: str) -> None:
    """Remove a port from a process's ``inputs`` or ``outputs`` and from its shape and dtype
    maps, so the edited plan still passes the schema."""
    prefix = side.removesuffix("s")
    for field_ in (side, f"{prefix}_shapes", f"{prefix}_dtypes"):
        del proc[field_][port]


@pytest.mark.parametrize("actors", [0, 2], ids=["no_process", "two_processes"])
def test_refuse_policy_actions_not_on_one_robot_process(
    ka_head: Head,
    ka_plan: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    actors: int,
) -> None:
    policy, fabric = (ka_plan["processes"][p] for p in (PROCESS.POLICY, PROCESS.FABRIC))
    if actors == 0:
        _drop_port(policy, "inputs", PORT.POLICY_ACTIONS)
    else:
        for field_ in ("inputs", "input_shapes", "input_dtypes"):
            fabric[field_][PORT.POLICY_ACTIONS] = policy[field_][PORT.POLICY_ACTIONS]
    load_plan(_write_plan(ka_plan, tmp_path))
    with pytest.raises(ValueError, match="must be an input of one") as caught:
        _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=_meta(ka_head))
    _refused(caught, PORT.POLICY_ACTIONS, *(ROBOT_PROCESSES if actors else ()))


@pytest.mark.parametrize("port", [PORT.Q, PORT.QD])
def test_refuse_plan_streaming_no_joints(
    ka_head: Head,
    ka_plan: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    port: str,
) -> None:
    """The plant's read has no port to land on — even with the joints' ref still streamed
    under another port (the fabric's seed reads the positions' ref)."""
    feeds = _feeds(ka_plan, Trace())
    _drop_port(ka_plan["processes"][PROCESS.POLICY], "inputs", port)
    load_plan(_write_plan(ka_plan, tmp_path))
    with pytest.raises(ValueError, match="nowhere to land") as caught:
        _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=_meta(ka_head), feeds=feeds)
    _refused(caught, port)


@pytest.mark.parametrize("port", [PORT.JOINT_POS_TARGET, PORT.JOINT_VEL_TARGET])
def test_refuse_plan_with_no_joint_target_output(
    ka_head: Head,
    ka_plan: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    port: str,
) -> None:
    _drop_port(ka_plan["processes"][PROCESS.FABRIC], "outputs", port)
    load_plan(_write_plan(ka_plan, tmp_path))
    with pytest.raises(ValueError, match="no joint target to write") as caught:
        _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=_meta(ka_head))
    _refused(caught, port)


def _wired(sources: Mapping[str, Any]) -> str:
    (wired,) = (key for key in sources.values() if "." in key)
    return wired


# each break of a Sourced entry the schema passes (it reads none), and the field refused
SOURCED_BREAKS: dict[str, tuple[Callable[[dict[str, Any]], object], str]] = {
    "no_default": (lambda e: e.pop("default"), "default"),
    "no_initial": (lambda e: e.pop("initial"), "initial"),
    "no_sources": (lambda e: e.pop("sources"), "sources"),
    "initial_outside_its_sources": (lambda e: e.update(initial="undeclared"), "initial"),
    "sources_a_list": (lambda e: e.update(sources=list(e["sources"].values())), "sources"),
    "source_not_a_string": (lambda e: e["sources"].update(numeric=0), "sources"),
    "no_wired_source": (
        lambda e: e.update(sources={n: k for n, k in e["sources"].items() if "." not in k}),
        "sources",
    ),
    "two_wired_sources": (lambda e: e["sources"].update(second=_wired(e["sources"])), "sources"),
}


@pytest.mark.parametrize("break_", SOURCED_BREAKS)
def test_refuse_sourced_entry_the_host_cannot_read(
    ka_head: Head,
    ka_plan: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    break_: str,
) -> None:
    """A ``Sourced`` entry missing a field, whose sources are no mapping of names to keys,
    whose initial is none of them, or with other than one wired source passes the schema;
    the host refuses it naming the port, its process and the field, with the remedy."""
    from dextrah.deployment.program.schema import REEXPORT

    breaks, field_ = SOURCED_BREAKS[break_]
    breaks(ka_plan["processes"][PROCESS.FABRIC]["inputs"][PORT.ARM_TARGET])
    load_plan(_write_plan(ka_plan, tmp_path))
    with pytest.raises(ValueError) as caught:
        _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=_meta(ka_head))
    assert REEXPORT in _refused(caught, PORT.ARM_TARGET, PROCESS.FABRIC, field_)


@pytest.mark.parametrize("break_", ["null", "shape"])
def test_refuse_sourced_default_no_operator_buffer_holds(
    ka_head: Head,
    ka_plan: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    break_: str,
) -> None:
    """The operator buffer starts at the plan's bring-up target: a null default or one of
    another shape than the port's is refused, never zero-filled or broadcast."""
    entry = ka_plan["processes"][PROCESS.FABRIC]["inputs"][PORT.ARM_TARGET]
    entry["default"] = None if break_ == "null" else [[*entry["default"][0], 0.0]]
    load_plan(_write_plan(ka_plan, tmp_path))
    phrase = "declares no default" if break_ == "null" else "has a default of shape"
    with pytest.raises(ValueError, match=phrase) as caught:
        _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=_meta(ka_head))
    message = _refused(caught, PORT.ARM_TARGET)
    if break_ == "shape":
        assert str(_input_spec(ka_plan, PORT.ARM_TARGET).shape) in message


@pytest.mark.parametrize("source", ["nominal_shape", "sidecar_dtype"])
def test_refuse_frozen_value_of_another_spec_than_its_port(
    ka_head: Head,
    ka_plan: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
) -> None:
    """A frozen port's resolved value must be the buffer the plan sizes (the graph holds the
    buffer to the plan's spec): a plan nominal of another shape, or a sidecar value of another
    dtype, is refused naming the port, its process and both specs."""
    fabric = ka_plan["processes"][PROCESS.FABRIC]
    meta = _meta(ka_head)
    if source == "nominal_shape":
        port = PORT.HOME_TARGET
        fabric["frozen_nominals"][port] = [[*fabric["frozen_nominals"][port][0], 0.0]]
        value = torch.tensor(fabric["frozen_nominals"][port])
    else:
        port = PORT.DAMPING
        key = fabric["inputs"][port]
        assert port not in fabric["frozen_nominals"]
        value = torch.as_tensor(meta.frozen_ports[key], dtype=torch.float64)
        meta = dataclasses.replace(meta, frozen_ports={**meta.frozen_ports, key: value})
    with pytest.raises(ValueError, match="resolves to shape") as caught:
        _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=meta)
    message = _refused(caught, port, PROCESS.FABRIC)
    spec = _input_spec(ka_plan, port)
    assert f"shape {tuple(value.shape)} and dtype {value.dtype}" in message
    assert f"shape {spec.shape} and dtype {spec.dtype}" in message


def test_refuse_home_target_without_a_cortex_source(
    ka_head: Head, ka_plan: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``home`` drives the hand through the cortex sources: a plan declaring a home target
    whose operator source goes by another name has no home mode to offer."""
    renamed = "operator"
    for entry in _sourced(ka_plan).values():
        entry["sources"] = {
            renamed if name == SOURCE.CORTEX else name: key
            for name, key in entry["sources"].items()
        }
        if entry["initial"] == SOURCE.CORTEX:
            entry["initial"] = renamed
    load_plan(_write_plan(ka_plan, tmp_path))
    with pytest.raises(ValueError, match="drive the hand through") as caught:
        _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=_meta(ka_head))
    _refused(caught, PORT.HOME_TARGET, SOURCE.CORTEX, "home")


def test_refuse_undeclared_mode(ka: Rig) -> None:
    """An undeclared mode changes nothing: the mode, the driver, the fabric stay as they were."""
    boot = ka.host.mode
    with pytest.raises(ValueError) as caught:
        ka.host.set_mode("undeclared")
    _refused(caught, "undeclared")
    assert ka.host.mode == boot
    assert ka.trace == []


@pytest.mark.parametrize(
    "port",
    [PORT.DAMPING, PORT.POLICY_ACTIONS, PORT.ARM_TARGET, PORT.FABRIC_Q],
    ids=["frozen", "actions", "operator", "cut"],
)
def test_refuse_stage_on_a_port_no_device_streams(ka: Rig, port: str) -> None:
    """Only the joints and the feeds are staged: a frozen port, the driver's actions, an
    operator target or a cut between the processes is refused at its own spec, naming the
    port, and no buffer changes."""
    spec = _input_spec(ka.plan, port)
    buffers = [*ka.host.inputs.values(), *ka.host.operator.values()]
    for proc in ka.plan["processes"].values():
        buffers.extend(ka.host.program.buffer(proc["inputs"][p]) for p in proc["frozen"])
    held = [buffer.clone() for buffer in buffers]
    with pytest.raises(ValueError, match="is not a device stream") as caught:
        ka.host.stage(port, torch.ones(spec.shape, dtype=spec.dtype))
    _refused(caught, port)
    for buffer, value in zip(buffers, held, strict=True):
        assert torch.equal(buffer, value)


@pytest.mark.parametrize("break_", ["shape", "dtype"])
def test_refuse_stage_of_another_spec(ka: Rig, break_: str) -> None:
    """The refusal names the port and both specs; the joints' buffer keeps its value."""
    q = _stage_inputs(ka, 0.1)
    spec = _input_spec(ka.plan, PORT.Q)
    if break_ == "shape":
        value = torch.zeros(*spec.shape[:-1], spec.shape[-1] + 1, dtype=spec.dtype)
    else:
        value = torch.zeros(spec.shape, dtype=torch.float64)
    with pytest.raises(ValueError, match="staged with shape") as caught:
        ka.host.stage(PORT.Q, value)
    message = _refused(caught, PORT.Q)
    assert f"shape {tuple(value.shape)} and dtype {value.dtype}" in message
    assert f"shape {spec.shape} and dtype {spec.dtype}" in message
    assert torch.equal(ka.host.inputs[PORT.Q], q)


@pytest.mark.parametrize("side", ["robot_input", "privileged_output"])
def test_refuse_output_no_robot_process_declares(ka: Rig, side: str) -> None:
    """``output`` serves the robot processes' outputs only: an input port, or a port only the
    privileged process outputs, is refused naming it."""
    robot_outputs = {p for proc in ROBOT_PROCESSES for p in ka.plan["processes"][proc]["outputs"]}
    port = (
        PORT.Q
        if side == "robot_input"
        else min(p for p in _privileged(ka.plan)["outputs"] if p not in robot_outputs)
    )
    with pytest.raises(ValueError, match="is no output of the plan") as caught:
        ka.host.output(port)
    _refused(caught, port)


# ── c2: the buffers are the plan's ────────────────────────────────────────────────────────


@pytest.fixture(scope="module", params=DEPLOY_CASES, ids=[case.id for case in DEPLOY_CASES])
def head(request: pytest.FixtureRequest) -> Head:
    return _export(request.param)


def _spec(buffer: torch.Tensor) -> PortSpec:
    return PortSpec(tuple(buffer.shape), buffer.dtype)


def test_same_named_frozen_ports_do_not_change_a_shared_ref_buffer(
    ka_head: Head, ka_plan: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later alias of the policy goal must not pick up the fabric's same-named speed."""
    policy = ka_plan["processes"][PROCESS.POLICY]
    fabric = ka_plan["processes"][PROCESS.FABRIC]
    port, alias = PORT.ARM_SPEED_SCALE, "policy_goal_alias"
    _alias_frozen(policy, PORT.OBJECT_GOAL, policy, port)
    assert policy["inputs"][port] != fabric["inputs"][port]
    _alias_frozen(policy, port, fabric, alias)
    _assert_alias_keeps_goal_buffer(ka_head, ka_plan, tmp_path, monkeypatch, PROCESS.FABRIC, alias)


def _alias_frozen(source: dict[str, Any], port: str, target: dict[str, Any], alias: str) -> None:
    """Append ``alias`` to ``target`` as a frozen port reading ``source``'s ``port`` ref."""
    for field_ in ("inputs", "input_shapes", "input_dtypes"):
        target[field_][alias] = source[field_][port]
    target["frozen"].append(alias)
    if port in source["unbatched_ports"]:
        target["unbatched_ports"].append(alias)


def _assert_alias_keeps_goal_buffer(
    ka_head: Head,
    ka_plan: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    process: str,
    alias: str,
) -> None:
    """An alias of the policy's goal ref keeps its sidecar value and buffer, distinct from
    the fabric's speed ref even when their port names coincide."""
    alias_ref = ka_plan["processes"][process]["inputs"][alias]
    goal_ref = ka_plan["processes"][PROCESS.POLICY]["inputs"][PORT.OBJECT_GOAL]
    speed_ref = ka_plan["processes"][PROCESS.FABRIC]["inputs"][PORT.ARM_SPEED_SCALE]
    assert alias_ref == goal_ref != speed_ref
    meta = _meta(ka_head)
    values = {
        goal_ref: torch.full_like(torch.as_tensor(meta.frozen_ports[goal_ref]), 0.25),
        speed_ref: torch.tensor(0.75),
    }
    meta = dataclasses.replace(meta, frozen_ports={**meta.frozen_ports, **values})
    host = _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=meta)
    alias_buffer = host.program.buffer(alias_ref)
    speed = host.program.buffer(speed_ref)
    assert alias_buffer is not speed
    torch.testing.assert_close(alias_buffer, values[goal_ref])
    torch.testing.assert_close(speed, values[speed_ref])


def test_a_policy_alias_named_as_a_fabric_port_keeps_its_refs_buffer(
    ka_head: Head, ka_plan: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A policy alias of its goal ref, named as the fabric's speed port, must neither take
    the fabric's speed value nor share the fabric's buffer."""
    policy = ka_plan["processes"][PROCESS.POLICY]
    alias = PORT.ARM_SPEED_SCALE
    assert alias not in policy["inputs"]
    _alias_frozen(policy, PORT.OBJECT_GOAL, policy, alias)
    _assert_alias_keeps_goal_buffer(ka_head, ka_plan, tmp_path, monkeypatch, PROCESS.POLICY, alias)


def test_a_fabric_alias_of_a_policy_ref_keeps_that_refs_buffer(
    ka_head: Head, ka_plan: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fabric alias of the policy's goal ref, resolved after the fabric's own speed port,
    must neither take the speed value nor share the speed buffer."""
    policy = ka_plan["processes"][PROCESS.POLICY]
    fabric = ka_plan["processes"][PROCESS.FABRIC]
    alias = "policy_goal"
    assert alias not in fabric["inputs"]
    _alias_frozen(policy, PORT.OBJECT_GOAL, fabric, alias)
    _assert_alias_keeps_goal_buffer(ka_head, ka_plan, tmp_path, monkeypatch, PROCESS.FABRIC, alias)


def test_one_ref_cannot_be_read_as_frozen_and_streamed(
    ka_head: Head, ka_plan: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = ka_plan["processes"][PROCESS.POLICY]
    _alias_frozen(policy, PORT.OBJECT_GOAL, policy, "object_goal_stream")
    policy["frozen"].remove("object_goal_stream")
    with pytest.raises(
        ValueError, match="'object_goal' and 'object_goal_stream' read one ref .* as frozen"
    ):
        _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=_meta(ka_head))


@pytest.mark.parametrize("ref_port", [PORT.Q, PORT.QD])
def test_a_device_port_name_requires_one_binding(
    ka_head: Head,
    ka_plan: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ref_port: str,
) -> None:
    policy = ka_plan["processes"][PROCESS.POLICY]
    fabric = ka_plan["processes"][PROCESS.FABRIC]
    for field_ in ("inputs", "input_shapes", "input_dtypes"):
        fabric[field_][PORT.Q] = policy[field_][ref_port]
    if ref_port == PORT.QD:
        with pytest.raises(ValueError, match="device port 'q'.*different refs"):
            _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=_meta(ka_head))
    else:
        host = _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=_meta(ka_head))
        assert host.inputs[PORT.Q] is host.program.buffer(policy["inputs"][PORT.Q])


def test_a_sourced_port_name_cannot_belong_to_two_processes(
    ka_head: Head,
    ka_plan: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy = ka_plan["processes"][PROCESS.POLICY]
    fabric = ka_plan["processes"][PROCESS.FABRIC]
    for field_ in ("inputs", "input_shapes", "input_dtypes"):
        policy[field_][PORT.ARM_TARGET] = fabric[field_][PORT.ARM_TARGET]
    with pytest.raises(ValueError, match="Sourced port 'arm_target'.*host-wide"):
        _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=_meta(ka_head))


@pytest.mark.parametrize("sourced_first", [False, True])
def test_device_and_sourced_ports_cannot_share_a_name(
    ka_head: Head,
    ka_plan: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sourced_first: bool,
) -> None:
    policy = ka_plan["processes"][PROCESS.POLICY]
    fabric = ka_plan["processes"][PROCESS.FABRIC]
    for field_ in ("inputs", "input_shapes", "input_dtypes"):
        if sourced_first:
            policy[field_][PORT.ARM_TARGET] = fabric[field_][PORT.ARM_TARGET]
            fabric[field_][PORT.ARM_TARGET] = policy[field_][PORT.Q]
        else:
            policy[field_][PORT.ARM_TARGET] = policy[field_][PORT.Q]
    with pytest.raises(ValueError, match="port 'arm_target'.*host-wide"):
        _construct(ka_head, tmp_path, monkeypatch, ka_plan, meta=_meta(ka_head))


def test_buffers_of_every_head_are_the_plans(
    head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every host-owned buffer — device streams, frozen ports, the actions stage, the operator
    targets — and every output it serves is its plan port's spec; a cut between the robot
    processes has no host buffer; a ref two ports read is one buffer, pinned on that ref; a
    frozen port holds its resolved value and an operator target the plan's default."""
    plan, meta = head.plan, _meta(head)
    host = _construct(head, tmp_path, monkeypatch, plan, meta=meta)
    members = {m for p in ROBOT_PROCESSES for m in plan["processes"][p]["members"]}
    owned: dict[tuple[str, str], str] = {}  # process/port -> the ref it reads
    buffers: dict[tuple[str, str], torch.Tensor] = {}
    staged: set[str] = set()
    for process in ROBOT_PROCESSES:
        proc = plan["processes"][process]
        specs = input_specs(plan, process)
        statics, _ = resolve_frozen_statics(proc, process, meta, SIDECAR, "cpu")
        for port, entry in proc["inputs"].items():
            if isinstance(entry, dict):
                assert _spec(host.operator[port]) == specs[port], (process, port)
                default = torch.tensor(entry["default"], dtype=specs[port].dtype)
                assert torch.equal(host.operator[port], default), (process, port)
                continue
            if entry.rpartition(".")[0] in members:
                assert port not in host.inputs, (process, port)
                continue
            if port in proc["frozen"]:
                buffer = host.program.buffer(entry)
                assert torch.equal(buffer, statics[port]), (process, port)
            else:
                buffer = host.inputs[port]
                staged.add(port)
            assert _spec(buffer) == specs[port], (process, port)
            if port != PORT.POLICY_ACTIONS:
                assert host.program.buffer(entry) is buffer, (process, port)
            owned[process, port] = entry
            buffers[process, port] = buffer
        for port, spec in output_specs(plan, process).items():
            assert _spec(host.output(port)) == spec, (process, port)
    assert set(host.inputs) == staged
    assert set(host.operator) == set(_sourced(plan))
    assert set(host.inputs) | set(host.operator) <= PORT_NAMES
    for ref in set(owned.values()):
        assert len({id(buffers[p]) for p, r in owned.items() if r == ref}) == 1, ref
    assert host.inputs[PORT.Q_SEED] is host.inputs[PORT.Q]


def test_heads_each_run_the_loop_under_every_source_and_cspace(
    head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every head's host runs the loop in each mode of its table: every source name of its
    ``Sourced`` ports, and ``home`` (the arm attractors on joint space) when its fabric
    declares a home target. Under the wired sources a tick forwards the driver once and steps
    the fabric through ``pre_physics_step``; under an operator source it runs one fabric wave
    and never the driver; every write is the tick's own joint targets."""
    rig = _rig(head, tmp_path, monkeypatch)
    wired = _wired_sources(head.plan)
    fabric_inputs = head.plan["processes"][PROCESS.FABRIC]["inputs"]
    assert set(rig.host.modes) == {*wired, *(["home"] if PORT.HOME_TARGET in fabric_inputs else [])}
    feeds = [f"stage:{port}" for port in rig.feeds]
    # a student without an action memory (no last_actions output) steps none
    outputs = {port for p in ROBOT_PROCESSES for port in head.plan["processes"][p]["outputs"]}
    policy_body = [
        e for e in POLICY_BODY if e != "last_actions_step" or PORT.LAST_ACTIONS in outputs
    ]
    for name in rig.host.modes:
        rig.host.set_mode(name)
        assert rig.fabric.arm_action_mode == ("cspace" if name == "home" else "pose"), name
        rig.trace.clear()
        _run(rig, 2)
        body = policy_body if wired.get(name, False) else ["fabric_wave"]
        for index, tick in enumerate(rig.trace.ticks()):
            names = _tick_names(tick)
            if index == 0:
                names = names[: names.index("reset")] + names[names.index("reset_end") + 1 :]
            after = names[names.index(f"stage:{PORT.QD}") + 1 :]
            assert after == [*feeds, *body, "write"], (name, index)
            ((pos, vel, _, _, seen),) = tick.payloads("write")
            target_pos, target_vel = seen["joint_targets"]
            np.testing.assert_array_equal(pos, target_pos.reshape(-1).double().numpy())
            np.testing.assert_array_equal(vel, target_vel.reshape(-1).double().numpy())
            assert np.isfinite(pos).all() and np.isfinite(vel).all(), (name, index)


HOST_MODULES = ("host", "robot_loop")
ROBOTS = ("kuka", "allegro", "rizon", "sharpa")
# the robot profile's widths: the host sizes every buffer from the plan instead
PROFILE_WIDTHS = {"num_joints", "num_arm_joints", "total_dim", "create_action_layout"}


@pytest.mark.parametrize("module", HOST_MODULES)
def test_literal_free_host_modules(module: str) -> None:
    """No port name, robot name, dtype, width or count is spelled in the host's modules: every
    one comes from the plan and ``contract.PORT``."""
    tree = ast.parse(Path(robot_loop.__file__).with_name(f"{module}.py").read_text())
    named = [
        s
        for s in _string_literals(tree)
        if s in PORT_NAMES or any(robot in s.lower() for robot in ROBOTS)
    ]
    assert named == []
    dtypes = {name for name, value in vars(torch).items() if isinstance(value, torch.dtype)}
    spelled = [
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "torch"
        and node.attr in dtypes
    ]
    assert spelled == []
    counts = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and type(node.value) is int and node.value >= 2
    ]
    assert counts == []
    widths = [
        node.attr if isinstance(node, ast.Attribute) else node.id
        for node in ast.walk(tree)
        if (isinstance(node, ast.Attribute) and node.attr in PROFILE_WIDTHS)
        or (isinstance(node, ast.Name) and node.id in PROFILE_WIDTHS)
    ]
    widths += [
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.name in PROFILE_WIDTHS
    ]
    assert widths == []


_KIT_FREE_HOST = r"""
import sys
import threading

class _KitBlocker:
    # pxr (usd-core) is not Kit: a USD-backed profile parses its model at build.
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("isaaclab", "isaacsim", "omni", "carb"):
            raise ImportError(f"BLOCKED (Kit-free program robot host test): {name}")
        return None

sys.meta_path.insert(0, _KitBlocker())

import torch

from dextrah.assets.trees import bind_trees, fabrics_tree_pins, task_trees
from dextrah.deployment.checkpoint_metadata import CheckpointMetadata
from dextrah.deployment.program import robot_loop
from dextrah.deployment.program.host import ProgramRobotHost
from dextrah.deployment.program.scaffold import program_scaffold
from dextrah.envs import register_task
from dextrah.program.contract import PORT
from dextrah.nodes.fabric import FabricNode
from types import SimpleNamespace as Ports
from tests.program.cpu_boundary import _CPUFabricAdapter


class Fabric(_CPUFabricAdapter):
    def set_arm_action_mode(self, mode):
        pass


def create_fabric(node):
    return Fabric(node)


class Driver:
    action = None
    action_chunk_size = 1

    def forward(self, policy_obs, chunk_step=0):
        return self.action

    def reset(self, env_ids=None):
        pass


plan_path, sidecar, task, *feeds = sys.argv[1:]
register_task(task)
bind_trees(fabrics_tree_pins(task_trees(task)), pinned_by="fabrics-sim robot_trees.yaml")
FabricNode._create_fabric = create_fabric
driver = Driver()
host = ProgramRobotHost(
    plan_path, program_scaffold(task, "cpu", []), meta=CheckpointMetadata.load(sidecar),
    sidecar=sidecar, make_driver=lambda obs: driver,
    feeds=[Ports(ports=(port,)) for port in feeds], boot="cortex",
)
driver.action = torch.zeros_like(host.inputs[PORT.POLICY_ACTIONS])
for mode in host.modes:
    host.set_mode(mode)
    host.tick()
    host.output(PORT.PALM_POSE)
assert callable(robot_loop.run)
print("KIT-FREE-PROGRAM-ROBOT-HOST-OK")
"""


def test_kit_free_host_builds_and_runs_every_mode(ka_head: Head, tmp_path: Path) -> None:
    """The robot host has no Isaac Lab: the three modules import, the KA host builds on the
    scaffold and runs one tick per mode with every Kit root blocked."""
    sidecar = tmp_path / SIDECAR
    _meta(ka_head).save(str(sidecar))
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _KIT_FREE_HOST,
            str(_write_plan(ka_head.plan, tmp_path)),
            str(sidecar),
            ka_head.case.id,
            *_feed_ports(ka_head.plan),
        ],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=Path(__file__).resolve().parents[2],
    )
    assert "KIT-FREE-PROGRAM-ROBOT-HOST-OK" in result.stdout, (
        f"stdout: {result.stdout[-800:]}\nstderr: {result.stderr[-1500:]}"
    )


# ── c12: the host on the GPU ──────────────────────────────────────────────────────────────

GPU = "cuda:0"
# the rebuild test's tick count: its fabric-atomics floor was measured over three ticks
GPU_TICKS = 3


class GpuDriver(MockDriver):
    """The deployed driver's shape on the device: one fixed action buffer written by a pure
    function of the observations, so a recorded forward replays on this tick's inputs."""

    def __init__(self, spec: PortSpec, trace: Trace) -> None:
        super().__init__(spec, trace)
        self.action = self.action.to(GPU)
        self._pred_obj = self._pred_obj.to(GPU)
        self._gain = torch.linspace(-1.0, 1.0, spec.shape[-1], device=GPU)

    def forward(self, policy_obs: dict[str, torch.Tensor], chunk_step: int = 0) -> torch.Tensor:
        assert chunk_step == 0
        flat = torch.cat([value.flatten(1).float() for value in policy_obs.values()], dim=1)
        self.action.copy_(torch.tanh(flat.mean(dim=1, keepdim=True) * self._gain))
        return self.action


def _gpu_host(head: Head, tmp_path: Path, *, capture: bool = True) -> ProgramRobotHost:
    """The host of ``head`` on the GPU: the real fabric, a device driver, one fake feed per
    stream; ``capture=False`` keeps every tick eager (the recording is the tick itself)."""
    from dextrah.deployment.program import host as host_module

    trace = Trace()
    with pytest.MonkeyPatch.context() as patch:
        if not capture:
            patch.setattr(
                host_module, "capture_tick", lambda tick, device: SimpleNamespace(replay=tick)
            )
        return host_module.ProgramRobotHost(
            _write_plan(head.plan, tmp_path),
            program_scaffold(head.case.id, GPU, []),
            meta=_meta(head),
            sidecar=SIDECAR,
            make_driver=lambda obs: GpuDriver(_input_spec(head.plan, PORT.POLICY_ACTIONS), trace),
            feeds=tuple(_feeds(head.plan, trace).values()),
            boot=SOURCE.CORTEX,
        )


def _frames(plan: dict[str, Any], t: int) -> dict[str, torch.Tensor]:
    """Tick ``t``'s joints and one frame per device stream, deterministic in ``t``."""
    gen = torch.Generator().manual_seed(100 + t)
    frames = {}
    for port in (PORT.Q, PORT.QD, *_feed_ports(plan)):
        spec = _input_spec(plan, port)
        frames[port] = (
            torch.rand(spec.shape, generator=gen, dtype=spec.dtype) - 0.5
            if spec.dtype.is_floating_point
            else torch.randint(0, 255, spec.shape, generator=gen, dtype=spec.dtype)
        )
    return frames


def _stage(host: ProgramRobotHost, t: int) -> None:
    for port, value in _frames(host.plan, t).items():
        host.stage(port, value)


def _process_outputs(plan: dict[str, Any], process: str) -> list[str]:
    return list(plan["processes"][process]["outputs"])


def _fabric_dt(program: Program) -> float:
    from dextrah.program.contract import FabricHandle

    return FabricHandle.resolve(program).node.cfg.dt


def _assert_tick_matches(
    got: dict[str, torch.Tensor],
    ref: dict[str, torch.Tensor],
    plan: dict[str, Any],
    dt: float,
    what: str,
) -> None:
    """Policy ports bitwise; fabric ports within the rebuild test's fabric-atomics floor; the
    palm pose (forward kinematics of the fabric state) bitwise wherever the fabric state is."""
    from tests.test_deploy_process_rebuild import _assert_within_fabric_floor

    fabric = set(_process_outputs(plan, PROCESS.FABRIC))
    for port, value in ref.items():
        if port not in fabric:
            assert torch.equal(got[port], value), f"{what}: policy port {port}"
        elif port == PORT.PALM_POSE:
            if torch.equal(got[PORT.FABRIC_Q], ref[PORT.FABRIC_Q]):
                assert torch.equal(got[port], value), f"{what}: {port}"
        else:
            _assert_within_fabric_floor(got[port], value, port, dt, f"{what}: {port}")


def _split(
    plan: dict[str, Any], process: str, host: ProgramRobotHost
) -> tuple[Program, dict[str, torch.Tensor]]:
    """One robot process built alone, as a split deployment runs it: every input it does not
    compute pinned on a buffer of its own by ref, the frozen ones holding the host's values."""
    from dex_tensors.engine import pin

    from dextrah.program.deploy import deploy_build_for

    env = program_scaffold(KA_LIFT, GPU, [])
    env.cfg.deploy_build = deploy_build_for(plan, process)
    program = env.cfg.build_program(env)
    proc = plan["processes"][process]
    specs = input_specs(plan, process)
    buffers: dict[str, torch.Tensor] = {}
    for port, entry in proc["inputs"].items():
        ref = (
            entry
            if isinstance(entry, str)
            else next(key for key in entry["sources"].values() if "." in key)
        )
        if port == PORT.POLICY_ACTIONS or ref.rpartition(".")[0] in proc["members"]:
            continue
        buffers[ref] = (
            host.program.buffer(entry).clone()
            if port in proc["frozen"]
            else torch.zeros(specs[port].shape, dtype=specs[port].dtype, device=GPU)
        )
        pin(program.graph.ref(ref), buffers[ref])
    program.setup(
        warmup_args={"pre_physics_step": (torch.zeros_like(host.inputs[PORT.POLICY_ACTIONS]),)},
        entries=list(proc["entries"]),
    )
    return program, buffers


def _feed(
    program: Program, buffers: dict[str, torch.Tensor], values: Mapping[str, torch.Tensor]
) -> None:
    """Copy into the split process's pinned buffers by ref and mark them new."""
    from dex_tensors.engine import touch

    for ref, value in values.items():
        if ref in buffers:
            buffers[ref].copy_(value)
            touch(program.graph.ref(ref))


def _resolve(program: Program, plan: dict[str, Any], process: str) -> dict[str, torch.Tensor]:
    """Each output port of the process, by a resolving read (the node computes if stale)."""
    nodes = program.graph.nodes
    resolved = {}
    for port, key in plan["processes"][process]["outputs"].items():
        node, _, attr = key.rpartition(".")
        resolved[port] = getattr(nodes[node], attr).clone()
    return resolved


@pytest.mark.gpu
def test_gpu_union_host_is_the_split_processes(ka_head: Head, tmp_path: Path) -> None:
    """The host's one recording per tick against the policy and fabric processes built and
    driven apart, each fed the other's ports from the host's run as a split deployment's
    transport would carry them: policy ports bitwise, fabric ports within the floor."""
    plan = ka_head.plan
    host = _gpu_host(ka_head, tmp_path)
    host.set_mode(_modes_by_role(host)["policy"])
    policy, policy_buffers = _split(plan, PROCESS.POLICY, host)
    fabric, fabric_buffers = _split(plan, PROCESS.FABRIC, host)
    # the transport is keyed by ref: a stream may reach a process under another port name
    # (the fabric's seed is the joints), and a cut is the other process's output
    stream_refs = {
        port: entry
        for process in ROBOT_PROCESSES
        for port, entry in plan["processes"][process]["inputs"].items()
        if isinstance(entry, str)
    }
    output_ports = {
        key: port
        for process in ROBOT_PROCESSES
        for port, key in plan["processes"][process]["outputs"].items()
    }

    def streamed(t: int) -> dict[str, torch.Tensor]:
        return {stream_refs[port]: value.to(GPU) for port, value in _frames(plan, t).items()}

    def transported(
        buffers: Mapping[str, torch.Tensor], outputs: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        return {ref: outputs[output_ports[ref]] for ref in buffers if ref in output_ports}

    _stage(host, 0)
    host.reset()
    for program, buffers in ((policy, policy_buffers), (fabric, fabric_buffers)):
        _feed(program, buffers, streamed(0))
        program.reset()
    dt = _fabric_dt(fabric)
    for t in range(GPU_TICKS):
        _stage(host, t)
        before = {port: host.output(port).clone() for port in output_ports.values()}
        host.tick()
        ran = {port: host.output(port).clone() for port in output_ports.values()}
        action = host.inputs[PORT.POLICY_ACTIONS].clone()

        _feed(policy, policy_buffers, {**streamed(t), **transported(policy_buffers, before)})
        policy.pre_physics_step(action)
        _feed(policy, policy_buffers, transported(policy_buffers, ran))
        split = _resolve(policy, plan, PROCESS.POLICY)

        _feed(fabric, fabric_buffers, {**streamed(t), **transported(fabric_buffers, ran)})
        fabric.pre_physics_step(torch.zeros_like(action))
        split |= _resolve(fabric, plan, PROCESS.FABRIC)
        _assert_tick_matches(ran, split, plan, dt, f"tick {t}")


def _modes_by_role(host: ProgramRobotHost) -> dict[str, str]:
    """The policy source, the operator source and ``home``, by role, off the host's table."""
    (policy,) = (name for name, mode in host.modes.items() if mode.runs_policy)
    (operator,) = (
        name
        for name, mode in host.modes.items()
        if not mode.runs_policy and mode.arm_action_mode == "pose"
    )
    (home,) = (name for name, mode in host.modes.items() if mode.arm_action_mode == "cspace")
    return {"policy": policy, "operator": operator, "home": home}


def _episode(host: ProgramRobotHost, mode: str) -> list[dict[str, torch.Tensor]]:
    """An episode in ``mode`` from tick 0's joints, the operator targets moving each tick;
    every output the mode resolves, after each tick."""
    plan = host.plan
    resolved = [
        process
        for process in ROBOT_PROCESSES
        if host.modes[mode].runs_policy
        or any(isinstance(e, dict) for e in plan["processes"][process]["inputs"].values())
    ]
    host.set_mode(mode)
    _stage(host, 0)
    host.reset()
    rows = []
    for t in range(GPU_TICKS):
        _stage(host, t)
        for port in host.operator:
            host.operator[port].copy_(host.operator[port] + 0.01)
        host.tick()
        rows.append(
            {
                port: host.output(port).clone()
                for process in resolved
                for port in _process_outputs(plan, process)
            }
        )
    return rows


@pytest.mark.gpu
@pytest.mark.parametrize("role", ["policy", "operator", "home"])
def test_gpu_each_modes_replay_is_its_eager_compute(
    ka_head: Head, tmp_path: Path, role: str
) -> None:
    """The recorded tick of each mode replays what the same host computes eagerly, over an
    episode whose inputs and operator targets change every tick (the recording reads them
    from its fixed buffers)."""
    replayed = _gpu_host(ka_head, tmp_path)
    eager = _gpu_host(ka_head, tmp_path, capture=False)
    mode = _modes_by_role(replayed)[role]
    dt = _fabric_dt(replayed.program)
    for t, (got, ref) in enumerate(
        zip(_episode(replayed, mode), _episode(eager, mode), strict=True)
    ):
        _assert_tick_matches(got, ref, ka_head.plan, dt, f"{mode} tick {t}")


@pytest.mark.gpu
def test_gpu_home_selects_cspace_without_recapture(
    ka_head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One recording per distinct compute — the policy, and the operator ports cortex and home
    share — made at construction; switching through every mode records nothing more, and home
    drives the arm through the joint-space attractor: from the same start its targets are not
    the operator mode's."""
    from dextrah.deployment.program import host as host_module

    recorded = []
    capture_tick = host_module.capture_tick

    def counted(tick: Callable[[], None], device: str) -> Any:
        recorded.append(tick)
        return capture_tick(tick, device=device)

    monkeypatch.setattr(host_module, "capture_tick", counted)
    host = _gpu_host(ka_head, tmp_path)
    assert len(recorded) == len(_wired_sources(ka_head.plan))
    roles = _modes_by_role(host)
    for role in ("home", "operator", "policy", "home", "operator"):
        host.set_mode(roles[role])
        _stage(host, 1)
        host.tick()
    assert len(recorded) == len(_wired_sources(ka_head.plan))
    targets = {}
    for role in ("operator", "home"):
        targets[role] = _episode(host, roles[role])[-1][PORT.JOINT_POS_TARGET]
    assert not torch.allclose(targets["home"], targets["operator"])


@pytest.mark.gpu
def test_gpu_mock_driver_drives_an_episodic_shm_plant(ka_head: Head, tmp_path: Path) -> None:
    """The loop against a test-created episodic SHM region, its plant side on a thread: every
    tick writes one command carrying the reset it follows, a mid-run reset re-provenances the
    commands, and the last command is the host's joint targets."""
    from dextrah.deployment.sim_shm import ShmClient, SimRobotSharedMemory, robot_type_for_profile

    ticks, reset_at = 24, 20
    num_joints = _input_spec(ka_head.plan, PORT.Q).shape[-1]
    name = f"t01a9_robot_loop_{os.getpid()}"
    plant = SimRobotSharedMemory(
        name, num_joints, robot_type_for_profile(ka_head.env.profile.cfg.name), episodic=True
    )
    stop = threading.Event()
    boot_ns = time.time_ns()

    def plant_side() -> None:
        count, reset_seq, reset_ns = 0, 1, boot_ns
        while not stop.is_set():
            if count == reset_at:
                reset_seq, reset_ns = 2, time.time_ns()
            q = 0.1 * np.sin(0.01 * count + np.arange(num_joints))
            plant.write_all_episodic(
                q, 0.0 * q, q, 0.0 * q, reset_seq=reset_seq, done_mask=1, reset_wall_ns=reset_ns
            )
            count += 1
            time.sleep(0.001)

    thread = threading.Thread(target=plant_side, daemon=True)
    try:
        client = ShmClient(name, num_joints)
        host = _gpu_host(ka_head, tmp_path)
        host.set_mode(_modes_by_role(host)["policy"])
        thread.start()
        robot_loop.run(
            host,
            client,
            until=lambda tick: tick >= ticks,
            episodic=True,
            seq_per_tick=SEQ_PER_TICK,
            feed_stale_s=10 * host.step_dt,
            gate_stall_fatal=True,
            reset_feed_timeout_s=5.0,
        )
    finally:
        stop.set()
        if thread.is_alive():
            thread.join()
    try:
        pos, vel, has_velocity = plant.read_cmd_position()
        target_pos, target_vel = host.joint_targets()
        np.testing.assert_array_equal(pos, target_pos.reshape(-1).double().cpu().numpy())
        np.testing.assert_array_equal(vel, target_vel.reshape(-1).double().cpu().numpy())
        assert has_velocity
        assert plant.read_py_cmd_seq() == ticks
        assert plant.read_cmd_reset_seq() == 2
        assert np.isfinite(pos).all()
    finally:
        client.close()
        plant.close()


# ── the real loader, feeds and host: no schema, feed or host mocks ───────────────────────────
# Test-only insertion students cover a pair plus an independent camera, all three device
# kinds, and tactile alone. Their plans use the production exporter, loader and host.

THREE_CAMERA = "Test-RizonSharpa-FMB-Distill-PairWrist-Program"
VISUOTACTILE = "Dextrah-RizonSharpa-Cspace-FMB-Distill-Visuotactile-Program"
THREE_KIND = "Test-RizonSharpa-FMB-Distill-PairWristTacMap-Program"
CAMERA_FREE = "Test-RizonSharpa-FMB-Distill-TacMapOnly-Program"
VISUOTACTILE_PROGRAM = "insertion_visuotactile_distill"

_VISUOTACTILE_POLICY = RS_FMB_VISUOTACTILE_STUDENT.layout("policy")
_IMAGES = ("img_left", "img_right")
_THREE_CAMERA_STUDENT = RoleObs(
    policy=ObsLayout(
        "test_three_camera_student_policy",
        (
            *(
                part
                for part in RS_FMB_VISION_STUDENT.layout("policy").parts
                if part.name in _IMAGES
            ),
            ObsPart("img_wrist", None, kind="vision"),
            *(
                part
                for part in RS_FMB_VISION_STUDENT.layout("policy").parts
                if part.name not in _IMAGES
            ),
        ),
    ),
    teacher=RS_FMB_VISION_STUDENT.layout("teacher"),
)
_THREE_KIND_STUDENT = RoleObs(
    policy=ObsLayout(
        "test_three_kind_student_policy",
        (
            *(part for part in _VISUOTACTILE_POLICY.parts if part.name in _IMAGES),
            ObsPart("img_wrist", None, kind="vision"),
            *(part for part in _VISUOTACTILE_POLICY.parts if part.name not in _IMAGES),
        ),
    ),
    teacher=RS_FMB_VISUOTACTILE_STUDENT.layout("teacher"),
)
_CAMERA_FREE_STUDENT = RoleObs(
    policy=ObsLayout(
        "test_camera_free_student_policy",
        tuple(part for part in _VISUOTACTILE_POLICY.parts if part.name not in _IMAGES),
    ),
    teacher=RS_FMB_VISUOTACTILE_STUDENT.layout("teacher"),
)


@configclass
class _ThreeCameraCfg(DextrahRizonSharpaCspaceFMBDistillVisionProgramEnvCfg):
    """The vision student with an independent wrist stream beside its stereo pair."""

    cameras = {**RS_STEREO_320X240_CAMERAS, "wrist": RS_WRIST_CAMERA}

    def obs_layouts(self) -> RoleObs:
        return _THREE_CAMERA_STUDENT


@configclass
class _ThreeKindCfg(DextrahRizonSharpaCspaceFMBDistillVisuotactileProgramEnvCfg):
    """The visuotactile student with the wrist camera, unpaired, beside its stereo pair."""

    cameras = {**RS_STEREO_320X240_CAMERAS, "wrist": RS_WRIST_CAMERA}

    def obs_layouts(self) -> RoleObs:
        return _THREE_KIND_STUDENT


class _CameraFreeStudent(VisuotactileDistillInsertionTask):
    """The visuotactile student with no camera. ``Vision`` refuses an empty rig,
    so this student keeps the robot handles ``VisionStudent.vision_channels``
    sets and declares no camera in their place: no image, record, pair or mask."""

    def vision_channels(
        self, env: Any, cell: Any, *, board: Any
    ) -> dict[str, tuple[object, str, None]]:
        self.noise_q, self.noise_qd = self.sensing.noise_q, self.sensing.noise_qd
        control = self.control
        self.action_mapping, self.fabric = control.action_mapping, control.fabric
        self.palm_pose = control.palm_pose
        self.vision = SimpleNamespace(
            camera_records={}, camera_pairs=(), policy_masks=dict, step=lambda: None
        )
        self.raw_images, self.images = {}, {}
        self.object_rot_6d = ObjectRot6dNodeCfg().make(object_rot=self.object_state.object_rot)
        return {}


def _build_camera_free_student(env: Any, *, spec: Any, obs: RoleObs) -> Program:
    return insertion_task._build_student_program(
        _CameraFreeStudent, "test_camera_free_student", env, spec=spec, obs=obs
    )


@configclass
class _CameraFreeCfg(DextrahRizonSharpaCspaceFMBDistillVisuotactileProgramEnvCfg):
    """The camera-free student's task: TacMap is its one device stream."""

    cameras = {}

    PROGRAM: str = "test_camera_free_student"

    def obs_layouts(self) -> RoleObs:
        return _CAMERA_FREE_STUDENT


# test task -> (cfg, layouts, its own builder or None: the registered family's)
_TEST_TASKS = {
    THREE_CAMERA: (_ThreeCameraCfg, _THREE_CAMERA_STUDENT, None),
    THREE_KIND: (_ThreeKindCfg, _THREE_KIND_STUDENT, None),
    CAMERA_FREE: (_CameraFreeCfg, _CAMERA_FREE_STUDENT, _build_camera_free_student),
}


def _test_task_cut_values(
    cfg: ProgramEnvCfg, layouts: RoleObs, num_envs: int
) -> dict[str, torch.Tensor]:
    """The registered visuotactile student's simulator stand-ins with its cameras' replaced by
    those of exactly the cameras ``cfg`` declares."""
    values = insertion_student_cut_values(
        DextrahRizonSharpaCspaceFMBDistillVisuotactileProgramEnvCfg(),
        RIZON_SHARPA_FMB_INSERTION,
        layouts,
        WORLD_YAML_NAME,
        num_envs,
        tactile=isinstance(cfg, DextrahRizonSharpaCspaceFMBDistillVisuotactileProgramEnvCfg),
    )
    values = {key: value for key, value in values.items() if "_camera." not in key}
    for stream, camera in cfg.cameras.items():
        hw = (camera.img_height, camera.img_width)
        values[f"{stream}_camera.img_{stream}_raw"] = torch.zeros(
            num_envs, *hw, 3, dtype=torch.uint8
        )
        values[f"{stream}_camera.mask_{stream}"] = torch.zeros(num_envs, 1, *hw)
    return values


def _deploy_head(task: str, monkeypatch: pytest.MonkeyPatch) -> Head:
    """A registered task's exported head, or a test-only task's, registered for this test
    under its own gym id, with the visuotactile student's agent yaml, by a task module the
    hosts list (``PROGRAM_TASK_MODULES``, ``register_task``, ``gym.spec``) and, with a builder
    of its own, under its ``PROGRAM`` name."""
    if task not in _TEST_TASKS:
        (case,) = (case for case in DEPLOY_CASES if case.id == task)
        return _export(case)
    cfg_type, layouts, builder = _TEST_TASKS[task]
    if builder is not None:
        name = cfg_type().PROGRAM
        registry.get_program_builder(VISUOTACTILE_PROGRAM)  # the installed task package first
        monkeypatch.setitem(
            registry._REGISTRY,
            name,
            registry.BuilderRegistration(name, builder.__module__, builder.__qualname__, builder),
        )
    (visuotactile,) = (entry for entry in rs_fmb_gym_setup.TASKS if entry.id == VISUOTACTILE)
    module = SimpleNamespace(TASKS=(TaskEntry(task, cfg_type, visuotactile.agent),))
    module_name = f"test_task_gym_setup_{task}"
    monkeypatch.setitem(sys.modules, module_name, module)
    monkeypatch.setattr(
        dextrah_envs, "PROGRAM_TASK_MODULES", (*dextrah_envs.PROGRAM_TASK_MODULES, module_name)
    )
    register_program_tasks(module.TASKS)
    monkeypatch.setitem(gym.registry, task, gym.registry.pop(task))  # popped after the test
    case = TaskCase(
        id=task,
        cfg_factory=cfg_type,
        cell=RIZON_SHARPA_CELL,
        layouts=layouts,
        deploy_ids=ROBOT_PROCESSES,
        cut_values=lambda num_envs: _test_task_cut_values(cfg_type(), layouts, num_envs),
    )
    return _export(case)


def _loaded_host(
    head: Head, path: Path, feeds: tuple[Feed, ...], monkeypatch: pytest.MonkeyPatch
) -> ProgramRobotHost:
    """The production host of the plan file at ``path`` on ``head``'s CPU scaffold."""
    from dextrah.deployment.program.host import ProgramRobotHost

    _patch_cpu_seams(monkeypatch, Trace(), [])
    return ProgramRobotHost(
        path,
        program_scaffold(head.case.id, "cpu", []),
        meta=_meta(head),
        sidecar=SIDECAR,
        make_driver=lambda obs: MockDriver(_input_spec(head.plan, PORT.POLICY_ACTIONS), Trace()),
        feeds=feeds,
        boot=SOURCE.CORTEX,
    )


def test_real_loader_binds_independent_cameras_on_the_sim_plant(
    ka_head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit empty pair list binds independent SHM feeds with recorded calibration."""
    path = _write_plan(ka_head.plan | {"camera_pairs": []}, tmp_path)
    plan = load_plan(path)
    assert [camera.record for camera in program_launch.check_cameras(plan, "kuka_allegro")] == list(
        plan["camera_records"].values()
    )
    feeds = program_launch.bind_feeds(
        plan,
        "independent_plan",
        None,
        None,
        clock=time.time_ns,
        bind_address="127.0.0.1",
    )
    try:
        assert [(feed.ports, type(feed)) for feed in feeds] == [
            (("img_left_raw",), camera_feeds.ShmCameraFeed),
            (("img_right_raw",), camera_feeds.ShmCameraFeed),
        ]
        host = _loaded_host(ka_head, path, feeds, monkeypatch)
        assert host.feeds == feeds
    finally:
        for feed in feeds:
            feed.close()


def _by_cell_camera(plan: dict[str, Any], tcp: Mapping[str, int]) -> dict[str, int]:
    """The robot's ``--camera_port`` bindings for ``tcp``'s plan camera ports: by cell camera key."""
    return {plan["camera_records"][port]["cell_camera"]: number for port, number in tcp.items()}


def _send_frames(
    plan: dict[str, Any], tcp: Mapping[str, int], tactile: int | None, stamp: int
) -> list[zmq.Socket]:
    """One two-part frame per camera from outside publishers (``10 + i`` bytes for the plan's
    i-th camera; a pair's eyes on the one ``stamp``) and a TacMap message of ``77`` bytes."""
    pushes = []
    for index, (port, spec) in enumerate(plant_ports(plan).camera_specs.items()):
        push = zmq.Context.instance().socket(zmq.PUSH)
        push.setsockopt(zmq.LINGER, 0)
        push.connect(f"tcp://127.0.0.1:{tcp[port]}")
        pushes.append(push)
        height, width = camera_feeds.camera_hw(spec, port)
        frame = np.full((height, width, 3), 10 + index, np.uint8)
        push.send_multipart([struct.pack("<iiq", width, height, stamp), frame.tobytes()])
    if tactile is not None:
        push = zmq.Context.instance().socket(zmq.PUSH)
        push.setsockopt(zmq.LINGER, 0)
        push.connect(f"tcp://127.0.0.1:{tactile}")
        pushes.append(push)
        shape = _input_spec(plan, PORT.TACTILE_DEFORM_RAW).shape[1:]
        push.send_multipart(pack_zmq_frame(np.full(shape, 77, np.uint8), shape[1:], stamp))
    return pushes


@pytest.mark.parametrize("task", [THREE_CAMERA, VISUOTACTILE, THREE_KIND])
def test_real_loader_feeds_and_host_stage_every_device_stream(
    task: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plan file through ``load_plan``, the launcher's ``bind_feeds`` on ZMQ and the
    host: two-part frames from outside publishers (a pair's eyes on one stamp) and a TacMap
    message reach the host's buffers through the loop's own staging (``_DeviceFeeds``). The
    test-only task holds all three kinds in one host, bound pair, independent camera, TacMap."""
    head = _deploy_head(task, monkeypatch)
    path = _write_plan(head.plan, tmp_path)
    plan = load_plan(path)
    ports = plant_ports(plan)
    numbers = iter(free_ports(len(ports.camera_specs) + 1))
    tcp = {port: next(numbers) for port in ports.camera_specs}
    tactile = None if ports.tactile is None else next(numbers)
    feeds = program_launch.bind_feeds(
        plan,
        "unused",
        tactile,
        _by_cell_camera(plan, tcp),
        clock=time.time_ns,
        bind_address="127.0.0.1",
    )
    pushes = []
    try:
        kinds = {
            THREE_CAMERA: ["PairedCameraFeed", "ZmqFeed"],
            VISUOTACTILE: ["PairedCameraFeed", "TactileFeed"],
            THREE_KIND: ["PairedCameraFeed", "ZmqFeed", "TactileFeed"],
        }[task]
        assert [type(feed).__name__ for feed in feeds] == kinds
        host = _loaded_host(head, path, feeds, monkeypatch)
        stamp = time.time_ns()
        pushes = _send_frames(plan, tcp, tactile, stamp)
        staging = robot_loop._DeviceFeeds(host, host.step_dt, 1.0)
        staging.wait(0, reset_wall_ns=None, timeout_s=10.0)
        for index, port in enumerate(ports.camera_specs):
            assert torch.all(host.inputs[port] == 10 + index), port
        if tactile is not None:
            assert torch.all(host.inputs[PORT.TACTILE_DEFORM_RAW] == 77)
        assert set(staging.stamps.values()) == {stamp}
    finally:
        for push in pushes:
            push.close()
        for feed in feeds:
            feed.close()


def test_real_host_refuses_feeds_that_miss_or_repeat_one_of_three_kinds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The host's port coverage over a pair, an independent camera and TacMap: without any one
    of the three bound feeds, or with one twice, the host refuses, naming the ports."""
    head = _deploy_head(THREE_KIND, monkeypatch)
    path = _write_plan(head.plan, tmp_path)
    plan = load_plan(path)
    ports = plant_ports(plan)
    numbers = iter(free_ports(len(ports.camera_specs) + 1))
    tcp = {port: next(numbers) for port in ports.camera_specs}
    feeds = program_launch.bind_feeds(
        plan,
        "unused",
        next(numbers),
        _by_cell_camera(plan, tcp),
        clock=time.time_ns,
        bind_address="127.0.0.1",
    )
    try:
        for index, feed in enumerate(feeds):
            kept = feeds[:index] + feeds[index + 1 :]
            missing = re.escape(f"missing {list(feed.ports)}")
            with pytest.raises(ValueError, match=missing):
                _loaded_host(head, path, kept, monkeypatch)
            with pytest.raises(
                ValueError, match=re.escape(f"more than one feed {sorted(feed.ports)}")
            ):
                _loaded_host(head, path, (*feeds, feed), monkeypatch)
    finally:
        for feed in feeds:
            feed.close()


def test_real_loader_builds_the_host_on_a_camera_free_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The camera-free task's exported plan builds a real host and stages TacMap alone."""
    head = _deploy_head(CAMERA_FREE, monkeypatch)
    assert (head.plan["camera_pairs"], head.plan["camera_records"]) == ([], {})
    path = _write_plan(head.plan, tmp_path)
    plan = load_plan(path)
    assert program_launch.check_cameras(plan, "rizon4s_sharpa") == ()
    (tactile,) = free_ports(1)
    feeds = program_launch.bind_feeds(
        plan, "unused", tactile, None, clock=time.time_ns, bind_address="127.0.0.1"
    )
    pushes = []
    try:
        assert [(feed.ports, type(feed).__name__) for feed in feeds] == [
            ((PORT.TACTILE_DEFORM_RAW,), "TactileFeed")
        ]
        host = _loaded_host(head, path, feeds, monkeypatch)
        stamp = time.time_ns()
        pushes = _send_frames(plan, {}, tactile, stamp)
        staging = robot_loop._DeviceFeeds(host, host.step_dt, 1.0)
        staging.wait(0, reset_wall_ns=None, timeout_s=10.0)
        assert torch.all(host.inputs[PORT.TACTILE_DEFORM_RAW] == 77)
        assert staging.stamps == {0: stamp}
    finally:
        for push in pushes:
            push.close()
        for feed in feeds:
            feed.close()


@pytest.mark.parametrize("chunk_size", [1, 4])
def test_a_foveated_host_encodes_once_per_decision_and_samples_in_every_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chunk_size: int
) -> None:
    """The production host on the foveated plan, through its policy, cortex and home ticks: a
    decision samples the newest lens frame once and runs the frozen encoder once on it (its
    action moves the gaze, and the image the network read stands); a control that reuses the
    decision's action samples nothing, as training observes only at decisions; every operator
    tick samples the newest frame once, so the camera page follows the frames outside the
    policy too, where the encoder never runs."""
    from dextrah.deployment.program.host import HOME

    pytest.importorskip("fovi")
    head = _deploy_head(
        next(case.id for case in DEPLOY_CASES if "Foveated" in case.id), monkeypatch
    )
    rig = _rig(head, tmp_path, monkeypatch, action_chunk_size=chunk_size)
    host, graph = rig.host, rig.host.program.graph
    runs: list[str] = []
    for name in (NODE.RETINA_SAMPLER, NODE.FROZEN_VISION_ENCODER):
        node = graph.nodes[name]

        def counted(_name: str = name, _compute: Any = node.compute) -> None:
            runs.append(_name)
            _compute()

        monkeypatch.setattr(node, "compute", counted)
    (stand_in,) = graph.stand_ins()
    assert {SOURCE.POLICY, SOURCE.CORTEX, HOME} <= set(host.modes)
    tick = 0
    for mode in (SOURCE.POLICY, SOURCE.CORTEX, HOME, SOURCE.POLICY):
        host.set_mode(mode)
        for index in range(chunk_size + 1):
            tick += 1
            _stage_inputs(rig, 0.1 * tick)
            before = graph.buffer(stand_in.substitute_key).clone()
            runs.clear()
            host.tick()
            sampled = not torch.equal(before, graph.buffer(stand_in.substitute_key))
            decision = mode == SOURCE.POLICY and index % chunk_size == 0
            control = mode == SOURCE.POLICY and not decision
            expected = [] if control else [NODE.RETINA_SAMPLER]
            if decision:
                expected.append(NODE.FROZEN_VISION_ENCODER)
            # each tick stages a new lens frame: a sampling tick's sample is of it
            assert (sorted(runs), sampled) == (sorted(expected), not control), (mode, index)


def test_refuse_a_tactile_record_other_than_the_running_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plan whose recorded blur and anchor order are not the running task's keeps every
    shape and the digest; the host refuses it with no deploy-yaml cell, naming both fields,
    with the refusal ``build_plant`` raises through the same check."""
    head = _deploy_head(VISUOTACTILE, monkeypatch)
    check_plan_tactile(head.program.deployment_plan, head.plan)
    plan = copy.deepcopy(head.plan)
    record = plan["tactile_record"]
    record["blur"] = not record["blur"]
    record["anchor_link_names"] = record["anchor_link_names"][::-1]
    with pytest.raises(ValueError, match="STALE PLAN") as expected:
        check_plan_tactile(head.program.deployment_plan, plan)
    assert [line.split(":")[0].strip() for line in str(expected.value).splitlines()[1:]] == [
        "anchor_link_names",
        "blur",
    ]
    with pytest.raises(ValueError) as caught:
        _loaded_host(head, _write_plan(plan, tmp_path), (), monkeypatch)
    _same_refusal(caught, expected)
    del plan["tactile_record"]
    with pytest.raises(ValueError, match="the plan's tactile_record is None"):
        check_plan_tactile(head.program.deployment_plan, plan)
