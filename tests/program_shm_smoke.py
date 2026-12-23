"""Real program plant and robot host over SHM, with a deterministic mock policy.

Run ``python -m tests.program_shm_smoke --head all --ticks 200 --device cuda:0 --lockstep off``,
and again with ``--lockstep step`` for the plant's other mode.
``--ticks`` is the number of robot ticks in EACH mode.
"""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import numpy as np
import torch

from dextrah.deployment.camera_feeds import PairedCameraFeed
from dextrah.deployment.checkpoint_metadata import CheckpointMetadata
from dextrah.deployment.program import robot_loop, sim_worker
from dextrah.deployment.program.host import ProgramRobotHost
from dextrah.deployment.program.launch import MockDriver, bind_feeds
from dextrah.deployment.program.ports import PortSpec, input_specs
from dextrah.deployment.program.scaffold import program_scaffold
from dextrah.deployment.sim_shm import ShmClient, SimRobotSharedMemory
from dextrah.deployment.utils import GateStallMonitor, TickPacer
from dextrah.nodes.gaze import GAZE_ACTION_DIM
from dextrah.program.contract import PORT, PROCESS, SOURCE
from dextrah.program.obs_layout import observation_catalog
from tests.conftest import published_run_tree_pins, write_pinned_run
from tests.ports import free_ports

if TYPE_CHECKING:
    from dextrah.deployment.artifacts import ResolvedArtifacts
    from tests.program.test_program_deploy_schema import Head


TARGET_CHECKS_MARKER = "PROGRAM_SIM_TARGET_CHECKS"
PAIRING_CHECKS_MARKER = "PROGRAM_SIM_PAIRING_CHECKS"
FREE_RUN_CHECKS_MARKER = "PROGRAM_SIM_FREE_RUN_CHECKS"
# the run's bind_address: the robot's feeds bind it and the plant's TacMap PUSH dials it
BIND_ADDRESS = "127.0.0.1"


@contextmanager
def checked_pairing() -> Iterator[dict[str, int]]:
    """Assert the read echo at every adoption, including interrupted boundary waits."""
    counts = {"paired": 0, "stale_after_pairing": 0}
    last_read: tuple[int, SimRobotSharedMemory] | None = None
    read_echo = SimRobotSharedMemory.read_cmd_read_seq
    boundary = sim_worker.ProgramSimPlant._boundary

    def observed_echo(region: SimRobotSharedMemory) -> int:
        nonlocal last_read
        value = read_echo(region)
        last_read = (value, region)
        return value

    def checked_boundary(plant: sim_worker.ProgramSimPlant) -> None:
        adopted, stale = plant.counts.adopted, plant.counts.stale
        try:
            boundary(plant)
        finally:
            if adopted:
                counts["stale_after_pairing"] += plant.counts.stale - stale
                assert counts["stale_after_pairing"] == 0, "stale command after first pairing"
            if plant.counts.adopted > adopted:
                assert plant.counts.adopted == adopted + 1
                assert last_read is not None, "adoption without a read echo"
                read_seq, region = last_read
                assert read_seq == region.cpp_seq, (
                    f"adopted command read at {read_seq} at boundary {region.cpp_seq}"
                )
                counts["paired"] += 1

    with (
        patch.object(SimRobotSharedMemory, "read_cmd_read_seq", observed_echo),
        patch.object(sim_worker.ProgramSimPlant, "_boundary", checked_boundary),
    ):
        yield counts


@contextmanager
def checked_free_run() -> Iterator[dict[str, Any]]:
    """Assert the read echo at every free-running adoption: never past the plant's publish,
    always newer than the last adopted; count each adoption's lag as the plant should."""
    counts: dict[str, Any] = {"adopted": 0, "lags": {}}
    last_read: tuple[int, SimRobotSharedMemory] | None = None
    newest = -1
    read_echo = SimRobotSharedMemory.read_cmd_read_seq
    adopt = sim_worker.ProgramSimPlant._adopt_newest

    def observed_echo(region: SimRobotSharedMemory) -> int:
        nonlocal last_read
        value = read_echo(region)
        last_read = (value, region)
        return value

    def checked_adopt(plant: sim_worker.ProgramSimPlant) -> None:
        nonlocal newest
        adopted = plant.counts.adopted
        adopt(plant)
        if plant.counts.adopted > adopted:
            assert plant.counts.adopted == adopted + 1
            assert last_read is not None, "adoption without a read echo"
            read_seq, region = last_read
            assert newest < read_seq <= region.cpp_seq, (
                f"adopted command read at {read_seq}: the last adopted was read at {newest}, "
                f"the plant's last publish is {region.cpp_seq}"
            )
            newest = read_seq
            lag = str(region.cpp_seq - read_seq)  # the JSON key of the plant's lags
            counts["adopted"] += 1
            counts["lags"][lag] = counts["lags"].get(lag, 0) + 1

    with (
        patch.object(SimRobotSharedMemory, "read_cmd_read_seq", observed_echo),
        patch.object(sim_worker.ProgramSimPlant, "_adopt_newest", checked_adopt),
    ):
        yield counts


def checked_launch_main() -> None:
    """Run the real launcher and children with the plant's test assertions installed."""
    from dextrah.deployment import launch
    from dextrah.deployment.program import launch as program_launch

    build_sim_cmd = program_launch.build_sim_cmd

    def checked_sim_cmd(
        cfg: Mapping[str, Any],
        resolved: ResolvedArtifacts,
        args: argparse.Namespace,
        transport: program_launch.Transport,
    ) -> list[str]:
        command = build_sim_cmd(cfg, resolved, args, transport)
        assert command[1:3] == ["-m", "dextrah.deployment.program.sim_worker"]
        return [command[0], "-m", "tests.program_shm_smoke", "--plant-worker", *command[3:]]

    # the launcher spawns through BUILDERS, which captured each builder at import
    with patch.dict(program_launch.BUILDERS, {"sim": checked_sim_cmd}):
        launch.main()


def checked_plant_main() -> None:
    """Run the production CLI with assertions at the real simulator target setter."""
    from dextrah.nodes.scene.articulation import IsaacArticulation

    plan_path = Path(sys.argv[sys.argv.index("--plan") + 1])
    lockstep = sys.argv[sys.argv.index("--lockstep") + 1]
    oracle, marker = (
        (checked_pairing(), PAIRING_CHECKS_MARKER)
        if lockstep == "step"
        else (checked_free_run(), FREE_RUN_CHECKS_MARKER)
    )
    ports = sim_worker.plant_ports(json.loads(plan_path.read_text()))
    targets = ports.joint_targets
    expected: list[torch.Tensor] = []
    counts = {"home": 0, "commands": 0, "applied": 0, "changed": 0}
    make_env = sim_worker._plant_env
    command = sim_worker._ProgramPlantEnv.command
    set_targets = IsaacArticulation.set_joint_targets
    close = sim_worker.ProgramSimPlant.close

    def seeded_env(cfg: Any, seeds: dict[str, torch.Tensor]) -> Any:
        expected[:] = [seeds[key].clone() for key in targets]
        return make_env(cfg, seeds)

    def commanded_env(env: Any, pos: torch.Tensor, vel: torch.Tensor) -> None:
        # Keep the oracle independent of the graph's pinned storage and published adm_pos.
        if not torch.equal(pos.reshape(expected[0].shape).to(expected[0]), expected[0]):
            counts["changed"] += 1
        expected[:] = [pos.clone(), vel.clone()]
        counts["commands"] += 1
        command(env, pos, vel)

    def checked_targets(io: Any, node: Any, q: torch.Tensor, qd: torch.Tensor | None) -> None:
        assert qd is not None
        for actual, target in zip((q, qd), expected, strict=True):
            torch.testing.assert_close(
                actual,
                target.reshape(actual.shape).to(actual),
                rtol=0,
                atol=0,
                msg="sim command did not reach the articulation target",
            )
        counts["applied" if counts["commands"] else "home"] += 1
        set_targets(io, node, q, qd)

    def reported_close(plant: sim_worker.ProgramSimPlant) -> None:
        print(TARGET_CHECKS_MARKER + " " + json.dumps(counts), flush=True)
        print(marker + " " + json.dumps(adoptions), flush=True)
        close(plant)

    with (
        oracle as adoptions,
        patch.object(sim_worker, "_plant_env", seeded_env),
        patch.object(sim_worker._ProgramPlantEnv, "command", commanded_env),
        patch.object(IsaacArticulation, "set_joint_targets", checked_targets),
        patch.object(sim_worker.ProgramSimPlant, "close", reported_close),
    ):
        sim_worker.main()


@dataclass
class SmokeCounts:
    head: str
    lockstep: str
    ticks_by_mode: dict[str, int] = field(default_factory=dict)
    gates: int = 0
    reset_events: int = 0
    gate_stalls: int = 0
    plant: dict[str, int] = field(default_factory=dict)
    target_checks: dict[str, int] = field(default_factory=dict)
    pairing_checks: dict[str, int] = field(default_factory=dict)
    # pairs each SHM PairedCameraFeed staged, each with one stamp on both eyes, by "left+right"
    one_stamp_pairs: dict[str, int] = field(default_factory=dict)
    free_run_checks: dict[str, Any] = field(default_factory=dict)
    # policy ticks of a foveated head, how many of the images its retina sampler sampled out
    # of the plant's lens frames the rendered scene lit, and the samplings at a gaze off the
    # optical axis
    sampled_images: dict[str, int] = field(default_factory=dict)
    initial_read_phase: int = 1
    read_phases: dict[str, int] = field(default_factory=dict)


class GazingDriver(MockDriver):
    """The mock driver for a plan with a foveated camera: its action's trailing gaze part is
    a constant, so the gaze the robot process samples at leaves the optical axis."""

    GAZE_ACTION = 0.5

    def __init__(self, spec: PortSpec, device: str) -> None:
        super().__init__(spec, device)
        self.action[..., -GAZE_ACTION_DIM:] = self.GAZE_ACTION

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        super().reset(env_ids)
        self.action[..., -GAZE_ACTION_DIM:] = self.GAZE_ACTION


class OneStampPairs:
    """The SHM ``PairedCameraFeed`` against the real worker: the worker stamps every region of
    a render cycle with one instant, so each staged pair carries that stamp on both eyes."""

    def __init__(self, feed: PairedCameraFeed, counts: SmokeCounts) -> None:
        self.feed, self.ports, self.counts = feed, feed.ports, counts

    def poll(self) -> tuple[dict[str, torch.Tensor], int] | None:
        delivery = self.feed.poll()
        if delivery is not None:
            left, right = self.feed.last_left_ts, self.feed.last_right_ts
            assert left == right, f"pair {self.ports} staged eyes stamped {left} and {right}"
            key = "+".join(self.ports)
            self.counts.one_stamp_pairs[key] = self.counts.one_stamp_pairs.get(key, 0) + 1
        return delivery

    def close(self) -> None:
        self.feed.close()


class ObservedClient:
    """Keep the real transport and record each command's locked state read."""

    def __init__(self, client: ShmClient, counts: SmokeCounts) -> None:
        self.client = client
        self.counts = counts
        self.last_reset = 0
        self.last_seq = 0
        self.mode = "policy"
        self.trace: list[dict[str, int | str]] = []

    @property
    def cpp_seq(self) -> int:
        return self.client.cpp_seq

    def read_state_episodic(self) -> tuple[np.ndarray, np.ndarray, int, int, int, int]:
        state = self.client.read_state_episodic()
        q, qd, seq, reset, mask, stamp = state
        assert np.isfinite(q).all() and np.isfinite(qd).all()
        assert seq > self.last_seq
        self.last_seq = seq
        if reset > self.last_reset:
            assert mask == 1 and stamp > 0
            self.counts.reset_events += 1
            self.last_reset = reset
        self.counts.gates += 1
        return state

    def read_state(self) -> tuple[np.ndarray, np.ndarray, int]:
        raise AssertionError("smoke requires episodic SHM")

    def write_cmd_position(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        *,
        rate_hz: float,
        cmd_reset_seq: int | None = None,
        cmd_read_seq: int | None = None,
    ) -> None:
        assert np.isfinite(pos).all() and np.isfinite(vel).all()
        assert cmd_reset_seq == self.last_reset
        assert cmd_read_seq == self.last_seq
        self.client.write_cmd_position(
            pos, vel, rate_hz=rate_hz, cmd_reset_seq=cmd_reset_seq, cmd_read_seq=cmd_read_seq
        )
        self.trace.append(
            {
                "mode": self.mode,
                "cpp_seq": self.last_seq,
                "reset_seq": self.last_reset,
                "cmd_reset_seq": cmd_reset_seq,
                "cmd_read_seq": cmd_read_seq,
            }
        )
        self.counts.ticks_by_mode[self.mode] = self.counts.ticks_by_mode.get(self.mode, 0) + 1


@dataclass(frozen=True)
class RunFiles:
    """A head's run as a plant and a robot process read it."""

    plan: Path
    sidecar: Path
    checkpoint: Path
    policy_config: Path
    env_hydra_args: Path
    meta: CheckpointMetadata


def write_run(head: Head, directory: Path, tokens: Sequence[str]) -> RunFiles:
    """Write ``head``'s plan, its sidecar at ADR level 0, a checkpoint and policy config that
    pin the published trees, and ``tokens`` as the run's env arguments."""
    checkpoint, policy_config = write_pinned_run(head.case.id, directory, published_run_tree_pins)
    run = RunFiles(
        plan=directory / "deployment_plan.json",
        sidecar=directory / "checkpoint_meta.pkl",
        checkpoint=checkpoint,
        policy_config=policy_config,
        env_hydra_args=directory / "env_hydra_args.txt",
        meta=CheckpointMetadata.from_program(head.program, task=head.case.id),
    )
    run.plan.write_text(json.dumps(head.plan))
    run.meta.obs_contract = observation_catalog(
        head.env.cfg.observation_contract(head.program, head.env.profile)
    )
    run.meta.adr_level = 0
    run.meta.save(str(run.sidecar))
    run.env_hydra_args.write_text("\n".join(tokens) + "\n")
    return run


def run_head(
    head: Head,
    directory: Path,
    *,
    ticks: int,
    device: str,
    lockstep: str,
    initial_read_phase: int = 1,
    env_args: Sequence[str] = (),
) -> SmokeCounts:
    """Run one head for ``ticks`` per mode against the plant in its ``lockstep`` mode,
    returning asserted protocol counts. A foveated head's plant sends its camera's whole lens
    frame and the policy's retina sampler samples the foveated image out of it.
    ``env_args`` are the env overrides a run trained with (its ``env_hydra_args.txt``), such as
    its physics backend and renderer."""
    if ticks < 1:
        raise ValueError("ticks must be positive")
    if not 0 <= initial_read_phase < head.env.cfg.decimation:
        raise ValueError("initial_read_phase must be within one control period")
    name = f"program_smoke_{uuid.uuid4().hex}"
    # A short real episode exercises resets without changing the plan's ports.
    tokens = ["env.episode_length_s=1.0", *env_args]
    run = write_run(head, directory, tokens)
    plan_path, sidecar, meta = run.plan, run.sidecar, run.meta
    ports = sim_worker.plant_ports(head.plan)
    policy_specs = input_specs(head.plan, PROCESS.POLICY)
    tactile_port = None
    if ports.tactile is not None:
        (tactile_port,) = free_ports(1)
    stereo = (PORT.IMG_LEFT_RAW, PORT.IMG_RIGHT_RAW)
    if set(stereo) <= set(ports.cameras):
        assert ports.camera_pairs, f"{head.case.id}: streams {stereo} but declares no pair"
    counts = SmokeCounts(head.case.id, lockstep, initial_read_phase=initial_read_phase)
    foveated = PORT.GAZE_ANGLES_DEG in head.plan["processes"][PROCESS.POLICY]["outputs"]
    driver = GazingDriver if foveated else MockDriver
    scaffold = program_scaffold(head.case.id, device, tokens)
    observed_feeds = []
    for feed in bind_feeds(
        head.plan,
        name,
        tactile_port,
        None,
        clock=time.time_ns,
        bind_address=BIND_ADDRESS,
    ):
        if isinstance(feed, PairedCameraFeed):
            feed = OneStampPairs(feed, counts)
        observed_feeds.append(feed)
    feeds = tuple(observed_feeds)
    client = None
    observed = None
    worker = None
    log_path = directory / "plant.log"
    try:
        host = ProgramRobotHost(
            plan_path,
            scaffold,
            meta=meta,
            sidecar=str(sidecar),
            make_driver=lambda obs: driver(policy_specs[PORT.POLICY_ACTIONS], device),
            feeds=feeds,
            boot=SOURCE.CORTEX,
        )
        roles = {}
        for mode_name, mode in host.modes.items():
            if mode.runs_policy:
                roles["policy"] = mode_name
            elif mode.arm_action_mode == "cspace":
                roles["home"] = mode_name
            else:
                roles["cortex"] = mode_name
        assert set(roles) == {"policy", "cortex", "home"}
        command = [
            sys.executable,
            "-m",
            "tests.program_shm_smoke",
            "--plant-worker",
            "--task",
            head.case.id,
            "--plan",
            str(plan_path),
            "--sidecar",
            str(sidecar),
            "--checkpoint",
            str(run.checkpoint),
            "--policy_config",
            str(run.policy_config),
            "--env_hydra_args",
            str(run.env_hydra_args),
            "--shm_name",
            name,
            "--device",
            device,
            "--seed",
            "137",
            "--lockstep",
            lockstep,
            "--bind_address",
            BIND_ADDRESS,
        ]
        if tactile_port is not None:
            command.extend(["--tactile_port", str(tactile_port)])
        with log_path.open("w") as log:
            worker = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 180
        while sim_worker.READY_MARKER not in log_path.read_text():
            if worker.poll() is not None:
                raise RuntimeError(
                    f"plant exited {worker.returncode}:\n{log_path.read_text()[-8000:]}"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError(f"plant did not become ready:\n{log_path.read_text()[-8000:]}")
            time.sleep(0.05)
        client = ShmClient(name, policy_specs[PORT.Q].shape[-1])
        observed = ObservedClient(client, counts)
        mode_order = ("policy", "cortex", "home")
        sampled = None
        if foveated:
            (stand_in,) = host.program.graph.stand_ins()
            sampled = host.program.buffer(stand_in.substitute_key)
            counts.sampled_images.update(policy_ticks=0, lit=0, off_axis=0)

        def commands() -> None:
            tick = sum(counts.ticks_by_mode.values())
            role = mode_order[tick // ticks]
            observed.mode = role
            host.set_mode(roles[role])
            if sampled is not None and role == "policy":
                # the image the last policy tick sampled, at the gaze it sampled at
                counts.sampled_images["policy_ticks"] += 1
                counts.sampled_images["lit"] += int(sampled.any())
                gaze = host.output(PORT.GAZE_ANGLES_DEG)
                counts.sampled_images["off_axis"] += int(torch.count_nonzero(gaze) > 0)

        class CountedStallMonitor(GateStallMonitor):
            def start(self) -> None:
                self.started = time.monotonic()
                self.reported = False
                super().start()

            def poll(self, seq: int) -> None:
                if not self.reported and time.monotonic() - self.started >= self.FIRST_REPORT_S:
                    counts.gate_stalls += 1
                    self.reported = True
                super().poll(seq)

        def initial_pacer(seq_per_tick: float, *, start_seq: int) -> TickPacer:
            # Only change the first gate. Every subsequent advance/re-base stays real.
            offset = (initial_read_phase - start_seq) % head.env.cfg.decimation
            return TickPacer(seq_per_tick, start_seq=start_seq + offset)

        with (
            patch.object(robot_loop, "GateStallMonitor", CountedStallMonitor),
            patch.object(robot_loop, "TickPacer", initial_pacer),
        ):
            robot_loop.run(
                host,
                observed,
                until=lambda tick: tick >= ticks * len(mode_order),
                episodic=True,
                seq_per_tick=head.env.cfg.decimation,
                feed_stale_s=10 * host.step_dt,
                gate_stall_fatal=True,
                reset_feed_timeout_s=5.0,
                commands=commands,
            )
        worker.send_signal(signal.SIGINT)
        worker.wait(timeout=30)
        assert worker.returncode == 0, log_path.read_text()[-8000:]
        for line in log_path.read_text().splitlines():
            if line.startswith(sim_worker.COUNTS_MARKER + " "):
                counts.plant = json.loads(line.removeprefix(sim_worker.COUNTS_MARKER + " "))
            if line.startswith(TARGET_CHECKS_MARKER + " "):
                counts.target_checks = json.loads(line.removeprefix(TARGET_CHECKS_MARKER + " "))
            if line.startswith(PAIRING_CHECKS_MARKER + " "):
                counts.pairing_checks = json.loads(line.removeprefix(PAIRING_CHECKS_MARKER + " "))
            if line.startswith(FREE_RUN_CHECKS_MARKER + " "):
                counts.free_run_checks = json.loads(line.removeprefix(FREE_RUN_CHECKS_MARKER + " "))
        assert counts.plant, f"worker omitted PROGRAM_SIM_COUNTS: {log_path}"
        assert counts.ticks_by_mode == dict.fromkeys(mode_order, ticks)
        assert counts.gates == ticks * len(mode_order)
        assert counts.reset_events >= 1
        assert counts.plant["resets"] >= 1
        assert counts.plant["adopted"] > 0
        if lockstep == "step":
            assert counts.plant["dropped"] == 0
            assert counts.plant["stale"] <= 2
            assert counts.pairing_checks == {
                "paired": counts.plant["adopted"],
                "stale_after_pairing": 0,
            }
        else:
            # A reset drops at most the command in flight and one read from its last
            # pre-reset publish (DEPLOYMENT.md, `off` reset).
            assert counts.plant["dropped"] <= 2 * counts.plant["resets"]
            assert counts.plant["waits"] == 0
            assert counts.free_run_checks == {
                "adopted": counts.plant["adopted"],
                "lags": counts.plant["lags"],
            }
        assert counts.gate_stalls == 0
        # every declared pair was staged through its PairedCameraFeed, one stamp on both eyes
        assert set(counts.one_stamp_pairs) == {"+".join(pair) for pair in ports.camera_pairs}
        assert counts.target_checks["home"] > 0, "dry cycle did not apply the seeded home"
        assert counts.target_checks["applied"] >= counts.plant["steps"]
        assert counts.target_checks["changed"] > counts.plant["resets"] + 1
        if foveated:
            assert counts.sampled_images["policy_ticks"] == ticks
            assert counts.sampled_images["lit"] > 0, "every sampled foveated image is black"
            # the policy's gaze left the optical axis, and its retina sampler sampled there
            assert counts.sampled_images["off_axis"] > 0, "no image was sampled off the axis"
        assert "plant clock stalled" not in log_path.read_text()
        for state in observed.trace:
            phase = str(state["cpp_seq"] % head.env.cfg.decimation)
            counts.read_phases[phase] = counts.read_phases.get(phase, 0) + 1
        summary = json.dumps(asdict(counts), sort_keys=True)
        (directory / "counts.json").write_text(summary + "\n")
        if lockstep == "step":
            # a free-running plant can outrun a tick and re-base the robot's gate
            assert counts.read_phases == {str(initial_read_phase): ticks * len(mode_order)}
        print("PROGRAM_SHM_SMOKE " + summary, flush=True)
        return counts
    finally:
        if worker is not None and worker.poll() is None:
            worker.terminate()
            try:
                worker.wait(timeout=15)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait(timeout=15)
        if client is not None:
            client.close()
        for feed in feeds:
            feed.close()
        if observed is not None:
            (directory / "ticks.json").write_text(json.dumps(observed.trace) + "\n")


def main() -> None:
    from tests.program.asset_bindings import bind_probe_assets
    from tests.program.test_program_deploy_schema import DEPLOY_CASES, _export

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--head", choices=["all", *(case.id for case in DEPLOY_CASES)], required=True
    )
    parser.add_argument("--ticks", type=int, default=200)
    parser.add_argument("--device", required=True)
    parser.add_argument("--lockstep", choices=sim_worker.LOCKSTEP_MODES, required=True)
    parser.add_argument("--initial-read-phase", type=int, default=1)
    parser.add_argument(
        "--env-arg",
        action="append",
        default=[],
        help="an env override the run trained with, e.g. physics=newton_mjwarp or "
        "renderer=ovrtx (repeatable)",
    )
    args = parser.parse_args()
    cases = [case for case in DEPLOY_CASES if args.head in ("all", case.id)]
    with tempfile.TemporaryDirectory(prefix="program_shm_smoke_") as root:
        for index, case in enumerate(cases):
            directory = Path(root) / str(index)
            directory.mkdir()
            bind_probe_assets(case.id)
            head = _export(case)
            run_head(
                head,
                directory,
                ticks=args.ticks,
                device=args.device,
                lockstep=args.lockstep,
                initial_read_phase=args.initial_read_phase,
                env_args=args.env_arg,
            )


if __name__ == "__main__":
    if "--plant-worker" in sys.argv:
        sys.argv.remove("--plant-worker")
        checked_plant_main()
    elif "--launch-worker" in sys.argv:
        sys.argv.remove("--launch-worker")
        checked_launch_main()
    else:
        main()
