"""The program sim plant: a program task's sim process behind the robot SHM contract.

``main`` builds the run's task with the plan's ``sim`` process as its deploy build and serves
the program robot host (``host.py``, paced by ``robot_loop.py``) over the episodic robot
region, one camera region per camera stream, the TacMap ZMQ stream and one stream region
per other device stream — the plant side of ``DEPLOYMENT.md``'s protocol contracts for any
program task. Every value comes from the plan, the checkpoint sidecar or the run's
``env_hydra_args.txt``.

Three layers, so the CPU suite reaches every refusal without Kit:

- ``plant_ports`` reads the plan: the sim inputs to seed, the joint targets the robot
  commands, and the device streams the plant publishes, each by its transport.
- ``plant_setup`` (Kit-free) resolves the plant's cfg through ``program_scaffold`` — the
  run's tokens, one physics step per env step and the sidecar's ADR level with advancement
  off — and the seeds.
- ``build_plant`` (the simulator) builds the env and the regions; ``ProgramSimPlant`` steps it.

``main`` boots the runtime the run's cfg needs, as training does (``SimulationRuntime``): Kit
for PhysX or Isaac RTX, started in a process the worker re-execs into before the task's
imports, and none for a Kit-free run (Newton with the OVRTX or the Warp renderer), which OVRTX
cannot share a process with.

Operator views (never robot-facing): ``--gui`` opens the Kit viewport on the plant;
``--truth_port`` publishes the object's pose for the Viser observer (``TruthStream``). Closing the ``--gui`` window ends the run.

Timing: the plant runs ``decimation=1`` and bumps ``cpp_seq`` once per physics step, so the
robot's gate is exactly ``D`` counts (``cpp_seq_hz = 1 / sim.dt``), ``D`` the run's decimation.
It runs in one of two modes (``LOCKSTEP_MODES``): ``off`` free-runs and adopts
the newest command before any physics step; ``step`` adopts, every ``D`` physics steps, the
command computed from the state the robot read. The cfg re-derives the episode length and the
success dwell from the decimation, so their durations hold. ADR advancement is frozen
(``replay_adr_pin``). The plant scales ADR patience (``ADR_PATIENCE``) and physics-DR
reset dwell (``RESET_DWELL``) by ``D`` to preserve their durations.
The once-per-env-step sim entries (dones, success, the measurement noise) run once per physics
step.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import signal
import sys
import threading
import time
import traceback
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import torch
from dex_tensors.engine import pin, touch

from dextrah.deployment.checkpoint_metadata import plan_declaration_digest, sidecar_adr_increments
from dextrah.deployment.program.episodes import EpisodeSuccessCounter, success_key
from dextrah.deployment.program.ports import PortSpec, input_specs, is_sourced
from dextrah.deployment.program.scaffold import (
    check_plan_nominals,
    check_plan_tactile,
    program_scaffold,
)
from dextrah.deployment.program.schema import (
    REEXPORT,
    load_plan,
    verify_commanded_inputs,
    verify_plan_digest,
)
from dextrah.deployment.sim_shm import (
    SimCameraSharedMemory,
    SimRobotSharedMemory,
    StreamSharedMemory,
    robot_type_for_profile,
)
from dextrah.program.contract import (
    NODE,
    OBJECT_POSE_KEYS,
    PORT,
    PROCESS,
    camera_node,
    camera_stream,
)
from dextrah.program.deploy import deploy_build_for
from dextrah.training.simulation_runtime import SimulationRuntime
from dextrah.training.teacher_adr import check_replay_adr_pin, replay_adr_pin

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from dextrah.envs.program_env_cfg import ProgramEnvCfg
    from dextrah.robots.base import RobotProfile
    from dextrah.sensors.tactile import TactileRecord

# The plant's modes: free-run, or one command per boundary.
LOCKSTEP_MODES = ("off", "step")
# Under step, a booted robot that sends no command for this long at a control boundary is
# gone.
STALL_TIMEOUT_S = 5.0
# The lockstep wait's poll period (the robot loop's gate poll).
WAIT_POLL_S = 0.0002
# The device transports' wire formats (DEPLOYMENT.md, protocol contracts): both carry bytes;
# a camera region holds the C++ Realsense driver's (H, W, RGB) frame, batch 1 ahead.
WIRE_DTYPE = torch.uint8
FRAME_RANK = 4
RGB_CHANNELS = 3
# The TacMap PUSH high-water mark: a few frames queue, a full pipe drops.
TACTILE_SNDHWM = 4
# Appended after the run's tokens: one physics step per env step, and the env-step counts the
# plant restates in physics steps.
ONE_PHYSICS_STEP = "env.decimation=1"
ADR_PATIENCE = "env.min_steps_for_dr_change"
RESET_DWELL = "env.physics_reset_dwell"
# The plant runs one env (program_scaffold), so a reset's done mask is bit 0.
ENV0 = 1
# main's stdout lines for scripts: the boot state is published; the PlantCounts JSON at exit.
READY_MARKER = "PROGRAM_SIM_READY"
COUNTS_MARKER = "PROGRAM_SIM_COUNTS"


def region_name(shm_name: str, port: str) -> str:
    """A device stream's SHM region: the robot region's name, then the robot-side port name."""
    return f"{shm_name}_{port}"


@dataclass(frozen=True)
class PlantPorts:
    """What the plant seeds, commands and publishes, as ref keys (``node.attr``): the plan's,
    except that a camera or the TacMap stream reads its source (``plant_ports``)."""

    seeds: Mapping[str, PortSpec]  # every sim input -> its plan spec
    joint_targets: tuple[str, str]  # the sim inputs the robot's position / velocity targets feed
    joints: tuple[str, str]  # the sim outputs the robot's q / qd streams read
    cameras: Mapping[str, str]  # robot camera port -> the source output it reads
    camera_specs: Mapping[str, PortSpec]  # robot camera port -> its frame spec
    camera_pairs: tuple[tuple[str, str], ...]  # earlier / later port, in rig order
    tactile: str | None  # the source output the robot's TacMap stream reads
    # the finger_order index of each map on the TacMap wire, in the record's driver_finger_order
    tactile_driver_order: tuple[int, ...] | None
    streams: Mapping[str, str]  # every other robot device port -> the sim output it reads
    stream_specs: Mapping[str, PortSpec]  # each such port -> its value's spec


def plant_ports(plan: dict[str, Any]) -> PlantPorts:
    """The plant's ports, read off a validated plan.

    The device streams are the robot processes' inputs that are neither ``Sourced`` nor
    frozen and that a sim member produces; each goes out on its transport: the joints in the
    robot region (with every port that reads a joint ref), a camera in its own region, the
    TacMap on ZMQ and any other stream in a stream region (``stream_region``). A camera or
    the TacMap stream publishes its source's current frame: a run trained on delayed frames
    records its delay select's output, which keeps the source's output name
    (``dextrah.nodes.delay``), and the plant leaves the frame's age to the transport, as the
    robot.

    The robot commands the joint targets alone: every other robot output the sim reads
    stays at its seed.

    Raises:
        ValueError: the plan has no sim process; a robot port reads two refs; the robot
            reads no joints from the sim or feeds it no joint target; a camera stream is not
            an RGB8 frame, or the TacMap stream not a byte map; a camera or TacMap stream
            reads an output not named as its port.
    """
    processes = plan["processes"]
    if PROCESS.SIM not in processes:
        raise ValueError(
            f"the plan has no {PROCESS.SIM!r} process (processes: {sorted(processes)}): there "
            f"is nothing for the plant to build — {REEXPORT}"
        )
    sim = processes[PROCESS.SIM]
    seeds = {sim["inputs"][port]: spec for port, spec in input_specs(plan, PROCESS.SIM).items()}
    produced = set(sim["outputs"].values())
    streams: dict[str, str] = {}
    specs: dict[str, PortSpec] = {}
    robot_outputs: dict[str, str] = {}
    for name, proc in processes.items():
        if proc["privileged"]:
            continue
        robot_outputs.update(proc["outputs"])
        proc_specs = input_specs(plan, name)
        for port, entry in proc["inputs"].items():
            if is_sourced(entry) or port in proc["frozen"] or entry not in produced:
                continue
            if streams.setdefault(port, entry) != entry:
                raise ValueError(
                    f"device stream {port!r} reads {streams[port]!r} in one robot process and "
                    f"{entry!r} in {name!r}: one port, one stream"
                )
            specs[port] = proc_specs[port]

    missing = [port for port in (PORT.Q, PORT.QD) if port not in streams]
    if missing:
        raise ValueError(
            f"the plan's robot processes read no device stream {missing} from the sim: the "
            f"plant's joints have nowhere to land"
        )
    joints = (streams.pop(PORT.Q), streams.pop(PORT.QD))
    # a port reading a joint ref (the fabric's seed) shares the joints' buffer, as in the host
    streams = {port: key for port, key in streams.items() if key not in joints}
    joint_targets = []
    for port in (PORT.JOINT_POS_TARGET, PORT.JOINT_VEL_TARGET):
        key = robot_outputs.get(port)
        if key not in seeds:
            raise ValueError(
                f"the plan's robot processes feed the sim no {port!r} (output {key!r}): the "
                f"plant has no joint target to apply"
            )
        joint_targets.append(key)

    cameras = {
        port: streams.pop(port) for port in tuple(streams) if camera_stream(port) is not None
    }
    sources = {port: f"{camera_node(camera_stream(port))}.{port}" for port in cameras}
    if PORT.TACTILE_DEFORM_RAW in streams:
        sources[PORT.TACTILE_DEFORM_RAW] = f"{NODE.SHARPA_TACTILE}.{PORT.TACTILE_DEFORM_RAW}"
    for port in sources:
        key = cameras.get(port, streams.get(port))
        if key.rpartition(".")[2] != port:
            raise ValueError(
                f"device stream {port!r} reads {key!r}: the plant publishes the source output "
                f"{sources[port]!r}, which a delay select's output names alike"
            )
    for port in cameras:
        spec = specs[port]
        if (
            spec.dtype != WIRE_DTYPE
            or len(spec.shape) != FRAME_RANK
            or spec.shape[-1] != RGB_CHANNELS
        ):
            raise ValueError(
                f"camera port {port!r} has no region: a SimCameraSharedMemory region carries "
                f"(1, H, W, RGB) uint8 frames and the plan records {spec}"
            )
    tactile = streams.pop(PORT.TACTILE_DEFORM_RAW, None)
    if tactile is not None and specs[PORT.TACTILE_DEFORM_RAW].dtype != WIRE_DTYPE:
        raise ValueError(
            f"the TacMap stream {PORT.TACTILE_DEFORM_RAW!r} is "
            f"{specs[PORT.TACTILE_DEFORM_RAW]}; pack_zmq_frame sends uint8 byte maps"
        )
    camera_pairs = tuple(tuple(pair) for pair in plan["camera_pairs"])
    return PlantPorts(
        seeds=seeds,
        joint_targets=(joint_targets[0], joint_targets[1]),
        joints=joints,
        cameras={port: sources[port] for port in cameras},
        camera_specs={port: specs[port] for port in cameras},
        camera_pairs=camera_pairs,
        tactile=None if tactile is None else sources[PORT.TACTILE_DEFORM_RAW],
        tactile_driver_order=None if tactile is None else driver_order(plan["tactile_record"]),
        streams=streams,
        stream_specs={port: specs[port] for port in streams},
    )


def stream_region(shm_name: str, port: str, spec: PortSpec, *, create: bool) -> StreamSharedMemory:
    """The stream region of ``port`` (``region_name``), holding one value of its plan spec:
    created by the plant, attached by the robot process."""
    dtype = torch.empty(0, dtype=spec.dtype).numpy().dtype
    return StreamSharedMemory(region_name(shm_name, port), spec.shape, dtype, create=create)


def serves_object_pose(plan: dict[str, Any]) -> bool:
    """Whether the plan's sim process computes the object pose (``OBJECT_POSE_KEYS``) the
    operator views read."""
    return NODE.OBJECT_STATE in plan["processes"][PROCESS.SIM]["members"]


def driver_order(record: TactileRecord) -> tuple[int, ...]:
    """The ``finger_order`` index of each map in the robot driver's order: the wire's map ``i``
    is the plan's map ``driver_order(record)[i]`` (names the schema has matched as sets)."""
    fingers = record["finger_order"]
    return tuple(fingers.index(name) for name in record["driver_finger_order"])


def plan_nominal(plan: dict[str, Any], port: str) -> Any:
    """The one frozen nominal the plan's processes declare for ``port``.

    Raises:
        ValueError: no process, or more than one, declares it.
    """
    found = [
        proc["frozen_nominals"][port]
        for proc in plan["processes"].values()
        if port in proc["frozen_nominals"]
    ]
    if len(found) != 1:
        raise ValueError(
            f"the plan declares {len(found)} frozen nominals for {port!r} and the plant reads "
            f"exactly one — {REEXPORT}"
        )
    return found[0]


def plant_seeds(
    plan: dict[str, Any], ports: PlantPorts, home_position: Sequence[float], device: str
) -> dict[str, torch.Tensor]:
    """Every sim input's seed: zeros of its plan spec; the joint position target the
    profile's home, whose arm slice must be the plan's frozen ``home_target``.

    Raises:
        ValueError: the home is not the joint target's width, or its arm slice is not the
            plan's ``home_target`` nominal.
    """
    seeds = {
        key: torch.zeros(spec.shape, dtype=spec.dtype, device=device)
        for key, spec in ports.seeds.items()
    }
    target = seeds[ports.joint_targets[0]]
    arm_home = np.asarray(plan_nominal(plan, PORT.HOME_TARGET), dtype=float)
    home = np.asarray(home_position, dtype=float).reshape(1, -1)
    if home.shape != tuple(target.shape) or not np.array_equal(
        home[:, : arm_home.shape[-1]], arm_home
    ):
        raise ValueError(
            f"the profile's home_position {home.tolist()} cannot seed the joint target "
            f"{ports.joint_targets[0]!r}: the target is {tuple(target.shape)} and the plan's "
            f"frozen {PORT.HOME_TARGET!r} is {arm_home.tolist()}"
        )
    target.copy_(torch.from_numpy(home))
    return seeds


@dataclass(frozen=True)
class PlantSetup:
    """Everything the Kit side builds from, resolved and checked without Kit."""

    plan: dict[str, Any]
    ports: PlantPorts
    cfg: ProgramEnvCfg  # frozen: one physics step per env step, ADR pinned, the sim build
    profile: RobotProfile
    robot_type: int
    control_decimation: int  # the run's decimation: physics steps per control period
    adr_level: int
    seeds: dict[str, torch.Tensor]
    tactile_port: int | None
    success: str  # the plan's declared success surface (``success_key``)


def plant_setup(
    task: str,
    plan_path: str,
    sidecar: str,
    env_hydra_args: Sequence[str],
    device: str,
    seed: int,
    tactile_port: int | None,
    *,
    checkpoint: str | None,
    policy_config: str | None,
) -> PlantSetup:
    """Bind the run's task trees before the plan or a cfg is read, then resolve the plant's cfg,
    seeds and transports; every construction refusal fires here.

    The run's cfg (``program_scaffold`` of its tokens) gives the control decimation and the
    robot type; the plant's cfg is the same tokens plus ``env.decimation=1`` and the
    sidecar's ADR level with advancement off. It states the ADR patience and the reset dwell
    in physics steps, and it clears the max-start flag so neither validation nor runtime
    assembly can replace the checkpoint's level with max.
    The recorded policy config supplies its tree declarations, not plant settings.

    Raises:
        FileNotFoundError, ValueError: see ``sidecar_adr_increments``, ``success_key``,
            ``plant_ports`` and ``plant_seeds``; the TacMap port and the plan disagree; the profile has no robot
            type; the plant's cfg is
            refused, or moves the ADR start off the sidecar's level;
            only one of ``checkpoint`` and ``policy_config`` is given.
        AssetPinError: The checkpoint's pins differ from the run's declared trees.
        AssetTreeMismatchError: A cached generation does not match its pin.
    """
    from dextrah.deployment.artifacts import bind_deployment_trees

    bind_deployment_trees(task, checkpoint, policy_config, robot=False)
    plan = load_plan(plan_path)
    ports = plant_ports(plan)
    success = success_key(plan, plan_path)
    if (ports.tactile is None) != (tactile_port is None):
        raise ValueError(
            f"the plan streams TacMap as {ports.tactile!r} and the tactile port is "
            f"{tactile_port!r}: a TacMap stream needs its port and only a TacMap stream takes one"
        )
    level = sidecar_adr_increments(
        sidecar, "the plant pins its ADR level from the checkpoint's sidecar"
    )
    run = program_scaffold(task, device, env_hydra_args)
    robot_type = robot_type_for_profile(run.profile.cfg.name)
    tokens = [
        *env_hydra_args,
        ONE_PHYSICS_STEP,
        *replay_adr_pin(level),
        f"{ADR_PATIENCE}={run.cfg.min_steps_for_dr_change * run.cfg.decimation}",
        f"{RESET_DWELL}={run.cfg.physics_reset_dwell * run.cfg.decimation}",
    ]
    try:
        plant = program_scaffold(task, device, tokens)
    except ValueError as exc:
        raise ValueError(
            f"the plant's cfg — the run's tokens plus {', '.join(tokens[len(env_hydra_args) :])} "
            f"(the ADR pin at level {level} from the sidecar {sidecar}) — is refused:\n{exc}"
        ) from exc
    cfg = plant.cfg
    check_replay_adr_pin(cfg, level, f"the sidecar {sidecar}")
    cfg.deploy_build = deploy_build_for(plan, PROCESS.SIM)
    cfg.table_pose_override = plan_nominal(plan, PORT.TABLE_TRANSFORMS)
    cfg.seed = seed
    return PlantSetup(
        plan=plan,
        ports=ports,
        cfg=cfg,
        profile=plant.profile,
        robot_type=robot_type,
        control_decimation=run.cfg.decimation,
        adr_level=level,
        seeds=plant_seeds(plan, ports, plant.profile.cfg.home_position, device),
        tactile_port=tactile_port,
        success=success,
    )


class PlantEnv(Protocol):
    """The env the plant steps: one physics step per ``step``."""

    def step(self) -> torch.Tensor:
        """One physics step; the per-env done flags (terminated or truncated)."""
        ...

    def read(self, key: str) -> torch.Tensor:
        """The resolving read of a sim output, by its plan key."""
        ...

    def read_raw(self, key: str) -> torch.Tensor:
        """A sim output's buffer as its last compute left it, by its plan key: no resolution."""
        ...

    def command(self, pos: torch.Tensor, vel: torch.Tensor) -> None:
        """Copy the joint targets into the pinned target inputs."""
        ...


class PlantRegion(Protocol):
    """The episodic robot region (``SimRobotSharedMemory``) as the plant uses it."""

    @property
    def cpp_seq(self) -> int: ...

    def read_py_cmd_seq(self) -> int: ...

    def read_cmd_reset_seq(self) -> int: ...

    def read_cmd_read_seq(self) -> int: ...

    def read_cmd_position(self) -> tuple[np.ndarray, np.ndarray, bool]: ...

    def write_all_episodic(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        adm_pos: np.ndarray,
        adm_vel: np.ndarray,
        reset_seq: int,
        done_mask: int,
        reset_wall_ns: int,
    ) -> None: ...

    def close(self) -> None: ...


class CameraRegion(Protocol):
    def write_color_frame(self, frame: np.ndarray, stamp_ns: int) -> None: ...

    def close(self) -> None: ...


class StreamRegion(Protocol):
    """A stream region (``StreamSharedMemory``) as the plant uses it."""

    def write(self, value: np.ndarray, stamp_ns: int) -> None: ...

    def close(self) -> None: ...


class TactileSocket(Protocol):
    def send_multipart(self, msg_parts: list[bytes], flags: int) -> Any: ...

    def close(self, linger: int | None = None) -> None: ...


class ObjectTruth(Protocol):
    def publish(self, env: PlantEnv) -> None: ...

    def close(self) -> None: ...


class TruthStream:
    """The object's pose (``OBJECT_POSE_KEYS``) as one latest-wins dict frame
    (``viser_streams.TRUTH_FRAME``), at most ``rate_hz``."""

    def __init__(self, bind_address: str, port: int, rate_hz: float) -> None:
        from dex_tensors.network_transport import NetworkTensorBuffer

        from dextrah.deployment.viser_streams import (
            TRUTH_FRAME,
            TRUTH_FRAME_SPEC,
            PublishRateGate,
        )

        self._gate = PublishRateGate(rate_hz)
        self._frame = NetworkTensorBuffer(
            tensor_name=TRUTH_FRAME,
            shape=(1,),
            dtype=torch.float32,
            is_producer=True,
            bind=True,
            host=bind_address,
            port=port,
            is_dict=True,
            dict_spec=TRUTH_FRAME_SPEC,
        )

    def publish(self, env: PlantEnv) -> None:
        """Send the env's current object pose when the rate gate is due."""
        if not self._gate.ready():
            return
        position, rotation = OBJECT_POSE_KEYS
        frame = {"position": env.read(position), "rotation_xyzw": env.read(rotation)}
        self._frame.publish(frame, time.time())

    def close(self) -> None:
        self._frame.close()


@dataclass
class PlantCounts:
    """What the plant did: physics steps, lockstep waits, commands adopted, dropped
    (provenance from another reset) and stale (read from an earlier publish), env resets, the
    adopted commands by lag — the physics steps from the publish the robot read to the
    plant's last publish when it adopted (always 0 under ``step``) — and the counted episodes
    and their successes (``EpisodeSuccessCounter``: those begun after the first adopted
    command)."""

    steps: int = 0
    waits: int = 0
    adopted: int = 0
    dropped: int = 0
    stale: int = 0
    resets: int = 0
    lags: dict[int, int] = field(default_factory=dict)
    episodes: int = 0
    successes: int = 0


class ProgramSimPlant:
    """One physics step per ``step``, under the episodic SHM protocol, in a ``LOCKSTEP_MODES``
    mode.

    Under ``off`` the plant never waits: before every physics step it adopts the newest
    command, if the robot sent one since the last, so a
    command acts from the first physics step that begins after it lands. Its
    ``cmd_read_seq`` only measures the command's lag; one read from an earlier publish is
    stale and still adopted.

    Under ``step`` the plant adopts a command only before the physics step that follows the
    publish it was computed from (its ``cmd_read_seq``), so a command acts on the next physics
    step, as in training. Before the robot's first command the plant free-runs on the held
    target (boot grace). From then on it waits at the count the robot reads next,
    ``control_decimation`` counts after the read of its last command, and a wait past
    ``stall_timeout_s`` is fatal; a command read from an earlier publish is stale and never
    adopted.

    In both modes a command from another reset is dropped. Then the physics step and its
    episode accounting (``success``, the plan's success surface, read raw: ``episodes.py``),
    which prints each counted episode's line; on a done the reset fields advance and the
    target holds the post-reset joints. Then the TacMap frame, the camera frames
    and the other streams, and last the one ``write_all_episodic`` — whose ``cpp_seq`` bump
    tells the robot the step's frames are already out. The object truth, an operator view,
    follows it.
    """

    def __init__(
        self,
        env: PlantEnv,
        region: PlantRegion,
        *,
        ports: PlantPorts,
        cameras: Mapping[str, CameraRegion],
        streams: Mapping[str, StreamRegion],
        tactile: TactileSocket | None,
        truth: ObjectTruth | None,
        control_decimation: int,
        lockstep: str,
        stall_timeout_s: float,
        success: str,
    ) -> None:
        if lockstep not in LOCKSTEP_MODES:
            raise ValueError(f"lockstep {lockstep!r} is not one of {list(LOCKSTEP_MODES)}")
        if set(cameras) != set(ports.cameras):
            raise ValueError(
                f"camera regions {sorted(cameras)} are not the plan's camera streams "
                f"{sorted(ports.cameras)}"
            )
        if (tactile is None) != (ports.tactile is None):
            raise ValueError(
                f"a TacMap socket is given iff the plan streams TacMap ({ports.tactile!r})"
            )
        if set(streams) != set(ports.streams):
            raise ValueError(
                f"stream regions {sorted(streams)} are not the plan's other device streams "
                f"{sorted(ports.streams)}"
            )
        self._env = env
        self._region = region
        self._ports = ports
        self._cameras = dict(cameras)
        self._streams = dict(streams)
        self._tactile = tactile
        self._truth = truth
        if tactile is not None:
            import zmq

            from dextrah.deployment.utils import pack_zmq_frame

            self._pack = pack_zmq_frame
            # the robot driver's finger order, which the robot process matches by name
            self._tactile_wire_order = list(ports.tactile_driver_order)
            self._noblock = zmq.NOBLOCK
            self._again = zmq.Again
        self._decimation = control_decimation
        self._lockstep = lockstep
        self._stall_timeout_s = stall_timeout_s
        self._cmd_seq = region.read_py_cmd_seq()
        # step: the count the robot reads next, whose command the plant waits for; None in boot
        # grace
        self._due: int | None = None
        self._reset_seq = 0
        self._done_mask = 0
        self._reset_wall_ns = 0
        # the joint targets the env holds, as published: set by publish(), which runs first
        self._target_pos = np.zeros(0)
        self._target_vel = np.zeros(0)
        self._success = success
        # the plant's one env, on the host as the joints it publishes; one env step is one physics
        # step (PlantEnv; _ProgramPlantEnv refuses another decimation)
        self._episodes = EpisodeSuccessCounter(1, "cpu", physics_steps_per_update=1)
        self.counts = PlantCounts()

    def publish(self) -> None:
        """Hold and publish the env's current (post-reset) state: once, before step 0."""
        q, qd = self._joints()
        self._hold(q)
        self._publish(q, qd)

    def step(self) -> None:
        """One physics step."""
        if self._lockstep == "off":
            self._adopt_newest()
        elif self._due is None or self._region.cpp_seq == self._due:
            self._boundary()
        dones = self._env.step()
        # before any resolving read: one would re-run the success from the reset dwell
        success = self._env.read_raw(self._success).cpu()
        for record in self._episodes.update(success, dones.cpu()):
            print(record.line(), flush=True)
        self.counts.episodes = self._episodes.episodes
        self.counts.successes = self._episodes.successes
        done = bool(dones.any())
        q, qd = self._joints()
        if done:
            self._reset_seq += 1
            self._done_mask = ENV0
            self._reset_wall_ns = time.time_ns()
            self.counts.resets += 1
            self._hold(q)
        self._publish(q, qd)
        self.counts.steps += 1

    def run(self, until: Callable[[int], bool]) -> PlantCounts:
        """Step until ``until(steps)``."""
        while not until(self.counts.steps):
            self.step()
        return self.counts

    def _boundary(self) -> None:
        published = self._region.cpp_seq
        seq = self._region.read_py_cmd_seq()
        waited = False
        while True:
            if seq == self._cmd_seq:
                if self._due is None:
                    return  # boot grace: free-run on the held target until the robot commands
                if not waited:
                    self.counts.waits += 1
                    waited = True
                seq = self._wait(seq)
            seq, read_seq, cmd_reset_seq, pos, vel = self._read_command(seq)
            self._cmd_seq = seq
            if self._lag(read_seq, published) == 0:
                break
            # Computed from an earlier publish: never adopted. The robot reads next at
            # read_seq + D, so the plant waits there, holding its target, or here if that
            # count is already out.
            self.counts.stale += 1
            self._due = max(read_seq + self._decimation, published)
            if self._due > published:
                return
        self._due = published + self._decimation
        self._take(cmd_reset_seq, pos, vel, lag=0)

    def _adopt_newest(self) -> None:
        seq = self._region.read_py_cmd_seq()
        if seq == self._cmd_seq:
            return
        published = self._region.cpp_seq
        self._cmd_seq, read_seq, cmd_reset_seq, pos, vel = self._read_command(seq)
        lag = self._lag(read_seq, published)
        if lag:
            self.counts.stale += 1
        self._take(cmd_reset_seq, pos, vel, lag)

    @staticmethod
    def _lag(read_seq: int, published: int) -> int:
        """Physics steps from the publish a command was read at to the plant's last publish."""
        if read_seq > published:
            raise RuntimeError(
                f"command read at cpp_seq {read_seq}, past the plant's last publish "
                f"{published}: the robot cannot have read a state the plant has not published"
            )
        return published - read_seq

    def _take(self, cmd_reset_seq: int, pos: np.ndarray, vel: np.ndarray, lag: int) -> None:
        """Adopt a command; drop (and count) one computed before the current reset."""
        if cmd_reset_seq != self._reset_seq:
            self.counts.dropped += 1
            return
        self._target_pos = pos
        self._target_vel = vel
        self._env.command(torch.from_numpy(self._target_pos), torch.from_numpy(self._target_vel))
        self._episodes.start()
        self.counts.adopted += 1
        self.counts.lags[lag] = self.counts.lags.get(lag, 0) + 1

    def _read_command(self, seq: int) -> tuple[int, int, int, np.ndarray, np.ndarray]:
        """The newest command: its ``py_cmd_seq``, read and reset seqs, position and velocity
        (zeros when the robot sent none).

        The robot writes a command, its seqs and the ``py_cmd_seq`` bump in one locked write,
        so a ``py_cmd_seq`` unchanged across the reads names the command they read.
        """
        while True:
            read_seq = self._region.read_cmd_read_seq()
            reset_seq = self._region.read_cmd_reset_seq()
            pos, vel, has_vel = self._region.read_cmd_position()
            seq_after = self._region.read_py_cmd_seq()
            if seq_after == seq:
                return seq, read_seq, reset_seq, pos, vel if has_vel else np.zeros_like(pos)
            seq = seq_after

    def _wait(self, seq: int) -> int:
        start = time.monotonic()
        while seq == self._cmd_seq:
            if time.monotonic() - start > self._stall_timeout_s:
                raise TimeoutError(
                    f"lockstep stall: py_cmd_seq stayed at {seq} for {self._stall_timeout_s}s "
                    f"at a control boundary — the robot process sent no command"
                )
            time.sleep(WAIT_POLL_S)
            seq = self._region.read_py_cmd_seq()
        return seq

    def _joints(self) -> tuple[np.ndarray, np.ndarray]:
        q_key, qd_key = self._ports.joints
        return (
            self._env.read(q_key).detach().cpu().numpy().reshape(-1),
            self._env.read(qd_key).detach().cpu().numpy().reshape(-1),
        )

    def _hold(self, q: np.ndarray) -> None:
        # The post-reset joints, still: a command computed before the reset is dropped, so
        # the target must not stay a pre-reset one.
        self._target_pos = q.astype(float)
        self._target_vel = np.zeros_like(self._target_pos)
        self._env.command(torch.from_numpy(self._target_pos), torch.from_numpy(self._target_vel))

    def _publish(self, q: np.ndarray, qd: np.ndarray) -> None:
        if self._tactile is not None:
            frame = self._env.read(self._ports.tactile).detach().cpu().numpy()[0]
            frame = frame[self._tactile_wire_order]
            message = self._pack(frame, frame.shape[1:], time.time_ns())
            try:
                self._tactile.send_multipart(message, self._noblock)
            except self._again:
                pass  # the receiver is behind: drop this frame, as the camera publishers do
        frames = {
            port: self._env.read(self._ports.cameras[port]).detach().cpu().numpy()[0]
            for port in self._cameras
        }
        values = {
            port: self._env.read(self._ports.streams[port]).detach().cpu().numpy()
            for port in self._streams
        }
        if frames or values:
            stamp_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
            for port, frame in frames.items():
                self._cameras[port].write_color_frame(frame, stamp_ns)
            for port, value in values.items():
                self._streams[port].write(value, stamp_ns)
        self._region.write_all_episodic(
            position=q,
            velocity=qd,
            adm_pos=self._target_pos,
            adm_vel=self._target_vel,
            reset_seq=self._reset_seq,
            done_mask=self._done_mask,
            reset_wall_ns=self._reset_wall_ns,
        )
        if self._truth is not None:
            self._truth.publish(self._env)

    def close(self) -> None:
        """Unlink the regions and close the TacMap socket and the object truth."""
        for region in (self._region, *self._cameras.values(), *self._streams.values()):
            region.close()
        if self._tactile is not None:
            self._tactile.close(linger=0)
        if self._truth is not None:
            self._truth.close()


class _ProgramPlantEnv:
    """``PlantEnv`` over a built program env whose decimation is 1."""

    def __init__(self, env: Any, joint_targets: tuple[str, str]) -> None:
        # one plant step is one physics step: the cpp_seq gate and the episode lines' steps=
        if env.cfg.decimation != 1:
            raise ValueError(
                f"the plant env must run {ONE_PHYSICS_STEP}, not decimation {env.cfg.decimation}"
            )
        self._env = env
        graph = env.program.graph
        self._graph = graph
        self._targets = [(env.seeds[key], graph.ref(key)) for key in joint_targets]
        self._actions = torch.zeros(env.num_envs, env.cfg.action_space, device=env.device)

    def step(self) -> torch.Tensor:
        _, _, terminated, truncated, _ = self._env.step(self._actions)
        return terminated | truncated

    def read(self, key: str) -> torch.Tensor:
        if "." not in key:
            return self._graph.buffer(key)
        node, _, attr = key.rpartition(".")
        return getattr(self._graph.nodes[node], attr)

    def read_raw(self, key: str) -> torch.Tensor:
        return self._graph.buffer(key)

    def command(self, pos: torch.Tensor, vel: torch.Tensor) -> None:
        for (buffer, ref), value in zip(self._targets, (pos, vel), strict=True):
            buffer.copy_(value.reshape(buffer.shape))
            touch(ref)


def _plant_env(cfg: ProgramEnvCfg, seeds: dict[str, torch.Tensor]) -> Any:
    """The task's program env with ``seeds`` pinned on the sim inputs before its dry cycle,
    so the dry cycle and every step before the first command read them, never zeros."""
    from dextrah.envs.dex_program_env import DexProgramEnv

    class SimPlantEnv(DexProgramEnv):
        def __init__(self) -> None:
            self.seeds = seeds
            super().__init__(cfg=cfg, render_mode=None)

        def _dry_cycle(self) -> None:
            for key, value in self.seeds.items():
                pin(self.program.graph.ref(key), value)
            super()._dry_cycle()

    return SimPlantEnv()


def build_plant(
    setup: PlantSetup,
    shm_name: str,
    lockstep: str,
    *,
    bind_address: str,
    truth: tuple[int, float] | None,
) -> ProgramSimPlant:
    """Build the env, check it serves the plan, take its first step, create the regions and
    publish the boot state; the plant runs in the ``lockstep`` mode. ``truth`` is the object
    truth's port and rate.

    Raises:
        ValueError: the plan is stale against the running task (``check_plan_nominals``,
            ``check_plan_tactile``, ``verify_plan_digest``, ``verify_commanded_inputs``).
    """
    env = _plant_env(setup.cfg, setup.seeds)
    program = env.program
    for name, proc in setup.plan["processes"].items():
        if not proc["privileged"]:
            check_plan_nominals(program.deployment_plan, proc["frozen_nominals"], name)
    check_plan_tactile(program.deployment_plan, setup.plan)
    verify_plan_digest(setup.plan, plan_declaration_digest(program.graph, program.deployment_plan))
    verify_commanded_inputs(setup.plan, program.deployment_plan)
    env.reset()
    plant_env = _ProgramPlantEnv(env, setup.ports.joint_targets)
    # A simulator's first step can take seconds (Newton captures its solver's graph, and
    # compiles its kernels on a cold cache), which a robot reading the region would see as a
    # stalled clock. It is taken here, on the seeds, before any region exists, and the reset
    # after it is the state the plant boots from.
    plant_env.step()
    env.reset()
    # The first publish can bind sockets lazily; own every resource until it succeeds.
    with ExitStack() as cleanup:
        truth_stream = None
        if truth is not None:
            truth_stream = TruthStream(bind_address, *truth)
            cleanup.callback(truth_stream.close)
        # the robot writes joint targets of the region's width
        target = setup.seeds[setup.ports.joint_targets[0]]
        region = SimRobotSharedMemory(
            shm_name,
            num_joints=target.shape[-1],
            robot_type=setup.robot_type,
            joint_names=list(setup.profile.cfg.joint_names),
            episodic=True,
        )
        cleanup.callback(region.close)
        cameras = {}
        for port, spec in setup.ports.camera_specs.items():
            camera = SimCameraSharedMemory(
                region_name(shm_name, port), color_width=spec.shape[-2], color_height=spec.shape[-3]
            )
            cleanup.callback(camera.close)
            cameras[port] = camera
        streams = {}
        for port, spec in setup.ports.stream_specs.items():
            streams[port] = stream_region(shm_name, port, spec, create=True)
            cleanup.callback(streams[port].close)
        tactile = None
        if setup.tactile_port is not None:
            import zmq

            tactile = zmq.Context.instance().socket(zmq.PUSH)
            cleanup.callback(tactile.close, linger=0)
            tactile.setsockopt(zmq.SNDHWM, TACTILE_SNDHWM)
            tactile.connect(f"tcp://{bind_address}:{setup.tactile_port}")
        plant = ProgramSimPlant(
            plant_env,
            region,
            ports=setup.ports,
            cameras=cameras,
            streams=streams,
            tactile=tactile,
            truth=truth_stream,
            control_decimation=setup.control_decimation,
            lockstep=lockstep,
            stall_timeout_s=STALL_TIMEOUT_S,
            success=setup.success,
        )
        plant.publish()
        cleanup.pop_all()
    return plant


def read_tokens(path: str) -> list[str]:
    """The run's ``env_hydra_args.txt``: one token per non-blank line.

    Raises:
        FileNotFoundError: no file at ``path`` (a run without env overrides records an
            empty one).
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no env_hydra_args file at {path}: the plant builds the run's cfg")
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def stop_on_interrupt() -> threading.Event:
    """Make SIGINT set the returned flag, then raise ``KeyboardInterrupt`` as Python's default.

    Kit runs physics and rendering in its own callbacks, which print and swallow a
    ``KeyboardInterrupt`` raised inside them; a plant inside ``env.step`` — a free-running
    plant almost always is — would step on past the stop. The run loop checks the flag every
    physics step; the raise still ends a lockstep wait.
    """
    stopped = threading.Event()

    def interrupt(signum: int, frame: Any) -> None:
        stopped.set()
        signal.default_int_handler(signum, frame)

    signal.signal(signal.SIGINT, interrupt)
    return stopped


def kit_app() -> Any | None:
    """The Kit app this process runs, or None in a Kit-free one."""
    from isaaclab.utils import has_kit

    if not has_kit():
        return None
    import omni.kit.app

    return omni.kit.app.get_app()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", required=True, help="the program task id the run trained")
    parser.add_argument("--plan", required=True, help="the run's deployment_plan.json")
    parser.add_argument("--sidecar", required=True, help="the checkpoint's *_meta.pkl")
    parser.add_argument(
        "--checkpoint",
        help="the run's checkpoint, given with --policy_config; both are required when the task "
        "declares asset trees",
    )
    parser.add_argument(
        "--policy_config", help="the run's dex_rl_exp.yaml, given with --checkpoint"
    )
    parser.add_argument("--env_hydra_args", required=True, help="the run's env_hydra_args.txt")
    parser.add_argument("--shm_name", required=True, help="the robot region's name")
    parser.add_argument("--device", required=True, help="the sim device, e.g. cuda:0")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--lockstep",
        choices=LOCKSTEP_MODES,
        required=True,
        help="'off': free-run, adopting the newest command before any physics step; 'step': "
        "adopt, every decimation physics steps, the command computed from the state the robot "
        "read, waiting for it",
    )
    parser.add_argument(
        "--bind_address",
        required=True,
        help="the run's bind_address: the truth stream binds it; the robot process's TacMap and "
        "prediction ports are on it",
    )
    parser.add_argument("--tactile_port", type=int, help="the TacMap PUSH port (TacMap plans only)")
    parser.add_argument("--steps", type=int, help="physics steps to serve (default: until stopped)")
    parser.add_argument(
        "--num_episodes",
        type=int,
        help="counted episodes to serve, those begun after the robot's first adopted command "
        "(default: until stopped)",
    )
    parser.add_argument("--gui", action="store_true", help="open the Kit viewport on the plant")
    parser.add_argument("--truth_port", type=int, help="publish the object's pose for Viser")
    parser.add_argument("--truth_hz", type=float, help="the object truth's rate")
    args = parser.parse_args()
    if args.num_episodes is not None and args.num_episodes < 1:
        parser.error(f"--num_episodes must be positive, got {args.num_episodes}")
    plan = load_plan(args.plan)
    ports = plant_ports(plan)
    if (args.truth_port is None) != (args.truth_hz is None):
        parser.error("--truth_port and --truth_hz go together")
    if args.truth_hz is not None:
        from dextrah.deployment.viser_streams import PublishRateGate

        try:
            PublishRateGate.validate_rate(args.truth_hz)
        except ValueError as exc:
            parser.error(f"--truth_hz: {exc}")
    if args.truth_port is not None and not serves_object_pose(plan):
        parser.error(
            f"--truth_port reads the object pose; the plan's sim process has no "
            f"{NODE.OBJECT_STATE!r} node"
        )

    # Kit starts here, in the process a plant that needs it re-execs into (``launch`` below),
    # ahead of the cfg's imports of the pip OpenUSD library; a Kit-free plant starts none.
    runtime = SimulationRuntime()
    # Kit's extension load can rewrite sys.path: re-assert it.
    for path in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        if path and path not in sys.path:
            sys.path.append(path)
    plant = None
    # Kit's fast shutdown ends the process as the runtime closes, before an exception
    # propagates: the runtime passes the block's status to it.
    with runtime:
        try:
            setup = plant_setup(
                args.task,
                args.plan,
                args.sidecar,
                read_tokens(args.env_hydra_args),
                args.device,
                args.seed,
                args.tactile_port,
                checkpoint=args.checkpoint,
                policy_config=args.policy_config,
            )
            if args.gui and setup.cfg.renderer_cfg.renderer_type == "ovrtx":
                raise ValueError(
                    "--gui opens the Kit viewport, and the run's renderer, ovrtx, cannot share a "
                    "process with Kit"
                )
            # an explicit Kit visualizer is the GUI (IsaacLab resolves it to a non-headless app)
            kit = {"visualizer": "kit"} if args.gui else {"headless": True}
            runtime.launch(
                setup.cfg,
                argparse.Namespace(enable_cameras=bool(ports.cameras), device=args.device, **kit),
            )
            stopped = stop_on_interrupt()  # after Kit, which installs its own SIGINT handler
            app = kit_app()
            if args.gui:
                from isaaclab.app.settings_manager import get_settings_manager

                if not get_settings_manager().get("/isaaclab/has_gui"):
                    # HEADLESS=1 in the environment wins over the Kit visualizer
                    raise RuntimeError("--gui: IsaacLab resolved the app headless; unset HEADLESS")
            plant = build_plant(
                setup,
                args.shm_name,
                args.lockstep,
                bind_address=args.bind_address,
                truth=None if args.truth_port is None else (args.truth_port, args.truth_hz),
            )
            adoption = (
                "free-running, adopting the newest command before any physics step"
                if args.lockstep == "off"
                else f"lockstep, adopting every {setup.control_decimation} physics steps"
            )
            # the boot state is out: a robot may attach (scripts wait for this line)
            print(
                f"{READY_MARKER} {args.task} on {args.shm_name}: {adoption}, ADR "
                f"{setup.adr_level}, cameras {sorted(ports.cameras)}, TacMap {setup.tactile_port}",
                flush=True,
            )
            plant.run(
                lambda steps: (
                    stopped.is_set()
                    # Kit stops running when the --gui window closes (or Kit shuts down
                    # headless): end the run with its counts rather than serve on without the app
                    or (app is not None and not app.is_running())
                    or (args.steps is not None and steps >= args.steps)
                    or (
                        args.num_episodes is not None and plant.counts.episodes >= args.num_episodes
                    )
                )
            )
        except KeyboardInterrupt:
            pass  # the operator's (or the smoke's) stop: report and shut down below
        except BaseException:
            traceback.print_exc()
            raise
        finally:
            if plant is not None:
                print(f"{COUNTS_MARKER} {json.dumps(dataclasses.asdict(plant.counts))}", flush=True)
                plant.close()


if __name__ == "__main__":
    main()
