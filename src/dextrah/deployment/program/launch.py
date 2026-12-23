"""A program run's launch: the refusals, the cell, the process commands and the robot process.

``dextrah.deployment.launch`` resolves the run; one that carries a deployment plan comes
here. ``program_refusals`` names every deploy-yaml block and launcher flag a program run
does not honour; ``launch_transport`` holds the yaml's robot cell against the plan, binds
its cameras by cell camera key; ``BUILDERS`` translate the yaml, the resolved artifacts
and that transport into each process's argv — the program sim worker, the robot process and the Viser
observer (TacMap needs no process: the sim worker publishes it to the robot process's
port) — and ``processes`` names the ones the launcher spawns; ``main`` is
the robot process (``python -m dextrah.deployment.program.launch``): the run's scaffold,
the manifest's timing checked against it, the plan's robot processes built as one host
with its policy driver and device feeds, ticked episodically on the sim plant's clock,
with the Viser streams on its ``commands`` callback. Kit-free: the robot
machine runs it.
"""

from __future__ import annotations

import argparse
import dataclasses
import ipaddress
import json
import sys
import time
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from typing import TYPE_CHECKING, Any

from dextrah.deployment.camera_feeds import (
    bind_zmq_cameras,
    camera_binding_args,
    camera_port_arg,
)
from dextrah.deployment.ports import (
    VISER_OPTIONAL_KEYS,
    VISER_PORT_KEYS,
    require_distinct_ports,
)
from dextrah.program.contract import PORT
from dextrah.robots import ROBOT_CELLS, robot_cell

if TYPE_CHECKING:
    import numpy as np
    import torch

    from dextrah.deployment.artifacts import ResolvedArtifacts
    from dextrah.deployment.camera_feeds import Clock
    from dextrah.deployment.cameras import DeployCamera
    from dextrah.deployment.manifest import DeploymentManifest
    from dextrah.deployment.program.host import Feed, ProgramRobotHost
    from dextrah.deployment.program.ports import PortSpec
    from dextrah.deployment.sim_shm import ShmClient
    from dextrah.robots.cell import RobotCellCfg

COUNTS_MARKER = "PROGRAM_ROBOT_COUNTS"
FEEDS_MARKER = "PROGRAM_ROBOT_FEEDS"
# The --loop_timing lines' label.
TIMING_LABEL = "robot-timing"

# The deploy-yaml keys a program run reads; every other key is refused by name.
PROGRAM_KEYS = (
    "wandb",
    "plant",
    "device",
    "robot_shm",
    "bind_address",
    "cameras",
    "cache_root",
    "tactile",
    "cell",
    "viser",
)
TACTILE_KEYS = ("port",)
_TACTILE = "tactile: {port: <port>}"
_KEY_REASONS = {
    "adr_custom_cfg_dict": "the plant and the host take the ADR level from the checkpoint sidecar",
    "foveated_supersampling": (
        "the run states whether its policy pools the foveated image it samples "
        "(env.foveated_camera.pool_enabled_deploy)"
    ),
    "node_config_overrides": "a program task's nodes are the plan's; an override voids its digest",
    "sim": "the sim worker's viewport is the launcher's --gui flag",
}
# What the deploy yaml's ``bind_address`` states.
BIND_ADDRESS_NEED = (
    "the IPv4 address of the interface the run's camera, TacMap and Viser sockets bind "
    "and its local processes dial (127.0.0.1 when every peer runs on this machine)"
)
# The Viser observer's scene draws the stereo pair at its fixed poses; a mounted camera has none.
VISER_CAMERAS = (PORT.IMG_LEFT_RAW, PORT.IMG_RIGHT_RAW)


def check_cell(plan: dict, name: str) -> RobotCellCfg:
    """The cell ``name``, once the plan's joints and tactile record match it.

    The cameras are checked separately by ``check_cameras``.

    Raises:
        ValueError: a name ``robot_cell`` refuses or a joint/tactile mismatch,
            naming the plan's side and the cell's.
    """
    from dextrah.deployment.program.sim_worker import plant_ports

    cell = robot_cell(name)
    ports = plant_ports(plan)
    mismatches = []
    plan_joints = ports.seeds[ports.joint_targets[0]].shape[-1]
    cell_joints = len(cell.profile_cfg.joint_names)
    if plan_joints != cell_joints:
        mismatches.append(
            f"joints: the plan commands {plan_joints}; the cell's profile {cell.profile_cfg.name!r} has {cell_joints}"
        )
    mismatches.extend(check_tactile(plan, cell))
    if mismatches:
        raise ValueError(f"cell {name!r} does not match the plan:\n  " + "\n  ".join(mismatches))
    return cell


def check_tactile(plan: dict[str, Any], cell: RobotCellCfg) -> list[str]:
    """Return tactile record/cell mismatches, naming each field and both values.

    The schema has already checked the record against the port's shape and dtype.
    A camera-only plan has no tactile record and imposes no tactile rig requirement.
    """
    from dextrah.robots.cell import active_hand

    if "tactile_record" not in plan:
        return []
    record = plan["tactile_record"]
    rig = active_hand(cell.profile_cfg).tactile
    if rig is None:
        return ["tactile: the plan streams TacMap; the cell's hand has no tactile rig"]
    mismatches = []
    for field, cell_value in (
        ("finger_order", list(rig.finger_order)),
        ("driver_finger_order", list(rig.driver_finger_order)),
        ("anchor_link_names", list(rig.anchor_link_names)),
        ("blur", rig.blur),
    ):
        if record[field] != cell_value:
            mismatches.append(
                f"tactile.{field}: the plan records {record[field]!r}; the cell has {cell_value!r}"
            )
    return mismatches


def check_cameras(plan: dict, name: str) -> tuple[DeployCamera, ...]:
    """The plan's deploy cameras held against the cell ``name`` (``cameras.program_cameras``).

    A plan records each camera's calibration and cell camera key; each record must
    identify exactly that one cell camera and agree with its measured ``K``.

    Raises:
        ValueError: a name ``robot_cell`` refuses or a record the cell disagrees with.
    """
    from dextrah.deployment.cameras import program_cameras

    return program_cameras(plan, robot_cell(name))


def processes(cfg: Mapping[str, Any]) -> tuple[str, ...]:
    """The processes a program run has, in spawn order: the sim worker, the robot process
    and the Viser observer when the yaml declares one."""
    return ("sim", "robot", *(("viser",) if "viser" in cfg else ()))


_PROCESS_NEEDS = {
    "viser": "a viser: block",
}


def _one_interface_ipv4(address: str) -> bool:
    """Whether ``address`` is one interface's IPv4 address, the one form ZeroMQ both binds and
    dials as ``tcp://address:port``: it binds an interface name or ``*`` that no dial reaches,
    and ``0.0.0.0`` binds every interface."""
    try:
        return not ipaddress.IPv4Address(address).is_unspecified
    except ipaddress.AddressValueError:
        return False


def program_refusals(cfg: Mapping[str, Any], args: argparse.Namespace, plan: dict) -> None:
    """Refuse every deploy-yaml block and launcher flag a program run does not honour.

    The yaml keeps the machine facts (``PROGRAM_KEYS``); ``bind_address`` is always required:
    the interface every socket of the run binds, and the address its local processes dial —
    never a default, so no socket listens on an interface the yaml does not name. ``tactile``
    (``port`` only, the legacy ``transport`` key refused) is required iff the plan streams
    TacMap — the robot process binds it, and the sim worker (two terminals under
    ``--process``) publishes to it. ``cameras`` is bound by cell camera key once the cell
    is known (``launch_transport``). ``cell`` (one of ``ROBOT_CELLS``) is required with
    ZMQ cameras or ``viser``; ``viser`` needs a plan whose cameras are the stereo pair
    (``VISER_CAMERAS``). The robot process boots the plan's policy source, so the plan
    must have one. A speed the robot runs at
    from the plan (a robot process's frozen ``arm_speed_scale`` / ``hand_speed_scale`` pinned
    from a plan nominal) lies within its declared training range, recorded with the plan
    in ``frozen_ranges``. A nominal speed without that range is refused.

    Raises:
        ValueError: one message listing every refused item, each with its reason.
    """
    from dextrah.deployment.program.ports import is_sourced
    from dextrah.deployment.program.scaffold import nominal_speed_refusals
    from dextrah.deployment.program.sim_worker import plant_ports
    from dextrah.program.contract import SOURCE

    ports = plant_ports(plan)
    refused = [
        f"{key}: {_KEY_REASONS.get(key, 'not a program-run key')}"
        for key in cfg
        if key not in PROGRAM_KEYS
    ]
    if (
        "bind_address" not in cfg
        or not isinstance(cfg["bind_address"], str)
        or cfg["bind_address"] in ("", "???")
    ):
        refused.append(f"bind_address: required — {BIND_ADDRESS_NEED}")
    elif not _one_interface_ipv4(cfg["bind_address"]):
        refused.append(
            f"bind_address: {cfg['bind_address']!r} is not one interface's IPv4 address; state "
            f"{BIND_ADDRESS_NEED}"
        )
    if "cell" in cfg:
        if cfg["cell"] not in ROBOT_CELLS:
            refused.append(
                f"cell: {cfg['cell']!r} is not a robot cell; the cells are {list(ROBOT_CELLS)}"
            )
    else:
        needs = [
            need
            for need, present in (
                ("ZMQ camera bindings", bool(cfg["cameras"])),
                ("viser", "viser" in cfg),
            )
            if present
        ]
        if needs:
            refused.append(
                f"cell: required with {', '.join(needs)} — the robot cell is a machine fact, "
                f"one of {list(ROBOT_CELLS)}, never a default"
            )
    if "viser" in cfg and set(ports.cameras) != set(VISER_CAMERAS):
        refused.append(
            f"viser: the Viser observer draws the stereo pair {list(VISER_CAMERAS)} at their "
            f"fixed poses; the plan streams {list(ports.cameras)} — a mounted camera's view is a "
            "deployment follow-up"
        )
    streams_tacmap = ports.tactile is not None
    if "tactile" in cfg:
        tactile = cfg["tactile"]
        if not isinstance(tactile, Mapping):
            refused.append(f"tactile: {tactile!r} is not a mapping; a program run reads {_TACTILE}")
        else:
            refused += [
                f"tactile.{key}: a program run reads only tactile.{' and tactile.'.join(TACTILE_KEYS)}"
                for key in tactile
                if key not in TACTILE_KEYS
            ]
        if not streams_tacmap:
            refused.append("tactile: the plan streams no TacMap")
    elif streams_tacmap:
        refused.append(
            f"tactile: the plan streams TacMap; declare {_TACTILE} — the sim and robot processes must agree on one port"
        )
    sources = {
        source
        for proc in plan["processes"].values()
        if not proc["privileged"]
        for entry in proc["inputs"].values()
        if is_sourced(entry)
        for source in entry["sources"]
    }
    if SOURCE.POLICY not in sources:
        refused.append(
            f"plan: the robot process boots the policy, and the plan's Sourced ports declare "
            f"no {SOURCE.POLICY!r} source (theirs: {sorted(sources)})"
        )
    refused += nominal_speed_refusals(plan)
    if args.num_episodes is not None and args.process not in (None, "sim"):
        refused.append(
            f"--num_episodes with --process {args.process}: the sim worker counts the episodes and "
            "stops on them; give it to --process sim. Only a full launch ends the other processes "
            f"with the plant: --process {args.process} runs until stopped"
        )
    if args.process is not None and args.process not in processes(cfg):
        refused.append(f"--process {args.process}: needs {_PROCESS_NEEDS[args.process]}")
    refused += loop_timing_refusals(args.loop_timing, args.process)
    refused += sim_view_refusals(cfg, args, plan)
    if refused:
        raise ValueError(
            "[launch] a program run (the run carries deployment_plan.json) refuses:\n  "
            + "\n  ".join(refused)
        )


def loop_timing_refusals(loop_timing: int | None, process: str | None) -> list[str]:
    """Require a positive timing window and a launch that includes the robot process."""
    if loop_timing is None:
        return []
    # Keep the tensor-backed runtime utility off the ordinary argument-parsing path.
    from dextrah.deployment.utils import LoopTimer

    refused = []
    try:
        LoopTimer.validate_window(loop_timing)
    except ValueError as exc:
        refused.append(f"--loop_timing: {exc}")
    if process not in (None, "robot"):
        refused.append(
            f"--loop_timing: a robot-process flag; --process {process} runs no robot process"
        )
    return refused


def sim_view_refusals(cfg: Mapping[str, Any], args: argparse.Namespace, plan: dict) -> list[str]:
    """The sim plant's operator views (``--gui``, ``viser.truth_port``): each needs the sim
    worker in the launch, the truth the object pose in the plan's sim process."""
    from dextrah.deployment.program.sim_worker import serves_object_pose

    refused = []
    if args.gui and args.process not in (None, "sim"):
        refused.append(f"--gui: a sim-worker flag; --process {args.process} runs no sim worker")
    if "viser" in cfg and "truth_port" in cfg["viser"] and not serves_object_pose(plan):
        refused.append("viser.truth_port: the plan's sim process computes no object pose")
    return refused


@dataclasses.dataclass(frozen=True)
class Transport:
    """One launch's device-stream transport, handed to every process builder.

    Attributes:
        tactile_port: the TacMap port, or None when the plan streams no TacMap.
        camera_ports: each cell camera key's ZMQ TCP port in plan order; empty for the sim
            plant's SHM regions (``cameras: {}``).
    """

    tactile_port: int | None
    camera_ports: Mapping[str, int]


def launch_transport(cfg: Mapping[str, Any], plan: dict, tactile_port: int | None) -> Transport:
    """Check that the services' ports are distinct and the cell, and bind its camera keys,
    before spawning any process."""
    from dextrah.deployment.cameras import bind_yaml_cameras

    reserved = reserved_ports(cfg, tactile_port)
    require_distinct_ports(reserved, context="[launch]")
    if "cell" not in cfg:
        return Transport(tactile_port, {})
    cell = check_cell(plan, cfg["cell"])
    cameras = check_cameras(plan, cfg["cell"])
    bound = bind_yaml_cameras(
        cfg["cameras"],
        cameras,
        cfg["cell"],
        cell,
        reserved=reserved,
    )
    return Transport(
        tactile_port,
        {camera.cell_camera: bound[camera.port] for camera in cameras if camera.port in bound},
    )


def reserved_ports(cfg: Mapping[str, Any], tactile_port: int | None) -> dict[str, int]:
    """Every TCP port the launch's other services bind, by yaml key, which no camera may
    take."""
    reserved = {} if tactile_port is None else {"tactile.port": tactile_port}
    if "viser" in cfg:
        viser = cfg["viser"]
        reserved |= {
            f"viser.{key}": viser[key]
            for key in VISER_PORT_KEYS + VISER_OPTIONAL_KEYS
            if key in viser
        }
    return reserved


def build_sim_cmd(
    cfg: Mapping[str, Any],
    resolved: ResolvedArtifacts,
    args: argparse.Namespace,
    transport: Transport,
) -> list[str]:
    """The program sim worker's argv; ``--seed`` overrides the run's recorded seed, and
    ``--num_episodes`` stops the plant after that many counted episodes, which ends a full
    launch."""
    from dextrah.deployment.artifacts import recorded_training_seed

    seed = args.seed if args.seed is not None else recorded_training_seed(resolved)
    cmd = [
        sys.executable,
        "-m",
        "dextrah.deployment.program.sim_worker",
        *_run_args(cfg, resolved),
        "--seed",
        str(seed),
        "--lockstep",
        args.lockstep,
        "--bind_address",
        cfg["bind_address"],
    ]
    if transport.tactile_port is not None:
        cmd += ["--tactile_port", str(transport.tactile_port)]
    if args.num_episodes is not None:
        cmd += ["--num_episodes", str(args.num_episodes)]
    if args.gui:
        cmd.append("--gui")
    if "viser" in cfg and "truth_port" in cfg["viser"]:
        viser = cfg["viser"]
        cmd += ["--truth_port", str(viser["truth_port"]), "--truth_hz", str(viser["publish_hz"])]
    return cmd


def build_robot_cmd(
    cfg: Mapping[str, Any],
    resolved: ResolvedArtifacts,
    args: argparse.Namespace,
    transport: Transport,
) -> list[str]:
    """The robot process argv: one ``--camera_port cell_key=tcp`` per bound camera."""
    cmd = [
        sys.executable,
        "-m",
        "dextrah.deployment.program.launch",
        *_run_args(cfg, resolved),
        "--manifest",
        resolved.deployment_manifest,
        "--bind_address",
        cfg["bind_address"],
    ]
    if args.mock:
        cmd.append("--mock")
    if transport.tactile_port is not None:
        cmd += ["--tactile_port", str(transport.tactile_port)]
    for cell_camera, tcp in transport.camera_ports.items():
        cmd += ["--camera_port", f"{cell_camera}={tcp}"]
    if "viser" in cfg:
        viser = cfg["viser"]
        cmd += [
            "--viser_policy_port",
            str(viser["policy_port"]),
            "--viser_collision_port",
            str(viser["collision_port"]),
            "--viser_publish_hz",
            str(viser["publish_hz"]),
        ]
    if args.num_ticks is not None:
        cmd += ["--num_ticks", str(args.num_ticks)]
    if args.loop_timing is not None:
        cmd += ["--loop_timing", str(args.loop_timing)]
    return cmd


def build_viser_cmd(
    cfg: Mapping[str, Any],
    resolved: ResolvedArtifacts,
    args: argparse.Namespace,
    transport: Transport,
) -> list[str]:
    """The Viser observer's argv: the scene from the plan, the cell and the run's task build
    (the task and env args the robot process gets), the streams from the viser block."""
    viser = cfg["viser"]
    cmd = [
        sys.executable,
        "-m",
        "dextrah.deployment.play_viser",
        "--checkpoint",
        resolved.checkpoint,
        "--policy_config",
        resolved.agent_cfg_path,
        "--plan",
        resolved.deployment_plan,
        "--cell",
        cfg["cell"],
        "--task",
        resolved.task,
        "--env_hydra_args",
        resolved.env_hydra_args_path,
        "--robot_host",
        cfg["bind_address"],
        "--policy_port",
        str(viser["policy_port"]),
        "--collision_port",
        str(viser["collision_port"]),
        "--viser_host",
        str(viser["host"]),
        "--viser_port",
        str(viser["port"]),
    ]
    if "truth_port" in viser:
        cmd += ["--truth_port", str(viser["truth_port"])]
    return cmd


# every process of ``processes``, by name: (cfg, resolved, launcher args, transport) -> argv
BUILDERS: dict[str, Callable[..., list[str]]] = {
    "sim": build_sim_cmd,
    "robot": build_robot_cmd,
    "viser": build_viser_cmd,
}


def _run_args(cfg: Mapping[str, Any], resolved: ResolvedArtifacts) -> list[str]:
    """The arguments both processes share: the run's task and artifacts, the region, the device."""
    return [
        "--task",
        resolved.task,
        "--checkpoint",
        resolved.checkpoint,
        "--policy_config",
        resolved.agent_cfg_path,
        "--plan",
        resolved.deployment_plan,
        "--sidecar",
        resolved.checkpoint_metadata,
        "--env_hydra_args",
        resolved.env_hydra_args_path,
        "--shm_name",
        cfg["robot_shm"],
        "--device",
        cfg["device"],
    ]


class MockDriver:
    """A capture-safe zero-action driver; the host still runs its complete fabric."""

    def __init__(self, spec: PortSpec, device: str) -> None:
        import torch

        self.action = torch.zeros(spec.shape, dtype=spec.dtype, device=device)

    has_pred_obj = False
    action_chunk_size = 1

    @property
    def pred_obj(self) -> torch.Tensor:
        raise RuntimeError("the mock driver runs no policy: it has no object-position prediction")

    def forward(self, policy_obs: dict[str, torch.Tensor], chunk_step: int = 0) -> torch.Tensor:
        if chunk_step != 0:
            raise ValueError(f"Mock policies require chunk_step=0, got {chunk_step}.")
        return self.action

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self.action.zero_()

    def validate_capture_state_storage(self, policy_obs: dict[str, torch.Tensor]) -> None:
        """This driver has no recurrent state or observation-dependent storage."""


def bind_feeds(
    plan: dict,
    shm_name: str,
    tactile_port: int | None,
    camera_ports: Mapping[str, int] | None,
    *,
    bind_address: str,
    clock: Clock,
) -> tuple[Feed, ...]:
    """One feed per device source of the plan other than the joints: one per declared camera
    pair (``PlantPorts.camera_pairs``, both eyes staged together), one per other camera,
    the TacMap stream on ``tactile_port`` (on the camera wire, under the same stamp-domain
    guard; its maps arrive in the record's ``driver_finger_order`` and are matched by name
    into ``finger_order``), and one per other device stream, read from the sim plant's
    stream region ``region_name(shm_name, port)``.

    Without ``camera_ports`` each camera reads its SHM region ``region_name(shm_name, port)``
    (attached on its first poll), a pair's two regions under one monotonic-to-wall offset.
    With them each cell camera key binds its own ZMQ port on the two-part camera wire. Every
    ZMQ feed binds ``bind_address``.
    ``clock`` is the wall clock of every camera's stamp-domain guard (production
    ``time.time_ns``).

    Raises:
        ValueError: a TacMap port without a TacMap stream in the plan, or the reverse;
            ZMQ camera keys that are not exactly the plan's cell cameras.
    """
    from dextrah.deployment.camera_feeds import ShmCameraFeed, shm_pair
    from dextrah.deployment.program.feeds import (
        ShmStreamFeed,
        tactile_feed,
    )
    from dextrah.deployment.program.ports import input_specs
    from dextrah.deployment.program.sim_worker import plant_ports, region_name
    from dextrah.program.contract import PROCESS

    ports = plant_ports(plan)
    specs = ports.camera_specs
    if (tactile_port is None) != (ports.tactile is None):
        raise ValueError(
            f"a TacMap port is given iff the plan streams TacMap: port {tactile_port!r}, stream {ports.tactile!r}"
        )
    if camera_ports is None:
        tcp_by_plan_port = None
    else:
        keys = {port: plan["camera_records"][port]["cell_camera"] for port in specs}
        if set(camera_ports) != set(keys.values()):
            raise ValueError(
                f"the ZMQ camera keys {sorted(camera_ports)} are not the plan's cell cameras {sorted(keys.values())}"
            )
        tcp_by_plan_port = {port: camera_ports[key] for port, key in keys.items()}
    feeds: list[Feed] = []
    try:
        if tcp_by_plan_port is None:
            paired = {port for pair in ports.camera_pairs for port in pair}
            for pair in ports.camera_pairs:
                pair_specs = (specs[pair[0]], specs[pair[1]])
                regions = (region_name(shm_name, pair[0]), region_name(shm_name, pair[1]))
                feeds.append(shm_pair(pair, regions, pair_specs, clock))
            for port, spec in specs.items():
                if port in paired:
                    continue
                camera = ShmCameraFeed(port, region_name(shm_name, port), spec, clock)
                feeds.append(camera)
        else:
            feeds.extend(
                bind_zmq_cameras(
                    specs,
                    ports.camera_pairs,
                    tcp_by_plan_port,
                    address=bind_address,
                    clock=clock,
                )
            )
        if tactile_port is not None:
            spec = input_specs(plan, PROCESS.POLICY)[PORT.TACTILE_DEFORM_RAW]
            feeds.append(
                tactile_feed(
                    PORT.TACTILE_DEFORM_RAW,
                    tactile_port,
                    spec,
                    ports.tactile_driver_order,
                    clock,
                    address=bind_address,
                )
            )
        for port, spec in ports.stream_specs.items():
            feeds.append(ShmStreamFeed(port, shm_name, spec, clock))
    except BaseException:
        for feed in feeds:
            feed.close()
        raise
    return tuple(feeds)


def check_timing(manifest: DeploymentManifest, cfg: Any, manifest_path: str) -> None:
    """The run's manifest must carry the scaffold's own physics step and decimation.

    Raises:
        ValueError: either differs, naming both pairs.
    """
    if (manifest.physics_dt, manifest.env_decimation) != (cfg.sim.dt, cfg.decimation):
        raise ValueError(
            f"{manifest_path} records physics_dt={manifest.physics_dt!r}, "
            f"env_decimation={manifest.env_decimation!r}; the scaffold of the run's task and "
            f"env args runs sim.dt={cfg.sim.dt!r}, decimation={cfg.decimation!r} — the plan "
            f"was not exported by this code"
        )


@dataclasses.dataclass
class RobotCounts:
    """What the robot did: control ticks completed, reset events read after its first read."""

    ticks: int = 0
    resets: int = 0


class _CountedPlant:
    """The attached client, counting the reset events the loop reads.

    The plant free-runs until the robot's first command, so its reset sequence may have
    advanced before the robot attached: the first read is the baseline, not an event.
    """

    def __init__(self, client: ShmClient, counts: RobotCounts) -> None:
        self.client = client
        self.counts = counts
        self._reset_seq: int | None = None

    @property
    def cpp_seq(self) -> int:
        return self.client.cpp_seq

    def read_state_episodic(self) -> tuple[np.ndarray, np.ndarray, int, int, int, int]:
        state = self.client.read_state_episodic()
        reset_seq = state[3]
        if self._reset_seq is not None and reset_seq > self._reset_seq:
            self.counts.resets += 1
        self._reset_seq = reset_seq
        return state

    def write_cmd_position(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        *,
        rate_hz: float,
        cmd_reset_seq: int,
        cmd_read_seq: int,
    ) -> None:
        self.client.write_cmd_position(
            pos, vel, rate_hz=rate_hz, cmd_reset_seq=cmd_reset_seq, cmd_read_seq=cmd_read_seq
        )


class ViserStreams:
    """The Viser observer's two streams, off the host's last wave.

    The policy frame (``pack_policy_viser_frame``: the staged joints, a preview of each of
    the plan's two cameras, the driver's prediction when it has the head, the staged TacMap
    bytes) and the program fabric's collision state (``pack_collision_debug_frame``; its
    camera boxes sit at their nominal poses, the world the fabric was built with), both
    latest-wins at ``publish_hz``. ``publish`` is called from ``robot_loop.run``'s
    ``commands`` callback, so a frame shows the previous tick's outputs with this tick's
    joints. A preview is the camera's latest staged raw frame (likewise the previous
    tick's: ``commands`` runs before the tick stages its cameras) through its stream's
    own policy conversion (``ImagePreprocNode.policy_image``: the policy image, flipped
    as the stream's mounting says), computed at publish: the loop stages every frame in
    every mode, so the panels are live before any policy mode; ``policy_active`` says
    whether the prediction is current.
    """

    def __init__(
        self,
        host: ProgramRobotHost,
        *,
        bind_address: str,
        policy_port: int,
        collision_port: int,
        publish_hz: float,
    ) -> None:
        """Bind both streams on ``bind_address``; a failed bind closes what was bound.

        Raises:
            ValueError: the plan streams other than two cameras, or their frames differ in
                shape — the observer frame packs their previews as one ``(2, 3, H, W)``.
        """
        import torch
        from dex_tensors.network_transport import (
            NetworkTensorBuffer,
            ZeroMQPubSender,
            ZeroMQTransport,
        )

        from dextrah.deployment.program.sim_worker import plant_ports
        from dextrah.deployment.viser_streams import PublishRateGate
        from dextrah.program.contract import (
            FabricHandle,
            ImageStreamHandle,
            camera_stream,
        )

        cameras = list(plant_ports(host.plan).cameras)
        if len(cameras) != 2:
            raise ValueError(
                f"the Viser observer renders a two-camera policy; the plan streams {cameras}"
            )
        frames = [host.inputs[port] for port in cameras]
        if frames[0].shape != frames[1].shape:
            raise ValueError(
                f"the camera frames {cameras} are {[tuple(frame.shape) for frame in frames]}; "
                f"the observer frame packs their previews as one (2, 3, H, W)"
            )
        self._host = host
        # each camera's staged frame and its stream's policy conversion, in plan order
        self._previews = [
            (frame, ImageStreamHandle.resolve(host.program, camera_stream(port)).node)
            for port, frame in zip(cameras, frames)
        ]
        batch, height, width, channels = frames[0].shape
        self._q = host.inputs[PORT.Q]
        self._tactile = host.inputs.get(PORT.TACTILE_DEFORM_RAW)
        self._fabric = FabricHandle.resolve(host.program).node
        self._obstacles = {
            name: torch.tensor(spec["nominal_transform"], dtype=torch.float32).reshape(1, 7)
            for name, spec in (self._fabric.cfg.camera_collisions or {}).items()
        }
        spec: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
            "robot_q": (tuple(self._q.shape), torch.float32),
            "policy_stereo": ((2 * batch, channels, height, width), torch.float32),
            "iteration": ((1,), torch.int64),
            "policy_active": ((1,), torch.bool),
        }
        if host.driver.has_pred_obj:
            spec["prediction"] = ((self._q.shape[0], 3), torch.float32)
        if self._tactile is not None:
            spec["tactile"] = (tuple(self._tactile.shape), torch.uint8)
        self._gate = PublishRateGate(publish_hz)
        with ExitStack() as cleanup:
            self._policy_frame = NetworkTensorBuffer(
                tensor_name="viser_policy_frame",
                shape=(1,),
                dtype=torch.float32,
                is_producer=True,
                bind=True,
                host=bind_address,
                port=policy_port,
                is_dict=True,
                dict_spec=spec,
            )
            cleanup.callback(self._policy_frame.close)
            self._policy_frame.open()
            # the collision frame's row count is the fabric's, known only here: it goes out as
            # the transport's self-describing tensor message, not into a preallocated buffer
            self._transport = ZeroMQTransport()
            cleanup.callback(self._transport.close)
            self._collision = ZeroMQPubSender(bind_address, collision_port, self._transport.context)
            cleanup.callback(self._collision.close)
            self._collision.open()
            cleanup.pop_all()
        self._iteration = 0

    def publish(self) -> None:
        """Publish both frames when the rate gate is due."""
        import time

        import torch
        from dex_tensors.network_transport import serialize_tensor

        from dextrah.deployment.viser_streams import (
            pack_collision_debug_frame,
            pack_policy_viser_frame,
        )

        self._iteration += 1
        if not self._gate.ready():
            return
        host = self._host
        frame = pack_policy_viser_frame(
            self._q,
            torch.cat([node.policy_image(raw) for raw, node in self._previews], dim=0),
            host.driver.pred_obj if host.driver.has_pred_obj else None,
            self._tactile,
            num_joints=self._q.shape[-1],
            iteration=self._iteration,
            policy_active=host.modes[host.mode].runs_policy,
        )
        self._policy_frame.publish(frame, time.time())
        collision = pack_collision_debug_frame(self._fabric.collision_debug_state(self._obstacles))
        self._collision.send(serialize_tensor(collision, time.time()))

    def close(self) -> None:
        self._policy_frame.close()
        self._collision.close()
        self._transport.close()


def until(counts: RobotCounts, num_ticks: int | None) -> Callable[[int], bool]:
    """Stop after ``num_ticks`` ticks; else never."""

    def done(tick: int) -> bool:
        counts.ticks = tick
        return num_ticks is not None and tick >= num_ticks

    return done


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="The program robot process")
    parser.add_argument("--task", required=True, help="the program task id the run trained")
    parser.add_argument("--plan", required=True, help="the run's deployment_plan.json")
    parser.add_argument("--sidecar", required=True, help="the checkpoint's *_meta.pkl")
    parser.add_argument("--env_hydra_args", required=True, help="the run's env_hydra_args.txt")
    parser.add_argument("--manifest", required=True, help="the run's deployment_manifest.yaml")
    parser.add_argument("--shm_name", required=True, help="the robot region's name")
    parser.add_argument("--device", required=True, help="the robot device, e.g. cuda:0")
    parser.add_argument(
        "--bind_address",
        required=True,
        help="the interface every camera, TacMap and Viser socket binds (bind_address)",
    )
    parser.add_argument("--mock", action="store_true", help="zero actions, no policy")
    parser.add_argument("--checkpoint", help="the run's checkpoint (also pins assets with --mock)")
    parser.add_argument("--policy_config", help="the run's dex_rl_exp.yaml")
    parser.add_argument("--tactile_port", type=int, help="the TacMap PULL port (TacMap plans only)")
    parser.add_argument(
        "--camera_port",
        type=camera_port_arg,
        action="append",
        metavar="PORT=N",
        help="a cell camera's ZMQ PULL port, once per declared camera; without it each camera "
        "reads the sim plant's SHM region",
    )
    parser.add_argument("--viser_policy_port", type=int, help="the Viser policy-frame port")
    parser.add_argument("--viser_collision_port", type=int, help="the Viser collision port")
    parser.add_argument("--viser_publish_hz", type=float, help="the Viser streams' rate")
    parser.add_argument(
        "--loop_timing",
        type=int,
        metavar="TICKS",
        help="print the loop's per-section wall-clock means every TICKS ticks",
    )
    parser.add_argument("--num_ticks", type=int, help="stop after N control ticks")
    args = parser.parse_args(argv)
    _check_robot_args(parser, args)
    viser = (args.viser_policy_port, args.viser_collision_port, args.viser_publish_hz)
    if None in viser and viser != (None, None, None):
        parser.error(
            "--viser_policy_port, --viser_collision_port and --viser_publish_hz go together"
        )
    problems = loop_timing_refusals(args.loop_timing, "robot")
    if problems:
        parser.error("; ".join(problems))
    args.camera_ports = camera_binding_args(parser, args.camera_port, "camera_port")
    return args


def _check_robot_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """The robot process's cross-flag rules."""
    policy = (args.checkpoint is not None, args.policy_config is not None)
    if any(policy) and not all(policy):
        parser.error("--checkpoint and --policy_config must be given together")
    if not args.mock and not all(policy):
        parser.error("without --mock both --checkpoint and --policy_config are required")


def main(argv: list[str] | None = None) -> None:
    from dextrah.deployment.checkpoint_metadata import CheckpointMetadata
    from dextrah.deployment.manifest import DeploymentManifest
    from dextrah.deployment.play_robot import (
        POST_RESET_SENSOR_TIMEOUT_S,
        STALE_SENSOR_TIMEOUT_S,
        _open_shm,
        _wait_first_state,
    )
    from dextrah.deployment.policy_driver import DexRLPolicyDriver
    from dextrah.deployment.program import robot_loop
    from dextrah.deployment.program.host import ProgramRobotHost
    from dextrah.deployment.program.ports import input_specs
    from dextrah.deployment.program.scaffold import program_scaffold
    from dextrah.deployment.program.schema import commanded_statements, load_plan
    from dextrah.deployment.program.sim_worker import read_tokens
    from dextrah.deployment.utils import LoopTimer
    from dextrah.deployment.yaml_utils import load_yaml_config
    from dextrah.program.contract import PROCESS, SOURCE
    from dextrah.program.obs_layout import validate_observation_catalog

    args = parse_args(argv)
    from dextrah.deployment.artifacts import bind_deployment_trees

    meta = CheckpointMetadata.load(args.sidecar)
    validate_observation_catalog(meta.obs_contract, source=f"sidecar {args.sidecar}")
    bind_deployment_trees(args.task, args.checkpoint, args.policy_config, robot=True)
    env = program_scaffold(args.task, args.device, read_tokens(args.env_hydra_args))
    check_timing(DeploymentManifest.load(args.manifest), env.cfg, args.manifest)
    plan = load_plan(args.plan)
    action = input_specs(plan, PROCESS.POLICY)[PORT.POLICY_ACTIONS]
    if args.mock:

        def make_driver(policy_obs: dict[str, torch.Tensor]) -> MockDriver:
            return MockDriver(action, args.device)

    else:
        policy_cfg = load_yaml_config(args.policy_config)

        def make_driver(policy_obs: dict[str, torch.Tensor]) -> DexRLPolicyDriver:
            return DexRLPolicyDriver(
                policy_obs,
                action.shape[-1],
                policy_cfg,
                args.checkpoint,
                args.device,
                env_stated=commanded_statements(plan),
            )

    feeds = bind_feeds(
        plan,
        args.shm_name,
        args.tactile_port,
        args.camera_ports,
        bind_address=args.bind_address,
        clock=time.time_ns,
    )
    viser = None
    client = None
    counts = None
    try:
        host = ProgramRobotHost(
            args.plan,
            env,
            meta=meta,
            sidecar=args.sidecar,
            make_driver=make_driver,
            feeds=feeds,
            # the policy drives from the first tick
            boot=SOURCE.POLICY,
        )
        print(f"[robot] boots in {host.mode!r}", flush=True)
        if args.viser_policy_port is not None:
            viser = ViserStreams(
                host,
                bind_address=args.bind_address,
                policy_port=args.viser_policy_port,
                collision_port=args.viser_collision_port,
                publish_hz=args.viser_publish_hz,
            )

        def commands() -> None:
            if viser is not None:
                viser.publish()

        client = _open_shm(args.shm_name, host.inputs[PORT.Q].shape[-1])
        # the plant's first state is out only after it created every camera region
        _wait_first_state(client)
        counts = RobotCounts()
        robot_loop.run(
            host,
            _CountedPlant(client, counts),
            # the sim worker owns the episode stop: it alone counts the policy's episodes
            until=until(counts, args.num_ticks),
            episodic=True,
            # cpp_seq counts the sim's physics steps
            seq_per_tick=env.cfg.decimation,
            # one freshness budget, held for every feed
            feed_stale_s=STALE_SENSOR_TIMEOUT_S,
            # a sim worker descheduled on a loaded host is reported and waited for
            gate_stall_fatal=False,
            reset_feed_timeout_s=POST_RESET_SENSOR_TIMEOUT_S,
            commands=commands,
            timer=None if args.loop_timing is None else LoopTimer(args.loop_timing, TIMING_LABEL),
        )
    except KeyboardInterrupt:
        pass  # the launcher's (or the operator's) stop: report and shut down below
    finally:
        if counts is not None:
            print(f"{COUNTS_MARKER} {json.dumps(dataclasses.asdict(counts))}", flush=True)
            report = {
                port: {"frames": feed.frames, "last_stamp_ns": feed.last_stamp_ns}
                for feed in feeds
                for port in feed.ports
            }
            print(f"{FEEDS_MARKER} {json.dumps(report)}", flush=True)
        if client is not None:
            client.close()
        if viser is not None:
            viser.close()
        for feed in feeds:
            feed.close()


if __name__ == "__main__":
    main()
