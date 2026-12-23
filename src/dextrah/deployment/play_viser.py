"""Browser-based robot deployment visualization with Viser.

The viewer is an observer only: every input is a latest-wins PUB/SUB stream,
so connecting, disconnecting, or rendering slowly cannot block control.

It takes the run's ``--plan --cell`` and the same ``--task --env_hydra_args``
artifacts as its robot process.
"""

from __future__ import annotations

import argparse
import os
import time
from typing import TYPE_CHECKING, Any, Protocol

# Viser performs many tiny FK/image operations. Letting BLAS or OpenMP fan
# those out across every host core severely starves Isaac Sim when both run on
# one workstation. Set these before importing torch/numpy-backed scene code;
# explicit user settings still win.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import torch

from dextrah.deployment.viser_scene import (
    RobotViserScene,
    policy_camera_poses_from_collision_specs,
)
from dextrah.deployment.viser_streams import (
    TRUTH_FRAME,
    TRUTH_FRAME_SPEC,
    unpack_collision_debug_frame,
)
from dextrah.fabric.world import (
    FabricWorld,
    build_fabric_world,
    validate_camera_collision_specs,
)
from dextrah.robots.base import RobotProfile

if TYPE_CHECKING:
    from dextrah.nodes.fabric import FabricNodeCfg as ProgramFabricNodeCfg


class _PolicyFrameScene(Protocol):
    def update_deployment_policy_frame(
        self,
        *,
        robot_q: torch.Tensor,
        policy_stereo: torch.Tensor,
        prediction: torch.Tensor | None,
        tactile: torch.Tensor | None,
    ) -> None: ...


class _TruthScene(Protocol):
    def update_truth(self, position: torch.Tensor, rotation_xyzw: torch.Tensor) -> None: ...


def _load_plan_scene(
    plan_path: str,
    cell_name: str,
    task: str,
    env_hydra_args_path: str,
) -> tuple[
    RobotProfile,
    ProgramFabricNodeCfg,
    FabricWorld,
    tuple[str, ...],
    dict[str, tuple[float, ...]],
    str,
    tuple[int, int],
    tuple[int, int, int, int] | None,
    tuple[str, ...] | None,
]:
    """Read the scene from the plan, cell and the run's recorded task configuration."""
    from dex_tensors.engine import DeployBuild

    from dextrah.deployment.checkpoint_metadata import plan_declaration_digest
    from dextrah.deployment.program.launch import check_cameras, check_cell
    from dextrah.deployment.program.ports import input_specs
    from dextrah.deployment.program.scaffold import check_plan_nominals, program_scaffold
    from dextrah.deployment.program.schema import (
        load_plan,
        verify_commanded_inputs,
        verify_plan_digest,
    )
    from dextrah.deployment.program.sim_worker import read_tokens
    from dextrah.program.contract import PORT, PROCESS, FabricHandle, ImageStreamHandle
    from dextrah.robots.cell import active_hand

    plan = load_plan(plan_path)
    cell = check_cell(plan, cell_name)
    env = program_scaffold(task, "cpu", read_tokens(env_hydra_args_path))
    # Check the recorded cameras against the cell, as the launcher does.
    check_cameras(plan, cell_name)
    procs = {name: proc for name, proc in plan["processes"].items() if not proc["privileged"]}
    members = {member for proc in procs.values() for member in proc["members"]}
    env.cfg.deploy_build = DeployBuild("+".join(procs), members)
    program = env.cfg.build_program(env)
    for name, proc in procs.items():
        check_plan_nominals(program.deployment_plan, proc["frozen_nominals"], name)
    verify_plan_digest(plan, plan_declaration_digest(program.graph, program.deployment_plan))
    verify_commanded_inputs(plan, program.deployment_plan)
    fabric_cfg = FabricHandle.resolve(program).node.cfg
    nominals = plan["processes"][PROCESS.FABRIC]["frozen_nominals"]
    table_transforms = torch.tensor(nominals[PORT.TABLE_TRANSFORMS], dtype=torch.float32)
    env_origins = torch.tensor(nominals[PORT.ENV_ORIGINS], dtype=torch.float32)
    camera_collisions = validate_camera_collision_specs(fabric_cfg.camera_collisions)
    world = build_fabric_world(
        world_name=fabric_cfg.world_name,
        table_transforms=table_transforms,
        env_origins=env_origins,
        robot_base_pos=tuple(env.profile.cfg.robot_base_pos),
        table_height_delta=float(fabric_cfg.table_height_delta),
        camera_collisions=camera_collisions,
    )
    flipped = [
        name
        for name in env.cfg.cameras
        if ImageStreamHandle.resolve(program, name).flip == "rotate180"
    ]
    if len(flipped) > 1 or any(name not in ("left", "right") for name in flipped):
        raise ValueError("the viser camera view supports one rotated fixed camera at most")
    camera_flip_side = flipped[0] if flipped else "none"
    policy_camera_poses = policy_camera_poses_from_collision_specs(
        camera_collisions, camera_flip_side
    )
    specs = input_specs(plan, PROCESS.POLICY)
    image_shape = specs[PORT.IMG_LEFT_RAW].shape[1:3]
    tactile_shape = None
    tactile_finger_names = None
    if PORT.TACTILE_DEFORM_RAW in specs:
        tactile_shape = specs[PORT.TACTILE_DEFORM_RAW].shape
        tactile_finger_names = tuple(active_hand(cell.profile_cfg).tactile.anchor_link_names)
    return (
        env.profile,
        fabric_cfg,
        world,
        tuple(sorted(camera_collisions)),
        policy_camera_poses,
        camera_flip_side,
        image_shape,
        tactile_shape,
        tactile_finger_names,
    )


def _policy_frame_spec(
    num_joints: int,
    image_shape: tuple[int, ...],
    tactile_shape: tuple[int, ...] | None,
) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Receive schema for the robot process's policy frame.

    The transport hands back a pre-allocated zero tensor for every schema entry
    whether or not the producer sent it, so the schema lists only what every
    policy publishes. ``prediction`` is cloned in on arrival for policies with an
    object-position head, which keeps ``"prediction" in frame`` meaningful.
    """
    spec: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
        "robot_q": ((1, num_joints), torch.float32),
        "policy_stereo": ((2, 3, *image_shape), torch.float32),
        "iteration": ((1,), torch.int64),
        "policy_active": ((1,), torch.bool),
    }
    if tactile_shape is not None:
        spec["tactile"] = (tactile_shape, torch.uint8)
    return spec


def _consume_policy_frame(
    buffer: Any,
    scene: _PolicyFrameScene,
) -> tuple[int, bool] | None:
    """Render one acquired policy frame and always release its buffer slot."""
    _, frame, _ = buffer.consumer_acquire(timeout=0.0)
    if frame is None:
        return None
    try:
        policy_active = bool(frame["policy_active"].item())
        scene.update_deployment_policy_frame(
            robot_q=frame["robot_q"],
            policy_stereo=frame["policy_stereo"],
            prediction=frame["prediction"] if policy_active and "prediction" in frame else None,
            tactile=frame["tactile"] if "tactile" in frame else None,
        )
        return int(frame["iteration"].item()), policy_active
    finally:
        buffer.consumer_release()


def _consume_truth_frame(buffer: Any, scene: _TruthScene) -> bool:
    """Render one acquired object-truth frame, if any, and always release its buffer slot."""
    _, frame, _ = buffer.consumer_acquire(timeout=0.0)
    if frame is None:
        return False
    try:
        scene.update_truth(frame["position"], frame["rotation_xyzw"])
        return True
    finally:
        buffer.consumer_release()


def main() -> None:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # Another import may already have initialized the inter-op pool.
        pass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, help="The program run's deployment_plan.json")
    parser.add_argument("--cell", required=True, help="The program run's robot cell")
    parser.add_argument("--checkpoint", help="The served run's asset pins")
    parser.add_argument("--policy_config", help="The served run's dex_rl_exp.yaml")
    parser.add_argument(
        "--task", required=True, help="The program task recorded in the resolved run"
    )
    parser.add_argument(
        "--env_hydra_args", required=True, help="The run's recorded env_hydra_args.txt"
    )
    parser.add_argument("--robot_host", required=True, help="The deploy yaml's bind_address.")
    parser.add_argument("--policy_port", type=int, default=5590)
    parser.add_argument("--collision_port", type=int, default=5593)
    parser.add_argument("--viser_host", default="0.0.0.0")
    parser.add_argument("--viser_port", type=int, default=8080)
    parser.add_argument(
        "--truth_port",
        type=int,
        help="The sim plant's object-pose stream, on --robot_host",
    )
    args = parser.parse_args()

    from dextrah.deployment.artifacts import bind_deployment_trees

    bind_deployment_trees(args.task, args.checkpoint, args.policy_config, robot=True)

    from dex_tensors.network_transport import (
        NetworkTensorBuffer,
        ZeroMQSubReceiver,
        ZeroMQTransport,
        deserialize_tensor,
    )

    scene_config = _load_plan_scene(args.plan, args.cell, args.task, args.env_hydra_args)
    (
        profile,
        _,
        world,
        obstacle_names,
        policy_camera_poses,
        camera_flip_side,
        image_shape,
        tactile_shape,
        tactile_finger_names,
    ) = scene_config
    scene = RobotViserScene(
        profile=profile,
        world=world,
        policy_camera_poses=policy_camera_poses,
        camera_flip_side=camera_flip_side,
        num_envs=1,
        host=args.viser_host,
        port=args.viser_port,
        image_shape=image_shape,
        tactile_shape=None if tactile_shape is None else tactile_shape[1:],
        tactile_finger_names=tactile_finger_names,
        object_truth=args.truth_port is not None,
    )

    policy_frame_spec = _policy_frame_spec(profile.num_joints, image_shape, tactile_shape)
    policy_frame = NetworkTensorBuffer(
        tensor_name="viser_policy_frame",
        shape=(1,),
        dtype=torch.float32,
        is_producer=False,
        bind=False,
        host=args.robot_host,
        port=args.policy_port,
        is_dict=True,
        dict_spec=policy_frame_spec,
    )
    collision_transport = ZeroMQTransport()
    collisions = ZeroMQSubReceiver(
        args.robot_host, args.collision_port, collision_transport.context
    )
    truth = None
    if args.truth_port is not None:
        truth = NetworkTensorBuffer(
            tensor_name=TRUTH_FRAME,
            shape=(1,),
            dtype=torch.float32,
            is_producer=False,
            bind=False,
            host=args.robot_host,
            port=args.truth_port,
            is_dict=True,
            dict_spec=TRUTH_FRAME_SPEC,
        )

    feeds_seen = {"robot frame": False, "collision": False}
    if truth is not None:
        feeds_seen["object truth"] = False
    last_frame_iteration = None
    last_policy_active = None
    displayed_frames = 0
    skipped_frames = 0
    last_status = time.monotonic()
    try:
        policy_frame.open()
        collisions.open()
        if truth is not None:
            truth.open()
        while True:
            updated = False
            policy_frame_status = _consume_policy_frame(policy_frame, scene)
            if policy_frame_status is not None:
                frame_iteration, policy_active = policy_frame_status
                if last_frame_iteration is not None and frame_iteration > last_frame_iteration:
                    skipped_frames += max(0, frame_iteration - last_frame_iteration - 1)
                last_frame_iteration = frame_iteration
                last_policy_active = policy_active
                displayed_frames += 1
                feeds_seen["robot frame"] = True
                updated = True

            collision_message = collisions.receive(timeout_ms=0)
            if collision_message is not None:
                collision_frame, _ = deserialize_tensor(collision_message)
                positions, radii, distances, engage_depth, overrides = unpack_collision_debug_frame(
                    collision_frame, obstacle_names
                )
                scene.update_collision_components(
                    positions,
                    radii,
                    distances,
                    engage_depth,
                    overrides,
                )
                feeds_seen["collision"] = True
                updated = True

            if truth is not None and _consume_truth_frame(truth, scene):
                feeds_seen["object truth"] = True
                updated = True

            now = time.monotonic()
            if now - last_status >= 1.0:
                status_interval = now - last_status
                display_hz = displayed_frames / status_interval
                active = [name for name, seen in feeds_seen.items() if seen]
                missing = [name for name, seen in feeds_seen.items() if not seen]
                inference = (
                    "waiting"
                    if last_policy_active is None
                    else "active"
                    if last_policy_active
                    else "inactive"
                )
                scene.status.content = (
                    f"**Active:** {', '.join(active) or 'none'}  \n"
                    f"**Waiting:** {', '.join(missing) or 'none'}  \n"
                    f"**Policy inference:** {inference}  \n"
                    f"**Robot iteration:** "
                    f"{last_frame_iteration if last_frame_iteration is not None else 'waiting'}  \n"
                    f"**Displayed robot frames:** {display_hz:.1f} Hz "
                    f"({skipped_frames} skipped)  \n"
                    "**Robot joints:** raw SHM measurement; deployment "
                    "injects no position noise"
                )
                displayed_frames = 0
                skipped_frames = 0
                last_status = now
            if not updated:
                time.sleep(0.005)
    except KeyboardInterrupt:
        print("\n[viser] Shutting down")
    finally:
        policy_frame.close()
        collisions.close()
        collision_transport.close()
        if truth is not None:
            truth.close()
        scene.close()


if __name__ == "__main__":
    main()
