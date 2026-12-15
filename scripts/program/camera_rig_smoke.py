"""Build and step each declared RGB camera rig on the simulator and check its cameras.

For every rig named, a Kit child builds the rig's program task through ``gym.make`` with
cameras enabled, resets twice and steps on zero actions. It asserts that the scene's camera
sensors are exactly the cfg's declared cameras, each with one USD camera prim (a fixed camera at
``/World/envs/env_0/Camera_<name>``, a link-mounted one under its link); that every camera's
source node publishes ``camera_<name>_transform`` as a finite (N, 7) pose with a unit
quaternion at every step, and the second reset redraws randomized poses (mount-local for
link cameras, excluding arm motion); and that every policy image is
finite, in [0, 1] at its camera's size and
not blank in any env. Any failure exits non-zero.

Run from the repository root::

    PYTHONPATH=src python scripts/program/camera_rig_smoke.py \
        --rigs Dextrah-RizonSharpa-Lift-Distill-Program \
        --envs 16 --steps 20 --device cuda:0
"""

import argparse
import os
import subprocess
import sys
import traceback
from typing import TYPE_CHECKING

from dextrah.assets import ASSET_TREE_FLAG
from dextrah.assets.trees import parse_asset_tree_flags

if TYPE_CHECKING:
    import torch

    from dextrah.nodes.camera_rig import CameraStreamCfg

COMPLETED = "CAMERA_RIG_OK "


def validate_rgb_rig(task_id: str, cameras: dict[str, "CameraStreamCfg"]) -> None:
    """Refuse rigs this RGB smoke cannot check before constructing the environment."""
    if not cameras:
        raise ValueError(f"{task_id}: cameras must declare at least one stream for a camera smoke")
    for name, stream in cameras.items():
        if "rgb" not in stream.data_types:
            raise ValueError(f"{task_id}: camera {name!r} must provide RGB for this camera smoke")


def check_pose(name: str, pose: "torch.Tensor", num_envs: int) -> None:
    """Check an (N, 7) XYZ/XYZW pose in metres, in either env or mount-link frame."""
    import torch

    assert pose.shape == (num_envs, 7), (name, tuple(pose.shape))
    assert torch.isfinite(pose).all(), f"{name}: non-finite camera pose"
    norms = torch.linalg.vector_norm(pose[:, 3:], dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5, rtol=0), (
        f"{name}: camera quaternion is not unit length"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rigs", nargs="+", required=True, metavar="TASK_ID")
    parser.add_argument("--envs", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--dump_dir", help="write each camera's last raw frame of env 0 here")
    parser.add_argument(
        f"--{ASSET_TREE_FLAG}",
        action="append",
        default=[],
        help="TREE=ROOT for every tree declared by the rig's task; repeat for each tree",
    )
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be at least 1: the image checks read the last step's frame")
    return args


def check_rig(
    task_id: str,
    num_envs: int,
    steps: int,
    device: str,
    dump_dir: str | None,
    asset_roots: dict[str, str],
) -> str:
    """The checks above for one rig, in a process whose Kit is up; returns the summary line."""
    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils import parse_env_cfg

    from dextrah.envs import register_task
    from dextrah.envs.program_env_cfg import validate_program_cfg
    from dextrah.nodes.scene.camera import camera_transform_name
    from dextrah.program.contract import camera_node, image_port, raw_image_port
    from dextrah.robots.base import create_action_layout
    from dextrah.sensors.camera import MOUNTED_CAMERA_PRIM_NAME
    from dextrah.training.asset_pins import bind_run_trees

    register_task(task_id)
    bind_run_trees(
        task_id, {}, asset_roots, resume_checkpoint=None, pinned_by="camera rig smoke --asset_tree"
    )
    cfg = parse_env_cfg(task_id, device=device, num_envs=num_envs)
    validate_program_cfg(cfg)
    validate_rgb_rig(task_id, cfg.cameras)
    env = gym.make(task_id, cfg=cfg)
    try:
        raw = env.unwrapped
        nodes = raw.program.graph.nodes
        declared = tuple(cfg.cameras)
        sensors = {key for key in raw.scene.sensors if key.startswith("tiled_camera_")}
        assert sensors == {f"tiled_camera_{name}" for name in declared}, (sorted(sensors), declared)

        stage = raw.scene.stage
        robot_path = nodes["articulation"].robot.cfg.spawn.spawn_path
        for name in declared:
            link = nodes[camera_node(name)].cfg.parent_link
            path = (
                f"/World/envs/env_0/Camera_{name}"
                if link is None
                else f"{robot_path}/{link}/{MOUNTED_CAMERA_PRIM_NAME}_{name}"
            )
            prim = stage.GetPrimAtPath(path)
            assert prim.IsValid() and prim.GetTypeName() == "Camera", (name, path)
        prims = [
            p
            for p in stage.Traverse()
            if p.GetTypeName() == "Camera" and str(p.GetPath()).startswith("/World/envs/env_0/")
        ]
        assert len(prims) == len(declared), [str(p.GetPath()) for p in prims]

        def transforms() -> dict[str, torch.Tensor]:
            out = {}
            for name in declared:
                node = nodes[camera_node(name)]
                pose = getattr(node, camera_transform_name(name))
                check_pose(name, pose, num_envs)
                out[name] = node.reset_pose()
                check_pose(name, out[name], num_envs)
            return out

        env.reset()
        first = transforms()
        env.reset()
        second = transforms()
        for name in declared:
            if nodes[camera_node(name)].randomized:
                assert not torch.equal(first[name], second[name]), (
                    f"{name}: the reset kept the pose"
                )

        actions = torch.zeros(num_envs, create_action_layout(raw.profile).total_dim, device=device)
        for _ in range(steps):
            obs, *_ = env.step(actions)
            transforms()
            for name in declared:
                image = obs["policy"][image_port(name)]
                size = (cfg.cameras[name].img_height, cfg.cameras[name].img_width)
                assert image.shape == (num_envs, 3, *size), (name, tuple(image.shape))
                assert torch.isfinite(image).all() and image.min() >= 0 and image.max() <= 1, name
        for name in declared:
            # blank: no channel varies over the frame, so a uniformly coloured image is blank too
            blank = obs["policy"][image_port(name)].flatten(2).std(dim=2).amax(dim=1) == 0
            assert not blank.any(), (
                f"{image_port(name)} is blank in envs {blank.nonzero().flatten().tolist()} after {steps} steps"
            )
        if dump_dir is not None:
            from PIL import Image

            for name in declared:
                node = nodes[camera_node(name)]
                assert "rgb" in node.cfg.data_types, f"{name}: no RGB stream to dump"
                frame = getattr(node, raw_image_port(name))[0].cpu().numpy()
                Image.fromarray(frame).save(os.path.join(dump_dir, f"{task_id}_{name}.png"))
        return (
            f"{task_id}: sensors {sorted(sensors)}, one Camera prim each, transforms "
            f"finite (N, 7), unit quaternions and re-drawn by reset, {steps} steps of finite images"
        )
    finally:
        env.close()


def run_child(
    task_id: str,
    num_envs: int,
    steps: int,
    device: str,
    dump_dir: str | None,
    asset_roots: dict[str, str],
) -> None:
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=True, device=device).app
    try:
        summary = check_rig(task_id, num_envs, steps, device, dump_dir, asset_roots)
        print(f"{COMPLETED}{summary}", flush=True)
    except BaseException:
        # Kit's close can exit successfully, masking the exception.
        traceback.print_exc()
        sys.stdout.flush()
        os._exit(1)
    app.close()


def main() -> None:
    args = parse_args()
    asset_roots = parse_asset_tree_flags(args.asset_tree)
    if args.child:
        (rig,) = args.rigs
        run_child(rig, args.envs, args.steps, args.device, args.dump_dir, asset_roots)
        return
    dump = []
    if args.dump_dir is not None:
        os.makedirs(args.dump_dir, exist_ok=True)
        dump = ["--dump_dir", args.dump_dir]
    failed = []
    for rig in args.rigs:
        result = subprocess.run(
            [
                sys.executable,
                __file__,
                "--child",
                "--rigs",
                rig,
                "--envs",
                str(args.envs),
                "--steps",
                str(args.steps),
                "--device",
                args.device,
                *dump,
                *(f"--{ASSET_TREE_FLAG}={value}" for value in args.asset_tree),
            ],
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        # Kit can exit zero during a native failure before the Python checks finish.
        completed = any(
            line.startswith(f"{COMPLETED}{rig}:") for line in result.stdout.splitlines()
        )
        if result.returncode != 0 or not completed:
            failed.append(rig)
            print(f"FAILED {rig} (exit {result.returncode}):\n{result.stdout[-6000:]}", flush=True)
        else:
            print(result.stdout, end="", flush=True)
    if failed:
        sys.exit(f"camera rig smoke failed: {failed}")


if __name__ == "__main__":
    main()
