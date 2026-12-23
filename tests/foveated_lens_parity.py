"""Capture a foveated plant's sampled image beside the traced one, in one scene.

A deployed foveated camera sends its lens's whole frame and the policy's retina sampler
samples the foveated image out of it; training traces the retina's rays. This builds the sim
plant's env with the traced camera and the retina sampler beside the plant's lens camera, on
the lens camera's jittered mount. Over two episodes, a reset and a new mount apart, it saves at
each gaze the traced image and the sampled one, on the first step after the gaze turns and once
settled (``python -m tests.foveated_lens_parity``; ``tests/program/test_program_sim_worker.py``
runs it and compares them).
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import numpy as np
import torch
from dex_tensors.engine import DeployBuild, touch

from dextrah.deployment.program import sim_worker
from dextrah.nodes.scene import foveated_camera
from dextrah.nodes.scene.camera import camera_transform_name
from dextrah.program.contract import NODE, PORT, PROCESS
from dextrah.training.simulation_runtime import SimulationRuntime

if TYPE_CHECKING:
    from collections.abc import Callable

TRACED_CAMERA = "traced_camera"
# (tilt, pan) [deg] from the optical axis: on it, and off it to either side.
GAZES_DEG = ((0.0, 0.0), (6.0, -12.0), (-8.0, 15.0))
# Physics steps at each gaze: the first step's frames already follow the gaze set before it,
# and the last shows the image holds.
SETTLE_STEPS = 3
# Episodes captured, each on a mount its reset draws.
EPISODES = 2


def with_traced_camera(build_view: Callable[..., Any], built: dict[str, Any]) -> Callable[..., Any]:
    """The task's view builder, which also builds the training camera beside the plant's and
    keeps the plant's lens camera and the ref of its env-local pose in ``built``."""

    def build(task: Any, env: Any) -> Any:
        view = build_view(task, env)
        built["lens"] = view.camera
        built["lens_pose"] = getattr(view.camera, camera_transform_name(view.camera.cfg.name))
        traced = task.foveated_camera.cfg
        task.traced_camera = dataclasses.replace(traced, name=f"{traced.name}_traced").make(
            env,
            name=TRACED_CAMERA,
            refresh_on=task.sim_tick.tick,
            gaze_angles_deg=task.gaze.gaze_angles_deg,
        )
        return view

    return build


def lens_mount(built: dict[str, Any]) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    """The traced camera's mount draw, which takes the lens camera's last one instead: the two
    jitter apart, and their images compare only from one mount. The lens camera resets first,
    being built first. The draw runs inside the traced camera's reset stage, where a handle
    read of another node is refused, so it reads the lens pose's raw buffer."""

    def draw(
        position: torch.Tensor, quat_xyzw: torch.Tensor, pos_range_m: float, rot_range_deg: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lens = built["lens"]
        graph = lens.env.program.graph
        pose = graph.buffer(graph.ref_key(built["lens_pose"]))  # (n, 7) env-local XYZ [m], XYZW
        if pose.shape[0] != position.shape[0]:
            raise RuntimeError("the parity capture resets every env at once")
        return pose[:, :3] + lens.env.scene.env_origins, pose[:, 3:]

    return draw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--sidecar", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--policy_config", required=True)
    parser.add_argument("--env_hydra_args", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", required=True, help="the .npz the captures are saved to")
    args = parser.parse_args()

    runtime = SimulationRuntime()
    # Kit's extension load can rewrite sys.path: re-assert it.
    for path in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        if path and path not in sys.path:
            sys.path.append(path)
    with runtime:
        setup = sim_worker.plant_setup(
            args.task,
            args.plan,
            args.sidecar,
            sim_worker.read_tokens(args.env_hydra_args),
            args.device,
            args.seed,
            None,
            checkpoint=args.checkpoint,
            policy_config=args.policy_config,
        )
        cfg = setup.cfg
        sim = cfg.deploy_build
        # Neither camera is a member of the plan's sim process: the build takes both, and the
        # policy's gaze they read is pinned like the plant's other inputs.
        cfg.deploy_build = DeployBuild(
            sim.process, sim.members | {TRACED_CAMERA, NODE.RETINA_SAMPLER}
        )
        gaze_key = setup.plan["processes"][PROCESS.POLICY]["outputs"][PORT.GAZE_ANGLES_DEG]
        gaze = torch.zeros(1, 2, device=args.device)
        runtime.launch(
            cfg, argparse.Namespace(enable_cameras=True, device=args.device, headless=True)
        )
        from dextrah.tasks.foveated_clutter_lift import FoveatedClutterLiftTask

        built: dict[str, Any] = {}
        build_view = with_traced_camera(FoveatedClutterLiftTask.build_view, built)
        with (
            patch.object(FoveatedClutterLiftTask, "build_view", build_view),
            patch.object(foveated_camera, "jittered_mount_poses", lens_mount(built)),
        ):
            env = sim_worker._plant_env(cfg, {**setup.seeds, gaze_key: gaze})
            plant = sim_worker._ProgramPlantEnv(env, setup.ports.joint_targets)
            graph = env.program.graph
            traced = graph.nodes[TRACED_CAMERA]
            sampler = graph.nodes[NODE.RETINA_SAMPLER]
            captures: dict[str, np.ndarray] = {"gazes_deg": np.asarray(GAZES_DEG)}
            for episode in range(EPISODES):
                env.reset()
                captures[f"mount_{episode}"] = built["lens"].reset_pose().cpu().numpy()
                for index, gaze_deg in enumerate(GAZES_DEG):
                    gaze.copy_(torch.tensor([gaze_deg], device=gaze.device))
                    touch(graph.ref(gaze_key))
                    for step in range(SETTLE_STEPS):
                        # The task turns its own camera each step; the traced one is this
                        # script's.
                        traced.set_gaze(gaze)
                        done = plant.step()
                        if done.any():
                            raise RuntimeError(
                                f"the env reset during the capture at gaze {gaze_deg}"
                            )
                        if step in (0, SETTLE_STEPS - 1):
                            key = f"{episode}_{index}_{step}"
                            captures[f"traced_{key}"] = traced.img_foveated_raw.cpu().numpy()
                            captures[f"sampled_{key}"] = sampler.img_foveated_raw.cpu().numpy()
        np.savez(Path(args.out), **captures)
        print(f"FOVEATED_LENS_PARITY {args.out}", flush=True)


if __name__ == "__main__":
    main()
