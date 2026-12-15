"""Manual Newton step benchmark; matching task/cameras does not imply quality parity.

Run with the selected renderer preset and an idle GPU UUID. Optional OVRTX
diagnostics change only this process.
"""

# ruff: noqa: E402 -- Start Kit before imports when the resolved backend requires it.
import argparse
import cProfile
import json
import os
import pstats
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from isaaclab.app import add_launcher_args

from dextrah.assets import ASSET_TREE_FLAG
from dextrah.assets.trees import parse_asset_tree_flags
from dextrah.training.simulation_runtime import SimulationRuntime

runtime = SimulationRuntime()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Dextrah-KukaAllegro-Pose-Lift-Distill-Program")
parser.add_argument(f"--{ASSET_TREE_FLAG}", action="append", default=[], metavar="TREE=ROOT")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--count", type=int, default=256)
parser.add_argument("--frames", type=int, default=60)
parser.add_argument("--probe-camera-writes", action="store_true")
add_launcher_args(parser)
args, overrides = parser.parse_known_args()
if args.count < 1 or args.frames < 1:
    parser.error("--count and --frames must be positive")
args.enable_cameras = True
sys.argv = [sys.argv[0], *overrides]
visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
if not visible.startswith("GPU-") or "," in visible:
    raise RuntimeError("Select exactly one idle GPU UUID in CUDA_VISIBLE_DEVICES")

import fabrics_sim.utils.warp_compat  # noqa: F401
import gymnasium as gym
import numpy as np
import torch
from isaaclab_tasks.utils.hydra import hydra_task_config

from dextrah.envs import finalize_env_cfg, register_task

register_task(args.task)


@contextmanager
def measure_calls(target, names, timings, prefix=""):
    originals = {}
    for name in names:
        original = getattr(target, name)
        originals[name] = original

        def measured(*pos, _name=name, _original=original, **kw):
            start = time.perf_counter()
            try:
                return _original(*pos, **kw)
            finally:
                timings.setdefault(prefix + _name, []).append(time.perf_counter() - start)

        setattr(target, name, measured)
    try:
        yield
    finally:
        for name, original in originals.items():
            setattr(target, name, original)


def summarize(values):
    return {
        "count": len(values),
        "mean_ms": float(np.mean(values) * 1000),
        "median_ms": float(np.median(values) * 1000),
        "p95_ms": float(np.percentile(values, 95) * 1000),
    }


@hydra_task_config(args.task, "")
def main(cfg, _agent_cfg):
    from dextrah.training.asset_pins import bind_run_trees

    bind_run_trees(
        args.task,
        {},
        parse_asset_tree_flags(args.asset_tree),
        resume_checkpoint=None,
        pinned_by="renderer benchmark --asset_tree",
    )
    cfg.scene.num_envs = args.count
    cfg.seed = 42
    args.output.mkdir(parents=True, exist_ok=True)
    renderer_type = cfg.renderer_cfg.renderer_type
    if args.probe_camera_writes and renderer_type != "ovrtx":
        raise ValueError("Camera-write diagnostics require the ovrtx renderer")
    if renderer_type == "ovrtx":
        cfg.renderer_cfg.log_file_path = str(args.output.resolve() / "native.log")
    finalize_env_cfg(cfg)
    with runtime:
        runtime.launch(cfg, args)
        with gym.make(args.task, cfg=cfg) as wrapped:
            env = wrapped.unwrapped
            wrapped.reset()
            renderer = env.sim.get_or_create_backend(cfg.renderer_cfg)
            if args.probe_camera_writes:
                if not renderer._use_ovstage:
                    raise ValueError("Camera ordinal probe requires ISAAC_LAB_OVRTX_USE_OVSTAGE=1")
                original_camera = renderer._update_camera_ovstage
                camera_args = []

                def record_camera(*pos):
                    camera_args[:] = pos
                    original_camera(*pos)

                renderer._update_camera_ovstage = record_camera
            cameras = [env.scene.sensors[f"tiled_camera_{name}"] for name in cfg.cameras]
            actions = torch.zeros(wrapped.action_space.shape, device=env.device)
            report = {
                "gpu": torch.cuda.get_device_name(),
                "gpu_uuid": visible,
                "renderer": renderer_type,
                "num_envs": args.count,
                "seed": cfg.seed,
                "dt": cfg.sim.dt,
                "decimation": cfg.decimation,
                "render_interval": cfg.sim.render_interval,
                "cameras": [
                    {
                        "width": c.cfg.width,
                        "height": c.cfg.height,
                        "outputs": list(c.cfg.data_types),
                    }
                    for c in cameras
                ],
                "phases": [],
            }
            if renderer_type == "ovrtx":
                from importlib.metadata import version

                report["ovrtx_runtime"] = {
                    "ovrtx": version("ovrtx"),
                    "ovstage": version("ovstage"),
                    "use_ovstage": renderer._use_ovstage,
                    "read_gpu_transforms": os.environ.get(
                        "ISAAC_LAB_OVRTX_READ_GPU_TRANSFORMS", "1"
                    ),
                    "gpu_output_sync": os.environ.get(
                        "ISAAC_LAB_OVRTX_DISABLE_LINUX_CUDA_CPU_SYNC", "0"
                    ),
                }
            if renderer_type == "isaac_rtx":
                import carb

                settings = carb.settings.get_settings()
                report["rtx_settings"] = {
                    k: settings.get(k)
                    for k in (
                        "/rtx/rendermode",
                        "/rtx/post/aa/op",
                        "/rtx/post/dlss/execMode",
                        "/rtx/directLighting/sampledLighting/samplesPerPixel",
                        "/rtx/pathtracing/spp",
                        "/rtx/pathtracing/maxBounces",
                        "/rtx/raytracing/maxBounces",
                        "/rtx/indirectDiffuse/enabled",
                        "/rtx/reflections/enabled",
                        "/rtx/shadows/enabled",
                        "/rtx/ambientOcclusion/enabled",
                        "/rtx/post/autoexposure/enabled",
                    )
                }
            for _ in range(10):
                wrapped.step(actions)
            for profiled in (False, True):
                profile = cProfile.Profile()
                times, calls = [], {}
                with ExitStack() as scopes:
                    scopes.enter_context(
                        measure_calls(
                            renderer,
                            (
                                "update_camera",
                                "render",
                                "render_batch",
                                "read_output",
                                "update_transforms",
                            ),
                            calls,
                        )
                    )
                    scopes.enter_context(measure_calls(env.sim, ("render",), calls, "sim."))
                    torch.cuda.synchronize()
                    if profiled:
                        profile.enable()
                    for _ in range(20 if profiled else args.frames):
                        start = time.perf_counter()
                        wrapped.step(actions)
                        torch.cuda.synchronize()
                        times.append(time.perf_counter() - start)
                    if profiled:
                        profile.disable()
                phase = {
                    "profiled": profiled,
                    "wall": summarize(times),
                    "calls": {k: summarize(v) for k, v in calls.items()},
                    "samples_ms": [t * 1000 for t in times],
                }
                report["phases"].append(phase)
                print(json.dumps({k: v for k, v in phase.items() if k != "samples_ms"}), flush=True)
                (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
                if profiled:
                    profile.dump_stats(str(args.output / "step.prof"))
                    with (args.output / "step-profile.txt").open("w") as stream:
                        pstats.Stats(profile, stream=stream).sort_stats("cumulative").print_stats(
                            90
                        )
            if args.probe_camera_writes:
                probes = []
                for prelude in ("none", "delay", "floor"):
                    for _ in range(10):
                        costs = []
                        if prelude == "delay":
                            time.sleep(0.05)
                        if prelude == "floor":
                            start = time.perf_counter()
                            with renderer.backend.stage.get_attribute_write_floor() as query:
                                query.fetch()
                            costs.append(time.perf_counter() - start)
                        for _ in range(3):
                            start = time.perf_counter()
                            original_camera(*camera_args)
                            costs.append(time.perf_counter() - start)
                        renderer.render(camera_args[0])
                        torch.cuda.synchronize()
                        probes.append({"prelude": prelude, "times_ms": [t * 1000 for t in costs]})
                report["camera_write_probe"] = probes
                print(json.dumps({"camera_write_probe": probes}), flush=True)
                (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
