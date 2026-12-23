"""Resolve viewport recording requirements before Isaac Lab launches."""

import os
from argparse import Namespace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.sim import SimulationCfg


def enable_viewport_capture(args: Namespace, sim_cfg: "SimulationCfg") -> None:
    """Select Kit for an explicit capture request, preserving other visualizers."""
    if (getattr(args, "distributed", False) or getattr(args, "multi_gpu", False)) and int(
        os.environ.get("RANK", "0")
    ) != 0:
        return
    visualizers = args.visualizer
    disabled = visualizers == []
    if visualizers is None:
        visualizers = []
    elif isinstance(visualizers, str):
        visualizers = [value.strip() for value in visualizers.split(",") if value.strip()]
    if disabled or "none" in visualizers:
        print("[INFO] Video capture overrides visualizer=none and enables Kit.")
        visualizers = [value for value in visualizers if value != "none"]
    added_kit = "kit" not in visualizers
    if added_kit:
        visualizers = [*visualizers, "kit"]
    args.visualizer = ",".join(visualizers)
    args.enable_cameras = True

    from isaaclab.app import validate_launch
    from isaaclab_visualizers.kit import KitBackendCfg

    validate_launch(sim_cfg, args)
    if added_kit:
        # Adding a capture backend must not implicitly request an interactive window.
        for visualizer in sim_cfg.visualizer_cfgs:
            if isinstance(visualizer.backend, KitBackendCfg):
                visualizer.headless = True
