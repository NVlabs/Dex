"""Resolve viewport recording requirements before Isaac Lab launches."""

import os
from argparse import Namespace


def enable_viewport_capture(args: Namespace) -> None:
    """Select Kit for an explicit capture request, preserving other visualizers."""
    if (getattr(args, "distributed", False) or getattr(args, "multi_gpu", False)) and int(
        os.environ.get("RANK", "0")
    ) != 0:
        return
    visualizers = args.visualizer
    # Isaac Lab's parser turns an explicit --visualizer=none into an empty list.
    disabled = visualizers == []
    if visualizers is None:
        visualizers = []
    elif isinstance(visualizers, str):
        visualizers = [value.strip() for value in visualizers.split(",") if value.strip()]
    if disabled or "none" in visualizers:
        print("[INFO] Video capture overrides visualizer=none and enables Kit.")
        visualizers = [value for value in visualizers if value != "none"]
    if "kit" not in visualizers:
        # Adding a capture backend must not implicitly request an interactive window.
        args.headless = True
        visualizers = [*visualizers, "kit"]
    args.visualizer = ",".join(visualizers)
    args.enable_cameras = True
