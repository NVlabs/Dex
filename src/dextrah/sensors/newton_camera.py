"""Translate a measured OpenCV fisheye K/D into Isaac Lab's Newton distortion config.

Newton builds its ray field from cfg.spawn.distortion, whereas RTX reads lens
attributes authored on USD prims. This adapter only translates calibration;
Isaac Lab owns rendering, scheduling, buffers and cleanup. Its distortion config
accepts pixel-corner intrinsics, KB4 coefficients and a field of view in radians.
"""

from __future__ import annotations

import math

import numpy as np
from isaaclab.sensors import CameraCfg
from isaaclab.sim import OpenCvFisheyeDistortionCfg
from numpy.typing import NDArray

from dextrah.sensors.camera import OPENCV_TO_RENDERER_PIXEL_OFFSET, OpenCvFisheyeLens


def configure_calibrated_camera(
    cfg: CameraCfg, matrix: NDArray[np.float64], lens: OpenCvFisheyeLens
) -> None:
    """Attach an integer-center OpenCV fisheye calibration to the upstream Newton renderer.

    Args:
        cfg: The camera cfg whose spawn receives the distortion cfg.
        matrix: K in integer-center pixels at the cfg's (width, height).
        lens: The camera's KB4 coefficients and field of view (validated by the lens).
    """
    cfg.spawn.distortion = OpenCvFisheyeDistortionCfg(
        image_size=(cfg.width, cfg.height),
        fx=float(matrix[0, 0]),
        fy=float(matrix[1, 1]),
        # Newton and OmniLens use the same pixel-corner coordinate convention.
        cx=float(matrix[0, 2]) + OPENCV_TO_RENDERER_PIXEL_OFFSET,
        cy=float(matrix[1, 2]) + OPENCV_TO_RENDERER_PIXEL_OFFSET,
        **dict(zip(("k1", "k2", "k3", "k4"), lens.coefficients, strict=True)),
        max_fov=math.radians(lens.max_fov_deg),
    )
