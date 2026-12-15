"""CPU ray geometry through Isaac Lab's Newton OpenCV adapter."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("isaaclab_newton")


def test_calibrated_newton_fisheye_rays_reproject_to_every_sensor_pixel() -> None:
    import warp as wp
    from isaaclab.sensors import CameraCfg
    from isaaclab.sim import PinholeCameraCfg
    from isaaclab_newton.renderers import NewtonWarpRendererCfg
    from isaaclab_newton.renderers.newton_warp_renderer import RenderData
    from newton._src.sensors.warp_raytrace.utils import Utils

    from dextrah.robots.rizon_sharpa.camera_calibration import (
        BASLER_CENTER_DISTORTION_COEFFICIENTS,
        BASLER_CENTER_INTRINSIC_MATRIX,
    )
    from dextrah.sensors.camera import OpenCvFisheyeLens, resize_camera_intrinsics
    from dextrah.sensors.newton_camera import configure_calibrated_camera

    width, height = 320, 200
    matrix = resize_camera_intrinsics(BASLER_CENTER_INTRINSIC_MATRIX, (1920, 1200), (width, height))
    renderer_cfg = NewtonWarpRendererCfg()
    original_class = renderer_cfg.class_type
    cfg = CameraCfg(width=width, height=height, spawn=PinholeCameraCfg(), renderer_cfg=renderer_cfg)
    configure_calibrated_camera(
        cfg, matrix, OpenCvFisheyeLens(BASLER_CENTER_DISTORTION_COEFFICIENTS, 190.0)
    )
    assert renderer_cfg.class_type == cfg.renderer_cfg.class_type == original_class
    utils = Utils(SimpleNamespace(device=wp.get_device("cpu")))
    render_data = SimpleNamespace(
        _distortion=cfg.spawn.distortion,
        newton_sensor=SimpleNamespace(utils=utils),
        width=width,
        height=height,
    )
    rays = RenderData._build_distortion_rays(render_data)
    assert rays.shape == (1, height, width, 2)
    values = rays.numpy()[0]
    np.testing.assert_array_equal(values[:, :, 0], 0.0)
    directions = values[:, :, 1].astype(np.float64)
    np.testing.assert_allclose(np.linalg.norm(directions, axis=-1), 1.0, atol=2e-7)
    x, y, z = np.moveaxis(directions, -1, 0)
    theta = np.arctan2(np.hypot(x, y), -z)
    radius = theta.copy()
    for i, coefficient in enumerate(BASLER_CENTER_DISTORTION_COEFFICIENTS, start=1):
        radius += coefficient * theta ** (2 * i + 1)
    scale = radius / np.hypot(x, y)
    assert z[-1, 0] > 0.0, "the calibrated rearward corner must survive"
    cfg.spawn.distortion.max_fov = math.pi
    clipped = RenderData._build_distortion_rays(render_data).numpy()[0, :, :, 1]
    np.testing.assert_array_equal(clipped[-1, 0], 0.0)
    u = matrix[0, 0] * x * scale + matrix[0, 2]
    v = -matrix[1, 1] * y * scale + matrix[1, 2]
    yy, xx = np.mgrid[:height, :width]
    np.testing.assert_allclose(u, xx, atol=2e-4)
    np.testing.assert_allclose(v, yy, atol=2e-4)
