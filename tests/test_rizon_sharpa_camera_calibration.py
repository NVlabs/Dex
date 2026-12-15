"""Rizon-Sharpa camera extrinsics: proper rigid transforms, pinned to the 2026-11-02 fit."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from dextrah.robots.rizon_sharpa import camera_calibration as cal

# Consumer-frame camera poses from the 2026-11-02 fit.
EXPECTED_POSES = {
    "LEFT_CAMERA_TF": ((0.596431, 0.63434, 0.551821), (85.8471, -82.0507, 55.553)),
    "CENTER_CAMERA_TF": ((1.269742, -0.054335, 0.61217), (-83.4912, -83.0359, 57.1607)),
    "WRIST_CAMERA_OPTICAL_T_CAM": ((0.003028, -0.000719, 0.025754), (-0.7286, -0.1422, 0.0479)),
}

# Raw full-resolution 1920x1200 wrist K from the 2026-11-02 ChArUco calibration.
RAW_WRIST_K = ((954.129, 0.0, 957.347), (0.0, 955.385, 612.473), (0.0, 0.0, 1.0))


def _transform(name: str) -> np.ndarray:
    return np.asarray(getattr(cal, name), dtype=np.float64).reshape(4, 4)


@pytest.mark.parametrize("name", ["LEFT_CAMERA_TF", "CENTER_CAMERA_TF"])
def test_fixed_camera_transforms_are_proper_rigid_transforms(name: str) -> None:
    transform = _transform(name)
    rotation = transform[:3, :3]
    assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-6)
    assert np.allclose(transform[3], (0.0, 0.0, 0.0, 1.0))


@pytest.mark.parametrize(("name", "expected"), sorted(EXPECTED_POSES.items()))
def test_extrinsics_pin_the_2026_11_02_fit(
    name: str, expected: tuple[tuple[float, ...], tuple[float, ...]]
) -> None:
    """A mistyped digit or a stale copy of one camera fails here, not on the robot."""
    transform = _transform(name)
    translation, rotvec_deg = expected
    assert np.allclose(transform[:3, 3], translation, atol=1.5e-6)
    assert np.allclose(
        R.from_matrix(transform[:3, :3]).as_rotvec(degrees=True), rotvec_deg, atol=1e-3
    )


def test_replacement_wrist_intrinsics_match_recorded_published_pixels() -> None:
    """Pin the actual rectified feed, before CameraNode's render-size resize."""
    from dextrah.robots.rizon_sharpa import camera_intrinsics as intr

    assert intr.RIZON_WRIST_INTRINSICS_SERIAL == "41923853"
    assert intr.RIZON_WRIST_INTRINSICS_SOURCE_RESOLUTION == (640, 400)
    matrix = np.asarray(intr.RIZON_WRIST_INTRINSIC_MATRICES["wrist"])
    # Match the selected producer: float32 multiplication and half-pixel centers.
    expected = np.asarray(RAW_WRIST_K, dtype=np.float32)
    scale = np.float32(1.0 / 3.0)
    expected[:2] *= scale
    expected[0, 2] = (np.float32(RAW_WRIST_K[0][2]) + np.float32(0.5)) * scale - np.float32(0.5)
    expected[1, 2] = (np.float32(RAW_WRIST_K[1][2]) + np.float32(0.5)) * scale - np.float32(0.5)
    np.testing.assert_array_equal(matrix, expected)
