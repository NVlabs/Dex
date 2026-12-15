"""Vetted sim-to-real stereo calibration for the Kuka Allegro rig.

This module intentionally has no Isaac Lab dependency so deployment tools can
use the exact same camera geometry as the training environment.

``LEFT_CAMERA_TF``, ``RIGHT_CAMERA_TF``, and ``CENTER_CAMERA_TF`` are the
single source of truth — row-major ``robot_T_cam`` 4x4 matrices copied verbatim
from robot-control's calibration files.  All other constants are derived.
"""

from __future__ import annotations

import math

import numpy as np

# robot_T_cam matrices from robot-control calibration files, row-major.
# fmt: off
LEFT_CAMERA_TF: tuple[float, ...] = (
    -1.078255182636689152e-01, -9.941694243167632505e-01,  8.733730437334732109e-04, -5.819312022094947912e-01,
    -6.127707080476976070e-02,  7.522801310092646840e-03,  9.980924163732198817e-01, -5.856404223917042184e-01,
    -9.922795227315748257e-01,  1.075663221415776166e-01, -6.173094192023432375e-02,  5.309391780761154589e-01,
     0.0,                       0.0,                       0.0,                       1.0,
)
RIGHT_CAMERA_TF: tuple[float, ...] = (
     1.196058872063741063e-01,  9.927257884539905097e-01, -1.378180670682985914e-02, -5.305436057618283519e-01,
     8.529795147441533720e-02,  3.555214254137777346e-03,  9.963490745616812028e-01, -5.919305623658678295e-01,
     9.891504526729291147e-01, -1.203447906874783035e-01, -8.425225543734624067e-02,  4.625215381749092636e-01,
     0.0,                       0.0,                       0.0,                       1.0,
)
# Center camera (~1.18 m back, ~0.14 m left of base, 0.61 m up; overhead-back
# view).  Used by the FMB task as the second stereo eye (left+center pair).
CENTER_CAMERA_TF: tuple[float, ...] = (
     5.436422120607777714e-02, -3.221641217082815145e-01,  9.451215947968141240e-01, -1.186110072920891545e+00,
    -9.980489254098586782e-01, -4.663938458139069154e-02,  4.151065472152747071e-02,  1.436197644294796849e-01,
     3.070663950405970455e-02, -9.455343127061528463e-01, -3.240710474751055115e-01,  6.109257851781266790e-01,
     0.0,                       0.0,                       0.0,                       1.0,
)
# fmt: on

IMAGE_WIDTH = 160
IMAGE_HEIGHT = 120
FOCAL_LENGTH_MM = 23.59
HORIZONTAL_APERTURE_MM = 21.02


def _matrix_to_quat_xyzw(matrix: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a rotation matrix to a normalized XYZW quaternion."""
    matrix = np.asarray(matrix, dtype=np.float64)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (matrix[2, 1] - matrix[1, 2]) / scale
        y = (matrix[0, 2] - matrix[2, 0]) / scale
        z = (matrix[1, 0] - matrix[0, 1]) / scale
    else:
        index = int(np.argmax(np.diag(matrix)))
        if index == 0:
            scale = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
            x = 0.25 * scale
            y = (matrix[0, 1] + matrix[1, 0]) / scale
            z = (matrix[0, 2] + matrix[2, 0]) / scale
            w = (matrix[2, 1] - matrix[1, 2]) / scale
        elif index == 1:
            scale = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
            x = (matrix[0, 1] + matrix[1, 0]) / scale
            y = 0.25 * scale
            z = (matrix[1, 2] + matrix[2, 1]) / scale
            w = (matrix[0, 2] - matrix[2, 0]) / scale
        else:
            scale = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
            x = (matrix[0, 2] + matrix[2, 0]) / scale
            y = (matrix[1, 2] + matrix[2, 1]) / scale
            z = 0.25 * scale
            w = (matrix[1, 0] - matrix[0, 1]) / scale
    quaternion = np.asarray((x, y, z, w), dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    return tuple(float(value) for value in quaternion)


def _quat_xyzw_to_matrix(quaternion: tuple[float, float, float, float]) -> np.ndarray:
    """Convert a normalized XYZW quaternion to a rotation matrix."""
    x, y, z, w = np.asarray(quaternion, dtype=np.float64)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm == 0.0:
        raise ValueError("Camera quaternion must be non-zero")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def policy_camera_pose_xyzw(
    physical_pose: tuple[float, ...],
    rotate_180: bool,
) -> tuple[float, ...]:
    """Align one physical optical pose with its postprocessed policy image."""
    if len(physical_pose) != 7:
        raise ValueError("Physical camera pose must contain XYZ + XYZW quaternion")
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = _quat_xyzw_to_matrix(physical_pose[3:])
    transform[:3, 3] = physical_pose[:3]
    if rotate_180:
        # A 180-degree H+W image rotation defines an equivalent virtual camera
        # frame rotated by pi about the physical camera's optical (+Z) axis.
        transform[:3, :3] = transform[:3, :3] @ np.diag((-1.0, -1.0, 1.0))
    return (
        *(float(value) for value in transform[:3, 3]),
        *_matrix_to_quat_xyzw(transform[:3, :3]),
    )


def vertical_fov_and_aspect(
    width: int = IMAGE_WIDTH,
    height: int = IMAGE_HEIGHT,
) -> tuple[float, float]:
    """Return Viser's vertical field-of-view and image aspect ratio."""
    aspect = float(width) / float(height)
    horizontal_fov = 2.0 * math.atan(HORIZONTAL_APERTURE_MM / (2.0 * FOCAL_LENGTH_MM))
    vertical_fov = 2.0 * math.atan(math.tan(horizontal_fov * 0.5) / aspect)
    return vertical_fov, aspect
