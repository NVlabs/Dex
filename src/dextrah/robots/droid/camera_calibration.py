"""Camera calibration of the Droid rig: poses in the robot spawn frame and the fx pinhole.

No Isaac Lab dependency, so deployment tools use the same camera geometry as training.

The extrinsics are robot-control's AprilTag calibration of the Droid bench,
T_robot_from_camera in panda_link0 as position and wxyz quaternion. A cell's `robot_T_cam` is
in the robot spawn frame instead, which the asset yaws 180 degrees from panda_link0
(`constants.T_BASE_FROM_LINK0`), so each pose is composed with that yaw.

The pinhole is the student cameras' render pinhole: a fixed focal length and the aperture that
reproduces a calibrated color fx at it.
"""

from __future__ import annotations

import numpy as np

from dextrah.robots.droid import camera_intrinsics, constants

# (position, quaternion_wxyz) of each camera in panda_link0.
LEFT_CAMERA_POSE_LINK0 = (
    (0.2626694786789907, 0.6264723221165281, 0.44432984670647896),
    (0.3915173411369324, 0.5031222105026245, 0.7360714673995972, -0.2275543212890625),
)
RIGHT_CAMERA_POSE_LINK0 = (
    (0.19694532130603093, 0.595453091490492, 0.44078388476603036),
    (0.21160805225372314, 0.7394219040870667, -0.4990920424461365, 0.3992299735546112),
)


def _robot_T_cam(pose_link0: tuple[tuple[float, ...], tuple[float, ...]]) -> tuple[float, ...]:
    """The flat row-major 4x4 of a panda_link0 camera pose in the robot spawn frame."""
    position, (w, x, y, z) = pose_link0
    norm = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    link0_T_cam = np.eye(4)
    link0_T_cam[:3, :3] = (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )
    link0_T_cam[:3, 3] = position
    return tuple(float(value) for value in (constants.T_BASE_FROM_LINK0 @ link0_T_cam).ravel())


LEFT_CAMERA_TF = _robot_T_cam(LEFT_CAMERA_POSE_LINK0)
RIGHT_CAMERA_TF = _robot_T_cam(RIGHT_CAMERA_POSE_LINK0)

# The students' stereo render: a quarter of the real 640x480 stream, same 4:3 aspect.
IMAGE_WIDTH = 160
IMAGE_HEIGHT = 120
# The student cameras' focal length, the one the Rizon-Sharpa students render at too.
FOCAL_LENGTH_MM = 23.59


# Both stereo eyes render at one aperture, the left camera's, as the existing Droid students
# trained. The aperture reproduces the left color fx at FOCAL_LENGTH_MM. It is scale-free in
# resolution, so fx and width come from one stream.
STEREO_HORIZONTAL_APERTURE_MM = (
    camera_intrinsics.INTRINSICS_SOURCE_RESOLUTION[0]
    * FOCAL_LENGTH_MM
    / camera_intrinsics.LEFT_COLOR_FX_PX
)
