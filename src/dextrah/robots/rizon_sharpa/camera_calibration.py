"""Measured sim-to-real camera calibration for the Rizon4s-Sharpa rig.

This module intentionally has no Isaac Lab dependency so deployment tools can
use the exact same camera geometry as the training environment.

Fixed stereo pair: ``LEFT_CAMERA_TF`` and ``CENTER_CAMERA_TF`` are the single
source of truth — row-major ``robot_T_cam`` 4x4 matrices: robot-control's
calibration refined by the 2026-11-02 extrinsics-only silhouette fit
(provenance below). The stereo pair is left + center (center serves as the
right eye, same convention as Kuka-Allegro left + center).

Wrist camera: a Basler dart on the wrist camera mount, modelled in the fabrics-sim
robot as the ``wrist_camera_optical_frame`` link (the CAD optical frame in the
ROS convention). ``WRIST_CAMERA_OPTICAL_T_CAM`` is the calibrated correction
from that link to the real camera; the sim camera is mounted on the link at
that offset so it moves with the arm.
"""

from __future__ import annotations

# 2026-11-02 replacement-camera session; fixed K, corrected Astra hand masks.
# Fit uses 38 retained images, translation bounded to 10 mm/axis and rotation
# to 3 degrees. Held-out IoU: left 0.8339 -> 0.8831, center 0.6817 -> 0.8553.
# fmt: off
LEFT_CAMERA_TF: tuple[float, ...] = (
    5.32256388210589765e-02, -9.98513730305804370e-01, -1.17159324035116166e-02, 5.96431065763035839e-01,
    -3.59929914004525064e-01, -8.23945012172114417e-03, -9.32943004597220571e-01, 6.34339779180554508e-01,
    9.31459870904600806e-01, 5.38734043519365005e-02, -3.59833517996518415e-01, 5.51820745519731592e-01,
    0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 1.00000000000000000e+00,
)
# Center camera (~1.27 m back, overhead view). Used as the right stereo eye
# in the left+center pair (matches robot-control's deployment convention).
CENTER_CAMERA_TF: tuple[float, ...] = (
    1.85592752368318945e-02, 3.39430501516638450e-01, -9.40448010414807523e-01, 1.26974230507979136e+00,
    9.99654008522590232e-01, 1.12376425326902278e-02, 2.37836144811786644e-02, -5.43346540381347762e-02,
    1.86412974731247419e-02, -9.40564061100546356e-01, -3.39104484534671125e-01, 6.12170057588556027e-01,
    0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 1.00000000000000000e+00,
)
# fmt: on

IMAGE_WIDTH = 160
IMAGE_HEIGHT = 120
FOCAL_LENGTH_MM = 23.59
HORIZONTAL_APERTURE_MM = 21.02

# ── Wrist camera (Basler dart daA1920-160uc, SN 41923853) ──

# Robot link that carries the camera in the fabrics-sim URDF/USD. Its frame is
# the camera optical frame in the ROS convention (+X image right, +Y image down,
# +Z along the view axis), taken from the adapter CAD.
WRIST_CAMERA_LINK = "wrist_camera_optical_frame"

# optical_T_cam: base_T_cam = base_T_optical(q) @ optical_T_cam.
# Exported from the 2026-11-02 adapter_link-frame fit using the captured
# model kinematics; do not use the adapter-frame matrix directly here.
# Held-out wrist IoU: 0.8313 -> 0.9046 (2 views). Row-major 4x4.
# fmt: off
WRIST_CAMERA_OPTICAL_T_CAM: tuple[float, ...] = (
    9.99996594595315536e-01, -8.19519701895680356e-04, -2.48784784993355632e-03, 3.02767583280273700e-03,
    8.51087566281360933e-04, 9.99918801366101562e-01, 1.27145810636063519e-02, -7.19074564981107139e-04,
    2.47722645437796919e-03, -1.27166541394356323e-02, 9.99916066098983647e-01, 2.57543054881507263e-02,
    0.00000000000000000e+00, 0.00000000000000000e+00, 0.00000000000000000e+00, 1.00000000000000000e+00,
)
# fmt: on


# Measured fixed Basler-center camera (rizon_sharpa_basler_center: serial 41923848,
# Commonlands CIL926 lens), recorded 2026-09-22.
#
# This camera publishes unrectified 1920x1200 RGB. The OpenCV fisheye / KB4
# coefficients apply to theta, not the radius of a pinhole projection:
# theta_d = theta * (1 + k1*theta**2 + k2*theta**4 + k3*theta**6 + k4*theta**8).
# Small coefficients therefore describe a nearly equidistant *fisheye*, not a
# nearly undistorted pinhole camera. K uses OpenCV integer-center pixels.
#
# Sources in robot-control at commit d8bdd486:
#   config/basler/rizon_sharpa_basler_center.yaml (intrinsics, distortion)
#   calibration/robot_cam_rizon_sharpa_basler_center_calibration.txt (robot_T_cam)
#     SHA256: f7fc6589ae2370971df6939a60d94bd216ee190347e87dbe002602e4cafb0f09
#
# Intrinsics: 33 accepted ChArUco views from 40 captures; 0.348283 px RMS.
# Extrinsics: 19 AprilTag poses; final cost 8.7e-7, approximately 0.762 mm RMS
# point-fit residual. These are fit statistics, not held-out accuracy bounds.
# ROBOT_T_CAMERA maps optical-camera coordinates (+X right, +Y down, +Z forward)
# to the robot-base frame, with translation in meters. This is a fixed rig
# camera, separate from the Basler mounted on the robot wrist.


BASLER_CENTER_SOURCE_RESOLUTION = (1920, 1200)
BASLER_CENTER_INTRINSIC_MATRIX = (
    (712.731686803, 0.0, 965.703518882),
    (0.0, 711.969733755, 579.259500623),
    (0.0, 0.0, 1.0),
)
BASLER_CENTER_DISTORTION_COEFFICIENTS = (
    0.000073869126,
    -0.003871958121,
    0.001958585313,
    -0.000450310583,
)

# Row-major robot_T_cam copied without rounding from the extrinsics export.
# fmt: off
BASLER_CENTER_ROBOT_T_CAMERA: tuple[float, ...] = (
    -1.425647545258118543e-01,  3.952420208667665746e-01, -9.074464379644923140e-01, 1.019666045767547269e+00,
     9.893970885682477068e-01,  8.259059052343663276e-02, -1.194669641139746302e-01, 2.268835180776811733e-01,
     2.772813978919550643e-02, -9.148565923843295922e-01, -4.028257666830535877e-01, 5.111535733201665321e-01,
     0.0,                       0.0,                       0.0,                      1.0,
)
# fmt: on

# Farthest calibrated corner is 93.54 degrees off axis; retain it with margin.
BASLER_CENTER_MAX_FOV_DEG = 190.0
