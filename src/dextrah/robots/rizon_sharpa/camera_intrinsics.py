"""Measured color-camera intrinsics for the Rizon-Sharpa rig.

Stereo pair: serial-verified 320x240 intrinsics supplied for the Rizon FMB rig.
These are zero-distortion inverse-Brown intrinsics, not an extrinsic update.
Capture-session identity and the source export's resizing convention are not
independently verified. The camera's render setup performs any subsequent explicit
resizing (``dextrah.sensors.camera``).

Wrist camera: the Basler dart on the hand adapter, calibrated at the full
sensor readout by robot-control's ``basler_calibrate``. The driver rectifies
frames on the host, so the published stream is this pinhole without the
fitted plumb_bob distortion; the camera's render setup resizes K to the render
resolution and authors it on the RTX camera like the stereo pair.
"""

RIZON_FMB_INTRINSICS_SOURCE_RESOLUTION = (320, 240)
RIZON_FMB_INTRINSICS_SOURCE_SHA256 = (
    "279b3841c9aa3c300334c8c9d8c26c12cb69353eaf6812ca315f252904ad9ec3"
)
RIZON_FMB_INTRINSICS_SERIALS = {"left": "831512060946", "right": "851112062226"}
RIZON_FMB_INTRINSICS_PHYSICAL_EYES = {"left": "left", "right": "center"}
RIZON_FMB_INTRINSIC_MATRICES = {
    "left": (
        (308.1826477050781, 0.0, 155.12940979003906),
        (0.0, 308.1014709472656, 118.2999038696289),
        (0.0, 0.0, 1.0),
    ),
    "right": (
        (307.1590881347656, 0.0, 163.63233947753906),
        (0.0, 307.0208435058594, 118.1042251586914),
        (0.0, 0.0, 1.0),
    ),
}

# Replacement Basler dart daA1920-160uc, calibrated 2026-11-02 with a
# 10x7 ChArUco board (30 mm squares, 22 mm markers). Source is the actual
# rectified 640x400 SHM stream: producer float32 half-pixel resize from native sensor pixels.
# The render setup applies its half-pixel resize only from this published grid.
# The raw 1920x1200 K maps to this grid (pinned in tests/test_rizon_sharpa_camera_calibration.py);
# distortion must not be applied to rectified images.
RIZON_WRIST_INTRINSICS_SOURCE_RESOLUTION = (640, 400)
RIZON_WRIST_INTRINSICS_SERIAL = "41923853"
RIZON_WRIST_INTRINSIC_MATRICES = {
    "wrist": (
        (318.04302978515625, 0.0, 318.7823486328125),
        (0.0, 318.461669921875, 203.8243408203125),
        (0.0, 0.0, 1.0),
    ),
}
