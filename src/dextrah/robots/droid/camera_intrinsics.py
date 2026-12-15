"""Factory color-stream focal length of the Droid rig's left RealSense.

Recorded from the running driver's color stream. The bench drivers align depth to color, so
the color stream also describes the depth image.

The cell renders the pinhole whose aperture reproduces this fx (camera_calibration.py). The
fx is that aperture's source, not a measured K the render authors.
"""

# Width and height the fx is stated at.
INTRINSICS_SOURCE_RESOLUTION = (640, 480)

# The left camera's color fx, in pixels at INTRINSICS_SOURCE_RESOLUTION.
LEFT_COLOR_FX_PX = 379.145751953125
