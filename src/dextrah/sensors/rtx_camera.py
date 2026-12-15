"""Isaac Sim 6.1 RTX fisheye render domain: the guard canvas an OpenCV fisheye camera renders.

PIN-SENSITIVE WORKAROUND: RTX clips native OpenCV-fisheye rays outside the horizontal image
circle, including valid corners of a rectangular sensor. The camera node renders a canvas
widened on both sides so the circle encloses every physical sensor corner, shifts cx by the
padding and crops the calibrated rectangle back out of the RGB read. Re-check the clipping on
an Isaac Sim upgrade and delete this module when RTX keeps the corner rays itself;
``tests/test_camera_fisheye.py`` pins the padding.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from dextrah.sensors.camera import farthest_pixel_edge


def fisheye_render_padding(matrix: NDArray[np.float64], resolution: Sequence[int]) -> int:
    """The horizontal guard pixels per side that keep a fisheye sensor inside RTX's circle.

    The circle is centred on the principal point with the radius of the horizontal half-width
    to the nearer edge; the padding grows that half-width to the distance of the farthest
    sensor corner (the vertical leg scaled by fx/fy to horizontal pixels), measured to the
    corner pixel's outer edge in the renderer's pixel-corner coordinates. The ``+ 2`` is a
    margin past that exact distance, so the circle's boundary falls in the cropped guard and
    never on a calibrated pixel.

    Args:
        matrix: K in integer-center pixels at ``resolution``.
        resolution: The sensor's (width, height).

    Returns:
        The guard pixels to add on each side of the sensor's width.
    """
    horizontal, vertical = farthest_pixel_edge(matrix, resolution)
    radius = np.hypot(horizontal, vertical * matrix[0, 0] / matrix[1, 1])
    # the nearer horizontal edge is the width less the farther one
    return max(0, int(np.ceil(radius - (resolution[0] - horizontal)))) + 2
