"""A foveated camera's retina: its sampling geometry and the lens it looks through.

A foveated camera (``isaaclab_fovi.sensors.FoveatedCamera``) samples the scene through a
retina whose sample density falls off from the gaze, turns the retina inside a fixed lens's
field of view, and publishes the samples as a square image, the foveated image. What reads the
foveated image (the policy's encoder) or makes one (a robot's sampler of a real camera image)
rebuilds the retina's sampling grid from the geometry stated here.

``fovi`` comes with Isaac Lab's ``fovi`` extra and is imported where a retina is built, so
this module loads without it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, TypedDict

import numpy as np

from dextrah.sensors.camera import OpenCvFisheyeLens

if TYPE_CHECKING:
    from fovi.sensing.coords import SamplingCoords
    from numpy.typing import NDArray

    from dextrah.sensors.camera_params import FixedCameraParams


class FisheyeCalibration(TypedDict):
    """A fisheye lens as ``fovi``'s camera model takes it: the stated keys of its
    ``fovi.sensing.projection.CameraCalibration``."""

    model: Literal["fisheye"]
    image_size: tuple[int, int]  # the calibrated image's (height, width) [px]
    intrinsics: tuple[float, float, float, float]  # K's (fx, fy, cx, cy) [px]
    distortion: tuple[float, float, float, float]  # the OpenCV fisheye k1..k4
    max_angle_deg: float  # the angle from the optical axis the lens sees to [deg]


RETINAL_WINDOW_SIDE = "short"
"""The image side whose angular span is the retina's field of view."""

# The retina's sampling geometry, stated here for whatever reads the foveated image to rebuild it.
RETINA_STYLE = "warped_cartesian_as_grid"  # the one style that publishes a square image
RETINA_FOV_TYPE = "circular"
RETINA_RADIUS_NORM = 2.0
RETINA_FIELD_GEOMETRY = "spherical"  # the camera samples directions, not image-plane points


def fovi_camera_calibration(camera: FixedCameraParams) -> FisheyeCalibration:
    """A cell's fisheye camera as ``fovi``'s camera model takes it.

    Args:
        camera: The cell camera's record, whose lens is an ``OpenCvFisheyeLens`` about its
            measured K.

    Raises:
        ValueError: The camera's lens is not a fisheye; no foveated task looks through
            another lens yet.
    """
    lens = camera.lens
    if not isinstance(lens, OpenCvFisheyeLens):
        raise ValueError(
            f"a foveated camera looks through an OpenCvFisheyeLens, got {type(lens).__name__}"
        )
    matrix = camera.intrinsic_matrix
    width, height = camera.intrinsics_source_resolution
    return {
        "model": "fisheye",
        "image_size": (height, width),
        "intrinsics": (matrix[0][0], matrix[1][1], matrix[0][2], matrix[1][2]),
        "distortion": lens.coefficients,
        "max_angle_deg": lens.max_fov_deg / 2.0,
    }


def renderer_lens(
    camera_model: FisheyeCalibration,
) -> tuple[NDArray[np.float64], OpenCvFisheyeLens]:
    """The calibration as a renderer of the lens's whole image takes it.

    Returns:
        K in integer-centre pixels at the calibrated image size, shape (3, 3), and the lens.
    """
    fx, fy, cx, cy = camera_model["intrinsics"]
    matrix = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    lens = OpenCvFisheyeLens(
        coefficients=camera_model["distortion"], max_fov_deg=2.0 * camera_model["max_angle_deg"]
    )
    return matrix, lens


def retina_field_radius_deg(camera_model: FisheyeCalibration) -> float:
    """Half the retina's field of view [deg]: half the angle the lens's short side spans."""
    from fovi.sensing.projection import CameraModel

    return CameraModel.from_config(camera_model).field_of_view(RETINAL_WINDOW_SIDE, 1.0) / 2.0


def retina_sensor(retina_fov_deg: float, cmf_a_deg: float, foveated_res: int) -> SamplingCoords:
    """The retina's sampling grid, as the foveated camera builds it.

    Args:
        retina_fov_deg: The angle the retina spans [deg].
        cmf_a_deg: The cortical magnification constant [deg]; smaller foveates harder.
        foveated_res: The foveated image's side [samples].
    """
    from fovi.sensing.coords import SamplingCoords

    return SamplingCoords(
        fov=retina_fov_deg,
        cmf_a=cmf_a_deg,
        res=foveated_res,
        style=RETINA_STYLE,
        fov_type=RETINA_FOV_TYPE,
        field_geometry=RETINA_FIELD_GEOMETRY,
        radius_norm=RETINA_RADIUS_NORM,
    )
