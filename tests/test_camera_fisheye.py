"""CPU contracts for native RTX OpenCV fisheye authoring; no Kit launch."""

import warnings

import numpy as np
import pytest

from dextrah.sensors.camera import (
    OpenCvFisheyeLens,
    PinholeLens,
    author_rtx_camera_intrinsics,
    lens_from_record,
    require_lens_intrinsics,
    resize_camera_intrinsics,
)
from dextrah.sensors.rtx_camera import fisheye_render_padding

_K = np.array([[710.0, 0.0, 957.0], [0.0, 711.0, 581.0], [0.0, 0.0, 1.0]])
_COEFFS = (0.001, -0.003, 0.002, -0.0004)


@pytest.mark.parametrize("resolution", [(1920, 1200), (640, 400), (320, 200)])
def test_fisheye_canvas_contains_every_physical_sensor_corner(resolution: tuple[int, int]) -> None:
    from dextrah.robots.rizon_sharpa.camera_calibration import BASLER_CENTER_INTRINSIC_MATRIX

    matrix = resize_camera_intrinsics(BASLER_CENTER_INTRINSIC_MATRIX, (1920, 1200), resolution)
    original = matrix.copy()
    padding = fisheye_render_padding(matrix, resolution)
    width, height = resolution
    center_x, center_y = matrix[:2, 2] + 0.5
    for x in (0, width):
        for y in (0, height):
            radius = np.hypot(x - center_x, (y - center_y) * matrix[0, 0] / matrix[1, 1])
            assert radius < min(center_x + padding, width + padding - center_x)
    np.testing.assert_array_equal(matrix, original)


def test_fisheye_lens_normalizes_its_values_to_floats_and_zero_is_valid() -> None:
    lens = OpenCvFisheyeLens([0, 0, 0, 0], 190)
    assert lens == OpenCvFisheyeLens((0.0, 0.0, 0.0, 0.0), 190.0)
    assert type(lens.coefficients) is tuple
    assert all(type(value) is float for value in (*lens.coefficients, lens.max_fov_deg))
    assert lens.record_fields() == {
        "fisheye": {"coefficients": [0.0, 0.0, 0.0, 0.0], "max_fov_deg": 190.0}
    }
    assert PinholeLens().record_fields() == {}


@pytest.mark.parametrize(
    "coefficients, max_fov_deg, message",
    [
        (None, 190.0, "four finite real"),
        ((), 190.0, "four finite real"),
        ((1, 2, 3), 190.0, "four finite real"),
        ((1, 2, 3, 4, 5), 190.0, "four finite real"),
        ((0, 0, 0, float("nan")), 190.0, "four finite real"),
        ((0, 0, 0, float("inf")), 190.0, "four finite real"),
        (("0", "0", "0", "0"), 190.0, "four finite real"),
        ((True, False, False, False), 190.0, "four finite real"),
        (np.zeros(4), 190.0, "four finite real"),
        (_COEFFS, None, r"max_fov_deg must be a finite real in \(0, 360\]"),
        (_COEFFS, True, r"max_fov_deg must be a finite real in \(0, 360\]"),
        (_COEFFS, float("nan"), r"max_fov_deg must be a finite real in \(0, 360\]"),
        (_COEFFS, 0.0, r"max_fov_deg must be a finite real in \(0, 360\]"),
        (_COEFFS, 360.5, r"max_fov_deg must be a finite real in \(0, 360\]"),
        ((0, 0, 0, 10**400), 190.0, "four finite real"),
        (_COEFFS, 10**400, r"max_fov_deg must be a finite real in \(0, 360\]"),
        ((1e308, -1e308, 0, 0), 190.0, "overflow the KB4 polynomial"),
        ((0, 0, 0, 1e308), 0.001, "overflow the KB4 polynomial"),
        ((0, 0, 0, 1e307), 190.0, "overflow the KB4 polynomial"),
        (
            (-1.0, 0.3, 0, 0),
            180.0,
            r"radius decrease inside max_fov_deg / 2 \(fastest at 57.30 deg\)",
        ),
        ((0, 0, -1e307, 1e306), 1.0, r"radius decrease inside max_fov_deg / 2"),
        # A = 2**30: the slope dips below zero both at u ~ 1, within rounding, and at
        # u ~ 1.4e-9, decisively; the first is the lower value, so it must not mask the second
        (
            (
                (-2 - 3 * 2**30) / 3,
                (1 + 6 * 2**30 + 2**60) / 5,
                (-3 * 2**30 - 2**61) / 7,
                (2**60 - 4096) / 9,
            ),
            180.0,
            r"radius decrease inside max_fov_deg / 2 \(fastest at 0.00 deg\)",
        ),
    ],
)
def test_fisheye_lens_refuses_invalid_values(
    coefficients: object, max_fov_deg: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        OpenCvFisheyeLens(coefficients, max_fov_deg)


def test_a_kb4_radius_may_decrease_only_past_the_bound() -> None:
    """Newton bisects the radius over the bound; this one peaks at 37.25 deg off the axis."""
    OpenCvFisheyeLens((-1.0, 0.3, 0.0, 0.0), 74.0)
    with pytest.raises(ValueError, match="radius decrease"):
        OpenCvFisheyeLens((-1.0, 0.3, 0.0, 0.0), 75.0)
    # slopes (1 - theta^2)^2 and (1 - 2.34375 theta^2)^2 touch zero at 57.30 and 37.43 deg: the
    # radius never decreases, though the second one's minimum rounds to -2.8e-17 once scaled
    OpenCvFisheyeLens((-2 / 3, 0.2, 0.0, 0.0), 180.0)
    OpenCvFisheyeLens((-1.5625, 1.0986328125, 0.0, 0.0), 90.0)


@pytest.mark.parametrize(
    "coefficients", [(0, 0, 0, 1e307), (0, 0, 1e307, 1e306), (1.0, 0, 0, 1e-320)]
)
def test_a_kb4_slope_with_extreme_finite_coefficients_is_checked_without_overflow(
    coefficients: tuple[float, ...],
) -> None:
    """Finding the slope's critical points must not overflow, or the check fails unnamed."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        OpenCvFisheyeLens(coefficients, 1.0)


def test_lens_intrinsics_refuse_a_fisheye_without_k_and_an_unknown_variant() -> None:
    matrix, resolution = _K, (1920, 1200)
    require_lens_intrinsics(PinholeLens(), None, None)
    require_lens_intrinsics(OpenCvFisheyeLens(_COEFFS, 190.0), matrix, resolution)
    with pytest.raises(ValueError, match="requires the camera's measured intrinsic_matrix"):
        require_lens_intrinsics(OpenCvFisheyeLens(_COEFFS, 190.0), None, None)
    with pytest.raises(ValueError, match="lens must be a PinholeLens or an OpenCvFisheyeLens"):
        require_lens_intrinsics("opencv_fisheye", matrix, resolution)


def _farthest_ray_deg(
    matrix: np.ndarray, resolution: tuple[int, int], k: tuple[float, ...]
) -> float:
    """The off-axis angle of the farthest pixel edge, by bisection of the KB4 polynomial."""
    width, height = resolution
    x = max(matrix[0, 2] + 0.5, width - 0.5 - matrix[0, 2]) / matrix[0, 0]
    y = max(matrix[1, 2] + 0.5, height - 0.5 - matrix[1, 2]) / matrix[1, 1]
    radius = np.hypot(x, y)
    low, high = 0.0, np.pi
    for _ in range(60):
        theta = (low + high) / 2
        distorted = theta * (
            1 + k[0] * theta**2 + k[1] * theta**4 + k[2] * theta**6 + k[3] * theta**8
        )
        if distorted < radius:
            low = theta
        else:
            high = theta
    return float(np.degrees(low))


def test_a_fisheye_bound_inside_the_image_is_refused_and_the_basler_keeps_its_corners() -> None:
    """Newton blanks rays past half the bound and RTX keeps them, so the bound must hold the
    image."""
    from dextrah.robots.rizon_sharpa import camera_calibration as calibration
    from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL

    matrix = np.array(calibration.BASLER_CENTER_INTRINSIC_MATRIX)
    resolution = calibration.BASLER_CENTER_SOURCE_RESOLUTION
    coefficients = calibration.BASLER_CENTER_DISTORTION_COEFFICIENTS
    corner = _farthest_ray_deg(matrix, resolution, coefficients)
    require_lens_intrinsics(
        OpenCvFisheyeLens(coefficients, calibration.BASLER_CENTER_MAX_FOV_DEG), matrix, resolution
    )
    require_lens_intrinsics(OpenCvFisheyeLens(coefficients, 2 * corner + 0.01), matrix, resolution)
    with pytest.raises(ValueError, match="max_fov_deg"):
        require_lens_intrinsics(
            OpenCvFisheyeLens(coefficients, 2 * corner - 0.01), matrix, resolution
        )
    camera = RIZON_SHARPA_CELL.cameras["basler_center"]
    with pytest.raises(ValueError, match="max_fov_deg"):
        camera.replace(lens=OpenCvFisheyeLens(coefficients, 180.0))


def test_lens_from_record_reads_the_pinhole_from_an_absent_key_and_the_fisheye_entry() -> None:
    assert lens_from_record({"stream": "left"}) == PinholeLens()
    lens = OpenCvFisheyeLens(_COEFFS, 190.0)
    assert lens_from_record(lens.record_fields()) == lens


@pytest.mark.parametrize(
    "entry, message",
    [
        (None, "holds exactly coefficients and max_fov_deg"),
        ([], "holds exactly coefficients and max_fov_deg"),
        ({"coefficients": list(_COEFFS)}, "holds exactly coefficients and max_fov_deg"),
        (
            {"coefficients": list(_COEFFS), "max_fov_deg": 190.0, "model": "kb4"},
            "holds exactly coefficients and max_fov_deg",
        ),
        ({"coefficients": [0, 0, 0], "max_fov_deg": 190.0}, "four finite real"),
        ({"coefficients": list(_COEFFS), "max_fov_deg": None}, "max_fov_deg must be"),
    ],
)
def test_lens_from_record_refuses_a_malformed_fisheye_entry(entry: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        lens_from_record({"fisheye": entry})


@pytest.mark.parametrize("resolution", [(1920, 1200), (320, 200), (123, 111)])
@pytest.mark.parametrize("coefficients", [_COEFFS, (0.0, 0.0, 0.0, 0.0)])
def test_native_fisheye_schema_projects_resized_rays_and_survives_clone(
    resolution: tuple[int, int], coefficients: tuple[float, float, float, float]
) -> None:
    pytest.importorskip("pxr")
    from pxr import Sdf, Usd, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    prim = UsdGeom.Camera.Define(stage, "/fisheye").GetPrim()
    matrix = resize_camera_intrinsics(_K, (1920, 1200), resolution)
    author_rtx_camera_intrinsics(prim, matrix, resolution, OpenCvFisheyeLens(coefficients, 190.0))
    assert prim.GetAttribute("omni:lensdistortion:model").Get() == "opencvFisheye"
    assert "OmniLensDistortionOpenCvFisheyeAPI" in prim.GetMetadata("apiSchemas").GetAppliedItems()
    prefix = "omni:lensdistortion:opencvFisheye:"
    assert not prim.GetAttribute("omni:lensdistortion:opencvPinhole:fx").IsValid()
    assert tuple(prim.GetAttribute(prefix + "imageSize").Get()) == resolution
    authored_coeffs = np.array([prim.GetAttribute(prefix + f"k{i}").Get() for i in range(1, 5)])
    np.testing.assert_allclose(authored_coeffs, coefficients, atol=1e-9)

    # Evaluate KB4 independently at measured ray angles, including a rearward
    # corner ray. This checks USD parameters, not the native renderer's domain.
    theta = np.deg2rad([0.0, 30.0, 75.0, 93.5])
    azimuth = np.array([0.0, 0.3, -0.8, 0.5])
    powers = theta[:, None] ** np.array([2, 4, 6, 8])
    native_radius = theta * (1.0 + powers @ np.asarray(coefficients))
    native_points = np.column_stack(
        (
            _K[0, 2] + _K[0, 0] * native_radius * np.cos(azimuth),
            _K[1, 2] + _K[1, 1] * native_radius * np.sin(azimuth),
        )
    )
    lens_radius = theta * (1.0 + powers @ authored_coeffs)
    rendered_points = np.column_stack(
        (
            prim.GetAttribute(prefix + "cx").Get()
            + prim.GetAttribute(prefix + "fx").Get() * lens_radius * np.cos(azimuth)
            - 0.5,
            prim.GetAttribute(prefix + "cy").Get()
            + prim.GetAttribute(prefix + "fy").Get() * lens_radius * np.sin(azimuth)
            - 0.5,
        )
    )
    expected = (native_points + 0.5) * (np.array(resolution) / (1920, 1200)) - 0.5
    np.testing.assert_allclose(rendered_points, expected, atol=1e-4)
    np.testing.assert_array_equal(prim.GetAttribute("dextrah:camera:intrinsicMatrix").Get(), matrix)
    Sdf.CopySpec(stage.GetRootLayer(), prim.GetPath(), stage.GetRootLayer(), "/clone")
    clone = stage.GetPrimAtPath("/clone")
    assert clone.GetAttribute("omni:lensdistortion:model").Get() == "opencvFisheye"
    assert clone.GetAttribute(prefix + "k4").Get() == prim.GetAttribute(prefix + "k4").Get()
