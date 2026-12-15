"""CPU contracts for full per-eye camera intrinsics; no Kit launch."""

import copy
from collections.abc import Mapping, Sequence
from typing import TypedDict

import numpy as np
import pytest
from numpy.typing import ArrayLike, NDArray

from dextrah.robots.rizon_sharpa.camera_intrinsics import (
    RIZON_FMB_INTRINSIC_MATRICES,
    RIZON_FMB_INTRINSICS_PHYSICAL_EYES,
    RIZON_FMB_INTRINSICS_SERIALS,
    RIZON_FMB_INTRINSICS_SOURCE_RESOLUTION,
)
from dextrah.sensors.camera import (
    PinholeLens,
    author_rtx_camera_intrinsics,
    checked_camera_intrinsics,
    require_intrinsics_renderer,
    resize_camera_intrinsics,
)


class IntrinsicsOverrides(TypedDict, total=False):
    matrices: Mapping[str, ArrayLike] | None
    source_resolution: Sequence[int] | None
    renderer_type: str


def _resolve(
    *,
    matrices: Mapping[str, ArrayLike] | None = RIZON_FMB_INTRINSIC_MATRICES,
    source_resolution: Sequence[int] | None = RIZON_FMB_INTRINSICS_SOURCE_RESOLUTION,
    output_resolution: Sequence[int] = (160, 120),
    sides: tuple[str, ...] = ("left", "right"),
    renderer_type: str = "isaac_rtx",
) -> dict[str, NDArray[np.float64]]:
    require_intrinsics_renderer(matrices is not None, renderer_type)
    return checked_camera_intrinsics(
        matrices,
        source_resolution,
        output_resolution,
        sides=sides,
    )


def test_measured_intrinsics_preserve_serial_mapping_and_exact_native_values() -> None:
    assert RIZON_FMB_INTRINSICS_SERIALS == {"left": "831512060946", "right": "851112062226"}
    assert RIZON_FMB_INTRINSICS_PHYSICAL_EYES == {"left": "left", "right": "center"}
    native = _resolve(output_resolution=(320, 240))
    assert native["left"][0].tolist() == [308.1826477050781, 0.0, 155.12940979003906]
    assert native["right"][1].tolist() == [0.0, 307.0208435058594, 118.1042251586914]
    for side in native:
        np.testing.assert_array_equal(native[side], RIZON_FMB_INTRINSIC_MATRICES[side])


@pytest.mark.parametrize("resolution", [(160, 120), (640, 480), (123, 111), (320, 240)])
def test_half_pixel_resize_projects_the_same_optical_points(resolution: tuple[int, int]) -> None:
    before = copy.deepcopy(RIZON_FMB_INTRINSIC_MATRICES)
    resized = _resolve(output_resolution=resolution)
    points = np.array([[0.1, -0.05, 1.0], [-0.2, 0.1, 2.0], [0.0, 0.0, 0.5]])
    scale = np.array(resolution) / np.array((320, 240))
    for side, matrix in resized.items():
        native = np.asarray(before[side])
        original_pixels = (points @ native.T)[:, :2] / points[:, 2:]
        resized_pixels = (points @ matrix.T)[:, :2] / points[:, 2:]
        np.testing.assert_allclose(resized_pixels, (original_pixels + 0.5) * scale - 0.5)
    assert RIZON_FMB_INTRINSIC_MATRICES == before
    resized["left"][0, 0] = 1.0
    assert RIZON_FMB_INTRINSIC_MATRICES == before


def test_half_resolution_is_not_naive_principal_point_scaling() -> None:
    left = _resolve()["left"]
    assert left[0, 0] == pytest.approx(154.09132385253906)
    assert left[0, 2] == pytest.approx(77.31470489501953)
    assert left[1, 2] == pytest.approx(58.89995193481445)


def test_default_path_remains_available_to_other_renderers() -> None:
    assert _resolve(matrices=None, source_resolution=None, renderer_type="newton_warp") == {}


def test_mono_requires_only_the_active_sides_calibration() -> None:
    with pytest.raises(ValueError, match="keyed by camera sides left"):
        _resolve(sides=("left",))
    assert set(
        _resolve(matrices={"left": RIZON_FMB_INTRINSIC_MATRICES["left"]}, sides=("left",))
    ) == {"left"}


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"matrices": None}, "supplied together"),
        ({"source_resolution": None}, "supplied together"),
        ({"renderer_type": "newton_warp"}, "isaac_rtx"),
        ({"renderer_type": "ovrtx"}, "isaac_rtx"),
        ({"matrices": {}}, "Missing"),
        ({"matrices": {"center": np.eye(3)}}, "left/right"),
        ({"matrices": {"left": np.eye(3)}}, "Missing"),
        ({"matrices": []}, "left/right"),
    ],
)
def test_invalid_per_eye_configuration_fails_before_spawning(
    overrides: IntrinsicsOverrides, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _resolve(**overrides)


@pytest.mark.parametrize(
    "resolution", [(0, 240), (-1, 240), (320.0, 240), (True, 240), (320,), (320, 240, 1)]
)
def test_invalid_resolution_rejected(resolution: tuple[int | float, ...]) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        _resolve(source_resolution=resolution)
    with pytest.raises(ValueError, match="positive integer"):
        _resolve(output_resolution=resolution)


@pytest.mark.parametrize(
    "row, column, value",
    [
        (0, 0, 0.0),
        (1, 1, -1.0),
        (0, 0, float("nan")),
        (1, 2, float("inf")),
        (0, 1, 0.1),
        (1, 0, 0.1),
        (2, 0, 1.0),
        (2, 2, 2.0),
        (0, 2, 320.0),
        (1, 2, -1.0),
    ],
)
def test_invalid_matrix_values_rejected(row: int, column: int, value: float) -> None:
    matrix = np.array(RIZON_FMB_INTRINSIC_MATRICES["left"])
    matrix[row, column] = value
    with pytest.raises(ValueError, match="Camera K"):
        resize_camera_intrinsics(matrix, (320, 240), (160, 120))


@pytest.mark.parametrize("matrix", [np.eye(4), np.ones((3, 3), dtype=bool), [["1"] * 3] * 3])
def test_non_numeric_or_wrong_shape_matrix_rejected(matrix: ArrayLike) -> None:
    with pytest.raises(ValueError, match="numeric 3x3"):
        resize_camera_intrinsics(matrix, (320, 240), (160, 120))


def test_authored_lens_has_per_eye_k_adapter_and_zero_distortion() -> None:
    pytest.importorskip("pxr")
    from pxr import Sdf, Usd, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    matrices = _resolve()
    for side, matrix in matrices.items():
        before = matrix.copy()
        prim = UsdGeom.Camera.Define(stage, f"/{side}").GetPrim()
        author_rtx_camera_intrinsics(prim, matrix, (160, 120), PinholeLens())
        camera = UsdGeom.Camera(prim)
        focal_length = camera.GetFocalLengthAttr().Get()
        assert focal_length * 160 / camera.GetHorizontalApertureAttr().Get() == pytest.approx(
            matrix[0, 0]
        )
        assert focal_length * 120 / camera.GetVerticalApertureAttr().Get() == pytest.approx(
            matrix[1, 1]
        )
        assert (
            "OmniLensDistortionOpenCvPinholeAPI" in prim.GetMetadata("apiSchemas").GetAppliedItems()
        )
        assert prim.GetAttribute("omni:lensdistortion:model").Get() == "opencvPinhole"
        prefix = "omni:lensdistortion:opencvPinhole:"
        assert prim.GetAttribute(prefix + "fx").Get() == pytest.approx(matrix[0, 0])
        assert prim.GetAttribute(prefix + "fy").Get() == pytest.approx(matrix[1, 1])
        assert prim.GetAttribute(prefix + "cx").Get() == pytest.approx(matrix[0, 2] + 0.5)
        assert prim.GetAttribute(prefix + "cy").Get() == pytest.approx(matrix[1, 2] + 0.5)
        assert tuple(prim.GetAttribute(prefix + "imageSize").Get()) == (160, 120)
        for coefficient in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6", "s1", "s2", "s3", "s4"):
            assert prim.GetAttribute(prefix + coefficient).Get() == 0.0
        np.testing.assert_array_equal(
            prim.GetAttribute("dextrah:camera:intrinsicMatrix").Get(), matrix
        )
        np.testing.assert_array_equal(matrix, before)
        assert not prim.GetAttribute("horizontalApertureOffset").HasAuthoredValueOpinion()
        assert not prim.GetAttribute("verticalApertureOffset").HasAuthoredValueOpinion()
        Sdf.CopySpec(stage.GetRootLayer(), prim.GetPath(), stage.GetRootLayer(), f"/{side}_clone")
        assert (
            stage.GetPrimAtPath(f"/{side}_clone").GetAttribute(prefix + "cx").Get()
            == prim.GetAttribute(prefix + "cx").Get()
        )


def test_author_rejects_non_camera_prim() -> None:
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    prim = UsdGeom.Xform.Define(stage, "/not_a_camera").GetPrim()
    with pytest.raises(ValueError, match="USD Camera"):
        author_rtx_camera_intrinsics(prim, _resolve()["left"], (160, 120), PinholeLens())
