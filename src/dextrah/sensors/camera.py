"""Camera calibration helpers and mounted-camera names for the program's camera nodes.

Used by the program scene nodes (``src/dextrah/nodes/scene/``) and camera
rig. Module-level imports are numpy/torch/stdlib and ``dextrah.geometry.transforms``; ``pxr`` is
imported where it is called.
"""

from __future__ import annotations

import dataclasses
import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from numbers import Integral, Real
from typing import TYPE_CHECKING, TypedDict

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray

from dextrah.geometry.transforms import quat_apply_xyzw, quat_mul_xyzw

if TYPE_CHECKING:
    from pxr import Usd


# OpenCV stores integer pixel centers; renderer lens APIs sample index + 0.5.
# Add once to cx/cy in author_rtx_camera_intrinsics, farthest_pixel_edge and newton_camera's
# adapter: they use edge-origin coordinates. test_camera_fisheye and
# test_newton_camera_calibration pin the authoring and ray conventions.
OPENCV_TO_RENDERER_PIXEL_OFFSET = 0.5


class FisheyeCalibration(TypedDict):
    coefficients: list[float]
    max_fov_deg: float


# slots: Isaac Lab's configclass post-init rewrites every field of a nested dataclass that has
# a __dict__, which a frozen lens refuses; a slotted lens is left as the immutable value it is.
@dataclasses.dataclass(frozen=True, slots=True)
class PinholeLens:
    """The zero-distortion projection: the measured K when the camera has one, else the
    spawn focal length and aperture."""

    def record_fields(self) -> CameraProjection:
        """No camera record entry: an absent ``fisheye`` key is the pinhole."""
        return CameraProjection()


@dataclasses.dataclass(frozen=True, slots=True)
class OpenCvFisheyeLens:
    """OpenCV's fisheye (Kannala-Brandt KB4) projection about the camera's measured K.

    ``theta_d = theta * (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8)`` maps the
    ray angle off the optical axis to the image radius; zero coefficients are the
    equidistant fisheye, not a pinhole.

    Attributes:
        coefficients: OpenCV fisheye k1..k4, dimensionless.
        max_fov_deg: The full field of view Newton's ray model keeps (its rays past half of it
            are blank), degrees in (0, 360]. RTX's lens schema has no such bound, so
            ``require_lens_intrinsics`` refuses a bound that falls inside the image.

    Raises:
        ValueError: The coefficients are not four finite reals, the field of view is not a
            finite real in (0, 360], the polynomial overflows the float range inside the bound
            or the radius decreases before it.
    """

    coefficients: tuple[float, float, float, float]
    max_fov_deg: float

    def __post_init__(self) -> None:
        coefficients = self.coefficients
        if (
            not isinstance(coefficients, (tuple, list))
            or len(coefficients) != 4
            or not all(_finite_real(value) for value in coefficients)
        ):
            raise ValueError(
                "OpenCvFisheyeLens.coefficients must be four finite real k1..k4 "
                f"(got {coefficients!r})"
            )
        if not _finite_real(self.max_fov_deg) or not 0 < self.max_fov_deg <= 360:
            raise ValueError(
                f"OpenCvFisheyeLens.max_fov_deg must be a finite real in (0, 360] "
                f"(got {self.max_fov_deg!r})"
            )
        # a JSON record carries a list: the lens holds a tuple, so equality compares values
        object.__setattr__(self, "coefficients", tuple(float(value) for value in coefficients))
        object.__setattr__(self, "max_fov_deg", float(self.max_fov_deg))
        theta_max = math.radians(self.max_fov_deg) / 2
        k1, k2, k3, k4 = self.coefficients
        # Newton inverts the radius by bisection over [0, max_fov_deg / 2], so it must not
        # decrease there. Its slope d(theta_d)/d(theta) is this quartic in u = theta^2, whose
        # coefficients must be finite before numpy finds its critical points.
        slope = np.polynomial.Polynomial((1.0, 3 * k1, 5 * k2, 7 * k3, 9 * k4))
        if not all(math.isfinite(value) for value in (*slope.coef, self.radius(theta_max))):
            raise ValueError(
                f"OpenCvFisheyeLens.coefficients {self.coefficients} overflow the KB4 polynomial "
                f"within max_fov_deg={self.max_fov_deg}"
            )
        # The slope's least value on [0, u_max] is at an end or a critical point; a complex
        # critical point only adds a sample. A slope that touches zero keeps one inverse.
        # Scaling by the largest coefficient keeps its roots and sign, and keeps its derivative's
        # coefficients (up to 4x) finite. The roots divide by the derivative's leading
        # coefficient, so terms below float resolution of the scaled slope are trimmed first.
        shape = slope / np.abs(slope.coef).max()
        eps = np.finfo(float).eps
        u_max = theta_max**2
        samples = np.array([0.0, u_max, *np.clip(shape.deriv().trim(eps).roots().real, 0.0, u_max)])
        # A tangent slope's minimum is zero only up to rounding: refuse a sample below Horner's
        # error bound for a quartic, 8 eps times the sum of the terms' magnitudes, at that sample.
        # Each sample has its own bound, so a large bound at the lowest one excuses no other.
        rounding = 8 * eps * np.polynomial.Polynomial(np.abs(shape.coef))(samples)
        decreasing = samples[shape(samples) < -rounding]
        if decreasing.size:
            fastest = decreasing[np.argmin(shape(decreasing))]
            raise ValueError(
                f"OpenCvFisheyeLens.coefficients {self.coefficients} make the KB4 radius decrease "
                f"inside max_fov_deg / 2 (fastest at {math.degrees(math.sqrt(fastest)):.2f} deg): "
                "Newton's inverse projection needs it non-decreasing up to the bound"
            )

    def radius(self, theta: float) -> float:
        """The normalized image radius of a ray ``theta`` radians off the optical axis."""
        k1, k2, k3, k4 = self.coefficients
        theta2 = theta * theta
        return theta * (1 + k1 * theta2 + k2 * theta2**2 + k3 * theta2**3 + k4 * theta2**4)

    def record_fields(self) -> CameraProjection:
        """The camera record's ``fisheye`` entry (``lens_from_record`` reads it back)."""
        return CameraProjection(
            fisheye=FisheyeCalibration(
                coefficients=list(self.coefficients), max_fov_deg=self.max_fov_deg
            )
        )


CameraLens = PinholeLens | OpenCvFisheyeLens


def _finite_real(value: object) -> bool:
    # a bound, not math.isfinite: a JSON integer past the float range raises OverflowError there
    return (
        isinstance(value, Real) and not isinstance(value, bool) and abs(value) <= sys.float_info.max
    )


def farthest_pixel_edge(
    matrix: NDArray[np.float64], resolution: Sequence[int]
) -> tuple[float, float]:
    """The pixel distances from the principal point to the farthest image edges.

    Args:
        matrix: K in integer-center pixels at ``resolution``.
        resolution: The image's (width, height).

    Returns:
        The horizontal and vertical distances, to the outer edge of the farthest pixel. In
        these edge-origin coordinates the two horizontal distances sum to the width, so the
        nearer one is the width less the first.
    """
    width, height = resolution
    cx, cy = matrix[:2, 2] + OPENCV_TO_RENDERER_PIXEL_OFFSET
    return float(max(cx, width - cx)), float(max(cy, height - cy))


def require_lens_intrinsics(
    lens: CameraLens, matrix: ArrayLike | None, resolution: Sequence[int] | None
) -> None:
    """Refuse an unknown lens, or a fisheye without a measured K whose image its bound holds.

    Newton blanks the rays past ``max_fov_deg / 2`` and RTX's lens schema has no such bound,
    so the renderers agree only when every pixel lies inside it. The lens refuses a KB4 radius
    that decreases before the bound, so the bound holds the image when the radius it reaches
    is past the farthest pixel edge's.

    Args:
        lens: The camera's projection.
        matrix: The measured K in integer-center pixels at ``resolution``, or None.
        resolution: The (width, height) K was measured at, or None.

    Raises:
        ValueError: ``lens`` is neither variant, or an ``OpenCvFisheyeLens`` lacks a K, has an
            invalid one or has a bound inside its image.
    """
    if isinstance(lens, PinholeLens):
        return
    if not isinstance(lens, OpenCvFisheyeLens):
        raise ValueError(f"lens must be a PinholeLens or an OpenCvFisheyeLens (got {lens!r})")
    if matrix is None or resolution is None:
        raise ValueError(
            "an OpenCvFisheyeLens requires the camera's measured intrinsic_matrix and "
            "intrinsics_source_resolution"
        )
    # resizing to its own resolution validates a recorded K against it and returns it as floats
    matrix = resize_camera_intrinsics(matrix, resolution, resolution)
    horizontal, vertical = farthest_pixel_edge(matrix, resolution)
    edge = np.hypot(horizontal / matrix[0, 0], vertical / matrix[1, 1])
    if lens.radius(math.radians(lens.max_fov_deg) / 2) <= edge:
        raise ValueError(
            f"OpenCvFisheyeLens.max_fov_deg={lens.max_fov_deg} falls inside the calibrated "
            "image: Newton would blank the pixels past it, which RTX renders"
        )


def lens_from_record(record: Mapping[str, object]) -> CameraLens:
    """The lens a camera record states: its ``fisheye`` entry, or the pinhole without one.

    Records that predate the fisheye lens carry no ``fisheye`` key, so their bytes and
    digests are unchanged; an explicit null or a malformed entry is refused.

    Raises:
        ValueError: The ``fisheye`` entry is not exactly ``coefficients`` and
            ``max_fov_deg``, or ``OpenCvFisheyeLens`` refuses its values.
    """
    if "fisheye" not in record:
        return PinholeLens()
    fisheye = record["fisheye"]
    if not isinstance(fisheye, Mapping) or set(fisheye) != {"coefficients", "max_fov_deg"}:
        raise ValueError(
            f"a fisheye record holds exactly coefficients and max_fov_deg (got {fisheye!r})"
        )
    return OpenCvFisheyeLens(**fisheye)


class CameraProjection(TypedDict, total=False):
    # an OpenCvFisheyeLens's record; absent for the pinhole (lens_from_record)
    fisheye: FisheyeCalibration


class CameraCalibration(CameraProjection):
    """Recorded projection and nominal base- or link-frame pose of one RGB stream."""

    stream: str
    mounted: bool
    link: str | None
    pos: list[float]
    quat_xyzw: list[float]
    height: int
    width: int
    intrinsic_matrix: list[list[float]] | None
    intrinsics_source_resolution: list[int] | None
    focal_length_mm: float
    horizontal_aperture_mm: float


class CameraRecord(CameraCalibration):
    """A recorded camera calibration with its identified physical cell camera."""

    cell_camera: str


def _camera_resolution(resolution: Sequence[int], name: str) -> tuple[int, int]:
    # a recorded resolution is plan data: a non-iterable or an integer past the float range
    # is refused here by name, not as a TypeError/OverflowError in the caller's K arithmetic
    values = tuple(resolution) if isinstance(resolution, Iterable) else ()
    if len(values) != 2 or any(
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or not 0 < value <= sys.float_info.max
        for value in values
    ):
        raise ValueError(f"{name} must contain positive integer width and height.")
    return int(values[0]), int(values[1])


def resize_camera_intrinsics(
    matrix: ArrayLike,
    source_resolution: Sequence[int],
    output_resolution: Sequence[int],
) -> NDArray[np.float64]:
    """Resize zero-distortion K using OpenCV's integer-center, half-pixel convention.

    Source K is never modified. Image flips remain ImagePreprocNode's concern;
    this matrix describes the native, unflipped sensor image.

    Args:
        matrix: Finite 3x3 pinhole K with zero skew and an in-image principal point.
        source_resolution: Width and height at which K was measured.
        output_resolution: Desired sensor width and height.

    Returns:
        A resized copy of K in integer-center pixel coordinates.

    Raises:
        ValueError: K or either resolution is invalid.
    """
    source_width, source_height = _camera_resolution(source_resolution, "source_resolution")
    width, height = _camera_resolution(output_resolution, "output_resolution")
    matrix = np.asarray(matrix)
    if matrix.shape != (3, 3) or matrix.dtype.kind not in "iuf":
        raise ValueError("Camera intrinsic matrix must be a numeric 3x3 matrix.")
    matrix = matrix.astype(float, copy=True)
    if (
        not np.isfinite(matrix).all()
        or matrix[0, 0] <= 0
        or matrix[1, 1] <= 0
        or not np.allclose(matrix[2], (0.0, 0.0, 1.0), rtol=0, atol=1e-12)
        or abs(matrix[0, 1]) > 1e-12
        or abs(matrix[1, 0]) > 1e-12
        or not -0.5 <= matrix[0, 2] < source_width - 0.5
        or not -0.5 <= matrix[1, 2] < source_height - 0.5
    ):
        raise ValueError(
            "Camera K requires finite positive focal lengths, zero skew and an in-image principal point."
        )
    return _scaled_intrinsics(matrix, (source_width, source_height), (width, height))


def _scaled_intrinsics(
    matrix: ArrayLike, source_resolution: Sequence[int], output_resolution: Sequence[int]
) -> NDArray[np.float64]:
    """K resized from source to output resolution (integer-center convention), unchecked."""
    source_width, source_height = source_resolution
    width, height = output_resolution
    matrix = np.array(matrix, dtype=float)
    scale_x, scale_y = width / source_width, height / source_height
    matrix[0, 0] *= scale_x
    matrix[1, 1] *= scale_y
    matrix[0, 2] = (matrix[0, 2] + 0.5) * scale_x - 0.5
    matrix[1, 2] = (matrix[1, 2] + 0.5) * scale_y - 0.5
    return matrix


# The renderer a measured K renders on (its off-axis lens is RTX's), and the renderers whose
# fixed cameras render the centred projection from focal length and aperture instead.
MEASURED_INTRINSICS_RENDERER = "isaac_rtx"
CENTRED_PROJECTION_RENDERERS = ("ovrtx", "newton_warp")


def fixed_camera_intrinsics(
    matrices: Mapping[str, ArrayLike] | None,
    source_resolution: Sequence[int] | None,
    *,
    renderer_type: str,
) -> tuple[Mapping[str, ArrayLike] | None, Sequence[int] | None]:
    """The fixed cameras' (K, source resolution) the renderer renders.

    isaac_rtx renders the calibration as given; ovrtx and newton_warp render the centred
    projection from focal length and aperture, so a measured K is dropped there. A mounted
    camera has no such alternative: its K stays isaac_rtx-only (``require_intrinsics_renderer``).

    Args:
        matrices: The calibration's K keyed by camera side, or None for a pinhole calibration.
        source_resolution: The width and height K was measured at, or None with no K.
        renderer_type: The env's renderer.

    Returns:
        The calibration's pair on isaac_rtx, else ``(None, None)``.

    Raises:
        ValueError: The renderer is none of isaac_rtx, ovrtx and newton_warp, whether or not
            the calibration carries a K.
    """
    if renderer_type == MEASURED_INTRINSICS_RENDERER:
        return matrices, source_resolution
    if renderer_type in CENTRED_PROJECTION_RENDERERS:
        return None, None
    raise ValueError(
        f"Unsupported camera renderer {renderer_type!r}: the fixed cameras render on "
        f"{MEASURED_INTRINSICS_RENDERER} (measured K) or "
        f"{' / '.join(CENTRED_PROJECTION_RENDERERS)} (centred projection)."
    )


# Whether each renderer renders a camera from the sensor's pose data rather than its USD prim:
# isaac_rtx renders the prim's live transform, so a link-mounted camera follows its link;
# newton_warp renders the sensor's poses; ovrtx binds each camera prim's own world transform
# (omni:resetXformStack) and renders only the pose the sensor writes to it.
POSE_FROM_SENSOR_DATA = {"isaac_rtx": False, "newton_warp": True, "ovrtx": True}


def camera_refreshes_pose(renderer_type: str, *, mounted: bool) -> bool:
    """Whether a camera sensor re-reads its pose before every capture.

    The value of Isaac Lab's ``CameraCfg.update_latest_camera_pose``. A link-mounted camera
    moves with its link between captures, so it refreshes on a renderer that renders the
    sensor's poses. A world- or camera-parented camera moves only at reset, through
    ``Camera.set_world_poses``, which writes the new pose through to the renderer itself.

    Args:
        renderer_type: The env's renderer.
        mounted: Whether the camera rides a robot link.

    Raises:
        ValueError: The renderer is none of isaac_rtx, newton_warp and ovrtx, mounted or not.
    """
    if renderer_type not in POSE_FROM_SENSOR_DATA:
        raise ValueError(
            f"Unsupported camera renderer renderer_cfg.renderer_type={renderer_type!r}: the "
            f"camera pose rule covers {', '.join(POSE_FROM_SENSOR_DATA)}."
        )
    return mounted and POSE_FROM_SENSOR_DATA[renderer_type]


def checked_camera_intrinsics(
    matrices: Mapping[str, ArrayLike] | None,
    source_resolution: Sequence[int] | None,
    output_resolution: Sequence[int],
    *,
    sides: tuple[str, ...],
) -> dict[str, NDArray[np.float64]]:
    """Validate optional per-camera intrinsics, returning resized active-side copies.

    The calibration's own check, renderer aside: a camera cfg runs it when it is
    built, and ``require_intrinsics_renderer`` adds the renderer's.

    Args:
        matrices: K keyed by camera side, or None for a pinhole calibration.
        source_resolution: Calibration width and height, or None with no matrices.
        output_resolution: Desired sensor width and height.
        sides: The active camera sides; the matrices may carry only these.

    Returns:
        Active-side K copies, or an empty dictionary for a pinhole calibration.

    Raises:
        ValueError: Intrinsics are incomplete or invalid.
    """
    if matrices is None and source_resolution is None:
        return {}
    if matrices is None or source_resolution is None:
        raise ValueError(
            "intrinsic_matrices and intrinsics_source_resolution must be supplied together."
        )
    allowed = set(sides)
    if not isinstance(matrices, Mapping) or set(matrices) - allowed:
        raise ValueError(
            f"intrinsic_matrices must be keyed by camera sides {'/'.join(sorted(allowed))}."
        )
    missing = set(sides) - set(matrices)
    if missing:
        raise ValueError(f"Missing camera intrinsic matrices for {sorted(missing)}.")
    resized = {
        side: resize_camera_intrinsics(matrix, source_resolution, output_resolution)
        for side, matrix in matrices.items()
    }
    return {side: resized[side] for side in sides}


def require_intrinsics_renderer(has_intrinsics: bool, renderer_type: str) -> None:
    """A measured K renders only on isaac_rtx (its off-axis lens is RTX's).

    Raises:
        ValueError: ``has_intrinsics`` on any other renderer.
    """
    if has_intrinsics and renderer_type != MEASURED_INTRINSICS_RENDERER:
        raise ValueError(
            f"Full camera intrinsics require renderer_type='isaac_rtx', not {renderer_type!r}."
        )


def active_camera_intrinsics(
    matrices: Mapping[str, ArrayLike] | None,
    source_resolution: Sequence[int] | None,
    output_resolution: Sequence[int],
    sides: tuple[str, ...],
) -> dict[str, NDArray[np.float64]]:
    """The active sides' K resized to the render size, or ``{}`` with no K.

    Pure math for a calibration ``checked_camera_intrinsics`` already accepted (the camera
    cfgs check theirs when built), so a node's setup does not check it again.
    """
    if matrices is None:
        return {}
    return {
        side: _scaled_intrinsics(matrices[side], source_resolution, output_resolution)
        for side in sides
    }


def author_rtx_camera_intrinsics(
    prim: Usd.Prim, matrix: ArrayLike, resolution: Sequence[int], lens: CameraLens
) -> None:
    """Author Isaac 6's off-axis lens with an explicit RTX pixel-center adapter.

    OmniLens uses pixel-corner coordinates: cx/cy + 0.5 makes rendered image
    indices agree with OpenCV integer-center K. This is not a calibration
    correction. A pinhole's source distortion must already be zero/rectified;
    an OpenCV fisheye keeps its calibrated KB4 coefficients unchanged.

    Args:
        prim: Camera prototype to author before environment cloning.
        matrix: K in integer-center pixels at the sensor resolution.
        resolution: Sensor width and height.
        lens: The camera's projection.

    Raises:
        ValueError: The prim, aperture, matrix, resolution or lens is invalid.
    """
    from pxr import Gf, Sdf, UsdGeom

    if not prim.IsA(UsdGeom.Camera):
        raise ValueError(f"Expected a USD Camera prim, got {prim.GetPath()}.")
    matrix = resize_camera_intrinsics(matrix, resolution, resolution)
    if isinstance(lens, PinholeLens):
        schema, model = "OmniLensDistortionOpenCvPinholeAPI", "opencvPinhole"
        distortion = dict.fromkeys(
            ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6", "s1", "s2", "s3", "s4"), 0.0
        )
    elif isinstance(lens, OpenCvFisheyeLens):
        schema, model = "OmniLensDistortionOpenCvFisheyeAPI", "opencvFisheye"
        distortion = dict(zip(("k1", "k2", "k3", "k4"), lens.coefficients, strict=True))
    else:
        raise ValueError(f"lens must be a PinholeLens or an OpenCvFisheyeLens (got {lens!r})")
    camera = UsdGeom.Camera(prim)
    aperture = camera.GetHorizontalApertureAttr().Get()
    if not np.isfinite(aperture) or aperture <= 0:
        raise ValueError("Camera horizontal aperture must be finite and positive.")
    focal_length = matrix[0, 0] * aperture / resolution[0]
    camera.CreateFocalLengthAttr(float(focal_length))
    camera.CreateVerticalApertureAttr(float(focal_length * resolution[1] / matrix[1, 1]))
    lens_matrix = matrix.copy()
    lens_matrix[0, 2] += OPENCV_TO_RENDERER_PIXEL_OFFSET
    lens_matrix[1, 2] += OPENCV_TO_RENDERER_PIXEL_OFFSET
    prim.AddAppliedSchema(schema)
    prim.CreateAttribute("omni:lensdistortion:model", Sdf.ValueTypeNames.Token, custom=False).Set(
        model
    )
    values = {
        "fx": lens_matrix[0, 0],
        "fy": lens_matrix[1, 1],
        "cx": lens_matrix[0, 2],
        "cy": lens_matrix[1, 2],
    }
    values.update(distortion)
    for name, value in values.items():
        prim.CreateAttribute(
            f"omni:lensdistortion:{model}:{name}", Sdf.ValueTypeNames.Float, custom=False
        ).Set(float(value))
    prim.CreateAttribute(
        f"omni:lensdistortion:{model}:imageSize", Sdf.ValueTypeNames.Int2, custom=False
    ).Set(Gf.Vec2i(*resolution))
    prim.CreateAttribute("dextrah:camera:intrinsicMatrix", Sdf.ValueTypeNames.Matrix3d).Set(
        Gf.Matrix3d(*matrix.reshape(-1).tolist())
    )
    prim.CreateAttribute(
        "dextrah:camera:rendererPixelCenterOffset", Sdf.ValueTypeNames.Double2
    ).Set(Gf.Vec2d(0.5, 0.5))


# Prim name of the link-mounted camera. Not ``Camera``: the fixed cameras' view
# regex ``/World/envs/env_.*/Camera`` spans path segments, so a same-named prim
# under the robot would be collected into their views (two prims per env).
MOUNTED_CAMERA_PRIM_NAME = "MountedCamera"
# Side name of the link-mounted camera: tensors img_wrist_raw / depth_wrist /
# mask_wrist and CAMERA_TRANSFORM_TENSORS["wrist"].
MOUNTED_CAMERA_SIDE = "wrist"


def compose_mounted_camera_transform(
    body_pose_xyzw: torch.Tensor,
    mount_pos: torch.Tensor,
    mount_quat_xyzw: torch.Tensor,
    env_origins: torch.Tensor,
) -> torch.Tensor:
    """Env-relative camera pose of a camera mounted on a link.

    Args:
        body_pose_xyzw: Link pose in the world frame, (N, 7) as XYZ + XYZW.
        mount_pos: Camera position in the link frame, (N, 3).
        mount_quat_xyzw: Camera orientation in the link frame, (N, 4) XYZW.
        env_origins: Per-env world origins, (N, 3).

    Returns:
        (N, 7) XYZ + XYZW camera pose relative to each env origin.
    """
    body_pos = body_pose_xyzw[:, :3]
    body_quat = body_pose_xyzw[:, 3:7]
    position = body_pos + quat_apply_xyzw(body_quat, mount_pos) - env_origins
    orientation = quat_mul_xyzw(body_quat, mount_quat_xyzw)
    return torch.cat((position, orientation), dim=-1)
