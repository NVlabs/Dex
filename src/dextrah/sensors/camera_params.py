"""The frozen camera records: what a robot's fixed camera and a link-mounted camera are.

A record holds the robot's facts only — pose, the pinhole spawn intrinsics, the measured K
and the resolution it was measured at, the lens, the mount link — built from the robot's
calibration (``src/dextrah/robots/<robot>/camera_calibration.py`` through the robot cell's
cameras). The choices a task makes about a camera (render size, modalities, image flips, far
clip, mask depth, pose jitter) are not record fields: they stay on the task's overridable
``camera_rig`` cfgs.

The program's camera cfgs are built from these records, so each calibration number has one
source. Frozen with tuple contents, so a record cannot change after its checks ran; the
cfgs receive copies of its values.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np

from dextrah.geometry.transforms import pose_xyzw_from_transform
from dextrah.sensors.camera import (
    MOUNTED_CAMERA_SIDE,
    CameraLens,
    checked_camera_intrinsics,
    require_lens_intrinsics,
)

if TYPE_CHECKING:
    from dextrah.robots.cell import FixedCameraCfg, MountedCameraCfg

Matrix = tuple[tuple[float, ...], ...]


def _require_tuple(field: str, value: object, length: int) -> None:
    if not isinstance(value, tuple) or len(value) != length:
        raise ValueError(f"{field} must be a {length}-tuple (got {value!r})")


def _require_positive(field: str, value: float) -> None:
    if not value > 0:
        raise ValueError(f"{field} must be positive (got {value!r})")


def _require_matrix(field: str, value: object) -> None:
    if value is not None and not (
        isinstance(value, tuple) and all(isinstance(row, tuple) for row in value)
    ):
        raise ValueError(f"{field} must be a tuple of row tuples or None")


@dataclasses.dataclass(frozen=True)
class MountedCameraParams:
    """A camera riding a robot link.

    Attributes:
        parent_body: The link the camera rides.
        mount_pos: The camera's XYZ in the link frame (its ROS optical frame).
        mount_quat: The camera's XYZW orientation in the link frame.
        focal_length_mm: The pinhole spawn focal length.
        horizontal_aperture_mm: The pinhole spawn aperture.
        intrinsic_matrix: The measured K, or None.
        intrinsics_source_resolution: The (width, height) K was measured at, or None.
        lens: The projection about K (``CellCameraCfg.lens``).
    """

    parent_body: str
    mount_pos: tuple[float, float, float]
    mount_quat: tuple[float, float, float, float]
    focal_length_mm: float
    horizontal_aperture_mm: float
    intrinsic_matrix: Matrix | None
    intrinsics_source_resolution: tuple[int, int] | None
    lens: CameraLens

    def __post_init__(self) -> None:
        if not isinstance(self.parent_body, str) or not self.parent_body:
            raise ValueError(
                f"MountedCameraParams: parent_body must name a link (got {self.parent_body!r})"
            )
        _require_tuple("MountedCameraParams.mount_pos", self.mount_pos, 3)
        _require_tuple("MountedCameraParams.mount_quat", self.mount_quat, 4)
        _require_positive("MountedCameraParams.focal_length_mm", self.focal_length_mm)
        _require_positive("MountedCameraParams.horizontal_aperture_mm", self.horizontal_aperture_mm)
        _require_matrix("MountedCameraParams.intrinsic_matrix", self.intrinsic_matrix)
        source = self.intrinsics_source_resolution
        checked_camera_intrinsics(
            self.intrinsic_matrices(), source, source, sides=(MOUNTED_CAMERA_SIDE,)
        )
        require_lens_intrinsics(self.lens, self.intrinsic_matrix, source)

    def intrinsic_matrices(self) -> dict[str, Matrix] | None:
        """The measured K keyed by ``MOUNTED_CAMERA_SIDE``, or None for the pinhole."""
        if self.intrinsic_matrix is None:
            return None
        return {MOUNTED_CAMERA_SIDE: self.intrinsic_matrix}


def mounted_camera_params(camera: MountedCameraCfg) -> MountedCameraParams:
    """The record of a robot cell's mounted camera: its link, its pose in that link (the
    ``parent_T_cam`` calibration) and its intrinsics."""
    from scipy.spatial.transform import Rotation as R

    mount = np.asarray(camera.parent_T_cam, dtype=np.float64).reshape(4, 4)
    return MountedCameraParams(
        parent_body=camera.parent_body,
        mount_pos=tuple(mount[:3, 3].tolist()),
        mount_quat=tuple(R.from_matrix(mount[:3, :3]).as_quat().tolist()),
        focal_length_mm=camera.focal_length_mm,
        horizontal_aperture_mm=camera.horizontal_aperture_mm,
        intrinsic_matrix=camera.intrinsic_matrix,
        intrinsics_source_resolution=camera.intrinsics_source_resolution,
        lens=camera.lens,
    )


@dataclasses.dataclass(frozen=True)
class FixedCameraParams:
    """One camera fixed in the robot cell, on its own (the program's per-camera record).

    Attributes:
        pos: The camera's XYZ in the robot base frame.
        quat_xyzw: The camera's XYZW orientation in the robot base frame.
        focal_length_mm: The pinhole spawn focal length.
        horizontal_aperture_mm: The pinhole spawn aperture.
        intrinsic_matrix: The measured K, or None.
        intrinsics_source_resolution: The (width, height) K was measured at, or None.
        lens: The projection about K (``CellCameraCfg.lens``).
    """

    pos: tuple[float, float, float]
    quat_xyzw: tuple[float, float, float, float]
    focal_length_mm: float
    horizontal_aperture_mm: float
    intrinsic_matrix: Matrix | None
    intrinsics_source_resolution: tuple[int, int] | None
    lens: CameraLens

    def __post_init__(self) -> None:
        _require_tuple("FixedCameraParams.pos", self.pos, 3)
        _require_tuple("FixedCameraParams.quat_xyzw", self.quat_xyzw, 4)
        _require_positive("FixedCameraParams.focal_length_mm", self.focal_length_mm)
        _require_positive("FixedCameraParams.horizontal_aperture_mm", self.horizontal_aperture_mm)
        _require_matrix("FixedCameraParams.intrinsic_matrix", self.intrinsic_matrix)
        source = self.intrinsics_source_resolution
        matrices = None if self.intrinsic_matrix is None else {"camera": self.intrinsic_matrix}
        checked_camera_intrinsics(matrices, source, source, sides=("camera",))
        require_lens_intrinsics(self.lens, self.intrinsic_matrix, source)


def fixed_camera_params(camera: FixedCameraCfg) -> FixedCameraParams:
    """The record of a robot cell's fixed camera: its ``robot_T_cam`` pose and its intrinsics."""
    pos, quat_xyzw = pose_xyzw_from_transform(
        np.asarray(camera.robot_T_cam, dtype=np.float64).reshape(4, 4)
    )
    return FixedCameraParams(
        pos=pos,
        quat_xyzw=quat_xyzw,
        focal_length_mm=camera.focal_length_mm,
        horizontal_aperture_mm=camera.horizontal_aperture_mm,
        intrinsic_matrix=camera.intrinsic_matrix,
        intrinsics_source_resolution=camera.intrinsics_source_resolution,
        lens=camera.lens,
    )


def camera_in_camera(parent: FixedCameraCfg, camera: FixedCameraCfg) -> np.ndarray:
    """``camera``'s 4x4 pose in ``parent``'s frame, ``inv(robot_T_parent) @ robot_T_camera`` —
    derived from the two calibrations, never stored."""
    parent_tf = np.asarray(parent.robot_T_cam, dtype=np.float64).reshape(4, 4)
    camera_tf = np.asarray(camera.robot_T_cam, dtype=np.float64).reshape(4, 4)
    return np.linalg.inv(parent_tf) @ camera_tf
