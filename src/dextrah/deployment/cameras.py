"""Artifact-owned camera geometry and machine-owned transport bindings.

Raw frames keep the artifact's size. Calibration is recorded at training; the cell only
identifies the installed camera and checks that its calibration still agrees.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from dextrah.deployment.program.schema import validate_plan
from dextrah.geometry.transforms import transform_from_pose_xyzw
from dextrah.robots.cell import FixedCameraCfg, MountedCameraCfg, RobotCellCfg
from dextrah.sensors.camera import (
    CameraCalibration,
    CameraRecord,
    lens_from_record,
    resize_camera_intrinsics,
)

CALIBRATION_ATOL = 1e-6


@dataclass(frozen=True)
class DeployCamera:
    """One artifact RGB input and its uniquely identified physical camera."""

    port: str
    stream: str
    cell_camera: str
    mounted: bool
    height: int
    width: int
    record: CameraRecord


def program_cameras(plan: dict[str, Any], cell: RobotCellCfg) -> tuple[DeployCamera, ...]:
    """Resolve every robot-process RGB input from the plan and check it against the cell."""
    validate_plan(plan, source="camera discovery")
    records = cast(dict[str, CameraRecord], plan["camera_records"])
    cameras = []
    problems = []
    cell_ports: dict[str, str] = {}
    for port, record in records.items():
        key = record["cell_camera"]
        if key not in cell.cameras:
            problems.append(f"{port}: recorded cell_camera {key!r} is not in the cell")
            continue
        camera = cell.cameras[key]
        if not _same_pose(record, camera):
            problems.append(f"{port}: recorded pose/link differs from cell camera {key!r}")
        problems.extend(_intrinsic_problems(port, record, key, camera))
        if key in cell_ports:
            problems.append(f"{port} and {cell_ports[key]} identify the same cell camera {key!r}")
        cell_ports[key] = port
        cameras.append(
            DeployCamera(
                port,
                record["stream"],
                key,
                record["mounted"],
                record["height"],
                record["width"],
                record,
            )
        )
    if problems:
        raise ValueError(
            f"cell {cell.profile_cfg.name!r} does not match recorded cameras:\n  "
            + "\n  ".join(problems)
        )
    return tuple(cameras)


def _same_pose(record: CameraCalibration, camera: FixedCameraCfg | MountedCameraCfg) -> bool:
    if isinstance(camera, FixedCameraCfg) and record["link"] is None and not record["mounted"]:
        calibration = camera.robot_T_cam
    elif (
        isinstance(camera, MountedCameraCfg)
        and record["link"] == camera.parent_body
        and record["mounted"]
    ):
        calibration = camera.parent_T_cam
    else:
        return False
    pose = transform_from_pose_xyzw(record["pos"], record["quat_xyzw"])
    return bool(np.allclose(np.reshape(calibration, (4, 4)), pose, rtol=0, atol=CALIBRATION_ATOL))


def _intrinsic_problems(
    port: str, record: CameraCalibration, key: str, camera: FixedCameraCfg | MountedCameraCfg
) -> list[str]:
    problems = []
    if lens_from_record(record) != camera.lens:
        problems.append(f"{port}: recorded lens differs from cell camera {key!r}")
    if record["intrinsic_matrix"] is not None:
        if camera.intrinsic_matrix is None:
            problems.append(f"{port}: recorded intrinsic_matrix has no measured cell calibration")
        else:
            output = (record["width"], record["height"])
            recorded_k = resize_camera_intrinsics(
                record["intrinsic_matrix"], record["intrinsics_source_resolution"], output
            )
            cell_k = resize_camera_intrinsics(
                camera.intrinsic_matrix, camera.intrinsics_source_resolution, output
            )
            if not np.allclose(recorded_k, cell_k, rtol=0, atol=CALIBRATION_ATOL):
                problems.append(
                    f"{port}: recorded intrinsic_matrix differs from cell camera {key!r}"
                )
    return problems


def bind_yaml_cameras(
    yaml_cameras: Mapping[str, Any],
    cameras: Sequence[DeployCamera],
    cell_name: str,
    cell: RobotCellCfg,
    *,
    reserved: Mapping[str, int],
) -> dict[str, int]:
    """Bind exactly the artifact's cameras by cell key; collect all yaml errors at once.

    Empty bindings mean program sim SHM only; a non-empty block on a plan that streams no
    camera is refused. No resolution, rate or preprocessing choice belongs in this mapping.
    Reserved ports name the other services of this launch.
    """
    if not isinstance(yaml_cameras, Mapping):
        raise ValueError("cameras must be a mapping of cell camera keys to TCP ports")
    if not yaml_cameras:
        return {}
    problems = []
    if not cameras:
        problems.append("cameras: the plan streams no camera")
    expected = {camera.cell_camera: camera for camera in cameras}
    for camera in cameras:
        if camera.cell_camera not in yaml_cameras:
            problems.append(
                f"{camera.port}: missing binding for cell camera {camera.cell_camera!r}"
            )
    used = dict((port, name) for name, port in reserved.items())
    bindings = {}
    for key, port in yaml_cameras.items():
        if key in ("left_port", "right_port", "wrist_port"):
            stream = key.removesuffix("_port")
            matches = [camera.cell_camera for camera in cameras if camera.stream == stream]
            successor = matches[0] if len(matches) == 1 else "the recorded cell camera key"
            problems.append(f"cameras.{key} is retired; use cameras.{successor}")
        elif key not in cell.cameras:
            problems.append(
                f"cameras.{key} is not a camera of cell {cell_name!r}; cameras are {sorted(cell.cameras)}"
            )
        elif key not in expected:
            problems.append(f"cameras.{key} binds an unused cell camera")
        if type(port) is not int or not 1 <= port <= 65535:
            problems.append(f"cameras.{key}: port must be an integer in 1..65535, got {port!r}")
        elif port in used:
            problems.append(f"cameras.{key}: port {port} collides with {used[port]}")
        else:
            used[port] = f"cameras.{key}"
            if key in expected:
                bindings[expected[key].port] = port
    if problems:
        raise ValueError("camera bindings refused:\n  " + "\n  ".join(problems))
    return bindings
