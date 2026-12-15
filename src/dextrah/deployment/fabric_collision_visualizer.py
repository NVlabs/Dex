"""Fabric collision geometry for the viser debug view: obstacle markers and wall arrows."""

from __future__ import annotations

import math
from typing import TypedDict

import torch

from dextrah.fabric.world import (
    ONE_SIDED_BOUNDARY_DEBUG_KEY,
    FabricWorld,
)

_WALL_PLANE_THICKNESS = 0.006
_WALL_ARROW_SHAFT_OFFSET = 0.05
_WALL_ARROW_HEAD_OFFSET = 0.11

Point3 = tuple[float, float, float]
Color4 = tuple[float, float, float, float]


class FabricObstacleMarkerData(TypedDict):
    """Batched tensor data used to construct collision debug geometry."""

    positions: torch.Tensor
    orientations: torch.Tensor
    scales: torch.Tensor
    marker_indices: torch.Tensor
    arrow_positions: torch.Tensor
    arrow_orientations: torch.Tensor
    arrow_marker_indices: torch.Tensor
    arrow_scales: torch.Tensor


class FabricObstacleLineData(TypedDict):
    """Viewport line data for obstacle outlines and wall arrows."""

    starts: list[Point3]
    ends: list[Point3]
    colors: list[Color4]
    widths: list[float]


def _parse_values(value: str, expected_count: int, field_name: str) -> list[float]:
    values = [float(component) for component in value.split()]
    if len(values) != expected_count:
        raise ValueError(
            f"Fabric obstacle {field_name} must contain {expected_count} values, got {len(values)}"
        )
    return values


def _normal_to_arrow_quaternion(
    normal: Point3,
) -> tuple[float, float, float, float]:
    """Return XYZW rotation taking the arrow's +X axis to ``normal``."""
    root_half = math.sqrt(0.5)
    rotations = {
        (1.0, 0.0, 0.0): (0.0, 0.0, 0.0, 1.0),
        (-1.0, 0.0, 0.0): (0.0, 0.0, 1.0, 0.0),
        (0.0, 1.0, 0.0): (0.0, 0.0, root_half, root_half),
        (0.0, -1.0, 0.0): (0.0, 0.0, -root_half, root_half),
        (0.0, 0.0, 1.0): (0.0, -root_half, 0.0, root_half),
        (0.0, 0.0, -1.0): (0.0, root_half, 0.0, root_half),
    }
    try:
        return rotations[tuple(float(component) for component in normal)]
    except KeyError as exc:
        raise ValueError(f"Wall debug normal must be axis-aligned, got {normal}") from exc


def build_fabric_obstacle_marker_data(
    world_dict: FabricWorld,
    env_origins: torch.Tensor,
    robot_base_pos: tuple[float, float, float],
    transform_overrides: dict[str, torch.Tensor] | None = None,
) -> FabricObstacleMarkerData:
    """Build marker poses for every Fabric obstacle in every environment.

    Ordinary box meshes are represented directly. One-sided wall proxies are
    represented by only their original workspace-facing plane plus an arrow
    pointing toward the valid workspace.

    Args:
        world_dict: Fabric collision world definition.
        env_origins: Per-environment world origins.
        robot_base_pos: Robot-base offset within each environment.
        transform_overrides: Optional live obstacle transforms keyed by name.

    Returns:
        Batched marker tensors for obstacles and wall-normal arrows.
    """
    device = env_origins.device
    dtype = env_origins.dtype
    num_envs = env_origins.shape[0]
    base_offset = torch.as_tensor(robot_base_pos, device=device, dtype=dtype)

    positions: list[torch.Tensor] = []
    orientations: list[torch.Tensor] = []
    scales: list[torch.Tensor] = []
    marker_indices: list[int] = []
    arrow_positions: list[torch.Tensor] = []
    arrow_orientations: list[torch.Tensor] = []
    arrow_marker_indices: list[int] = []
    if transform_overrides is None:
        transform_overrides = {}

    for name, obstacle in world_dict.items():
        obstacle_type = obstacle["type"]
        if obstacle_type != "box":
            raise ValueError(
                f"Fabric collision visualization currently supports box obstacles; "
                f"{name!r} has type {obstacle_type!r}"
            )

        env_index = obstacle["env_index"]
        env_ids = range(num_envs) if env_index == "all" else (int(env_index),)
        debug_boundary = obstacle.get(ONE_SIDED_BOUNDARY_DEBUG_KEY)

        if debug_boundary is None:
            transform = _parse_values(obstacle["transform"], 7, "transform")
            scale = _parse_values(obstacle["scaling"], 3, "scaling")
            local_position = transform[:3]
            orientation = transform[3:]
            marker_index = 0
        else:
            transform = _parse_values(debug_boundary["transform"], 7, "transform")
            original_scale = _parse_values(debug_boundary["scaling"], 3, "scaling")
            normal = debug_boundary["valid_normal"]
            arrow_orientation = _normal_to_arrow_quaternion(normal)
            axis = next(i for i, component in enumerate(normal) if component)

            # Put the thin visualization rectangle just behind the exact
            # workspace boundary, so its visible face coincides with the plane
            # used by collision avoidance and does not intrude into the workspace.
            boundary = transform[axis] + normal[axis] * original_scale[axis] * 0.5
            scale = list(original_scale)
            scale[axis] = _WALL_PLANE_THICKNESS
            local_position = list(transform[:3])
            local_position[axis] = boundary - normal[axis] * _WALL_PLANE_THICKNESS * 0.5
            orientation = transform[3:]
            marker_index = 1

            arrow_shaft_position = list(transform[:3])
            arrow_shaft_position[axis] = boundary + normal[axis] * _WALL_ARROW_SHAFT_OFFSET
            arrow_head_position = list(transform[:3])
            arrow_head_position[axis] = boundary + normal[axis] * _WALL_ARROW_HEAD_OFFSET
        for env_id in env_ids:
            world_offset = env_origins[env_id] + base_offset
            transform_override = transform_overrides.get(name)
            if transform_override is None:
                position = torch.as_tensor(local_position, device=device, dtype=dtype)
                orientation_tensor = torch.as_tensor(orientation, device=device, dtype=dtype)
            else:
                if debug_boundary is not None:
                    raise ValueError(f"Dynamic transform override is unsupported for wall {name!r}")
                position = transform_override[env_id, :3]
                orientation_tensor = transform_override[env_id, 3:]
            positions.append(position + world_offset)
            orientations.append(orientation_tensor)
            scales.append(torch.as_tensor(scale, device=device, dtype=dtype))
            marker_indices.append(marker_index)

            if debug_boundary is not None:
                for arrow_position, arrow_marker_index in (
                    (arrow_shaft_position, 0),
                    (arrow_head_position, 1),
                ):
                    arrow_positions.append(
                        torch.as_tensor(arrow_position, device=device, dtype=dtype) + world_offset
                    )
                    arrow_orientations.append(
                        torch.as_tensor(arrow_orientation, device=device, dtype=dtype)
                    )
                    arrow_marker_indices.append(arrow_marker_index)

    def stack_tensors(values: list[torch.Tensor], width: int) -> torch.Tensor:
        if values:
            return torch.stack(values)
        return torch.empty((0, width), device=device, dtype=dtype)

    def stack_indices(values: list[int]) -> torch.Tensor:
        if values:
            return torch.tensor(values, device=device, dtype=torch.int32)
        return torch.empty((0,), device=device, dtype=torch.int32)

    return {
        "positions": stack_tensors(positions, 3),
        "orientations": stack_tensors(orientations, 4),
        "scales": stack_tensors(scales, 3),
        "marker_indices": stack_indices(marker_indices),
        "arrow_positions": stack_tensors(arrow_positions, 3),
        "arrow_orientations": stack_tensors(arrow_orientations, 4),
        "arrow_marker_indices": stack_indices(arrow_marker_indices),
        "arrow_scales": torch.full((len(arrow_positions), 3), 1.0, device=device, dtype=dtype),
    }


def _quaternion_xyzw_to_matrix(quaternion: torch.Tensor) -> torch.Tensor:
    """Convert one XYZW quaternion to a 3x3 rotation matrix."""
    quaternion = quaternion / torch.linalg.vector_norm(quaternion)
    x, y, z, w = quaternion.unbind()
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        )
    ).reshape(3, 3)


def _box_corners(
    center: torch.Tensor,
    orientation: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    signs = center.new_tensor(
        [
            [-1, -1, -1],
            [-1, -1, 1],
            [-1, 1, -1],
            [-1, 1, 1],
            [1, -1, -1],
            [1, -1, 1],
            [1, 1, -1],
            [1, 1, 1],
        ]
    )
    rotation = _quaternion_xyzw_to_matrix(orientation)
    return (signs * scale * 0.5) @ rotation.T + center


def _append_box_edges(
    starts: list[Point3],
    ends: list[Point3],
    center: torch.Tensor,
    orientation: torch.Tensor,
    scale: torch.Tensor,
) -> None:
    corners = _box_corners(center, orientation, scale)
    edge_indices = (
        (0, 1),
        (0, 2),
        (0, 4),
        (1, 3),
        (1, 5),
        (2, 3),
        (2, 6),
        (3, 7),
        (4, 5),
        (4, 6),
        (5, 7),
        (6, 7),
    )
    for start_index, end_index in edge_indices:
        starts.append(tuple(corners[start_index].tolist()))
        ends.append(tuple(corners[end_index].tolist()))


def _wall_corners(
    center: torch.Tensor,
    orientation: torch.Tensor,
    scale: torch.Tensor,
    valid_normal: torch.Tensor,
) -> torch.Tensor:
    """Return the corners of the original wall's workspace-facing plane."""
    rotation = _quaternion_xyzw_to_matrix(orientation)
    local_normal = rotation.T @ valid_normal
    normal_axis = int(torch.argmax(torch.abs(local_normal)).item())
    tangent_axes = [axis for axis in range(3) if axis != normal_axis]

    # Marker data places the thin cuboid just behind the exact boundary.
    boundary_center = center + valid_normal * scale[normal_axis] * 0.5
    corners = []
    for first_sign, second_sign in ((-1, -1), (-1, 1), (1, 1), (1, -1)):
        corner = torch.zeros(3, device=center.device, dtype=center.dtype)
        corner[tangent_axes[0]] = first_sign * scale[tangent_axes[0]] * 0.5
        corner[tangent_axes[1]] = second_sign * scale[tangent_axes[1]] * 0.5
        corners.append(rotation @ corner + boundary_center)
    return torch.stack(corners)


def _append_wall_outline(
    starts: list[Point3],
    ends: list[Point3],
    center: torch.Tensor,
    orientation: torch.Tensor,
    scale: torch.Tensor,
    valid_normal: torch.Tensor,
) -> None:
    """Append the four edges of the original wall's workspace-facing plane."""
    corners = _wall_corners(center, orientation, scale, valid_normal)
    for index in range(4):
        starts.append(tuple(corners[index].tolist()))
        ends.append(tuple(corners[(index + 1) % 4].tolist()))


def build_fabric_obstacle_line_data(
    world_dict: FabricWorld,
    env_origins: torch.Tensor,
    robot_base_pos: tuple[float, float, float],
    transform_overrides: dict[str, torch.Tensor] | None = None,
) -> FabricObstacleLineData:
    """Build viewport debug lines for obstacles, wall planes, and wall normals.

    Args:
        world_dict: Fabric collision world definition.
        env_origins: Per-environment world origins.
        robot_base_pos: Robot-base offset within each environment.
        transform_overrides: Optional live obstacle transforms keyed by name.

    Returns:
        Line endpoints, colors, and widths.
    """
    marker_data = build_fabric_obstacle_marker_data(
        world_dict, env_origins, robot_base_pos, transform_overrides
    )
    starts: list[Point3] = []
    ends: list[Point3] = []
    colors: list[Color4] = []
    widths: list[float] = []
    wall_index = 0

    for index in range(marker_data["positions"].shape[0]):
        before = len(starts)
        marker_index = int(marker_data["marker_indices"][index].item())
        if marker_index == 0:
            _append_box_edges(
                starts,
                ends,
                marker_data["positions"][index],
                marker_data["orientations"][index],
                marker_data["scales"][index],
            )
            count = len(starts) - before
            colors.extend([(0.1, 0.35, 1.0, 0.6)] * count)
            widths.extend([1.0] * count)
        else:
            shaft_center = marker_data["arrow_positions"][2 * wall_index]
            head_center = marker_data["arrow_positions"][2 * wall_index + 1]
            valid_normal = head_center - shaft_center
            valid_normal /= torch.linalg.vector_norm(valid_normal)
            _append_wall_outline(
                starts,
                ends,
                marker_data["positions"][index],
                marker_data["orientations"][index],
                marker_data["scales"][index],
                valid_normal,
            )
            count = len(starts) - before
            colors.extend([(0.0, 0.9, 1.0, 0.4)] * count)
            widths.extend([1.0] * count)

            arrow_start = shaft_center - valid_normal * 0.04
            arrow_tip = head_center + valid_normal * 0.025
            reference = valid_normal.new_tensor((0.0, 0.0, 1.0))
            if abs(float(valid_normal[2])) > 0.9:
                reference = valid_normal.new_tensor((0.0, 1.0, 0.0))
            tangent = torch.linalg.cross(valid_normal, reference)
            tangent /= torch.linalg.vector_norm(tangent)
            arrow_base = arrow_tip - valid_normal * 0.04
            for line_start, line_end in (
                (arrow_start, arrow_tip),
                (arrow_tip, arrow_base + tangent * 0.025),
                (arrow_tip, arrow_base - tangent * 0.025),
            ):
                starts.append(tuple(line_start.tolist()))
                ends.append(tuple(line_end.tolist()))
                colors.append((0.1, 1.0, 0.2, 0.8))
                widths.append(2.0)
            wall_index += 1

    return {"starts": starts, "ends": ends, "colors": colors, "widths": widths}


def build_fabric_wall_arrow_line_data(
    world_dict: FabricWorld,
    env_origins: torch.Tensor,
    robot_base_pos: tuple[float, float, float],
) -> FabricObstacleLineData:
    """Extract only the inward wall-normal arrows from the line geometry.

    Args:
        world_dict: Fabric collision world definition.
        env_origins: Per-environment world origins.
        robot_base_pos: Robot-base offset within each environment.

    Returns:
        Line data containing only wall-normal arrows.
    """
    lines = build_fabric_obstacle_line_data(world_dict, env_origins, robot_base_pos)
    arrow_color = (0.1, 1.0, 0.2, 0.8)
    indices = [index for index, color in enumerate(lines["colors"]) if color == arrow_color]
    return {
        "starts": [lines["starts"][index] for index in indices],
        "ends": [lines["ends"][index] for index in indices],
        "colors": [lines["colors"][index] for index in indices],
        "widths": [lines["widths"][index] for index in indices],
    }
