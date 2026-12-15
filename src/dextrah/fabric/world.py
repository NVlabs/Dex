"""Helpers for adapting Fabric world geometry before mesh construction."""

from typing import TypedDict

import torch

Vector3 = tuple[float, float, float]
# Policy-facing camera pose as (x, y, z, qx, qy, qz, qw).
CameraPose = tuple[float, float, float, float, float, float, float]


class CameraCollisionSpec(TypedDict):
    """Fabric collision box around a fixed camera mount, at its nominal robot-base pose."""

    nominal_transform: CameraPose


CameraCollisionSpecs = dict[str, CameraCollisionSpec]

# Per-side naming convention shared by the program camera source (which emits
# the transform tensors; the camera rig builds the collision specs) and the
# Isaac-free deployment/viser consumers. The wrist entry is the hand-mounted
# camera's live pose; it has no collision object because the fabric's own robot
# spheres already cover the camera housing.
CAMERA_TRANSFORM_TENSORS = {
    "left": "camera_left_transform",
    "right": "camera_right_transform",
    "wrist": "camera_wrist_transform",
}
CAMERA_COLLISION_OBJECTS = {
    "left": "camera_left",
    "right": "camera_right",
}
# A fixed cell camera that no stream renders keeps its mount box under this prefix plus
# its cell camera key; the box is an obstacle only, with no image and no frustum.
_CAMERA_MOUNT_COLLISION_PREFIX = "camera_mount_"


def camera_mount_collision_name(camera: str) -> str:
    """The fabric collision object guarding the mount of cell camera ``camera``, which no
    stream renders.

    Raises:
        ValueError: ``camera`` is empty.
    """
    if not camera:
        raise ValueError("a camera mount names a cell camera; got an empty key")
    return f"{_CAMERA_MOUNT_COLLISION_PREFIX}{camera}"


def is_camera_mount_collision(name: str) -> bool:
    """Whether ``name`` is a ``camera_mount_collision_name``, the inverse the Isaac-free
    consumers use to tell a mount box from a rendered camera's. The bare prefix names no
    cell camera, as ``camera_mount_collision_name`` refuses an empty key, so it is no mount."""
    prefix = _CAMERA_MOUNT_COLLISION_PREFIX
    return name.startswith(prefix) and len(name) > len(prefix)


class OneSidedBoundaryDebug(TypedDict):
    """Original wall geometry retained for debug visualization."""

    scaling: str
    transform: str
    valid_normal: Vector3


class FabricObstacle(TypedDict, total=False):
    """Fields used from a Fabric world obstacle definition."""

    env_index: str | int
    type: str
    scaling: str
    transform: str
    _one_sided_boundary_debug: OneSidedBoundaryDebug


FabricWorld = dict[str, FabricObstacle]


class FabricCollisionDebugState(TypedDict):
    """Renderer-independent collision state from one Fabric evaluation."""

    sphere_positions: torch.Tensor
    sphere_radii: torch.Tensor
    signed_distances: torch.Tensor
    engage_depth: float
    obstacle_transforms: dict[str, torch.Tensor]


# Valid-workspace normals for the axis-aligned Kuka boundary walls. The proxy
# box extends opposite this normal, into the forbidden half-space.
_KUKA_WALL_VALID_NORMALS: dict[str, Vector3] = {
    "left_wall": (0.0, 1.0, 0.0),
    "right_wall": (0.0, -1.0, 0.0),
    "back_wall": (-1.0, 0.0, 0.0),
    "top_wall": (0.0, 0.0, -1.0),
}

# Valid-workspace normals for the axis-aligned Rizon-Sharpa boundary walls and
# floor (rizon4s_sharpa_boxes.yaml). Same convention as the Kuka walls.
_RIZON_SHARPA_BOUNDARY_VALID_NORMALS: dict[str, Vector3] = {
    "left_wall": (0.0, -1.0, 0.0),
    "right_wall": (0.0, 1.0, 0.0),
    "back_wall": (1.0, 0.0, 0.0),
    "front_wall": (-1.0, 0.0, 0.0),
    "floor": (0.0, 0.0, 1.0),
}

ONE_SIDED_BOUNDARY_DEBUG_KEY = "_one_sided_boundary_debug"
CAMERA_COLLISION_SIDE_M = 6.0 * 0.0254
_ONE_SIDED_PROXY_SPAN_M = 20.0


def load_fabric_table_geometry(world_name: str) -> tuple[Vector3, Vector3]:
    """Load the nominal table position and size from a fabric world.

    Args:
        world_name: Fabrics-sim world YAML name.

    Returns:
        The table position and box size as three-element tuples.

    Raises:
        ValueError: If the table transform or scaling is malformed.
    """
    import yaml
    from fabrics_sim.utils.path_utils import get_world_path

    with open(get_world_path(world_name), encoding="utf-8") as world_file:
        world_dict: FabricWorld = yaml.safe_load(world_file)

    table = world_dict["table"]
    transform = [float(value) for value in table["transform"].split()]
    scaling = [float(value) for value in table["scaling"].split()]
    if len(transform) != 7:
        raise ValueError(
            f"Fabric world {world_name!r} table transform must contain 7 values, "
            f"got {len(transform)}"
        )
    if len(scaling) != 3:
        raise ValueError(
            f"Fabric world {world_name!r} table scaling must contain 3 values, got {len(scaling)}"
        )
    table_rotation = tuple(transform[3:])
    identity_rotations = ((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, -1.0))
    if not any(
        all(abs(value - expected) <= 1e-6 for value, expected in zip(table_rotation, identity))
        for identity in identity_rotations
    ):
        raise ValueError(
            f"Fabric world {world_name!r} table rotation must be identity for "
            f"axis-aligned top-Z geometry, got {table_rotation}"
        )
    position = (transform[0], transform[1], transform[2])
    size = (scaling[0], scaling[1], scaling[2])
    return position, size


def build_fabric_world(
    *,
    world_name: str | None,
    table_transforms: torch.Tensor,
    env_origins: torch.Tensor,
    robot_base_pos: tuple[float, float, float],
    table_height_delta: float,
    camera_collisions: CameraCollisionSpecs | None,
) -> FabricWorld:
    """Build the collision world shared by training, deployment, and Viser."""
    if world_name is None:
        return {}

    import yaml
    from fabrics_sim.utils.path_utils import get_world_path

    world_path = get_world_path(world_name)
    with open(world_path, encoding="utf-8") as world_file:
        world_dict: FabricWorld = yaml.safe_load(world_file)

    if world_name == "kuka_allegro_boxes":
        make_kuka_walls_one_sided(world_dict)
    elif world_name == "rizon4s_sharpa_boxes":
        make_rizon_sharpa_boundaries_one_sided(world_dict)

    # Whether the cameras are modelled as obstacles is a property of the run,
    # not of the world file: FabricNode syncs a live transform for every spec
    # it was given, so every world has to carry those objects. Only the Kuka
    # world also ships a stale hand-placed obstacle that has to come out first.
    if world_name == "kuka_allegro_boxes":
        configure_kuka_camera_collisions(world_dict, camera_collisions)
    else:
        add_camera_collisions(world_dict, camera_collisions)

    nominal_scaling = world_dict["table"]["scaling"]
    table_pos_w = table_transforms[:, :3]
    table_quat_w = table_transforms[:, 3:]
    # Fabrics-sim expresses its world in the robot-base frame and has no
    # separate base-pose input, so remove the full base translation here.
    robot_base = table_pos_w.new_tensor(robot_base_pos)
    table_pos_rel = table_pos_w - env_origins - robot_base
    table_pos_rel[:, 2] -= table_height_delta
    # The world declaration is CPU data. Export once instead of synchronizing
    # for each of seven coordinates in every environment.
    transforms = torch.cat((table_pos_rel, table_quat_w), dim=1).cpu().tolist()

    for env_index, transform in enumerate(transforms):
        world_dict[f"table_{env_index}"] = {
            "env_index": env_index,
            "type": "box",
            "scaling": nominal_scaling,
            "transform": " ".join(str(value) for value in transform),
        }
    del world_dict["table"]
    return world_dict


def _validate_camera_pose(camera_transform: CameraPose) -> None:
    if len(camera_transform) != 7:
        raise ValueError("Camera transform must contain XYZ + XYZW quaternion")


def validate_camera_collision_specs(
    camera_collisions: CameraCollisionSpecs | None,
) -> CameraCollisionSpecs:
    """Validate camera collision object names and nominal poses.

    Args:
        camera_collisions: Collision specs keyed by Fabric world object name.

    Returns:
        The validated specs, or an empty dict when camera collision is disabled.

    Raises:
        ValueError: If a name or pose is invalid.
    """
    if camera_collisions is None:
        return {}

    for object_name, spec in camera_collisions.items():
        if not object_name:
            raise ValueError("Camera collision object names must be non-empty")
        _validate_camera_pose(spec["nominal_transform"])
    return camera_collisions


def configure_kuka_camera_collisions(
    world_dict: FabricWorld,
    camera_collisions: CameraCollisionSpecs | None,
) -> FabricWorld:
    """Replace the stale Kuka camera obstacle with the rig's camera mount objects.

    Args:
        world_dict: Kuka Fabric world definition to update in place.
        camera_collisions: Collision specs keyed by Fabric object name. When
            None or empty, the stale obstacle is removed without replacement.

    Returns:
        The modified world dictionary.

    Raises:
        ValueError: If the expected stale camera obstacle or pose shape is invalid.
    """
    if "camera2" not in world_dict:
        raise ValueError("Kuka Fabric world is missing required obstacle 'camera2'")
    del world_dict["camera2"]

    return add_camera_collisions(world_dict, camera_collisions)


def add_camera_collisions(
    world_dict: FabricWorld,
    camera_collisions: CameraCollisionSpecs | None,
) -> FabricWorld:
    """Insert one collision box per fixed camera mount.

    Args:
        world_dict: Fabric world definition to update in place.
        camera_collisions: Collision specs keyed by Fabric object name. When
            None or empty, the world is returned unchanged.

    Returns:
        The modified world dictionary.

    Raises:
        ValueError: If a camera object name collides with existing geometry.
    """
    side = str(CAMERA_COLLISION_SIDE_M)
    for object_name, spec in validate_camera_collision_specs(camera_collisions).items():
        if object_name in world_dict:
            raise ValueError(
                f"Camera collision object name {object_name!r} conflicts with "
                "existing Fabric world geometry"
            )
        world_dict[object_name] = {
            "env_index": "all",
            "type": "box",
            "scaling": f"{side} {side} {side}",
            "transform": " ".join(str(value) for value in spec["nominal_transform"]),
        }
    return world_dict


def make_boundaries_one_sided(
    world_dict: FabricWorld,
    valid_normals: dict[str, Vector3],
    robot_name: str,
) -> FabricWorld:
    """Turn thin box boundaries into oriented half-space proxies.

    Fabric's environment collision term operates on closed meshes. A thin box
    therefore has two opposing faces: after crossing the box, avoidance can
    push farther away from the valid workspace. This helper preserves each
    workspace-facing boundary plane but expands the box only into the forbidden
    side. It also expands the tangent dimensions so, within the robot's
    reachable volume, the box behaves like an infinite one-sided boundary.

    Source boundaries must be axis-aligned and use identity rotations. The proxy
    span is much larger than the reachable workspace; remote faces still exist
    because the collision representation remains a closed box.

    Args:
        world_dict: Fabric world definition to update in place.
        valid_normals: Axis-aligned valid-workspace normal per boundary name.
        robot_name: Robot label used in error messages.

    Returns:
        The modified world dictionary.

    Raises:
        ValueError: If required boundaries are missing or their geometry is invalid.
    """
    missing_boundaries = sorted(valid_normals.keys() - world_dict.keys())
    if missing_boundaries:
        raise ValueError(
            f"{robot_name} Fabric world is missing required walls: {missing_boundaries}"
        )

    for name, valid_normal in valid_normals.items():
        boundary_object = world_dict[name]

        # Retain the workspace-facing source geometry because the collision
        # proxy itself deliberately extends far outside the visible workspace.
        if ONE_SIDED_BOUNDARY_DEBUG_KEY not in boundary_object:
            try:
                scaling = boundary_object["scaling"]
                transform = boundary_object["transform"]
            except KeyError as exc:
                raise ValueError(
                    f"{robot_name} Fabric wall {name!r} is missing {exc.args[0]!r}"
                ) from exc
            boundary_object[ONE_SIDED_BOUNDARY_DEBUG_KEY] = {
                "scaling": scaling,
                "transform": transform,
                "valid_normal": valid_normal,
            }

        debug_geometry = boundary_object[ONE_SIDED_BOUNDARY_DEBUG_KEY]
        scaling = [float(value) for value in debug_geometry["scaling"].split()]
        transform = [float(value) for value in debug_geometry["transform"].split()]
        if len(scaling) != 3 or len(transform) != 7:
            raise ValueError(f"Malformed Fabric wall geometry for {name!r}")
        if transform[3:] != [0.0, 0.0, 0.0, 1.0]:
            raise ValueError(
                f"One-sided {robot_name} wall proxy requires an axis-aligned wall: {name!r}"
            )

        axis = next(i for i, component in enumerate(valid_normal) if component)
        normal_sign = valid_normal[axis]

        # Preserve the face on the valid-workspace side of the original wall.
        boundary = transform[axis] + normal_sign * scaling[axis] * 0.5

        # Extend from that face opposite the valid normal. Large tangent
        # dimensions keep their remote side faces outside the reachable volume.
        transform[axis] = boundary - normal_sign * _ONE_SIDED_PROXY_SPAN_M * 0.5
        scaling[:] = [_ONE_SIDED_PROXY_SPAN_M] * 3

        boundary_object["scaling"] = " ".join(str(value) for value in scaling)
        boundary_object["transform"] = " ".join(str(value) for value in transform)

    return world_dict


def make_kuka_walls_one_sided(world_dict: FabricWorld) -> FabricWorld:
    """Turn Kuka's thin box walls into oriented half-space proxies.

    Args:
        world_dict: Kuka Fabric world definition to update in place.

    Returns:
        The modified world dictionary.

    Raises:
        ValueError: If required walls are missing or their geometry is invalid.
    """
    return make_boundaries_one_sided(world_dict, _KUKA_WALL_VALID_NORMALS, "Kuka")


def make_rizon_sharpa_boundaries_one_sided(world_dict: FabricWorld) -> FabricWorld:
    """Turn the Rizon-Sharpa thin walls and floor into half-space proxies.

    The tabletop is excluded: it is replaced per environment in
    ``build_fabric_world``, and its slab keeps both faces.

    Args:
        world_dict: Rizon-Sharpa Fabric world definition to update in place.

    Returns:
        The modified world dictionary.

    Raises:
        ValueError: If required boundaries are missing or their geometry is invalid.
    """
    return make_boundaries_one_sided(
        world_dict, _RIZON_SHARPA_BOUNDARY_VALID_NORMALS, "Rizon-Sharpa"
    )


# ---------------------------------------------------------------------------
# Signed distance to the built world (target feasibility)
# ---------------------------------------------------------------------------

# Query cap, matches ``body_repulsion.max_depth`` in fabrics-sim's
# global_fabric_params.yaml: a point with no mesh closer than this reads as
# ``max_depth - radius``.
WORLD_SIGNED_DISTANCE_MAX_DEPTH = 2.0
WORLD_MODEL_MAX_OBJECTS_PER_ENV = 20  # same slot count GlobalFabricAdapter uses

_WORLD_SIGNED_DISTANCE_KERNEL = None


def _world_signed_distance_kernel():
    """Build the Warp kernel once; Warp is imported lazily like the rest of the fabric stack."""
    global _WORLD_SIGNED_DISTANCE_KERNEL
    if _WORLD_SIGNED_DISTANCE_KERNEL is not None:
        return _WORLD_SIGNED_DISTANCE_KERNEL
    import warp as wp

    @wp.kernel
    def world_signed_distance_kernel(
        points: wp.array(dtype=wp.vec3, ndim=2),
        object_mesh: wp.array(dtype=wp.uint64, ndim=2),
        object_indicator: wp.array(dtype=wp.uint64, ndim=2),
        object_transforms: wp.array(dtype=float, ndim=3),
        radius: float,
        max_depth: float,
        signed_distance: wp.array(dtype=float, ndim=2),
    ):
        # Same query as fabrics-sim ``env_collision_response``: one thread per
        # (env, point, mesh slot); the point goes into the mesh's local frame,
        # the closest surface point comes back to the world frame, the sign is
        # the mesh's inside flag, and the per-point minimum is taken over slots.
        batch_index, point_index, mesh_index = wp.tid()
        if object_indicator[batch_index, mesh_index] == wp.uint64(0):
            return
        mesh_xform = wp.transform(
            wp.vec3(
                object_transforms[batch_index, mesh_index, 0],
                object_transforms[batch_index, mesh_index, 1],
                object_transforms[batch_index, mesh_index, 2],
            ),
            wp.quat(
                object_transforms[batch_index, mesh_index, 3],
                object_transforms[batch_index, mesh_index, 4],
                object_transforms[batch_index, mesh_index, 5],
                object_transforms[batch_index, mesh_index, 6],
            ),
        )
        point_world = points[batch_index, point_index]
        point_local = wp.transform_point(wp.transform_inverse(mesh_xform), point_world)
        inside = float(0.0)
        face = int(0)
        bary_u = float(0.0)
        bary_v = float(0.0)
        hit = wp.mesh_query_point(
            object_mesh[batch_index, mesh_index],
            point_local,
            max_depth,
            inside,
            face,
            bary_u,
            bary_v,
        )
        if not hit:
            return
        closest_local = wp.mesh_eval_position(
            object_mesh[batch_index, mesh_index], face, bary_u, bary_v
        )
        closest_world = wp.transform_point(mesh_xform, closest_local)
        d = wp.length(closest_world - point_world) * wp.sign(inside)
        wp.atomic_min(signed_distance, batch_index, point_index, d - radius)

    @wp.kernel
    def world_signed_distance_flat_kernel(
        points: wp.array(dtype=wp.vec3, ndim=1),
        env_ids: wp.array(dtype=int, ndim=1),
        object_mesh: wp.array(dtype=wp.uint64, ndim=2),
        object_indicator: wp.array(dtype=wp.uint64, ndim=2),
        object_transforms: wp.array(dtype=float, ndim=3),
        radius: float,
        max_depth: float,
        signed_distance: wp.array(dtype=float, ndim=1),
    ):
        # Same query, one thread per (point, mesh slot); the point's env picks
        # the slot row. This is the sampler-side shape: m candidates, each
        # tagged with the env it was drawn for.
        point_index, mesh_index = wp.tid()
        batch_index = env_ids[point_index]
        if object_indicator[batch_index, mesh_index] == wp.uint64(0):
            return
        mesh_xform = wp.transform(
            wp.vec3(
                object_transforms[batch_index, mesh_index, 0],
                object_transforms[batch_index, mesh_index, 1],
                object_transforms[batch_index, mesh_index, 2],
            ),
            wp.quat(
                object_transforms[batch_index, mesh_index, 3],
                object_transforms[batch_index, mesh_index, 4],
                object_transforms[batch_index, mesh_index, 5],
                object_transforms[batch_index, mesh_index, 6],
            ),
        )
        point_world = points[point_index]
        point_local = wp.transform_point(wp.transform_inverse(mesh_xform), point_world)
        inside = float(0.0)
        face = int(0)
        bary_u = float(0.0)
        bary_v = float(0.0)
        hit = wp.mesh_query_point(
            object_mesh[batch_index, mesh_index],
            point_local,
            max_depth,
            inside,
            face,
            bary_u,
            bary_v,
        )
        if not hit:
            return
        closest_local = wp.mesh_eval_position(
            object_mesh[batch_index, mesh_index], face, bary_u, bary_v
        )
        closest_world = wp.transform_point(mesh_xform, closest_local)
        d = wp.length(closest_world - point_world) * wp.sign(inside)
        wp.atomic_min(signed_distance, point_index, d - radius)

    _WORLD_SIGNED_DISTANCE_KERNEL = (
        world_signed_distance_kernel,
        world_signed_distance_flat_kernel,
    )
    return _WORLD_SIGNED_DISTANCE_KERNEL


def make_world_model(
    world_dict: FabricWorld,
    num_envs: int,
    device: str | torch.device,
    max_objects_per_env: int = WORLD_MODEL_MAX_OBJECTS_PER_ENV,
):
    """Instantiate fabrics-sim's ``WorldMeshesModel`` from a built world dict.

    This is the same construction ``GlobalFabricAdapter`` performs, exposed so
    a target sampler (or a test) can query the world the fabric enforces
    without standing up the whole fabric.
    """
    from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel

    return WorldMeshesModel(
        batch_size=num_envs,
        max_objects_per_env=max_objects_per_env,
        device=str(device),
        world_dict=world_dict,
    )


def world_signed_distance(
    world_model,
    points: torch.Tensor,
    radius: float = 0.0,
    *,
    robot_base_pos: Vector3 | None = None,
    max_depth: float = WORLD_SIGNED_DISTANCE_MAX_DEPTH,
) -> torch.Tensor:
    """Signed distance from env-frame points to the built Fabric world, minus ``radius``.

    The fabric's environment-collision term holds every collision sphere at
    ``|closest_point - center| - radius > 0`` (fabrics-sim
    ``env_collision_response``), so a target is reachable by a fingertip only
    if this function is positive for the fingertip sphere radius plus a
    standoff. Same meshes, same transforms, same query, so the result tracks
    the fabric when the world changes (per-env tables, one-sided walls,
    camera mounts when present).

    Args:
        world_model: ``WorldMeshesModel`` built from the same dict the fabric
            uses (``GlobalFabricAdapter.world_model`` or :func:`make_world_model`).
        points: ``(num_envs, num_points, 3)`` positions in the env frame.
        radius: Sphere radius subtracted from the surface distance.
        robot_base_pos: Robot-base offset within the env frame. The Fabric
            world is expressed in the robot-base frame (``build_fabric_world``
            subtracts the full ``robot_base_pos``); pass the profile's ``robot_base_pos``
            when it is not the env origin. Kuka-Allegro's is ``(0, 0, 0)``.
        max_depth: Query cap; points with nothing closer read ``max_depth - radius``.

    Returns:
        ``(num_envs, num_points)`` float32 tensor on ``points.device``:
        positive outside every obstacle by more than ``radius``, negative inside.
    """
    import warp as wp

    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError(
            f"world_signed_distance: points must be (num_envs, num_points, 3), got {tuple(points.shape)}"
        )
    object_ids, object_indicator, object_transforms, _ = world_model.get_object_ids()
    num_envs, num_slots = object_ids.shape
    if points.shape[0] != num_envs:
        raise ValueError(
            f"world_signed_distance: points has {points.shape[0]} envs, world model has {num_envs}"
        )
    if torch.device(str(world_model.device)) != points.device:
        raise ValueError(
            f"world_signed_distance: points on {points.device}, world model on {world_model.device}"
        )
    pts = points.to(dtype=torch.float32)
    if robot_base_pos is not None:
        pts = pts - torch.as_tensor(robot_base_pos, dtype=torch.float32, device=pts.device)
    pts = pts.contiguous()
    out = torch.full(
        pts.shape[:2], float(max_depth) - float(radius), dtype=torch.float32, device=pts.device
    )
    if num_slots == 0 or pts.shape[1] == 0:
        return out
    wp.launch(
        _world_signed_distance_kernel()[0],
        dim=(num_envs, pts.shape[1], num_slots),
        inputs=[
            wp.from_torch(pts, dtype=wp.vec3),
            object_ids,
            object_indicator,
            object_transforms,
            float(radius),
            float(max_depth),
        ],
        outputs=[wp.from_torch(out)],
        device=wp.device_from_torch(pts.device),
    )
    return out


def world_signed_distance_flat(
    world_model,
    points: torch.Tensor,
    env_ids: torch.Tensor,
    radius: float = 0.0,
    *,
    robot_base_pos: Vector3 | None = None,
    max_depth: float = WORLD_SIGNED_DISTANCE_MAX_DEPTH,
) -> torch.Tensor:
    """:func:`world_signed_distance` for ``m`` candidates each tagged with its env.

    The query takes ``points`` ``(m, 3)`` in the env
    frame, ``env_ids`` ``(m,)`` long, returns ``(m,)`` signed distance minus
    ``radius`` (positive = free). Same kernel math as the batched form; the
    env id selects the mesh-slot row (per-env table, camera mounts).
    """
    import warp as wp

    if points.ndim != 2 or points.shape[-1] != 3:
        raise ValueError(
            f"world_signed_distance_flat: points must be (m, 3), got {tuple(points.shape)}"
        )
    if env_ids.shape != points.shape[:1]:
        raise ValueError(
            f"world_signed_distance_flat: env_ids {tuple(env_ids.shape)} must be (m,) for m={points.shape[0]}"
        )
    object_ids, object_indicator, object_transforms, _ = world_model.get_object_ids()
    num_envs, num_slots = object_ids.shape
    if torch.device(str(world_model.device)) != points.device:
        raise ValueError(
            f"world_signed_distance_flat: points on {points.device}, world model on {world_model.device}"
        )
    pts = points.to(dtype=torch.float32)
    if robot_base_pos is not None:
        pts = pts - torch.as_tensor(robot_base_pos, dtype=torch.float32, device=pts.device)
    pts = pts.contiguous()
    ids = env_ids.to(dtype=torch.int32, device=pts.device).contiguous()
    out = torch.full(
        pts.shape[:1], float(max_depth) - float(radius), dtype=torch.float32, device=pts.device
    )
    if num_slots == 0 or pts.shape[0] == 0:
        return out
    if bool((ids < 0).any()) or bool((ids >= num_envs).any()):
        raise ValueError(f"world_signed_distance_flat: env_ids out of range [0, {num_envs})")
    wp.launch(
        _world_signed_distance_kernel()[1],
        dim=(pts.shape[0], num_slots),
        inputs=[
            wp.from_torch(pts, dtype=wp.vec3),
            wp.from_torch(ids, dtype=wp.int32),
            object_ids,
            object_indicator,
            object_transforms,
            float(radius),
            float(max_depth),
        ],
        outputs=[wp.from_torch(out)],
        device=wp.device_from_torch(pts.device),
    )
    return out
