# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

import torch
import warp as wp
from typing import Tuple


def query_closest_points(
    query_points: torch.Tensor,
    object_mesh_ids: torch.Tensor,
    object_transforms_xyzw: torch.Tensor,
    active_object_indices: torch.Tensor,
    max_depth: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Finds the closest points between a set of query points and the set of all provided objects.

    Uses warp internally to compute the exact closest point to the provided mesh in batch across all environments.
    Requires the object transforms to be provided as (point, quaternion) format with the quaternion in warp-compatible
    xyzw format.

    Isaac Lab 3 object root states already use this xyzw ordering, so they can be
    passed to Warp without reordering.

    Inputs:
        query_points: (batch_size x num_pts x 3) contains the 3d query points for each env.
        object_mesh_ids: (batch_size x num_objs) contains the warp IDs of the loaded meshes for each env.
        object_transforms_xyzw: (batch_size x num_objs x 7) contains (point, quaternion(xyzw)) object transforms for each env.
        active_object_indices: (batch_size) gives the index of the active object (to be picked) for each env.
        max_depth: the maximum depth for warp closest point calculation to consider.

    Outputs:
        closest_points: (batch_size x num_pts x num_objs) closest points in robot coords to each query point for each object.
        active_distances: (batch_size x num_pts) distances from each query point to the active object.
        min_distances: (batch_size x num_pts) min distances for each query point across all inactive objects.
    """
    batch_size = query_points.shape[0]
    if object_mesh_ids.shape[0] != batch_size:
        raise RuntimeError(
            "batch size mismatch: {query_points.shape[0]=} and {object_mesh_ids.shape[0]}"
        )

    device = str(
        query_points.device
    )  # note device compatibility will be checked by the warp kernel launch.
    rows = torch.arange(batch_size)

    num_pts = query_points.shape[1]
    num_objs = object_mesh_ids.shape[1]

    closest_points = torch.zeros(
        (batch_size, num_pts, num_objs, 3), dtype=torch.float, device=device
    )
    signed_distances = max_depth * torch.ones(
        (batch_size, num_pts, num_objs), dtype=torch.float, device=device
    )
    min_distances = max_depth * torch.ones((batch_size, num_pts), dtype=torch.float, device=device)

    # Set up the indicators for including all inactive objects in the min.
    include_obj_in_min_indicators = torch.ones(
        (batch_size, num_objs), dtype=torch.bool, device=device
    )
    include_obj_in_min_indicators[rows, active_object_indices] = False

    wp.launch(
        kernel=closest_distances_to_objects,
        dim=[batch_size, num_pts, num_objs],
        inputs=[
            wp.torch.from_torch(query_points, dtype=wp.vec3),
            wp.torch.from_torch(object_mesh_ids, dtype=wp.uint64),
            wp.torch.from_torch(object_transforms_xyzw, dtype=wp.transform),
            wp.torch.from_torch(include_obj_in_min_indicators),
            max_depth,
        ],
        outputs=[
            wp.torch.from_torch(closest_points, dtype=wp.vec3),
            wp.torch.from_torch(signed_distances),
            wp.torch.from_torch(min_distances),
        ],
        device=device,
    )

    # Extract out the signed distances for the active object only.
    active_distances = signed_distances[rows, :, active_object_indices]
    return closest_points, active_distances, min_distances


@wp.kernel
def closest_distances_to_objects(
    query_points: wp.array(dtype=wp.vec3, ndim=2),  # env x pt: stories the 3d body points
    object_mesh_ids: wp.array(
        dtype=wp.uint64, ndim=2
    ),  # env x obj: stores mesh IDs from wp.Mesh obj
    object_transforms: wp.array(
        dtype=wp.transform, ndim=2
    ),  # env x obj: stores obj trans (p,q) in query pt coords
    include_obj_in_min_indicators: wp.array(
        dtype=wp.bool, ndim=2
    ),  # env x obj: 0 or 1, indicates whether to include in min
    max_depth: float,
    # outputs
    closest_points: wp.array(dtype=wp.vec3, ndim=3),  # env x pt x obj
    signed_distances: wp.array(dtype=float, ndim=3),  # env x pt x obj
    min_distances: wp.array(dtype=float, ndim=2),  # env x pt
):
    batch_index, point_index, obj_index = wp.tid()

    f = int(0)  # hit face index
    inside = float(0.0)  # < 0 if inside the mesh, 0 >= otherwise
    bary_u = float(0.0)  # face u coord
    bary_v = float(0.0)  # face v coord

    # Get the object mesh and query_pt from the kernel indices
    object_mesh_id = object_mesh_ids[batch_index, obj_index]
    obj_transform = object_transforms[batch_index, obj_index]

    query_point_world = query_points[batch_index, point_index]
    query_point_local = wp.transform_point(wp.transform_inverse(obj_transform), query_point_world)

    # Warp query for closest point. inside, f(ace), bary_u, and bary_b are outputs.
    got_dist = wp.mesh_query_point(
        object_mesh_id, query_point_local, max_depth, inside, f, bary_u, bary_v
    )

    suppress_print = True
    print_now = not suppress_print and (batch_index == 0 and point_index == 0)
    if print_now:
        wp.printf("got_dist: %d\n", got_dist)
        wp.printf("bary_u: %f, bary_v: %f\n", bary_u, bary_v)

    # If a positive return on distance check, then calculate response
    if got_dist:
        # First get the closest point on the mesh to the body point
        closest_point_local = wp.mesh_eval_position(object_mesh_id, f, bary_u, bary_v)
        closest_points[batch_index, point_index, obj_index] = wp.transform_point(
            obj_transform, closest_point_local
        )

        if print_now:
            p = wp.transform_get_translation(obj_transform)
            wp.printf("T.p: (%f, %f, %f)\n", p[0], p[1], p[2])
            wp.printf(
                "closest_point_local: (%f, %f, %f)\n",
                closest_point_local[0],
                closest_point_local[1],
                closest_point_local[2],
            )

        d = wp.length(closest_point_local - query_point_local)
        d = d * wp.sign(inside)
        signed_distances[batch_index, point_index, obj_index] = d

        # Include this object in the min if it's flagged in the indicators tensor
        if include_obj_in_min_indicators[batch_index, obj_index]:
            wp.atomic_min(min_distances, batch_index, point_index, d)


@wp.kernel
def min_distances_to_objects(
    query_points: wp.array(dtype=wp.vec3, ndim=2),
    object_mesh_ids: wp.array(dtype=wp.uint64, ndim=2),
    object_transforms: wp.array(dtype=wp.transform, ndim=2),
    object_scales: wp.array(dtype=float, ndim=2),
    max_depth: float,
    # outputs
    signed_distances: wp.array(dtype=float, ndim=3),  # env x pt x obj
    min_distances: wp.array(dtype=float, ndim=2),  # env x pt
):
    """closest_distances_to_objects without the closest-point output and the include mask:
    the per-tick distance query (MeshDistanceSourceNode) reads distances only. The mesh is
    the body's geometry at unit scale; the query runs in mesh space (body frame divided by
    the body's uniform scale) and the distance is scaled back, so one mesh serves every
    spawned scale."""
    batch_index, point_index, obj_index = wp.tid()
    f = int(0)
    inside = float(0.0)
    bary_u = float(0.0)
    bary_v = float(0.0)
    object_mesh_id = object_mesh_ids[batch_index, obj_index]
    obj_transform = object_transforms[batch_index, obj_index]
    scale = object_scales[batch_index, obj_index]
    query_point_world = query_points[batch_index, point_index]
    query_point_local = (
        wp.transform_point(wp.transform_inverse(obj_transform), query_point_world) / scale
    )
    got_dist = wp.mesh_query_point(
        object_mesh_id, query_point_local, max_depth / scale, inside, f, bary_u, bary_v
    )
    if got_dist:
        closest_point_local = wp.mesh_eval_position(object_mesh_id, f, bary_u, bary_v)
        d = wp.length(closest_point_local - query_point_local) * scale
        d = d * wp.sign(inside)
        signed_distances[batch_index, point_index, obj_index] = d
        wp.atomic_min(min_distances, batch_index, point_index, d)


def query_min_distances(
    query_points: torch.Tensor,
    object_mesh_ids: torch.Tensor,
    object_transforms_xyzw: torch.Tensor,
    object_scales: torch.Tensor,
    max_depth: float,
    out: tuple | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Distances from every query point to EVERY provided mesh, and the minimum
    over the meshes (the hand-to-fixture observation
    takes the min over the receptacle instances; the hand-to-object variant
    passes one mesh per env).

    Inputs:
        query_points: (batch_size x num_pts x 3), in the frame the transforms are given in.
        object_mesh_ids: (batch_size x num_objs) warp mesh ids (uint64).
        object_transforms_xyzw: (batch_size x num_objs x 7) (position, quaternion xyzw).
        object_scales: (batch_size x num_objs) the uniform scale each body is spawned at; its
            mesh holds the geometry at unit scale (stage_meshes) and the query applies the scale.
        max_depth: the largest distance the warp query considers (in the query frame); farther
            points read max_depth.

    Outputs:
        min_distances: (batch_size x num_pts) the minimum signed distance over the meshes.
        signed_distances: (batch_size x num_pts x num_objs) per mesh (negative = inside).

    ``out`` = (min_distances, signed_distances) buffers of those shapes to write into (reset to
    max_depth here); the per-tick caller holds them so the query allocates nothing.
    """
    batch_size, num_pts = query_points.shape[0], query_points.shape[1]
    num_objs = object_mesh_ids.shape[1]
    if (
        object_mesh_ids.shape[0] != batch_size
        or object_transforms_xyzw.shape[:2] != (batch_size, num_objs)
        or tuple(object_scales.shape) != (batch_size, num_objs)
    ):
        raise RuntimeError(
            f"query_min_distances: batch/object mismatch: points {tuple(query_points.shape)}, "
            f"mesh ids {tuple(object_mesh_ids.shape)}, transforms {tuple(object_transforms_xyzw.shape)}, "
            f"scales {tuple(object_scales.shape)}"
        )
    device = str(query_points.device)
    if out is None:
        min_distances = torch.empty((batch_size, num_pts), dtype=torch.float, device=device)
        signed_distances = torch.empty(
            (batch_size, num_pts, num_objs), dtype=torch.float, device=device
        )
    else:
        min_distances, signed_distances = out
        if tuple(min_distances.shape) != (batch_size, num_pts) or tuple(signed_distances.shape) != (
            batch_size,
            num_pts,
            num_objs,
        ):
            raise RuntimeError(
                f"query_min_distances: out buffers {tuple(min_distances.shape)} / {tuple(signed_distances.shape)} "
                f"do not match ({batch_size}, {num_pts}) / ({batch_size}, {num_pts}, {num_objs})"
            )
    min_distances.fill_(max_depth)
    signed_distances.fill_(max_depth)
    wp.launch(
        kernel=min_distances_to_objects,
        dim=[batch_size, num_pts, num_objs],
        inputs=[
            wp.torch.from_torch(query_points.contiguous(), dtype=wp.vec3),
            wp.torch.from_torch(object_mesh_ids.contiguous(), dtype=wp.uint64),
            wp.torch.from_torch(object_transforms_xyzw.contiguous(), dtype=wp.transform),
            wp.torch.from_torch(object_scales.contiguous(), dtype=wp.float32),
            max_depth,
        ],
        outputs=[wp.torch.from_torch(signed_distances), wp.torch.from_torch(min_distances)],
        device=device,
    )
    return min_distances, signed_distances
