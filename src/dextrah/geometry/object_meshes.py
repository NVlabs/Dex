# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.


import numpy as np
import torch
import warp as wp
from isaaclab.assets import RigidObject
from isaaclab.utils.warp.ops import convert_to_warp_mesh
from numpy.typing import NDArray
from pxr import Usd, UsdGeom

from dextrah.physics.reads import isaaclab_array_to_torch


def get_warp_mesh_geometry(mesh_prim: Usd.Prim) -> tuple[NDArray[np.float32], NDArray[np.int32]]:
    """Read local collision geometry in the dtypes consumed by Warp.

    Transform and scale handling stay with the caller; this reads only the
    authored point and face-index attributes, without changing the USD prim.

    Args:
        mesh_prim: Collision mesh prim whose geometry is read at default time.

    Returns:
        Float32 points and flattened int32 triangle indices.
    """
    mesh = UsdGeom.Mesh(mesh_prim)
    points = np.array(mesh.GetPointsAttr().Get()).astype(np.float32)
    indices = np.array(mesh.GetFaceVertexIndicesAttr().Get()).astype(np.int32).flatten()
    return points, indices


def make_warp_mesh(mesh_prim: Usd.Prim, device: str, verbose: bool = False) -> wp.Mesh:
    if verbose:
        mesh = UsdGeom.Mesh(mesh_prim)
        print(f"{mesh.GetPrim().GetTypeName()=}, {mesh.GetPrim().GetPath()=}")

    mesh_points, mesh_indices = get_warp_mesh_geometry(mesh_prim)
    warp_mesh = convert_to_warp_mesh(points=mesh_points, indices=mesh_indices, device=device)
    return warp_mesh


def get_object_transforms(
    objects: RigidObject,
    env_origins: torch.Tensor,
    robot_height: float,
    quat_ordering: str = "xyzw",
) -> torch.Tensor:
    """Get the transforms (point, quaterion) of the provided tensor of objects.

    Subtracts off the origins and robot height or the objects are in robot base coordinates.

    Isaac Lab 3 stores object quaternions in xyzw order, which is also Warp-compatible.
    The output can instead be converted to wxyz for callers that explicitly request it.

    Inputs:
        objects: Batch tensor of objects.
        env_origins: Batch tensor of the origins of each environment.
        robot_height: Float value defining the height of the robot in env coordinates.
        quat_ordering: Output quaternion convention (xyzw by default, or wxyz).
    Returns: Matching tensor of object orientations (quat).
    """
    if quat_ordering != "wxyz" and quat_ordering != "xyzw":
        raise RuntimeError(f"{quat_ordering=} must be either 'wxyz' or 'xyzw'")

    # The first 7 dimensions are position and an IL3 xyzw quaternion. Shift the
    # position into robot-base coordinates and only reorder the quaternion when
    # a wxyz consumer (fabrics-sim, viser) explicitly requests that output convention.
    obj_T = isaaclab_array_to_torch(objects.data.root_link_pose_w).clone()
    obj_T[..., :3] -= env_origins
    obj_T[..., 2] -= robot_height

    if quat_ordering == "wxyz":
        obj_T[..., 3:7] = obj_T[..., 3:7].roll(shifts=1, dims=-1)
    return obj_T
