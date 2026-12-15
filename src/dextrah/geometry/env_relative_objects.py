# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

from typing import List

import torch

from isaaclab.assets import RigidObject
from isaaclab.sim.utils.stage import get_current_stage
from isaaclab.utils.warp.ops import convert_to_warp_mesh

from .closest_points import query_closest_points
from .object_meshes import get_warp_mesh_geometry, get_object_transforms


class EnvRelativeObjects:
    """Expresses the set of objects environment coordinates relative to the robot's base.

    It currently assumes the robot is at (x,y)=0 and simply is shifted in z (robot_height).

    Technically we can get the object prim paths from objects, but at the time of construction
    it doesn't look like those are initialized (the objects._root_physx_view internal member
    isn't created).

    prim_paths should be index aligend with objects.
    """

    def __init__(
        self,
        objects: List[RigidObject],  # len num_objects
        prim_paths: List[List[str]],  # num_objects x num_envs (parallels objects)
        active_object_indices: torch.Tensor,
        env_origins: torch.Tensor,
        robot_height: float,
        device: str,
    ):
        # Note that objects is not initialized at construction time, so it shouldn't be used either
        # here or during process meshes.
        self.objects = objects
        self.prim_paths = prim_paths

        self.num_envs = env_origins.shape[0]
        self.env_origins = env_origins
        self.robot_height = robot_height
        self.active_object_indices = active_object_indices
        self.device = device

        self.object_meshes = [[]]
        self.object_mesh_ids = torch.zeros(
            (self.num_envs, len(self.objects)), dtype=torch.int64, device=self.device
        )
        self.stage = get_current_stage()

    def process_meshes(self):
        """Build owner-local meshes shared only for identical read-only query geometry.

        Every prim is read, so per-environment vertex/topology edits stay distinct.
        Sharing lasts for this call only; new environments build their own meshes.
        Rows can reference the same mesh: consumers must not mutate its points or
        indices, or refit individual rows.
        """
        mesh_ids = [[] for _ in self.objects]
        meshes_by_geometry = {}
        for object_i in range(len(self.objects)):
            for env_i in range(self.num_envs):
                prim_path = self.prim_paths[object_i][env_i]
                points, indices = get_warp_mesh_geometry(
                    self.stage.GetPrimAtPath(prim_path + "/baseLink/collisions")
                )
                key = (points.shape, points.tobytes(), indices.tobytes())
                if key not in meshes_by_geometry:
                    meshes_by_geometry[key] = convert_to_warp_mesh(
                        points, indices, device=self.device
                    )
                warp_mesh = meshes_by_geometry[key]
                self.object_meshes.append([warp_mesh])
                mesh_ids[object_i].append(warp_mesh.id)
        # IDs originate on the host; upload the complete matrix once.
        host_ids = torch.tensor(mesh_ids, dtype=torch.int64, device="cpu")
        host_ids = host_ids.reshape(len(self.objects), self.num_envs).T.contiguous()
        self.object_mesh_ids.copy_(host_ids)

    def get_object_transforms(self, quat_ordering="xyzw"):
        """Get the tensor of object transforms.

        Returns a tensor of shape (num_envs, num_obs, 7), where the final dimension is the
        (pos, quat) transform.
        """
        transforms = torch.zeros(self.num_envs, len(self.objects), 7, device=self.device)
        for object_i in range(len(self.objects)):
            obj_trans = get_object_transforms(
                objects=self.objects[object_i],
                env_origins=self.env_origins,
                robot_height=self.robot_height,
                quat_ordering=quat_ordering,
            )
            transforms[:, object_i, :] = obj_trans
        return transforms
