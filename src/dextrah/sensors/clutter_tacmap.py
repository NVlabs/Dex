"""Sharpa TacMap against a clutter: every object of an env is felt, each at its own pose.

``SharpaTacmap`` casts a finger's rays against one object's mesh at one root pose. A clutter
holds several objects per env, each env's a different draw from the catalog. This sensor keeps
one mesh per catalog asset, shared by every env that holds it, reads one pose per object, and
takes for each ray the nearest object it presses into.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

import numpy as np
import omni.usd as omni_usd
import torch
import warp as wp
from isaaclab.sim.utils.stage import get_current_stage
from isaaclab.utils.configclass import configclass
from isaaclab.utils.warp import convert_to_warp_mesh, raycast_dynamic_meshes
from pxr import Usd, UsdPhysics

from dextrah.sensors.tactile_geometry import nearest_valid_depth, rigid_local_vertices
from dextrah.tacmap_sensor.sharpa_tacmap import SharpaTacmap
from dextrah.tacmap_sensor.sharpa_tacmap_cfg import SharpaTacmapCfg
from dextrah.tacmap_sensor.torch_jit_utils import copy_indexed_rows, deform_quantize


class ClutterBodies(Protocol):
    """The poses of a clutter's objects, read when the sensor updates."""

    @property
    def body_pos_w(self) -> torch.Tensor:
        """Each object's rigid body position in the world, shape (N, K, 3)."""

    @property
    def body_quat_w(self) -> torch.Tensor:
        """Each object's rigid body orientation in the world, xyzw, shape (N, K, 4)."""


class ClutterTacmap(SharpaTacmap):
    """TacMap deformation of one Sharpa elastomer against every object of its env."""

    def bind_clutter(
        self,
        bodies: ClutterBodies,
        *,
        object_names: Sequence[Sequence[str]],
        object_prim_paths: Mapping[str, str],
    ) -> None:
        """Bind the objects whose meshes receive the rays.

        Args:
            bodies: The objects' poses.
            object_names: The name of each env's objects, in the poses' order.
            object_prim_paths: For each of those objects, one prim where it is authored; its
                one rigid body's geometry is the object's mesh.
        """
        self._bodies = bodies
        self._object_names = [list(row) for row in object_names]
        self._object_prim_paths = dict(object_prim_paths)

    def _initialize_warp_meshes(self) -> None:
        if len(self._object_names) != self._num_envs:
            raise ValueError(
                f"The clutter assigns objects to {len(self._object_names)} envs; the sensor "
                f"has {self._num_envs}."
            )
        meshes = {}
        for name, path in self._object_prim_paths.items():
            vertices, faces = self._load_asset_mesh(path)
            meshes[name] = convert_to_warp_mesh(vertices, faces, device=self.device)
        self._warp_meshes = list(meshes.values())
        mesh_ids = [[meshes[name].id for name in row] for row in self._object_names]
        self._mesh_ids_wp = wp.array2d(mesh_ids, dtype=wp.uint64, device=self.device)
        self._num_meshes_per_env = self._mesh_ids_wp.shape[1]
        shape = (self._num_envs, self._num_meshes_per_env)
        self._mesh_positions_w = torch.zeros(*shape, 3, device=self.device)
        self._mesh_orientations_w = torch.zeros(*shape, 4, device=self.device)
        self._mesh_orientations_w[..., 3] = 1.0

    def _load_asset_mesh(self, path: str) -> tuple[np.ndarray, np.ndarray]:
        root = get_current_stage().GetPrimAtPath(path)
        if not root.IsValid():
            raise ValueError(f"The tactile target {path} is not on the stage.")
        bodies = [prim for prim in Usd.PrimRange(root) if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
        if len(bodies) != 1:
            raise ValueError(
                f"The tactile target {path} must hold one rigid body; it holds {len(bodies)}."
            )
        return self._load_target_local_mesh(bodies[0])

    @staticmethod
    def _transform_points_between_prims(
        points: np.ndarray, source_prim: Usd.Prim, target_prim: Usd.Prim
    ) -> np.ndarray:
        return rigid_local_vertices(
            points,
            np.asarray(omni_usd.get_world_transform_matrix(source_prim), dtype=np.float64).T,
            np.asarray(omni_usd.get_world_transform_matrix(target_prim), dtype=np.float64).T,
        )

    def _update_target_mesh_poses(self) -> None:
        positions, orientations = self._bodies.body_pos_w, self._bodies.body_quat_w
        if (
            positions.shape != self._mesh_positions_w.shape
            or orientations.shape != self._mesh_orientations_w.shape
        ):
            raise ValueError(
                f"The clutter's poses {tuple(positions.shape)} and {tuple(orientations.shape)} "
                f"do not match its {tuple(self._mesh_positions_w.shape[:2])} meshes."
            )
        self._mesh_positions_w.copy_(positions)
        self._mesh_orientations_w.copy_(orientations)

    def _update_buffers_impl(self, env_mask: wp.array) -> None:
        env_ids = wp.to_torch(env_mask).nonzero(as_tuple=False).squeeze(-1)
        if env_ids.numel() == 0:
            return
        self._update_ray_infos(env_mask)
        self._update_target_mesh_poses()

        num_envs, num_bodies = env_ids.numel(), self._num_meshes_per_env
        mesh_ids = wp.to_torch(self._mesh_ids_wp).view(torch.int64)
        # One cast per env and object: each object's rays meet that object's mesh alone.
        ray_starts = self._ray_starts_w_torch[env_ids].repeat_interleave(num_bodies, dim=0)
        ray_directions = self._ray_directions_w_torch[env_ids].repeat_interleave(num_bodies, dim=0)
        mesh_ids_wp = wp.from_torch(mesh_ids[env_ids].reshape(-1, 1).contiguous(), dtype=wp.uint64)
        positions = self._mesh_positions_w[env_ids].reshape(-1, 1, 3)
        orientations = self._mesh_orientations_w[env_ids].reshape(-1, 1, 4)

        ray_hits, ray_depth, _, _, _ = raycast_dynamic_meshes(
            ray_starts,
            ray_directions,
            mesh_ids_wp=mesh_ids_wp,
            max_dist=self.cfg.max_distance,
            mesh_positions_w=positions,
            mesh_orientations_w=orientations,
            return_distance=True,
        )
        if ray_depth is None:
            raise RuntimeError("TacMap raycast did not return the requested hit distances.")
        first_hit = torch.where(torch.isfinite(ray_depth), ray_depth, torch.zeros_like(ray_depth))
        reverse_starts = ray_starts + ray_directions * (first_hit.clamp_min(0.0) - 1e-4).unsqueeze(
            -1
        )
        _, reverse_depth, _, _, _ = raycast_dynamic_meshes(
            reverse_starts,
            -ray_directions,
            mesh_ids_wp=mesh_ids_wp,
            max_dist=self.cfg.cpd_max_dist,
            mesh_positions_w=positions,
            mesh_orientations_w=orientations,
            return_distance=True,
        )
        if reverse_depth is None:
            raise RuntimeError("TacMap reverse raycast did not return the requested hit distances.")

        grouped = (num_envs, num_bodies, self.num_rays)
        closest = ray_depth.reshape(grouped).argmin(dim=1)
        closest_hits = (
            ray_hits.reshape(*grouped, 3)
            .gather(1, closest[:, None, :, None].expand(-1, 1, -1, 3))
            .squeeze(1)
        )
        copy_indexed_rows(self._data.ray_hits_w.torch, env_ids, closest_hits)
        depth = nearest_valid_depth(ray_depth.reshape(grouped), reverse_depth.reshape(grouped))
        quantized = deform_quantize(depth.view(-1, self.num_rays, 1))
        quantized = quantized.reshape(num_envs, self.map_height, self.map_width)
        if self.cfg.blur and self._blur_kernel is not None:
            quantized = self._blur(quantized)
        copy_indexed_rows(
            self._data.output["distance_along_normal"],
            env_ids,
            quantized.view(num_envs, self.num_rays, 1),
        )


@configclass
class ClutterTacmapCfg(SharpaTacmapCfg):
    """A TacMap sensor whose targets are bound with ``ClutterTacmap.bind_clutter``;
    ``mesh_prim_paths`` names where they live and is not searched."""

    class_type: type = ClutterTacmap
