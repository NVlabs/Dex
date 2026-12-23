# Copyright 2025 Sharpa Group
# Modified by NVIDIA CORPORATION & AFFILIATES for Isaac Lab pose tracking and
# dynamic-mesh raycasts. Upstream portions: Apache-2.0; see LICENSE and NOTICE.

"""Sharpa TacMap tactile ray-cast sensor.

This is a local adapter for sharpa-robotics/sharpa-tacmap. It keeps the TacMap
surface-ray logic while using Isaac Lab's PhysX ray-caster pose tracking and a
small dynamic-mesh Warp raycast operation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
import numpy as np
import omni.usd as omni_usd
import torch
import trimesh
import warp as wp
from isaaclab.sensors.ray_caster.ray_caster_data import RayCasterData
from isaaclab.utils.warp import ProxyArray, convert_to_warp_mesh, raycast_dynamic_meshes
from isaaclab_isaacsim.sensors.ray_caster.ray_caster import RayCaster
from pxr import Usd, UsdGeom

from dextrah.physics.reads import isaaclab_array_to_torch
from dextrah.tacmap_sensor.torch_jit_utils import (
    copy_indexed_rows,
    deform_quantize,
    tacmap_blur,
    tacmap_blur_kernel,
)

if TYPE_CHECKING:
    from isaaclab.assets import RigidObject

    from dextrah.tacmap_sensor.sharpa_tacmap_cfg import SharpaTacmapCfg


class SharpaTacmapData(RayCasterData):
    """Ray-caster data augmented with TacMap deformation images."""

    def __init__(self) -> None:
        super().__init__()
        self.output: dict[str, torch.Tensor] = {}


class SharpaTacmap(RayCaster):
    """TacMap deformation sensor mounted on one Sharpa elastomer body."""

    cfg: SharpaTacmapCfg

    def __init__(self, cfg: SharpaTacmapCfg) -> None:
        for name in cfg.data_types:
            if name != "distance_along_normal":
                raise ValueError(f"Unsupported TacMap data type: {name}")
        super().__init__(cfg)
        self._data = SharpaTacmapData()
        self._target_object: RigidObject | None = None

    @property
    def data(self) -> SharpaTacmapData:
        self._update_outdated_buffers()
        return self._data

    def _initialize_warp_meshes(self) -> None:
        if len(self.cfg.mesh_prim_paths) != 1:
            raise NotImplementedError(
                "SharpaTacmap currently expects one target object prim expression."
            )

        target_expr = self.cfg.mesh_prim_paths[0]
        target_prims = sim_utils.find_matching_prims(target_expr)
        if not target_prims:
            raise RuntimeError(f"SharpaTacmap found no target prims for expression: {target_expr}")

        mesh_ids = []
        self._warp_meshes = []
        for target_prim in target_prims:
            vertices, faces = self._load_target_local_mesh(target_prim)
            wp_mesh = convert_to_warp_mesh(vertices, faces, device=self.device)
            self._warp_meshes.append(wp_mesh)
            mesh_ids.append(wp_mesh.id)

        if len(mesh_ids) == 1:
            mesh_ids_by_env = [mesh_ids] * self._num_envs
        else:
            if len(mesh_ids) % self._num_envs != 0:
                raise RuntimeError(
                    "SharpaTacmap target mesh count must be one global mesh or "
                    f"a multiple of num_envs. Got {len(mesh_ids)} meshes for "
                    f"{self._num_envs} envs from {target_expr}."
                )
            meshes_per_env = len(mesh_ids) // self._num_envs
            mesh_ids_by_env = [
                mesh_ids[i * meshes_per_env : (i + 1) * meshes_per_env]
                for i in range(self._num_envs)
            ]

        self._mesh_ids_wp = wp.array2d(mesh_ids_by_env, dtype=wp.uint64, device=self.device)
        self._num_meshes_per_env = self._mesh_ids_wp.shape[1]
        self._mesh_positions_w = torch.zeros(
            self._num_envs, self._num_meshes_per_env, 3, device=self.device
        )
        self._mesh_orientations_w = torch.zeros(
            self._num_envs, self._num_meshes_per_env, 4, device=self.device
        )
        self._mesh_orientations_w[..., 3] = 1.0

    def _initialize_rays_impl(self) -> None:
        step = self.cfg.resolution_step
        if step <= 0:
            raise ValueError(f"TacMap resolution_step must be positive, got {step}.")
        pts_np = np.load(self.cfg.points_npy)[::step, ::step, :]
        nrm_np = np.load(self.cfg.normals_npy)[::step, ::step, :]
        self.map_height = int(pts_np.shape[0])
        self.map_width = int(pts_np.shape[1])

        pts_np = np.asarray(pts_np).reshape(-1, 3)
        nrm_np = np.asarray(nrm_np).reshape(-1, 3)
        if pts_np.shape != nrm_np.shape or pts_np.shape[-1] != 3:
            raise RuntimeError(
                f"Invalid TacMap point/normal shapes: {pts_np.shape}, {nrm_np.shape}"
            )

        nrm_np = nrm_np / (np.linalg.norm(nrm_np, axis=-1, keepdims=True) + 1e-12)
        pts = torch.tensor(pts_np, dtype=torch.float32, device=self._device)
        nrms = torch.tensor(nrm_np, dtype=torch.float32, device=self._device)

        pts = pts * self.cfg.correction_scale
        nrms = -nrms
        pts = pts + float(self.cfg.pts_offsets) * nrms

        offset_quat = torch.tensor(self.cfg.offset.rot, device=self._device).repeat(pts.shape[0], 1)
        pts = math_utils.quat_apply(offset_quat, pts)
        nrms = math_utils.quat_apply(offset_quat, nrms)
        pts += torch.tensor(self.cfg.offset.pos, device=self._device)

        self.num_rays = pts.shape[0]
        ray_starts = pts.unsqueeze(0).repeat(self._view_count, 1, 1).contiguous()
        ray_directions = nrms.unsqueeze(0).repeat(self._view_count, 1, 1).contiguous()
        self.ray_starts = ProxyArray(wp.from_torch(ray_starts, dtype=wp.vec3f))
        self.ray_directions = ProxyArray(wp.from_torch(ray_directions, dtype=wp.vec3f))
        self.drift = ProxyArray(wp.zeros(self._view_count, dtype=wp.vec3f, device=self._device))
        self.ray_cast_drift = ProxyArray(
            wp.zeros(self._view_count, dtype=wp.vec3f, device=self._device)
        )
        self._ray_starts_w = wp.empty(
            (self._view_count, self.num_rays), dtype=wp.vec3f, device=self._device
        )
        self._ray_directions_w = wp.empty(
            (self._view_count, self.num_rays), dtype=wp.vec3f, device=self._device
        )
        self._ray_starts_w_torch = wp.to_torch(self._ray_starts_w)
        self._ray_directions_w_torch = wp.to_torch(self._ray_directions_w)

        self._data.create_buffers(self._view_count, self.num_rays, self._device)
        self._data.output = {
            "distance_along_normal": torch.zeros(
                (self._view_count, self.num_rays, 1),
                device=self._device,
                dtype=torch.uint8,
            )
        }
        self._setup_blur_kernel()

    def _update_buffers_impl(self, env_mask: wp.array) -> None:
        env_ids = wp.to_torch(env_mask).nonzero(as_tuple=False).squeeze(-1)
        if env_ids.numel() == 0:
            return

        super()._update_ray_infos(env_mask)
        self._update_target_mesh_poses()

        if env_ids.numel() == self._view_count:
            ray_starts = self._ray_starts_w_torch
            ray_directions = self._ray_directions_w_torch
            mesh_ids_wp = self._mesh_ids_wp
            mesh_positions_w = self._mesh_positions_w
            mesh_orientations_w = self._mesh_orientations_w
        else:
            ray_starts = self._ray_starts_w_torch.index_select(0, env_ids)
            ray_directions = self._ray_directions_w_torch.index_select(0, env_ids)
            mesh_ids = wp.to_torch(self._mesh_ids_wp).index_select(0, env_ids).contiguous()
            mesh_ids_wp = wp.from_torch(mesh_ids, dtype=wp.uint64)
            mesh_positions_w = self._mesh_positions_w.index_select(0, env_ids)
            mesh_orientations_w = self._mesh_orientations_w.index_select(0, env_ids)

        ray_hits, ray_depth, _, _, _ = raycast_dynamic_meshes(
            ray_starts,
            ray_directions,
            mesh_ids_wp=mesh_ids_wp,
            max_dist=self.cfg.max_distance,
            mesh_positions_w=mesh_positions_w,
            mesh_orientations_w=mesh_orientations_w,
            return_distance=True,
        )
        if ray_depth is None:
            raise RuntimeError("TacMap raycast did not return the requested hit distances.")
        copy_indexed_rows(self._data.ray_hits_w.torch, env_ids, ray_hits)

        first_hit_dist = torch.where(
            torch.isfinite(ray_depth), ray_depth, torch.zeros_like(ray_depth)
        )
        cpd_ray_starts = ray_starts + ray_directions * (
            first_hit_dist.clamp_min(0.0) - 1e-4
        ).unsqueeze(-1)
        _, cpd_ray_depth, _, _, _ = raycast_dynamic_meshes(
            cpd_ray_starts,
            -ray_directions,
            mesh_ids_wp=mesh_ids_wp,
            max_dist=self.cfg.cpd_max_dist,
            mesh_positions_w=mesh_positions_w,
            mesh_orientations_w=mesh_orientations_w,
            return_distance=True,
        )
        if cpd_ray_depth is None:
            raise RuntimeError("TacMap reverse raycast did not return the requested hit distances.")

        keep = torch.isfinite(ray_depth) & torch.isfinite(cpd_ray_depth)
        ray_depth_after_cpd = torch.where(keep, ray_depth, torch.zeros_like(ray_depth))
        quantized = deform_quantize(ray_depth_after_cpd.view(-1, self.num_rays, 1))
        quantized = quantized.reshape(env_ids.numel(), self.map_height, self.map_width)
        if self.cfg.blur and self._blur_kernel is not None:
            quantized = self._blur(quantized)
        copy_indexed_rows(
            self._data.output["distance_along_normal"],
            env_ids,
            quantized.view(env_ids.numel(), self.num_rays, 1),
        )

    def _update_target_mesh_poses(self) -> None:
        if self._target_object is None:
            raise RuntimeError("SharpaTacmap target object was not bound before sensor update.")
        pos_w = isaaclab_array_to_torch(
            self._target_object.data.root_pos_w,
            device=self._device,
            name="TacMap target root position",
        )
        quat_w = isaaclab_array_to_torch(
            self._target_object.data.root_quat_w,
            device=self._device,
            name="TacMap target root orientation",
        )
        self._mesh_positions_w.copy_(pos_w.unsqueeze(1).expand(-1, self._num_meshes_per_env, -1))
        self._mesh_orientations_w.copy_(
            quat_w.unsqueeze(1).expand(-1, self._num_meshes_per_env, -1)
        )

    def bind_target_object(self, target_object: RigidObject) -> None:
        """Bind the dynamic object whose mesh receives tactile rays.

        Args:
            target_object: Batched Isaac Lab rigid object represented by the
                meshes configured in ``mesh_prim_paths``.
        """
        self._target_object = target_object

    def _setup_blur_kernel(self) -> None:
        self._blur_kernel = None
        if not self.cfg.blur:
            return
        blur = tacmap_blur_kernel(self.cfg.resolution_step, device=self._device)
        if blur is None:
            return
        self._blur_kernel, self._blur_padding = blur

    def _blur(self, image: torch.Tensor) -> torch.Tensor:
        if self._blur_kernel is None:
            raise RuntimeError("TacMap blur was requested before its kernel was initialized.")
        return tacmap_blur(image, self._blur_kernel, self._blur_padding)

    def _load_target_local_mesh(self, target_prim: Usd.Prim) -> tuple[np.ndarray, np.ndarray]:
        supported = {"Mesh", "Cube", "Sphere", "Cylinder", "Capsule", "Cone"}
        mesh_prims = sim_utils.get_all_matching_child_prims(
            target_prim.GetPath(), lambda prim: prim.GetTypeName() in supported
        )
        if not mesh_prims:
            available = [
                f"{prim.GetPath()}:{prim.GetTypeName()}"
                for prim in sim_utils.get_all_matching_child_prims(
                    target_prim.GetPath(), lambda prim: True
                )
            ]
            raise RuntimeError(
                "SharpaTacmap found no supported geometry descendants under "
                f"{target_prim.GetPath()}. Available descendants: {available}"
            )

        all_vertices = []
        all_faces = []
        vertex_offset = 0
        for geom_prim in mesh_prims:
            mesh = self._trimesh_from_geom_prim(geom_prim)
            vertices = np.asarray(mesh.vertices, dtype=np.float32)
            vertices = self._transform_points_between_prims(vertices, geom_prim, target_prim)
            faces = np.asarray(mesh.faces, dtype=np.int32)
            all_vertices.append(vertices)
            all_faces.append(faces + vertex_offset)
            vertex_offset += vertices.shape[0]

        return (
            np.concatenate(all_vertices, axis=0).astype(np.float32),
            np.concatenate(all_faces, axis=0).astype(np.int32),
        )

    def _trimesh_from_geom_prim(self, prim: Usd.Prim) -> trimesh.Trimesh:
        type_name = prim.GetTypeName()
        if type_name == "Mesh":
            mesh = UsdGeom.Mesh(prim)
            vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
            faces = self._triangulated_face_indices(mesh)
            return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        if type_name == "Cube":
            size = float(UsdGeom.Cube(prim).GetSizeAttr().Get())
            if size <= 0.0:
                raise RuntimeError(f"TacMap cube has non-positive size at {prim.GetPath()}: {size}")
            return trimesh.creation.box(extents=(size, size, size))
        if type_name == "Sphere":
            radius = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get())
            if radius <= 0.0:
                raise RuntimeError(
                    f"TacMap sphere has non-positive radius at {prim.GetPath()}: {radius}"
                )
            return trimesh.creation.icosphere(subdivisions=2, radius=radius)
        if type_name == "Cylinder":
            geom = UsdGeom.Cylinder(prim)
            radius = float(geom.GetRadiusAttr().Get())
            height = float(geom.GetHeightAttr().Get())
            self._validate_radius_and_height(prim, radius, height)
            mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=32)
            return self._apply_axis(mesh, geom.GetAxisAttr().Get())
        if type_name == "Capsule":
            geom = UsdGeom.Capsule(prim)
            radius = float(geom.GetRadiusAttr().Get())
            height = float(geom.GetHeightAttr().Get())
            self._validate_radius_and_height(prim, radius, height)
            mesh = trimesh.creation.capsule(radius=radius, height=height)
            return self._apply_axis(mesh, geom.GetAxisAttr().Get())
        if type_name == "Cone":
            geom = UsdGeom.Cone(prim)
            radius = float(geom.GetRadiusAttr().Get())
            height = float(geom.GetHeightAttr().Get())
            self._validate_radius_and_height(prim, radius, height)
            mesh = trimesh.creation.cone(radius=radius, height=height, sections=32)
            mesh.apply_translation((0.0, 0.0, -height / 2.0))
            return self._apply_axis(mesh, geom.GetAxisAttr().Get())
        raise RuntimeError(f"Unsupported TacMap target geometry type: {type_name}")

    @staticmethod
    def _apply_axis(mesh: trimesh.Trimesh, axis: str | None) -> trimesh.Trimesh:
        if axis is None:
            raise RuntimeError("TacMap target geometry is missing its axis attribute.")
        axis = axis.upper()
        if axis == "Z":
            return mesh
        if axis == "X":
            mesh.apply_transform(
                trimesh.transformations.rotation_matrix(np.pi / 2.0, (0.0, 1.0, 0.0))
            )
            return mesh
        if axis == "Y":
            mesh.apply_transform(
                trimesh.transformations.rotation_matrix(-np.pi / 2.0, (1.0, 0.0, 0.0))
            )
            return mesh
        raise RuntimeError(f"Unsupported TacMap target geometry axis: {axis}")

    @staticmethod
    def _validate_radius_and_height(prim: Usd.Prim, radius: float, height: float) -> None:
        if radius <= 0.0 or height <= 0.0:
            raise RuntimeError(
                "TacMap geometry has non-positive radius or height at "
                f"{prim.GetPath()}: radius={radius}, height={height}"
            )

    @staticmethod
    def _triangulated_face_indices(mesh: UsdGeom.Mesh) -> np.ndarray:
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
        triangles = []
        cursor = 0
        for count in counts:
            face = indices[cursor : cursor + count]
            cursor += count
            if count < 3:
                continue
            for i in range(1, count - 1):
                triangles.append([face[0], face[i], face[i + 1]])
        if not triangles:
            raise RuntimeError("TacMap target mesh has no triangulatable faces.")
        return np.asarray(triangles, dtype=np.int32)

    @staticmethod
    def _transform_points_between_prims(
        points: np.ndarray,
        source_prim: Usd.Prim,
        target_prim: Usd.Prim,
    ) -> np.ndarray:
        source_w = np.asarray(omni_usd.get_world_transform_matrix(source_prim), dtype=np.float64).T
        target_w = np.asarray(omni_usd.get_world_transform_matrix(target_prim), dtype=np.float64).T
        rel = np.linalg.inv(target_w) @ source_w
        out = points @ rel[:3, :3].T + rel[:3, 3]
        return out.astype(np.float32)
