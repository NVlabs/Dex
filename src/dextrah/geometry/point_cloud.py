# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""
Point cloud sampling utilities for primitive objects.

Samples surface points from USD primitives (Cube, Sphere, Capsule, Cone, Mesh)
using trimesh, then downsamples via farthest-point sampling. Points are cached
per prim geometry, point count and seed to avoid resampling across resets: two
callers with the same geometry and different seeds get different clouds.
"""

import hashlib
import logging

import isaaclab.sim as sim_utils
import numpy as np
import omni.usd
import torch
import trimesh
from pxr import UsdGeom
from trimesh.sample import sample_surface

from dextrah.geometry.prim_mesh import (
    create_primitive_mesh,
    in_newton_convex_parts,
    triangulate_faces,
)

_PRIM_SAMPLE_CACHE: dict[tuple[str, int, int], np.ndarray] = {}
_FINAL_SAMPLE_CACHE: dict[str, np.ndarray] = {}


def clear_pointcloud_caches():
    _PRIM_SAMPLE_CACHE.clear()
    _FINAL_SAMPLE_CACHE.clear()


def sample_object_point_cloud(
    num_envs: int,
    num_points: int,
    prim_path: str,
    device: str = "cpu",
    seed: int = 42,
) -> torch.Tensor:
    """Sample point clouds for each env from USD prims under prim_path.

    Deterministic, and RNG-neutral: every draw (trimesh's surface sampling
    and the farthest-point seeds) comes from a dedicated numpy Generator and
    a dedicated torch Generator seeded with ``seed``. The GLOBAL torch and
    numpy streams are never touched — in particular ``torch.manual_seed``
    is never called here, since it reseeds every CUDA generator too and
    would restart the training run's device-side randomization (spawn
    draws, noise) at ``seed`` on the first reset of every task that samples
    a point cloud, regardless of the run's own ``--seed``.

    The numpy Generator is PCG64 (``np.random.default_rng(seed)``), threaded
    by identity so the stream is not restarted per prim: the same seed gives
    the same point sets.

    Returns: (num_envs, num_points, 3) in the object's local frame.
    """
    np_rng = np.random.default_rng(seed)
    torch_rng = torch.Generator(device=device)
    torch_rng.manual_seed(seed)

    points = torch.zeros((num_envs, num_points, 3), dtype=torch.float32, device=device)
    xform_cache = UsdGeom.XformCache()
    stage = omni.usd.get_context().get_stage()

    for i in range(num_envs):
        obj_path = prim_path.replace(".*", str(i))

        prims = sim_utils.get_all_matching_child_prims(
            obj_path,
            predicate=lambda p: (
                p.GetTypeName() in ("Mesh", "Cube", "Sphere", "Cylinder", "Capsule", "Cone")
                and not in_newton_convex_parts(p)
            ),
        )
        if not prims:
            raise KeyError(f"No valid prims under {obj_path}")

        object_prim = stage.GetPrimAtPath(obj_path)
        world_root = xform_cache.GetLocalToWorldTransform(object_prim)

        prim_hashes = []
        for prim in prims:
            prim_type = prim.GetTypeName()
            hasher = hashlib.sha256()

            rel = world_root.GetInverse() * xform_cache.GetLocalToWorldTransform(prim)
            mat_np = np.array([[rel[r][c] for c in range(4)] for r in range(4)], dtype=np.float32)
            hasher.update(mat_np.tobytes())

            if prim_type == "Mesh":
                mesh = UsdGeom.Mesh(prim)
                verts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
                hasher.update(verts.tobytes())
            else:
                if prim_type == "Cube":
                    size = UsdGeom.Cube(prim).GetSizeAttr().Get()
                    hasher.update(np.float32(size).tobytes())
                    # Include xform scale in hash — otherwise two
                    # cuboids with the same min(size) but different
                    # non-uniform scales collide in the prim cache.
                    xs = UsdGeom.Xformable(prim)
                    for op in xs.GetOrderedXformOps():
                        if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                            v = op.Get()
                            if v is not None:
                                hasher.update(
                                    np.float32([float(v[0]), float(v[1]), float(v[2])]).tobytes()
                                )
                elif prim_type == "Sphere":
                    r = UsdGeom.Sphere(prim).GetRadiusAttr().Get()
                    hasher.update(np.float32(r).tobytes())
                elif prim_type == "Cylinder":
                    c = UsdGeom.Cylinder(prim)
                    hasher.update(np.float32(c.GetRadiusAttr().Get()).tobytes())
                    hasher.update(np.float32(c.GetHeightAttr().Get()).tobytes())
                elif prim_type == "Capsule":
                    c = UsdGeom.Capsule(prim)
                    hasher.update(np.float32(c.GetRadiusAttr().Get()).tobytes())
                    hasher.update(np.float32(c.GetHeightAttr().Get()).tobytes())
                elif prim_type == "Cone":
                    c = UsdGeom.Cone(prim)
                    hasher.update(np.float32(c.GetRadiusAttr().Get()).tobytes())
                    hasher.update(np.float32(c.GetHeightAttr().Get()).tobytes())

            prim_hashes.append(hasher.hexdigest())

        # Note: we do NOT apply the object prim's xformOp:scale here.
        # The relative transform (line ~139) already captures the full
        # hierarchy from mesh to root, including any intermediate scales.
        # Applying base_scale on top would double-count.
        base_scale = torch.ones(3, dtype=torch.float32, device=device)

        env_key = "_".join(sorted(prim_hashes)) + f"_{num_points}_{seed}"
        env_hash = hashlib.sha256(env_key.encode()).hexdigest()

        if env_hash in _FINAL_SAMPLE_CACHE:
            arr = _FINAL_SAMPLE_CACHE[env_hash]
            points[i] = torch.from_numpy(arr).to(device) * base_scale.unsqueeze(0)
            continue

        all_samples_np: list[np.ndarray] = []
        for prim, ph in zip(prims, prim_hashes):
            key = (ph, num_points, seed)
            if key in _PRIM_SAMPLE_CACHE:
                samples = _PRIM_SAMPLE_CACHE[key]
            else:
                prim_type = prim.GetTypeName()
                if prim_type == "Mesh":
                    mesh = UsdGeom.Mesh(prim)
                    verts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
                    faces = triangulate_faces(prim)
                    mesh_tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
                else:
                    mesh_tm = create_primitive_mesh(prim, apply_local_scale=True)

                face_weights = mesh_tm.area_faces
                samples_np, _ = sample_surface(
                    mesh_tm, num_points * 2, face_weight=face_weights, seed=np_rng
                )

                tensor_pts = torch.from_numpy(samples_np.astype(np.float32)).to(device)
                prim_idxs = farthest_point_sampling(tensor_pts, num_points, generator=torch_rng)
                local_pts = tensor_pts[prim_idxs]

                # Compute the relative transform from mesh to object root,
                # but extract only rotation + translation (no scale).
                # The hierarchy may have intermediate scales that should NOT
                # inflate the pointcloud — the runtime object_pos/object_rot
                # from the rigid body are scale-free.
                child_world = xform_cache.GetLocalToWorldTransform(prim)
                root_inv = world_root.GetInverse()
                rel_full = child_world * root_inv

                # Extract rotation and translation, discard scale
                from pxr import Gf

                rot = rel_full.ExtractRotationMatrix()
                trans = rel_full.ExtractTranslation()
                # Normalize rotation columns to remove scale
                for col in range(3):
                    length = (rot[0][col] ** 2 + rot[1][col] ** 2 + rot[2][col] ** 2) ** 0.5
                    if length > 1e-8:
                        for row in range(3):
                            rot[row][col] /= length
                rel_clean = Gf.Matrix4d(1.0)
                for r in range(3):
                    for c in range(3):
                        rel_clean[r][c] = rot[r][c]
                rel_clean[3][0] = trans[0]
                rel_clean[3][1] = trans[1]
                rel_clean[3][2] = trans[2]

                mat_np = np.array(
                    [[rel_clean[r][c] for c in range(4)] for r in range(4)], dtype=np.float32
                )
                mat_t = torch.from_numpy(mat_np).to(device)

                ones = torch.ones((num_points, 1), device=device)
                pts_h = torch.cat([local_pts, ones], dim=1)
                root_h = pts_h @ mat_t
                samples = root_h[:, :3].detach().cpu().numpy()

                if prim_type == "Cone":
                    samples[:, 2] -= UsdGeom.Cone(prim).GetHeightAttr().Get() / 2

                _PRIM_SAMPLE_CACHE[key] = samples

            all_samples_np.append(samples)

        if len(all_samples_np) == 1:
            samples_final = torch.from_numpy(all_samples_np[0]).to(device)
        else:
            combined = torch.from_numpy(np.concatenate(all_samples_np, axis=0)).to(device)
            idxs = farthest_point_sampling(combined, num_points, generator=torch_rng)
            samples_final = combined[idxs]

        _FINAL_SAMPLE_CACHE[env_hash] = samples_final.detach().cpu().numpy()
        points[i] = samples_final * base_scale.unsqueeze(0)

    return points


def farthest_point_sampling(
    points: torch.Tensor,
    n_samples: int,
    memory_threshold=2 * 1024**3,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Farthest Point Sampling (FPS) for point sets.

    ``generator`` draws the random start index; pass one to keep the draw
    off the global stream (the default generator is the global one).

    Returns indices of sampled points (n_samples,).
    """
    device = points.device
    N = points.shape[0]
    elem_size = points.element_size()
    bytes_needed = N * N * elem_size
    if bytes_needed <= memory_threshold:
        dist_mat = torch.cdist(points, points)
        sampled_idx = torch.zeros(n_samples, dtype=torch.long, device=device)
        min_dists = torch.full((N,), float("inf"), device=device)
        farthest = torch.randint(0, N, (1,), device=device, generator=generator)
        for j in range(n_samples):
            sampled_idx[j] = farthest
            min_dists = torch.minimum(min_dists, dist_mat[farthest].view(-1))
            farthest = torch.argmax(min_dists)
        return sampled_idx
    logging.warning(f"FPS fallback to iterative (needed {bytes_needed} > {memory_threshold})")
    sampled_idx = torch.zeros(n_samples, dtype=torch.long, device=device)
    distances = torch.full((N,), float("inf"), device=device)
    farthest = torch.randint(0, N, (1,), device=device, generator=generator)
    for j in range(n_samples):
        sampled_idx[j] = farthest
        dist = torch.norm(points - points[farthest], dim=1)
        distances = torch.minimum(distances, dist)
        farthest = torch.argmax(distances)
    return sampled_idx
