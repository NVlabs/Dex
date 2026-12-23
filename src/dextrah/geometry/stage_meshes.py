"""Warp meshes of the prims under a per-env prim path, one mesh per UNIQUE
geometry, plus the uniform scale each env's root is spawned at.

The hand-to-object / hand-to-fixture distance observations query the exact
surface of what the env spawned. The stage has one prim tree per env and
the object source draws a scale per env, so the de-dup key must not see
the scale: meshes are keyed by a sha256 of their vertices and faces in the
ROOT PRIM'S LOCAL FRAME (each geometry prim's transform relative to the
root applied, the root's own transform — spawned pose and scale — not),
and every env gets the index of its mesh plus the root's scale as one
float. A library of 19 objects spawned as 4096 envs at 4096 different
scales is 19 unique meshes. The query (closest_points.query_min_distances)
divides the body-frame query point by that scale and multiplies the
distance back, so one mesh serves every scale; a non-uniform root scale
has no scalar and is refused.

Reads Isaac Lab's current stage by default; a composed ``Usd.Stage`` can be
passed instead (tests), and the distance node takes an injected mesh table
for CPU tests.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from pxr import Usd

_UNIFORM_SCALE_RTOL = 1e-6


def _prim_mesh_in_root_frame(prim, root, xform_cache) -> tuple[np.ndarray, np.ndarray]:
    """(vertices (V, 3) in the root prim's local frame, faces (F, 3)) of one geometry prim."""
    from pxr import UsdGeom

    from .prim_mesh import create_primitive_mesh, triangulate_faces

    if prim.GetTypeName() == "Mesh":
        mesh = UsdGeom.Mesh(prim)
        verts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        faces = triangulate_faces(prim)
    else:
        # the prim's own xformOp:scale is part of the relative transform below
        tm = create_primitive_mesh(prim, apply_local_scale=False)
        verts = np.asarray(tm.vertices, dtype=np.float64)
        faces = np.asarray(tm.faces, dtype=np.int64)
    rel, _ = xform_cache.ComputeRelativeTransform(prim, root)  # row-vector convention
    mat = np.array(rel, dtype=np.float64)
    verts_h = np.concatenate([verts, np.ones((verts.shape[0], 1))], axis=1) @ mat
    return verts_h[:, :3].astype(np.float32), faces.astype(np.int32)


def _root_uniform_scale(root, xform_cache) -> float:
    """The scale the root is spawned at (its world transform's axis lengths), which
    must be the same along x, y and z: the query applies one scalar per body."""
    world = xform_cache.GetLocalToWorldTransform(root)
    axis_lengths = np.linalg.norm(np.array(world, dtype=np.float64)[:3, :3], axis=1)
    if axis_lengths[0] <= 0.0 or not np.allclose(
        axis_lengths, axis_lengths[0], rtol=_UNIFORM_SCALE_RTOL, atol=0.0
    ):
        raise ValueError(
            f"collect_stage_meshes: {root.GetPath()} is spawned at a non-uniform scale "
            f"{tuple(axis_lengths.round(6).tolist())}; the surface query applies one positive scalar per body"
        )
    return float(axis_lengths[0])


def collect_stage_meshes(
    prim_regex: str,
    num_envs: int,
    device: str,
    stage: Usd.Stage | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[Any]]:
    """``(mesh_index (num_envs,) long, scale (num_envs,) float, meshes)``:
    ``meshes[mesh_index[i]]`` is the warp mesh of the geometry under
    ``prim_regex`` (``.*`` = env index) in env ``i``, in that root prim's
    unscaled local frame, and ``scale[i]`` the uniform scale the root is
    spawned at. ``stage`` defaults to Isaac Lab's current stage."""
    import warp as wp
    from pxr import Usd, UsdGeom

    from .prim_mesh import in_newton_convex_parts

    if stage is None:
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
    xform_cache = UsdGeom.XformCache()
    kinds = ("Mesh", "Cube", "Sphere", "Cylinder", "Capsule", "Cone")
    unique: dict[str, int] = {}
    meshes: list[Any] = []
    index = torch.zeros(num_envs, dtype=torch.long)
    scale = torch.zeros(num_envs, dtype=torch.float32)
    for i in range(num_envs):
        root_path = prim_regex.replace(".*", str(i))
        root = stage.GetPrimAtPath(root_path)
        if not root.IsValid():
            raise KeyError(f"collect_stage_meshes: no prim at {root_path}")
        # library assets spawn as instanceable references: their geometry prims are instance
        # proxies, which the default traversal does not descend into
        prims = [
            p
            for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
            if p.GetTypeName() in kinds and not in_newton_convex_parts(p)
        ]
        if not prims:
            raise KeyError(f"collect_stage_meshes: no geometry prims under {root_path}")
        scale[i] = _root_uniform_scale(root, xform_cache)
        verts_all, faces_all, offset = [], [], 0
        for prim in prims:
            v, f = _prim_mesh_in_root_frame(prim, root, xform_cache)
            verts_all.append(v)
            faces_all.append(f + offset)
            offset += v.shape[0]
        verts = np.concatenate(verts_all, axis=0)
        faces = np.concatenate(faces_all, axis=0)
        h = hashlib.sha256(verts.tobytes() + faces.tobytes()).hexdigest()
        if h not in unique:
            unique[h] = len(meshes)
            meshes.append(
                wp.Mesh(
                    points=wp.array(verts, dtype=wp.vec3, device=device),
                    indices=wp.array(faces.reshape(-1), dtype=wp.int32, device=device),
                )
            )
        index[i] = unique[h]
    return index, scale, meshes
