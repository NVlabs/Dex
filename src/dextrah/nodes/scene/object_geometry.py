"""Object geometry the object sources share: cfg checks, scale draws, point clouds, keypoints."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from dex_tensors.engine import NodeCfg

if TYPE_CHECKING:
    from .mesh_object import MeshObjectSourceNodeCfg
    from .primitive_object import PrimitiveObjectSourceNodeCfg


def draw_object_scales(
    cfg: PrimitiveObjectSourceNodeCfg | MeshObjectSourceNodeCfg,
    num_envs: int,
    device: torch.device | str,
) -> torch.Tensor:
    """Deterministic per-env scale draw, shared by the author and bind
    paths so the two can never drift. The dedicated generator keeps the
    draw off the live RNG streams: on the swap path, reseeding the global
    CUDA generator would silently restart the training run's randomization
    stream."""
    scale_min = float(cfg.object_scale_min)
    scale_max = float(cfg.object_scale_max)
    if scale_min == scale_max:
        return torch.full((num_envs, 1), scale_min, device=device)
    generator = torch.Generator(device=device)
    generator.manual_seed(42)
    return (scale_max - scale_min) * torch.rand(
        num_envs, 1, device=device, generator=generator
    ) + scale_min


_UNIT_NORM_TOLERANCE = 1e-6


def check_vector(owner: object, field: str, size: int) -> None:
    """``owner.field`` has exactly ``size`` entries, or a ValueError names it."""
    values = getattr(owner, field)
    if len(values) != size:
        raise ValueError(
            f"{type(owner).__name__}.{field} must have {size} entries, got {tuple(values)!r}"
        )


def check_unit_quat(owner: object, field: str) -> None:
    """``owner.field`` is a finite unit XYZW quaternion (4 entries, norm 1 within
    ``_UNIT_NORM_TOLERANCE``), or a ValueError names it."""
    check_vector(owner, field, 4)
    norm = math.hypot(*(float(v) for v in getattr(owner, field)))
    # a NaN entry makes the norm NaN, which compares false against any tolerance
    if not math.isfinite(norm) or abs(norm - 1.0) > _UNIT_NORM_TOLERANCE:
        raise ValueError(
            f"{type(owner).__name__}.{field} must be a unit XYZW quaternion, "
            f"got {tuple(getattr(owner, field))!r} (norm {norm:.6f})"
        )


def check_usd_subprim(cfg: NodeCfg) -> None:
    """``cfg.usd_subprim_path`` is ``""`` (the whole file) or an absolute prim path of
    ``cfg.usd_path``, or an error names it."""
    value = cfg.usd_subprim_path
    if value and not value.startswith("/"):
        raise ValueError(
            f"{type(cfg).__name__}.usd_subprim_path must be an absolute prim path of usd_path, "
            f"starting with '/' (\"\" = the whole file), got {value!r}"
        )


# Cube-corner keypoint order: bottom face CCW from (-, -, -), then the top face.
_BBOX_CORNER_SIGNS = (
    (-1.0, -1.0, -1.0),
    (1.0, -1.0, -1.0),
    (1.0, 1.0, -1.0),
    (-1.0, 1.0, -1.0),
    (-1.0, -1.0, 1.0),
    (1.0, -1.0, 1.0),
    (1.0, 1.0, 1.0),
    (-1.0, 1.0, 1.0),
)


def check_local_geometry_cfg(cfg: NodeCfg) -> None:
    """The optional local-geometry constants come as a pair (points need a seed)."""
    name = type(cfg).__name__
    if (cfg.pointcloud_num_points is None) != (cfg.pointcloud_seed is None):
        raise ValueError(
            f"{name}: pointcloud_num_points and pointcloud_seed are set together "
            f"(got {cfg.pointcloud_num_points!r}, {cfg.pointcloud_seed!r})"
        )
    if cfg.pointcloud_num_points is not None and int(cfg.pointcloud_num_points) <= 0:
        raise ValueError(f"{name}.pointcloud_num_points must be > 0")
    if cfg.keypoint_half_extent is not None and float(cfg.keypoint_half_extent) <= 0.0:
        raise ValueError(f"{name}.keypoint_half_extent must be > 0")


def object_point_cloud(cfg: NodeCfg, num_envs: int, prim_regex: str, device: str) -> torch.Tensor:
    """``(N, K, 3)`` surface points in the object's local frame as authored:
    sampled once from the prims, seeded, on the run device. The farthest-point
    start index is drawn from a generator on that device, and a CPU and a CUDA
    generator draw different numbers for one seed, so the device decides which
    points, in which order, a policy reads. The sampler discards a root
    ``xformOp:scale``, so a source whose prims carry the per-env scale there
    (the mesh source) multiplies it back at the call site; the primitive source
    bakes the scale into the shape sizes and publishes the samples as they are."""
    from dextrah.geometry.point_cloud import sample_object_point_cloud

    return sample_object_point_cloud(
        num_envs=num_envs,
        num_points=cfg.pointcloud_num_points,
        prim_path=prim_regex,
        device=device,
        seed=cfg.pointcloud_seed,
    )


def bbox_keypoint_offsets(half_extent: float, num_envs: int, device: str) -> torch.Tensor:
    """``(N, 8, 3)`` cube-corner offsets in the object's local frame at the
    cfg half extent, independent of object scale."""
    signs = torch.tensor(_BBOX_CORNER_SIGNS, dtype=torch.float32, device=device)
    return (float(half_extent) * signs).unsqueeze(0).expand(num_envs, -1, -1).clone()
