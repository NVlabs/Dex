"""Hand-to-surface distance observations via warp closest-point queries.

``MeshDistanceSourceNode`` measures, for each hand query point (the FK
points: palm and fingertips), the distance to the exact surface of one or
more spawned bodies and reports the minimum over them. Two uses:

- hand-to-OBJECT: one body per env (the manipulated object), the shape-and-
  proximity signal used by the lift policy instead of an object one-hot;
- hand-to-FIXTURE: the receptacle instances of an env (source and
  destination), min over instances, so a seated object's fixture reads as
  "a receptacle is holding it" while an empty destination reads only as the
  insertion target — no receptacle pose observation needed.

Meshes come from the live stage (one warp mesh per unique geometry at unit
scale plus each body's spawned scale, applied in the query; see
``dextrah.geometry.stage_meshes``) or from an injected table (CPU tests).
Query points and body poses are env-relative (the FK frame is the env
frame: robot_base_pos = 0); quaternions are xyzw (Isaac Lab 3).
Distances are signed (negative inside) and saturate at ``max_depth``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.program.bases import IdempotentPrivilegedNode


class MeshDistanceSourceNode(IdempotentPrivilegedNode):
    post_clone_setup = False  # reads the stage that other nodes authored
    # the object and robot resets move the geometry this node measures while
    # its own seeding hooks write no distances: the refresh those writes
    # schedule must survive the reset, or the first read of a new episode
    # serves the previous episode's distances
    refresh_after_reset = True

    def __init__(
        self,
        cfg: "MeshDistanceSourceNodeCfg",
        env: Any,
        *,
        query_points: Ref,
        body_pos: Ref,
        body_quat: Ref,
    ) -> None:
        self.env = env
        self.query_points = query_points  # (N, P*3) env frame
        self.body_pos = body_pos  # (N, 3) or (N, K, 3)
        self.body_quat = body_quat  # (N, 4) or (N, K, 4) xyzw
        self.dists = OutTensor()  # (N, P) min over bodies
        self._mesh_ids: torch.Tensor | None = None  # (N, K) uint64 warp ids
        self._mesh_scales: torch.Tensor | None = None  # (N, K) uniform scale of each body's mesh
        self._meshes: list[Any] = []  # keep the warp meshes alive
        self._setup_done = False

    @property
    def num_bodies(self) -> int:
        return len(self.cfg.prim_regexes)

    # ------------------------------------------------------------------
    # mesh table
    # ------------------------------------------------------------------

    def set_mesh_context(
        self,
        mesh_ids: torch.Tensor,
        meshes: list[Any] | None = None,
        scales: torch.Tensor | None = None,
    ) -> None:
        """Inject the per-env, per-body warp mesh id table ``(N, K)`` (tests,
        or a caller that already built the meshes). ``scales`` ``(N, K)`` is the
        uniform scale each body's mesh is queried at; None = the meshes are
        already at the bodies' size."""
        if mesh_ids.ndim != 2 or mesh_ids.shape[1] != self.num_bodies:
            raise ValueError(
                f"MeshDistanceSourceNode: mesh_ids must be (N, {self.num_bodies}), got {tuple(mesh_ids.shape)}"
            )
        if scales is None:
            scales = torch.ones(mesh_ids.shape, dtype=torch.float32, device=mesh_ids.device)
        elif tuple(scales.shape) != tuple(mesh_ids.shape):
            raise ValueError(
                f"MeshDistanceSourceNode: scales must match mesh_ids {tuple(mesh_ids.shape)}, got {tuple(scales.shape)}"
            )
        self._mesh_ids = mesh_ids.to(torch.int64)  # warp reads the 64-bit ids as uint64
        self._mesh_scales = scales.to(torch.float32)
        self._meshes = list(meshes or [])

    def _build_meshes_from_stage(self) -> None:
        from dextrah.geometry.stage_meshes import collect_stage_meshes

        N = self.info.num_envs
        device = str(self.info.device)
        columns, scale_columns = [], []
        for regex in self.cfg.prim_regexes:
            index, scale, meshes = collect_stage_meshes(regex, N, device)
            ids = torch.tensor([int(m.id) for m in meshes], dtype=torch.int64)
            columns.append(ids[index])
            scale_columns.append(scale)
            self._meshes.extend(meshes)
        self._mesh_ids = torch.stack(columns, dim=1).to(
            self.info.device
        )  # int64 view of uint64 ids
        self._mesh_scales = torch.stack(scale_columns, dim=1).to(self.info.device)

    # the host-side mesh table: ONE stage walk per env process. A behavior
    # swap builds a fresh node whose meshes would otherwise be re-derived by
    # walking every env prim again (~54 ms per prim = ~220 s per 4096-env
    # worker, enough to starve a learner shard past the NCCL timeout). Geometry is baked at authoring
    # (the object source's bind_scene rejects any library or scale change),
    # so the table keyed by (regexes, num_envs, device) stays valid for the
    # life of the stage; it lives on the env like the other stage records.
    _HOST_CACHE = "_mesh_distance_tables"

    def _cache_key(self) -> tuple:
        return (tuple(self.cfg.prim_regexes), int(self.info.num_envs), str(self.info.device))

    def _ensure_setup(self) -> None:
        if self._setup_done:
            return
        N = self.info.num_envs
        device = self.info.device
        if self._mesh_ids is None:
            cache = getattr(self.env, self._HOST_CACHE, None)
            if cache is None:
                cache = {}
                setattr(self.env, self._HOST_CACHE, cache)
            hit = cache.get(self._cache_key())
            if hit is not None:
                self._mesh_ids, self._mesh_scales, self._meshes = hit[0], hit[1], list(hit[2])
            else:
                self._build_meshes_from_stage()
                cache[self._cache_key()] = (self._mesh_ids, self._mesh_scales, list(self._meshes))
        P = self.query_points.shape[-1] // 3 if isinstance(self.query_points, torch.Tensor) else 0
        self.dists = torch.full((N, max(P, 1)), float(self.cfg.max_depth), device=device)
        # (min, per-body signed) query outputs, held across ticks (refresh); only the min is published
        self._query_buffers = None
        self._setup_done = True

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------

    def setup_scene(self) -> None:
        pass  # the bodies are authored by the object / fixture nodes

    def bind_scene(self) -> None:
        # a swapped-in graph reads the same stage: rebuild the table lazily
        self._setup_done = False
        if not self._meshes:
            self._mesh_ids = None
            self._mesh_scales = None

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self._ensure_setup()

    def adopt(self) -> None:
        self._ensure_setup()

    def refresh(self) -> None:
        self._ensure_setup()
        from dextrah.geometry.closest_points import query_min_distances

        q = self.query_points
        N = q.shape[0]
        pts = q.reshape(N, -1, 3).float()
        pos, quat = self.body_pos, self.body_quat
        if pos.ndim == 2:
            pos, quat = pos.unsqueeze(1), quat.unsqueeze(1)
        K = self.num_bodies
        if pos.shape[1] != K or quat.shape[1] != K:
            raise ValueError(
                f"MeshDistanceSourceNode: body poses cover {pos.shape[1]} bodies, cfg names {K}"
            )
        transforms = torch.cat([pos, quat], dim=-1).float().contiguous()  # (N, K, 7)
        P = pts.shape[1]
        if (
            self._query_buffers is None
            or self._query_buffers[0].shape != (N, P)
            or self._query_buffers[1].shape[2] != K
        ):
            # the query writes into node-held buffers keyed by (N, P, K): no per-tick allocation
            self._query_buffers = (
                torch.empty((N, P), dtype=torch.float, device=pts.device),
                torch.empty((N, P, K), dtype=torch.float, device=pts.device),
            )
        min_d, _ = query_min_distances(
            pts.contiguous(),
            self._mesh_ids,
            transforms,
            self._mesh_scales,
            float(self.cfg.max_depth),
            out=self._query_buffers,
        )
        self.dists = min_d  # (N, P)


@dataclass(kw_only=True)
class MeshDistanceSourceNodeCfg(NodeCfg):
    class_type = MeshDistanceSourceNode
    # one per-env prim regex per body (``.*`` = the env index), e.g. the
    # object's ``/World/envs/env_.*/object/grasp_object`` or the fixture
    # node's ``board_prim_regexes``
    prim_regexes: tuple[str, ...]
    max_depth: float = 2.0  # m; distances saturate here

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.prim_regexes:
            raise ValueError("MeshDistanceSourceNode: prim_regexes must name at least one body")
        if not (self.max_depth > 0.0):
            raise ValueError("MeshDistanceSourceNode: max_depth must be > 0")
