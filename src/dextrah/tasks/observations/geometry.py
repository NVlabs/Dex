"""Object geometry, keypoint errors and distance observations.

``PointDistanceNode`` takes no ``env_origins`` — both fk and object
positions are already env-relative.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.geometry.transforms import quat_apply_xyzw
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.bases import ComputeNode, PrivilegedNode

if TYPE_CHECKING:
    from dextrah.envs.dex_program_env import DexProgramEnv
    from dextrah.nodes.scene.mesh_object import MeshObjectSourceNode


class PointDistanceNode(ComputeNode):
    """Euclidean FK-point-to-object-center distances (the reposing swap of
    the warp mesh query — primitives have no collision mesh)."""

    def __init__(self, cfg: PointDistanceNodeCfg, *, fk_all_pos: Ref, object_pos: Ref) -> None:
        self.fk_all_pos = fk_all_pos
        self.object_pos = object_pos
        self.dists = OutTensor()

    def compute(self) -> None:
        fk_pos = self.fk_all_pos
        query_points = fk_pos.view(fk_pos.shape[0], -1, 3)
        self.dists = torch.norm(query_points - self.object_pos.unsqueeze(1), dim=-1)


@dataclass(kw_only=True)
class PointDistanceNodeCfg(NodeCfg):
    class_type = PointDistanceNode


class MeshQuery(Protocol):
    """The simulator side of ``MeshPointDistanceNode``: ``query`` once per
    compute. It serves the node it is given."""

    def query(
        self, node: MeshPointDistanceNode, query_points: torch.Tensor, transforms: torch.Tensor
    ) -> torch.Tensor:
        """(N, P) distances from ``query_points`` (N, P, 3) to the active
        object's surface posed by ``transforms`` (N, 1, 7) XYZW, robot frame."""


class WarpMeshQuery:
    """``MeshQuery``'s default: the node's own warp closest-point query."""

    def query(
        self, node: MeshPointDistanceNode, query_points: torch.Tensor, transforms: torch.Tensor
    ) -> torch.Tensor:
        return node._query(query_points, transforms)


# Backend-neutral: the query reads the authored USD meshes, not the simulator.
MESH_QUERIES = {PhysicsBackend.PHYSX: WarpMeshQuery, PhysicsBackend.NEWTON: WarpMeshQuery}


class MeshPointDistanceNode(PrivilegedNode):
    """FK-point-to-object-SURFACE distances via the warp mesh
    closest-point query, for mesh-library objects. ``PointDistanceNode``
    measures to the object CENTER — a valid simplification for
    primitives, but on mesh objects it inflates every distance by the
    local surface offset and correspondingly weakens
    hand_to_object_reward.

    Privileged: builds its mesh registry from ``env.scene`` (shared
    ``EnvRelativeObjects``, owned by this node), lazily on first compute.
    ``object_source`` is the object scene node (it knows the authored
    prim paths). The query goes through ``sim_io`` (a ``MeshQuery``; None =
    ``WarpMeshQuery``)."""

    def __init__(
        self,
        cfg: MeshPointDistanceNodeCfg,
        env: DexProgramEnv,
        *,
        fk_all_pos: Ref,
        object_pos: Ref,
        object_quat: Ref,
        env_origins: Ref,
        object_source: MeshObjectSourceNode,
        sim_io: MeshQuery | None = None,
    ) -> None:
        # Imported here, not at module level: the robot process imports this
        # module for its deployable nodes and never builds this privileged one.
        from dextrah.nodes.scene.sim_io import resolve_sim_io

        self._sim_io = resolve_sim_io(type(self).__name__, sim_io, MeshQuery, MESH_QUERIES, env)
        self.env = env
        self.fk_all_pos = fk_all_pos
        self.object_pos = object_pos  # WORLD frame root pos
        self.object_quat = object_quat  # XYZW
        self.env_origins = env_origins
        self._object_source = object_source
        self._ero = None
        self.dists = OutTensor()

    def _ensure_registry(self) -> None:
        if self._ero is not None:
            return
        env = self.env
        from dextrah.geometry.env_relative_objects import EnvRelativeObjects

        object_api = env.scene.rigid_objects["object"]
        prim_paths = self._object_source.object_prim_paths
        active = torch.zeros(env.num_envs, dtype=torch.int64, device=env.device)
        ero = EnvRelativeObjects(
            [object_api],
            prim_paths,
            active,
            self.env_origins,
            self.profile.cfg.robot_base_pos[2],
            env.device,
        )
        ero.process_meshes()
        self._ero = ero

    def _query(self, query_points: torch.Tensor, transforms: torch.Tensor) -> torch.Tensor:
        """``WarpMeshQuery.query``."""
        from dextrah.geometry.closest_points import query_closest_points

        self._ensure_registry()
        _, active_dists, _ = query_closest_points(
            query_points,
            self._ero.object_mesh_ids,
            transforms,
            self._ero.active_object_indices,
            self.cfg.max_depth,
        )
        return active_dists

    def compute(self) -> None:
        fk_pos = self.fk_all_pos
        query_points = fk_pos.view(fk_pos.shape[0], -1, 3)
        pos_robot = self.object_pos - self.env_origins
        pos_robot = pos_robot.clone()
        pos_robot[:, 2] -= self.profile.cfg.robot_base_pos[2]
        transforms = torch.cat([pos_robot, self.object_quat], dim=-1).unsqueeze(1)  # (N, 1, 7)
        self.dists = self._sim_io.query(self, query_points, transforms)


@dataclass(kw_only=True)
class MeshPointDistanceNodeCfg(NodeCfg):
    class_type = MeshPointDistanceNode
    max_depth: float  # metres, the query's reach; no surface within it reads max_depth

    def __post_init__(self) -> None:
        super().__post_init__()
        if not math.isfinite(self.max_depth) or self.max_depth <= 0.0:
            raise ValueError("MeshPointDistanceNodeCfg: max_depth must be positive and finite")


class Hand2ObjectObsNode(ComputeNode):
    def __init__(self, cfg: Hand2ObjectObsNodeCfg, *, per_arm_dists: list[Ref]) -> None:
        self.per_arm_dists = per_arm_dists  # list of (N, num_pts)
        self.out = OutTensor()

    def compute(self) -> None:
        k = self.cfg.num_points_per_arm
        self.out = torch.cat([dists[:, :k] for dists in self.per_arm_dists], dim=-1)


@dataclass(kw_only=True)
class Hand2ObjectObsNodeCfg(NodeCfg):
    class_type = Hand2ObjectObsNode
    num_points_per_arm: int  # the task's obs width


# ── goal distance ────────────────────────────────────────────────────────────


class CenterGoalDistanceNode(ComputeNode):
    """Position-only goal error (lift-to-target): Euclidean center
    distance plus the vertical error the lift reward reads."""

    def __init__(
        self, cfg: CenterGoalDistanceNodeCfg, *, object_pos: Ref, object_goal: Ref
    ) -> None:
        self.object_pos = object_pos
        self.object_goal = object_goal
        self.object_to_goal_error = OutTensor()
        self.object_vertical_error = OutTensor()

    def compute(self) -> None:
        delta = self.object_goal - self.object_pos
        self.object_to_goal_error = delta.norm(p=2, dim=-1)
        self.object_vertical_error = delta[:, 2].abs()


@dataclass(kw_only=True)
class CenterGoalDistanceNodeCfg(NodeCfg):
    class_type = CenterGoalDistanceNode


# ── keypoints (reposing pose error) ──────────────────────────────────────────


class PerEnvKeypointNode(ComputeNode):
    """Per-env offsets (from the object source's sampled bbox) rotated
    into a pose."""

    def __init__(self, cfg: PerEnvKeypointNodeCfg, *, offsets: Ref, pos: Ref, rot: Ref) -> None:
        self.offsets = offsets  # (N, K, 3)
        self.pos = pos
        self.rot = rot
        self.keypoints = OutTensor()

    def compute(self) -> None:
        offsets = self.offsets
        N, K, _ = offsets.shape
        rot_expanded = self.rot.unsqueeze(1).expand(-1, K, -1)
        rotated = quat_apply_xyzw(rot_expanded.reshape(-1, 4), offsets.reshape(-1, 3)).reshape(
            N, K, 3
        )
        self.keypoints = rotated + self.pos.unsqueeze(1)


@dataclass(kw_only=True)
class PerEnvKeypointNodeCfg(NodeCfg):
    class_type = PerEnvKeypointNode


class PointcloudMeshNode(ComputeNode):
    """Per-env sampled local pointcloud transformed by the current pose,
    flattened to (N, K·3)."""

    def __init__(
        self, cfg: PointcloudMeshNodeCfg, *, object_pc_local: Ref, object_pos: Ref, object_rot: Ref
    ) -> None:
        self.object_pc_local = object_pc_local  # (N, K, 3)
        self.object_pos = object_pos
        self.object_rot = object_rot
        self.pc_obs = OutTensor()

    def compute(self) -> None:
        pc_local = self.object_pc_local
        N, K, _ = pc_local.shape
        q = self.object_rot.unsqueeze(1).expand(N, K, 4)
        pc_world = quat_apply_xyzw(q, pc_local) + self.object_pos.unsqueeze(1)
        self.pc_obs = pc_world.reshape(N, K * 3)


@dataclass(kw_only=True)
class PointcloudMeshNodeCfg(NodeCfg):
    class_type = PointcloudMeshNode
