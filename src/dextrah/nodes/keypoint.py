"""Object-geometry observation nodes: box keypoints, pointclouds, the 6-D rotation,
pose packing and the grasp frame — deployable ``ComputeNode``s, torch only.

Torch-only quaternion math (``dextrah.geometry.transforms``) keeps these nodes usable
on the robot without Isaac Lab.
Quaternions are xyzw throughout (Isaac Lab 3.0). The goal these keypoints are measured
against belongs to the goal owner — ``object_goal`` / ``goal_quat`` /
``goal_tolerance``, the contract ``nodes/goal.py`` states.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.geometry.transforms import quat_apply_xyzw, quat_mul_xyzw, quat_xyzw_to_rotmat
from dextrah.program.bases import ComputeNode


def box_corner_offsets(
    half_extents: Sequence[float], device: torch.device | str | None = None
) -> torch.Tensor:
    """The 8 signed corners of a box (8, 3) in ``KeypointNode`` order —
    the bottom face CCW from (-, -, -), then the top face in the same order.
    ``KeypointFlatNode.keypoint_indices`` are defined against it."""
    hx, hy, hz = half_extents
    return torch.tensor(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=torch.float32,
        device=device,
    )


# ── keypoints ────────────────────────────────────────────────────────────────


class KeypointNode(ComputeNode):
    """Fixed box corners (``cfg.half_extents``) rotated into a pose, scaled per env
    by the optional ``scale`` column ((N, 1) — the KA FMB ``object_scale``) before the
    rotation; the translation is never scaled. Corner order: ``box_corner_offsets``."""

    def __init__(
        self, cfg: KeypointNodeCfg, *, pos: Ref, rot: Ref, scale: Ref | None = None
    ) -> None:
        self.pos = pos
        self.rot = rot
        self.scale = scale
        self.keypoints = OutTensor()
        self._offsets = box_corner_offsets(cfg.half_extents, device=self.info.device).unsqueeze(
            0
        )  # (1, 8, 3)

    def compute(self) -> None:
        pos, rot = self.pos, self.rot
        N = pos.shape[0]
        K = self._offsets.shape[1]
        offsets = self._offsets.expand(N, -1, -1)
        if self.scale is not None:
            offsets = offsets * self.scale.view(N, 1, 1)
        rot_expanded = rot.unsqueeze(1).expand(-1, K, -1)
        rotated = quat_apply_xyzw(rot_expanded.reshape(-1, 4), offsets.reshape(-1, 3)).reshape(
            N, K, 3
        )
        self.keypoints = rotated + pos.unsqueeze(1)


@dataclass(kw_only=True)
class KeypointNodeCfg(NodeCfg):
    class_type = KeypointNode
    half_extents: tuple[float, float, float]  # (hx, hy, hz), object frame


class PerEnvKeypointNode(ComputeNode):
    """Per-env local offsets ((N, K, 3) — the object source's sampled bbox
    corners) rotated into a pose."""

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


class KeypointFlatNode(ComputeNode):
    """Keypoints (N, K, 3) → (N, K'·3): the ``cfg.keypoint_indices`` subset in the
    given order (None = every keypoint), the optional ``center`` point appended last —
    the flat aux-regression target of the vision students. The indices are validated
    at construction and selected through one index tensor on ``info.device``."""

    def __init__(
        self, cfg: KeypointFlatNodeCfg, *, keypoints: Ref, center: Ref | None = None
    ) -> None:
        indices = cfg.keypoint_indices
        if indices is not None:
            self._indices = torch.tensor(indices, dtype=torch.long, device=self.info.device)
        else:
            self._indices = None
        self.keypoints = keypoints
        self.center = center
        self.out = OutTensor()

    def compute(self) -> None:
        kp = self.keypoints
        if self._indices is not None:
            kp = kp.index_select(1, self._indices)
        if self.center is not None:
            kp = torch.cat((kp, self.center.unsqueeze(1)), dim=1)
        self.out = kp.reshape(kp.shape[0], -1)


@dataclass(kw_only=True)
class KeypointFlatNodeCfg(NodeCfg):
    class_type = KeypointFlatNode
    keypoint_indices: tuple[int, ...] | None = None  # None = every keypoint, in corner order

    def __post_init__(self) -> None:
        super().__post_init__()
        indices = self.keypoint_indices
        if indices is not None:
            if not indices or any(i < 0 for i in indices) or len(indices) != len(set(indices)):
                raise ValueError(
                    f"KeypointFlatNodeCfg.keypoint_indices: a nonempty tuple of unique "
                    f"nonnegative ints, or None for every keypoint (got {indices!r})"
                )


class KeypointGoalDistanceNode(ComputeNode):
    """Pose-aware goal error: the mean over keypoints of the per-corner L2 distance
    (``object_to_goal_error`` — the insertion reward/success driver) and the vertical
    error the lift reward reads (``object_vertical_error``)."""

    def __init__(
        self,
        cfg: KeypointGoalDistanceNodeCfg,
        *,
        object_keypoints: Ref,
        goal_keypoints: Ref,
        object_pos: Ref,
        object_goal: Ref,
    ) -> None:
        self.object_keypoints = object_keypoints
        self.goal_keypoints = goal_keypoints
        self.object_pos = object_pos
        self.object_goal = object_goal
        self.object_to_goal_error = OutTensor()
        self.object_vertical_error = OutTensor()

    def compute(self) -> None:
        per_kp = torch.norm(self.object_keypoints - self.goal_keypoints, dim=-1)
        self.object_to_goal_error = per_kp.mean(dim=-1)
        self.object_vertical_error = torch.abs(self.object_goal[:, 2] - self.object_pos[:, 2])


@dataclass(kw_only=True)
class KeypointGoalDistanceNodeCfg(NodeCfg):
    class_type = KeypointGoalDistanceNode


class PointcloudMeshNode(ComputeNode):
    """Per-env local pointcloud ((N, K, 3), sampled by the object source) in the
    current pose, flattened to ``pc_obs (N, K·3)``."""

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


# ── object pose observations ─────────────────────────────────────────────────


class ObjectRot6dNode(ComputeNode):
    """``object_rot_6d (N, 6)`` — the first two rotation-matrix columns
    ``[c0.x, c0.y, c0.z, c1.x, c1.y, c1.z]`` (Zhou et al. 2018), the pose-auxiliary
    target of vision distillation."""

    def __init__(self, cfg: ObjectRot6dNodeCfg, *, object_rot: Ref) -> None:
        self.object_rot = object_rot
        self.object_rot_6d = OutTensor()

    def compute(self) -> None:
        R = quat_xyzw_to_rotmat(self.object_rot)
        self.object_rot_6d = R[:, :, :2].transpose(-1, -2).reshape(-1, 6)


@dataclass(kw_only=True)
class ObjectRot6dNodeCfg(NodeCfg):
    class_type = ObjectRot6dNode


class PoseConcatNode(ComputeNode):
    """``pose (N, 7) = cat[pos (N, 3), rot (N, 4) xyzw]`` — one flat pose entry (the
    board pose observation)."""

    def __init__(self, cfg: PoseConcatNodeCfg, *, pos: Ref, rot: Ref) -> None:
        self.pos = pos
        self.rot = rot
        self.pose = OutTensor()

    def compute(self) -> None:
        self.pose = torch.cat([self.pos, self.rot], dim=-1)


@dataclass(kw_only=True)
class PoseConcatNodeCfg(NodeCfg):
    class_type = PoseConcatNode


# ── grasp frame ──────────────────────────────────────────────────────────────


class GraspFrameNode(ComputeNode):
    """The hand-alignment target on the object: ``cfg.base_rotation`` aligns the
    local +z with the object's body axis, ``cfg.z_offset`` slides along it (positive
    = away from the tip, toward the base) —

        grasp_frame_quat = quat_mul_xyzw(object_rot, base_rotation)
        object_grasp_pos = object_pos + quat_apply_xyzw(grasp_frame_quat, (0, 0, z_offset))

    Both constants are required task parameters, shared across environments."""

    def __init__(self, cfg: GraspFrameNodeCfg, *, object_pos: Ref, object_rot: Ref) -> None:
        self.object_pos = object_pos
        self.object_rot = object_rot
        self.grasp_frame_quat = OutTensor()
        self.object_grasp_pos = OutTensor()
        device = self.info.device
        self._base_rotation = torch.tensor(
            cfg.base_rotation, dtype=torch.float32, device=device
        ).unsqueeze(0)  # (1, 4)
        self._local_offset = torch.tensor(
            [0.0, 0.0, float(cfg.z_offset)], dtype=torch.float32, device=device
        ).unsqueeze(0)  # (1, 3)

    def compute(self) -> None:
        grasp_quat = quat_mul_xyzw(self.object_rot, self._base_rotation)
        self.grasp_frame_quat = grasp_quat
        self.object_grasp_pos = self.object_pos + quat_apply_xyzw(grasp_quat, self._local_offset)


@dataclass(kw_only=True)
class GraspFrameNodeCfg(NodeCfg):
    class_type = GraspFrameNode
    base_rotation: tuple[float, float, float, float]  # xyzw, local +z onto the body axis
    z_offset: float  # metres along that axis, positive toward the base
