"""Success predicates, gates and bonus signals."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.program.bases import ComputeNode, require_cfg

# ── object state (env-relative) ──────────────────────────────────────────────


class ObjectStateNode(ComputeNode):
    """Environment-relative object pose from root state + env origins."""

    def __init__(
        self,
        cfg: ObjectStateNodeCfg,
        *,
        object_root_pos: Ref,
        object_root_quat: Ref,
        object_root_vel: Ref,
        env_origins: Ref,
    ) -> None:
        self.object_root_pos = object_root_pos
        self.object_root_quat = object_root_quat
        self.object_root_vel = object_root_vel
        self.env_origins = env_origins
        self.object_pos = OutTensor()
        self.object_rot = OutTensor()
        self.object_vel = OutTensor()

    def compute(self) -> None:
        pos = self.object_root_pos - self.env_origins
        pos[:, 2] -= self.cfg.robot_height
        self.object_pos = pos
        self.object_rot = self.object_root_quat
        self.object_vel = self.object_root_vel


@dataclass(kw_only=True)
class ObjectStateNodeCfg(NodeCfg):
    class_type = ObjectStateNode
    robot_height: float  # the task's robot base z


# ── success chain: flag → dwell integrator → truncation ─────────────────────


class InSuccessRegionNode(ComputeNode):
    """error < goal_tolerance. The tolerance is a cfg float OR a wired
    tensor (``goal_tolerance=`` at make(): 0-d, ``(1,)`` or per-env
    ``(N,)`` against the ``(N,)`` error) — exactly one of the two."""

    def __init__(
        self, cfg: InSuccessRegionNodeCfg, *, error: Ref, goal_tolerance: Ref | None = None
    ) -> None:
        if goal_tolerance is None:
            if cfg.goal_tolerance is None:
                raise ValueError(
                    f"{type(cfg).__name__}: required cfg field(s) not set: goal_tolerance"
                )
        elif cfg.goal_tolerance is not None:
            raise ValueError(
                "InSuccessRegionNodeCfg.goal_tolerance is set AND a goal_tolerance tensor is wired — pass exactly one"
            )
        else:
            self.goal_tolerance = goal_tolerance
        self._tolerance = cfg.goal_tolerance  # float, or None when wired
        self.error = error
        self.in_success_region = OutTensor()

    def compute(self) -> None:
        if self._tolerance is not None:
            tolerance = self._tolerance
        else:
            tolerance = self.goal_tolerance
            if tolerance.dim() > 1:
                # (N, 1) against an (N,) error broadcasts to (N, N) silently
                raise ValueError(
                    f"InSuccessRegionNode: wired goal_tolerance must be 0-d, (1,) or (N,), got {tuple(tolerance.shape)}"
                )
        self.in_success_region = self.error < tolerance


@dataclass(kw_only=True)
class InSuccessRegionNodeCfg(NodeCfg):
    class_type = InSuccessRegionNode
    goal_tolerance: float | None = None  # required unless wired


class SuccessTruncatedNode(ComputeNode):
    def __init__(self, cfg: SuccessTruncatedNodeCfg, *, time_in_success: Ref) -> None:
        self.time_in_success = time_in_success
        self.success_truncated = OutTensor()

    def compute(self) -> None:
        self.success_truncated = self.time_in_success >= self.cfg.success_timeout


@dataclass(kw_only=True)
class SuccessTruncatedNodeCfg(NodeCfg):
    class_type = SuccessTruncatedNode
    success_timeout: float = 2.0  # seconds of continuous success before truncation


# ── terminations ─────────────────────────────────────────────────────────────


class OutOfBoundsNode(ComputeNode):
    """Single-arm reset region:
    either a fixed env-frame AABB (x/y min/max) or, with
    ``table_half_extents`` and the table inputs, the env's
    own randomized table: out of bounds = the object left the table (its
    xy in the table frame past the half extents) or fell below z_min."""

    def __init__(
        self,
        cfg: OutOfBoundsNodeCfg,
        *,
        object_pos: Ref,
        table_transforms: Ref | None = None,
        env_origins: Ref | None = None,
    ) -> None:
        if cfg.table_half_extents is not None:
            if table_transforms is None or env_origins is None:
                raise ValueError(
                    "OutOfBoundsNode: table_half_extents needs the table_transforms and env_origins inputs"
                )
        self.object_pos = object_pos
        self.table_transforms = table_transforms
        self.env_origins = env_origins
        self.out_of_bounds = OutTensor()

    def compute(self) -> None:
        cfg = self.cfg
        pos = self.object_pos
        too_low = pos[:, 2] < cfg.z_min
        if cfg.table_half_extents is not None:
            from dextrah.program.table_frame import env_to_table_xy, table_pose_local

            center, yaw = table_pose_local(self.table_transforms, self.env_origins)
            local = env_to_table_xy(pos[:, :2], center.to(pos.device), yaw.to(pos.device))
            too_far_x = local[:, 0].abs() > float(cfg.table_half_extents[0])
            too_far_y = local[:, 1].abs() > float(cfg.table_half_extents[1])
        else:
            too_far_x = (pos[:, 0] < cfg.x_min) | (pos[:, 0] > cfg.x_max)
            too_far_y = (pos[:, 1] < cfg.y_min) | (pos[:, 1] > cfg.y_max)
        self.out_of_bounds = too_low | too_far_x | too_far_y


@dataclass(kw_only=True)
class OutOfBoundsNodeCfg(NodeCfg):
    class_type = OutOfBoundsNode
    x_min: float | None = None  # required without table_half_extents
    x_max: float | None = None  # metres, fixed XY bounds require all four endpoints
    y_min: float | None = None  # metres in the object-position frame, without a table-relative box
    y_max: float | None = None  # metres in the object-position frame, without a table-relative box
    z_min: float  # metres in the object-position frame; falling below ends the episode
    # (x, y) half extents of the table: the region is the env's own table
    table_half_extents: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.table_half_extents is not None:
            if any(float(v) <= 0.0 for v in self.table_half_extents):
                raise ValueError(
                    "OutOfBoundsNode: table_half_extents must be two positive "
                    f"half extents (x, y); received {self.table_half_extents!r}"
                )
        else:
            require_cfg(self, "x_min", "x_max", "y_min", "y_max")


class NonFiniteStateNode(ComputeNode):
    """``non_finite`` (N,) bool: the env holds a NaN or an infinity in one of ``states``,
    each ``(N, ...)``.

    MuJoCo Warp does not reset a world whose solve diverged: its joints and bodies stay NaN.
    Every comparison with NaN is false, so no bounds or region check ends that episode, and it
    runs to its timeout. A task terminates on this flag instead."""

    def __init__(self, cfg: NonFiniteStateNodeCfg, *, states: list[Ref]) -> None:
        self.states = states
        self.non_finite = OutTensor()

    def compute(self) -> None:
        finite = torch.isfinite(self.states[0]).flatten(1).all(dim=1)
        for state in self.states[1:]:
            finite = finite & torch.isfinite(state).flatten(1).all(dim=1)
        self.non_finite = ~finite


@dataclass(kw_only=True)
class NonFiniteStateNodeCfg(NodeCfg):
    class_type = NonFiniteStateNode


class TerminationAggregatorNode(ComputeNode):
    """``terminated`` = out of bounds | the task's failure flag (a TERMINAL
    failure: no value bootstrap) | a non-finite world (``NonFiniteStateNode``:
    there is no state to bootstrap from);
    ``truncated`` = timeout | success (when configured)."""

    def __init__(
        self,
        cfg: TerminationAggregatorNodeCfg,
        *,
        out_of_bounds: Ref,
        episode_timeout: Ref,
        success_truncated: Ref | None = None,
        failure: Ref | None = None,
        non_finite: Ref | None = None,
    ) -> None:
        self.out_of_bounds = out_of_bounds
        self.episode_timeout = episode_timeout
        self.success_truncated = success_truncated
        self.failure = failure
        self.non_finite = non_finite
        self.terminated = OutTensor()
        self.truncated = OutTensor()

    def compute(self) -> None:
        terminated = self.out_of_bounds
        if self.failure is not None:
            terminated = terminated | self.failure
        if self.non_finite is not None:
            terminated = terminated | self.non_finite
        self.terminated = terminated
        truncated = self.episode_timeout
        if self.success_truncated is not None and self.cfg.truncate_on_success:
            truncated = truncated | self.success_truncated
        self.truncated = truncated


@dataclass(kw_only=True)
class TerminationAggregatorNodeCfg(NodeCfg):
    class_type = TerminationAggregatorNode
    truncate_on_success: bool  # a task decision
