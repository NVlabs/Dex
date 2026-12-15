"""Insertion goal owners and curriculum fractions.

InsertionGoalNode follows a two-phase initial -> above-final -> seated path,
anchored on per-env reset geometry. Path and tolerance interpolation stay on
device. Its object_goal (N, 3), goal_quat (N, 4) and goal_tolerance (N,) feed
the task's success chain. HeldPathFractionNode can hold the path at one step
while tolerance continues to follow the live ADR level.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.program.bases import ComputeNode


class InsertionGoalNode(ComputeNode):
    """Insertion goal, orientation, tolerance and path phase from the reset geometry
    and the curriculum fraction.

    With ``step = path_fraction · num_adr_increments`` (``path_fraction`` is
    ``adr_fraction`` unless wired)::

        final       = board_reset_pos + final_goal_offset · board_scale
        initial     = (object_reset_pos.xy, initial_goal_height)
        above_final = final + (0, 0, above_height)
        goal = lerp(initial, above_final, step / midpoint)                 step <= midpoint
             = lerp(above_final, final, (step - midpoint) / (max - midpoint))   step <= max
             = final                                                       beyond max
        goal_tolerance = tolerance_initial + min(adr_fraction, 1) · (final - initial)

    ``anneal_goal_path=False`` pins the goal at ``final`` at every fraction; the
    tolerance still anneals. A wired ``path_fraction`` moves the path alone;
    the tolerance stays on ``adr_fraction``.

    ``final_goal_offset`` is an **environment-axis** offset: ``final`` adds it, scaled by
    ``board_scale``, to ``board_reset_pos`` without applying board rotation. The fixture's seat is the same point stated in the board's
    local frame, ``FixtureSourceNode.seated_object_pos = board_pos + R(board_quat) ·
    (board_scale · seat_pos_local)``; the two name one point when ``final_goal_offset =
    R(board_rot) · seat_pos_local`` (``specs.insertion.goal_offset_in_env_frame`` derives it
    so). Under a rotated board the two vectors differ: the RS FMB board sits at Rz(π), so
    its env-axis offset ``(0.07268, -0.07098, 0.05)`` is the shared local seat
    ``(-0.07268, 0.07098, 0.05)`` with x and y negated (the seat cases of
    ``tests/program/test_fixture_nodes.py``).

    Inputs:
        object_reset_pos: (N, 3) object spawn position (the initial goal's xy).
        board_reset_pos: (N, 3) board spawn position (the final goal's anchor).
        adr_fraction: 0-d or (1,) curriculum fraction ``adr_level / num_adr_increments``.
        path_fraction: optional 0-d or (1,) fraction that places the goal on its path in
            place of ``adr_fraction`` (``HeldPathFractionNode``).
        board_scale: optional (N, 1) or (N,) scale applied to ``final_goal_offset``.

    Outputs:
        object_goal: (N, 3)
        goal_quat: (N, 4) xyzw, the cfg constant.
        goal_tolerance: (N,)
    """

    def __init__(
        self,
        cfg: InsertionGoalNodeCfg,
        *,
        object_reset_pos: Ref,
        board_reset_pos: Ref,
        adr_fraction: Ref,
        path_fraction: Ref | None = None,
        board_scale: Ref | None = None,
    ) -> None:
        self.object_reset_pos = object_reset_pos
        self.board_reset_pos = board_reset_pos
        self.adr_fraction = adr_fraction
        self.path_fraction = path_fraction
        self.board_scale = board_scale
        self.object_goal = OutTensor()
        self.goal_quat = OutTensor()
        self.goal_tolerance = OutTensor()

        # constants built once per input dtype (the geometry constants in the dtype
        # of the reset positions, so a float64 run is exact): compute() allocates
        # nothing but its outputs after the first cycle
        num_envs, device = self.info.num_envs, self.info.device
        self._geometry: dict[torch.dtype, tuple[torch.Tensor, ...]] = {}
        self._goal_quat = (
            torch.tensor(cfg.goal_quat, dtype=torch.float32, device=device)
            .unsqueeze(0)
            .expand(num_envs, -1)
        )

    def _geometry_constants(self, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
        """``(final_goal_offset (3,), (0, 0, above_height) (3,), initial z (N, 1))``."""
        if dtype not in self._geometry:
            cfg = self.cfg
            kw = dict(dtype=dtype, device=self.info.device)
            self._geometry[dtype] = (
                torch.tensor(cfg.final_goal_offset, **kw),
                torch.tensor([0.0, 0.0, cfg.above_height], **kw),
                torch.full((self.info.num_envs, 1), cfg.initial_goal_height, **kw),
            )
        return self._geometry[dtype]

    def compute(self) -> None:
        cfg = self.cfg
        board, peg = self.board_reset_pos, self.object_reset_pos
        num_envs = board.shape[0]
        dtype = board.dtype
        offset, above, initial_z = self._geometry_constants(dtype)

        if self.board_scale is not None:
            offset = offset * self.board_scale.view(-1, 1)
        final = board + offset
        initial = torch.cat([peg[:, :2], initial_z], dim=-1)
        above_final = final + above

        fraction = self.adr_fraction.reshape(()).to(dtype)
        if cfg.anneal_goal_path:
            path = (
                fraction if self.path_fraction is None else self.path_fraction.reshape(()).to(dtype)
            )
            step = path * cfg.num_adr_increments
            midpoint, max_step = cfg.midpoint_increment, cfg.max_increment
            t_approach = (step / midpoint).clamp(0.0, 1.0)
            t_descent = ((step - midpoint) / (max_step - midpoint)).clamp(0.0, 1.0)
            goal = torch.where(
                step <= midpoint,
                torch.lerp(initial, above_final, t_approach),
                torch.lerp(above_final, final, t_descent),
            )
        else:
            goal = final

        tolerance = cfg.tolerance_initial + fraction.clamp(0.0, 1.0) * (
            cfg.tolerance_final - cfg.tolerance_initial
        )

        self.object_goal = goal
        self.goal_quat = self._goal_quat
        self.goal_tolerance = tolerance.expand(num_envs)


@dataclass(kw_only=True)
class InsertionGoalNodeCfg(NodeCfg):
    class_type = InsertionGoalNode
    # all required — the task states its goal geometry and curriculum in words
    # environment-axis offset board_reset_pos → final goal at board scale 1 (class docstring)
    final_goal_offset: tuple[float, float, float]
    goal_quat: tuple[float, float, float, float]  # xyzw
    above_height: float  # above_final = final + (0, 0, above_height)
    initial_goal_height: float  # initial goal z over the object spawn
    midpoint_increment: int  # ADR increment where the approach leg ends
    max_increment: int  # ADR increment where the descent leg ends
    num_adr_increments: int  # the curriculum length adr_fraction spans
    tolerance_initial: float  # metres, success radius at adr_fraction 0
    tolerance_final: float  # metres, success radius at adr_fraction 1 and beyond
    anneal_goal_path: bool  # False pins the goal at final

    def __post_init__(self) -> None:
        super().__post_init__()
        if not 0 < self.midpoint_increment < self.max_increment:
            raise ValueError(
                f"{type(self).__name__}: need 0 < midpoint_increment < max_increment, got "
                f"midpoint_increment={self.midpoint_increment}, max_increment={self.max_increment}"
            )
        if self.max_increment > self.num_adr_increments:
            raise ValueError(
                f"{type(self).__name__}: max_increment ({self.max_increment}) exceeds "
                f"num_adr_increments ({self.num_adr_increments})"
            )


class HeldPathFractionNode(ComputeNode):
    """A held goal-path step as a curriculum fraction, ``path_step / num_adr_increments``:
    ``InsertionGoalNode``'s ``path_fraction`` for a run that holds the goal path while the
    tolerance follows the live level. Divided as
    ``ADRFractionNode`` divides the stepper's float32 level, so the path held at ``k`` is the
    path the live level ``k`` gives.

    Outputs:
        path_fraction: 0-d.
    """

    def __init__(self, cfg: HeldPathFractionNodeCfg) -> None:
        level = torch.tensor(float(cfg.path_step), device=self.info.device)
        self._path_fraction = level / cfg.num_adr_increments
        self.path_fraction = OutTensor()

    def compute(self) -> None:
        self.path_fraction = self._path_fraction


@dataclass(kw_only=True)
class HeldPathFractionNodeCfg(NodeCfg):
    class_type = HeldPathFractionNode
    # both required — the run states the held step and the curriculum length it spans
    path_step: int
    num_adr_increments: int  # denominator converting the held path step to a fraction

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.num_adr_increments <= 0:
            raise ValueError(
                f"{type(self).__name__}: num_adr_increments={self.num_adr_increments}; the "
                "curriculum length must be positive"
            )
