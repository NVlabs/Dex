"""Reward terms and weighted aggregation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.program.bases import ComputeNode, PrivilegedNode

if TYPE_CHECKING:
    from dextrah.envs.dex_program_env import DexProgramEnv


# ── rewards ──────────────────────────────────────────────────────────────────


class ExpRewardNode(ComputeNode):
    """weight · exp(−sharpness · error), with optional slice/max reduction."""

    def __init__(self, cfg: ExpRewardNodeCfg, *, error: Ref, weight: Ref, sharpness: Ref) -> None:
        self.error = error
        self.weight = weight
        self.sharpness = sharpness
        self.out = OutTensor()

    def compute(self) -> None:
        error = self.error
        if self.cfg.reduce_slice is not None:
            error = error[:, : self.cfg.reduce_slice]
        if self.cfg.reduce_cols is not None:
            error = error[:, list(self.cfg.reduce_cols)]
        if self.cfg.reduce == "max":
            error = error.max(dim=-1).values
        elif self.cfg.reduce == "min":
            error = error.min(dim=-1).values
        self.out = float(self.cfg.sign) * self.weight * torch.exp(-self.sharpness * error)


@dataclass(kw_only=True)
class ExpRewardNodeCfg(NodeCfg):
    class_type = ExpRewardNode
    reduce: str | None = None  # None | "max" (the FARTHEST point) | "min" (the CLOSEST point)
    reduce_slice: int | None = None  # keep the first k columns of the error before reducing
    reduce_cols: tuple[int, ...] | None = (
        None  # ... or exactly these columns (e.g. the three fingertips)
    )
    sign: float = 1.0  # -1.0 turns the kernel into a proximity PENALTY


class QuadPenaltyNode(PrivilegedNode):
    """-weight · ||hand_dof − target_q||²  over the hand joint slice.

    With ``gate_dists`` (per-point hand-to-object distances, ``(N, P)``) the penalty
    is suspended while the hand's nearest point is within ``cfg.gate_min_dist`` of the
    object, so regularizing the idle pose never taxes grasp closure.
    The gate is on only when both the Ref and
    the distance are given; one without the other is refused.
    """

    def __init__(
        self,
        cfg: QuadPenaltyNodeCfg,
        env: DexProgramEnv,
        *,
        joint_pos: Ref,
        weight: Ref,
        gate_dists: Ref | None = None,
    ) -> None:
        if (gate_dists is None) != (cfg.gate_min_dist is None):
            raise ValueError(
                "QuadPenaltyNode: gate_dists and cfg.gate_min_dist are set together or "
                f"both left unset; got gate_dists={gate_dists!r}, "
                f"gate_min_dist={cfg.gate_min_dist!r}"
            )
        self.env = env
        self.joint_pos = joint_pos
        self.weight = weight
        self.gate_dists = gate_dists
        self._gate_min_dist = cfg.gate_min_dist
        self.out = OutTensor()
        lo, hi = cfg.hand_slice
        self._hand_slice = slice(lo, hi)
        self._target_q = torch.as_tensor(cfg.target_q, dtype=torch.float32, device=self.info.device)

    def compute(self) -> None:
        hand_dof = self.joint_pos[:, self._hand_slice]
        dist = (hand_dof - self._target_q).norm(p=2, dim=-1)
        penalty = -self.weight * dist**2
        if self.gate_dists is not None:
            far_from_object = self.gate_dists.min(dim=-1).values > self._gate_min_dist
            penalty = penalty * far_from_object.float()
        self.out = penalty


@dataclass(kw_only=True)
class QuadPenaltyNodeCfg(NodeCfg):
    class_type = QuadPenaltyNode
    hand_slice: tuple[int, int]  # (start, stop) — derived from the profile at R3
    target_q: tuple[float, ...]  # hand posture in radians, ordered by hand_slice
    gate_min_dist: float | None = None  # metres; with it, make(..., gate_dists=) is required


class RewardAggregatorNode(ComputeNode):
    """Single-arm total reward: Σ terms − Σ penalties.

    With ``non_finite`` (``NonFiniteStateNode``), an env whose world is non-finite is
    paid 0: its terms are computed from that world and are not numbers."""

    def __init__(
        self,
        cfg: RewardAggregatorNodeCfg,
        *,
        terms: list[Ref],
        penalties: list[Ref] | None = None,
        non_finite: Ref | None = None,
    ) -> None:
        self.terms = terms
        self.penalties = penalties
        self.non_finite = non_finite
        self.total_reward = OutTensor()

    def compute(self) -> None:
        total = self.terms[0]
        for term in self.terms[1:]:
            total = total + term
        for penalty in self.penalties or []:
            total = total - penalty
        if self.non_finite is not None:
            total = torch.where(self.non_finite, 0.0, total)
        self.total_reward = total


@dataclass(kw_only=True)
class RewardAggregatorNodeCfg(NodeCfg):
    class_type = RewardAggregatorNode


class TrueObjectiveNode(ComputeNode):
    """PBT objective: success rate below the ADR ramp, level on it, blended
    reward+success above it. The branch is selected on device
    (``torch.where`` on the level tensor) — no host sync per step."""

    def __init__(
        self,
        cfg: TrueObjectiveNodeCfg,
        *,
        adr_level: Ref,
        in_success_region: Ref,
        total_reward: Ref,
    ) -> None:
        self.adr_level = adr_level
        self.in_success_region = in_success_region
        self.total_reward = total_reward
        self.true_objective = OutTensor()
        self.true_objective_mean = OutTensor()

    def compute(self) -> None:
        cfg = self.cfg
        adr_level = self.adr_level.reshape(())
        success_rate = self.in_success_region.float().mean()
        total_reward = self.total_reward
        ones = torch.ones_like(total_reward)
        below_ramp = success_rate * ones
        on_ramp = adr_level * ones
        above_ramp = (
            cfg.reward_weight * total_reward + adr_level + cfg.success_weight * success_rate * ones
        )
        value = torch.where(
            adr_level == 0.0,
            below_ramp,
            torch.where(adr_level <= cfg.max_adr_level, on_ramp, above_ramp),
        )
        self.true_objective = value
        self.true_objective_mean = value.mean().reshape(())


@dataclass(kw_only=True)
class TrueObjectiveNodeCfg(NodeCfg):
    class_type = TrueObjectiveNode
    max_adr_level: float  # the task's ADR ramp top
    reward_weight: float = 1e-3  # total-reward coefficient above the ADR ramp in the PBT objective
    success_weight: float = 50.0  # success-rate coefficient above the ADR ramp in the PBT objective
