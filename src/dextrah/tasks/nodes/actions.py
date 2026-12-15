"""Action targets, deltas and exponential smoothing."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.program.bases import ComputeNode, ProgressiveComputeNode

# ── action chain ─────────────────────────────────────────────────────────────


class LastActionsNode(ProgressiveComputeNode):
    """Action memory, stepped in pre_physics after the action write.
    An idempotent refresh would go stale for NON-reset envs on
    reset-bearing cycles — a partial reset clears the pending refresh,
    leaving their obs at a_{t-1}. Stepping gives everyone a_t in
    pre-physics, then _reset_idx zeroes the reset envs."""

    def __init__(self, cfg: LastActionsNodeCfg, *, action: Ref) -> None:
        self.action = action
        self.last_actions = OutTensor()

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.last_actions = torch.zeros_like(self.action)
        else:
            self.last_actions[env_ids] = 0.0

    def step(self) -> None:
        self.last_actions = self.action

    # swap-continuity carry: last_actions is a POLICY OBSERVATION — the
    # reset(None) fallback zeroed it at every push (a one-step obs glitch
    # feeding the same physical transient as the fabric-state loss)
    def get_state(self) -> dict[str, torch.Tensor] | None:
        if not isinstance(self.last_actions, torch.Tensor):
            return None
        return {"last_actions": self.last_actions.detach().cpu().clone()}

    def set_state(self, blob: dict[str, torch.Tensor]) -> None:
        carried = blob["last_actions"]
        if tuple(carried.shape) != tuple(self.last_actions.shape):
            raise ValueError(
                f"LastActionsNode.set_state: shape mismatch {tuple(carried.shape)} vs "
                f"{tuple(self.last_actions.shape)} (the carried cohort differs)"
            )
        self.last_actions = carried.to(self.last_actions.device)


@dataclass(kw_only=True)
class LastActionsNodeCfg(NodeCfg):
    class_type = LastActionsNode


class RelativeActionTargetsNode(ComputeNode):
    """target = prev_q + action · max_delta, clamped to joint limits, split
    into arm/hand targets. Only the action is scaled by the per-step max_delta;
    prev_q is wired as a Feedback onto the fabric's owned q."""

    def __init__(
        self,
        cfg: RelativeActionTargetsNodeCfg,
        *,
        action: Ref,
        prev_q: Ref,
        lower: Ref | torch.Tensor,
        upper: Ref | torch.Tensor,
    ) -> None:
        self.action = action
        self.prev_q = prev_q
        self.lower = lower
        self.upper = upper
        self.arm_target = OutTensor()
        self.hand_target = OutTensor()

    def compute(self) -> None:
        target = self.prev_q + self.action * float(self.cfg.max_delta)
        target = torch.clamp(target, self.lower, self.upper)
        n_arm = self.cfg.num_arm_joints
        self.arm_target = target[:, :n_arm]
        self.hand_target = target[:, n_arm:]


@dataclass(kw_only=True)
class RelativeActionTargetsNodeCfg(NodeCfg):
    class_type = RelativeActionTargetsNode
    max_delta: float = 0.1  # joint-position increment per unit action, radians
    num_arm_joints: int  # from the profile at R3 (KA: 7)


class PoseActionTargetsNode(ComputeNode):
    """Absolute pose_pca and pose action mapping:
    lerp raw [-1, 1] action to the layout limits, the palm pose target from the
    leading slice and the hand target from the rest (PCA under pose_pca, joint
    positions under pose). Single active arm (the slices are contiguous:
    [0:n_arm] pose, [n_arm:] hand)."""

    def __init__(
        self,
        cfg: PoseActionTargetsNodeCfg,
        *,
        action: Ref,
        arm_lower: Ref | torch.Tensor,
        arm_upper: Ref | torch.Tensor,
        hand_lower: Ref | torch.Tensor,
        hand_upper: Ref | torch.Tensor,
    ) -> None:
        self.action = action
        self.arm_lower = arm_lower
        self.arm_upper = arm_upper
        self.hand_lower = hand_lower
        self.hand_upper = hand_upper
        self.arm_target = OutTensor()
        self.hand_target = OutTensor()

    def compute(self) -> None:
        action = self.action
        n_arm = self.arm_lower.shape[-1]
        t_arm = ((action[:, :n_arm] + 1.0) * 0.5).clamp(0.0, 1.0)
        t_hand = ((action[:, n_arm:] + 1.0) * 0.5).clamp(0.0, 1.0)
        self.arm_target = torch.lerp(self.arm_lower, self.arm_upper, t_arm)
        self.hand_target = torch.lerp(self.hand_lower, self.hand_upper, t_hand)


@dataclass(kw_only=True)
class PoseActionTargetsNodeCfg(NodeCfg):
    class_type = PoseActionTargetsNode
