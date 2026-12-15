"""Robot state and nominal-delta observations."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.program.bases import ComputeNode

# ── proprioception ───────────────────────────────────────────────────────────


class ProprioceptionNode(ComputeNode):
    """Clean joint and FK positions and velocities, in joint-then-arm order."""

    def __init__(
        self,
        cfg: ProprioceptionNodeCfg,
        *,
        joint_pos: Ref,
        joint_vel: Ref,
        arm_fk_pos: list[Ref],
        arm_fk_vel: list[Ref],
    ) -> None:
        self.joint_pos = joint_pos
        self.joint_vel = joint_vel
        self.arm_fk_pos = arm_fk_pos  # list, one per arm
        self.arm_fk_vel = arm_fk_vel
        self.out = OutTensor()

    def compute(self) -> None:
        components = [self.joint_pos, self.joint_vel]
        for fk_pos, fk_vel in zip(self.arm_fk_pos, self.arm_fk_vel):
            components.append(fk_pos)
            components.append(fk_vel)
        self.out = torch.cat(components, dim=-1)


@dataclass(kw_only=True)
class ProprioceptionNodeCfg(NodeCfg):
    class_type = ProprioceptionNode


class NominalDeltaNode(ComputeNode):
    """[nominal_q − arm_q, nominal_fk − fk_pos] (single-arm)."""

    def __init__(
        self,
        cfg: NominalDeltaNodeCfg,
        *,
        joint_pos: Ref,
        nominal_q: Ref,
        fk_pos: Ref,
        nominal_fk: Ref,
    ) -> None:
        self.joint_pos = joint_pos
        self.nominal_q = nominal_q
        self.fk_pos = fk_pos
        self.nominal_fk = nominal_fk
        self.out = OutTensor()

    def compute(self) -> None:
        lo, hi = self.cfg.arm_joint_slice
        arm_q = self.joint_pos[:, lo:hi]
        self.out = torch.cat([self.nominal_q - arm_q, self.nominal_fk - self.fk_pos], dim=-1)


@dataclass(kw_only=True)
class NominalDeltaNodeCfg(NodeCfg):
    class_type = NominalDeltaNode
    arm_joint_slice: tuple[int, int]  # (start, stop) — from the profile


class JointSliceNode(ComputeNode):
    """A contiguous slice of a joint-space tensor, ``q[:, start:stop]`` —
    e.g. the hand joints of a single-arm profile as an observation block
    in their own right (the expanded RND target)."""

    def __init__(self, cfg: JointSliceNodeCfg, *, joint_pos: Ref) -> None:
        self.joint_pos = joint_pos
        self.out = OutTensor()

    def compute(self) -> None:
        lo, hi = self.cfg.joint_slice
        self.out = self.joint_pos[:, lo:hi]


@dataclass(kw_only=True)
class JointSliceNodeCfg(NodeCfg):
    class_type = JointSliceNode
    joint_slice: tuple[int, int]  # (start, stop) — from the profile


# ── task-space observations ──────────────────────────────────────────────────


class TaskObsCleanNode(ComputeNode):
    def __init__(
        self, cfg: TaskObsCleanNodeCfg, *, object_pos: Ref, object_rot: Ref, object_vel: Ref
    ) -> None:
        self.object_pos = object_pos
        self.object_rot = object_rot
        self.object_vel = object_vel
        self.object_state = OutTensor()

    def compute(self) -> None:
        self.object_state = torch.cat([self.object_pos, self.object_rot, self.object_vel], dim=-1)


@dataclass(kw_only=True)
class TaskObsCleanNodeCfg(NodeCfg):
    class_type = TaskObsCleanNode


class TaskObsNoisyNode(ComputeNode):
    def __init__(self, cfg: TaskObsNoisyNodeCfg, *, object_pos: Ref, object_rot: Ref) -> None:
        self.object_pos = object_pos
        self.object_rot = object_rot
        self.object_state_noisy = OutTensor()

    def compute(self) -> None:
        self.object_state_noisy = torch.cat([self.object_pos, self.object_rot], dim=-1)


@dataclass(kw_only=True)
class TaskObsNoisyNodeCfg(NodeCfg):
    class_type = TaskObsNoisyNode


class ContactForcesObsNode(ComputeNode):
    """Flat concat of per-body contact forces (palm + fingertips → 15-D)."""

    def __init__(self, cfg: ContactForcesObsNodeCfg, *, forces: list[Ref]) -> None:
        self.forces = forces  # list of (N, 3) per-body forces
        self.contact_forces_obs = OutTensor()

    def compute(self) -> None:
        self.contact_forces_obs = torch.cat(list(self.forces), dim=-1)


@dataclass(kw_only=True)
class ContactForcesObsNodeCfg(NodeCfg):
    class_type = ContactForcesObsNode
