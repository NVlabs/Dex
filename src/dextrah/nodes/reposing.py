"""Nodes only the reposing family needs: the resampling goal owner, the gravity
curriculum, the contact-gated reward terms and the relative-arm / absolute-hand action
mapping.

**The goal-owner contract** (shared with ``goal.InsertionGoalNode``): ``object_goal
(N, 3)`` and ``goal_quat (N, 4)`` xyzw. One node owns both so a success decision redraws
position and orientation together. Two owners cannot share a success decision on the engine:
a progressive write invalidates stateless memos (engine rule 4), so a derived error read by
the second owner's ``step()`` would recompute from the first's fresh goal and suppress its
resample. The owner reads one ``error`` (the object-to-goal error the success chain also
reads) and progresses on the family's ``step()`` call.

**Reach.** ``tasks/cspace_reposing.py``'s ``CspaceReposingTask`` builds these for every
registered id whose ``PROGRAM`` is a ``cspace_reposing*`` builder (``list_tasks()``; each
``gym_setup.py``'s ``TASKS`` names its ids): the goal owner for all of them, the
contact-gated reward where the spec states a ``contact_gate`` and the gravity anneal where
it states a ``gravity_anneal``. The mapping is the ``ActionFabric``'s
(``tasks/action_fabric.py``) for a spec stating ``hand_action_mode="absolute_hand"``; every
registered spec states ``relative``, so no registered id builds it.

**Simulator cadence and random draws**:

- The family calls ``set_gravity()`` at the head of every step. PhysX pushes the owned
  scalar on every call with a host scalar read.
  Newton writes the device scalar once per reset pass and queues a model change for
  MJWarp. The scalar is unseeded until the first ``reset()``: PhysX refuses a driver call
  before it, whereas Newton writes nothing and
  retains the configured simulator gravity.
- Resample-on-success draws ``N`` fresh goals per enabled step and keeps them where the
  error is under the threshold. Drawing for every environment avoids a host read of the
  hit count, but consumes random numbers even on steps with no hits. With the threshold
  at 0, nothing is drawn; every registered reposing spec disables this play-time helper.
- The reward node emits the gate and the two gated terms; the sum belongs to the family's
  ``RewardAggregatorNode``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.geometry.transforms import rpy_to_quat_xyzw
from dextrah.nodes.scene.sim_io import resolve_sim_io
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.bases import (
    ComputeNode,
    IdempotentPrivilegedNode,
    ProgressiveComputeNode,
)

Range = tuple[float, float]


# ── sampling helpers ──────────────────────────────────────────────────────


def _check_range(cfg: NodeCfg, field: str) -> Range:
    """``(lo, hi)`` of finite floats with ``lo <= hi``, or a ValueError naming the cfg and
    field. A degenerate pair ``(v, v)`` is the fixed-goal spelling (``uniform_(v, v)`` is
    ``v`` exactly)."""
    value = getattr(cfg, field)
    lo, hi = float(value[0]), float(value[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        raise ValueError(
            f"{type(cfg).__name__}.{field} must be finite with lo <= hi; got {value!r}"
        )
    return lo, hi


def _uniform(n: int, bounds: Range, device: torch.device | str) -> torch.Tensor:
    return torch.empty(n, device=device).uniform_(bounds[0], bounds[1])


def sample_goal_pos(
    n: int, x_range: Range, y_range: Range, z_range: Range, device: torch.device | str
) -> torch.Tensor:
    """``(n, 3)`` uniform in the box, drawn x, then y, then z for reproducible seeds."""
    return torch.stack(
        [_uniform(n, x_range, device), _uniform(n, y_range, device), _uniform(n, z_range, device)],
        dim=-1,
    )


def sample_goal_quat(
    n: int, roll_range: Range, pitch_range: Range, yaw_range: Range, device: torch.device | str
) -> torch.Tensor:
    """``(n, 4)`` xyzw from uniform roll, then pitch, then yaw, in radians."""
    roll = _uniform(n, roll_range, device)
    pitch = _uniform(n, pitch_range, device)
    yaw = _uniform(n, yaw_range, device)
    return rpy_to_quat_xyzw(roll, pitch, yaw)


def goal_box(
    *,
    center_xy: Sequence[float],
    spawn_widths_xy: Sequence[float],
    goal_inset: float,
    z_range: Sequence[float],
) -> tuple[Range, Range, Range]:
    """The spawn footprint about the table-relative centre — ``center ∓ width / 2`` —
    pulled in by ``goal_inset`` on each side so the reach stays clear of the fabric
    workspace walls, and the task's z band.
    ``spawn_widths_xy`` are the full spawn widths at the ADR range's upper bound."""
    x_c, y_c = (float(v) for v in center_xy)
    w_x, w_y = (float(v) for v in spawn_widths_xy)
    inset = float(goal_inset)
    if inset < 0.0 or not math.isfinite(inset):
        raise ValueError(f"goal_box: goal_inset must be finite and >= 0; got {goal_inset!r}")
    x_range = (x_c - w_x / 2.0 + inset, x_c + w_x / 2.0 - inset)
    y_range = (y_c - w_y / 2.0 + inset, y_c + w_y / 2.0 - inset)
    z_lo, z_hi = (float(v) for v in z_range)
    for name, (lo, hi) in (("x", x_range), ("y", y_range), ("z", (z_lo, z_hi))):
        if lo > hi:
            raise ValueError(
                f"goal_box: the {name} band is empty ({lo:.4f} > {hi:.4f}); the inset "
                f"{inset} exceeds half the spawn width or z_range is reversed"
            )
    return x_range, y_range, (z_lo, z_hi)


# ── goal owners ──────────────────────────────────────────────────────────────


_POS_FIELDS = ("x_range", "y_range", "z_range")
_RPY_FIELDS = ("roll_range", "pitch_range", "yaw_range")


class ResamplingGoalNode(ProgressiveComputeNode):
    """Owns ``object_goal (N, 3)`` and ``goal_quat (N, 4)`` xyzw. ``reset()`` draws the
    position uniformly in the cfg box, then orientation from uniform roll, pitch, yaw.
    ``step()`` is the resample-on-success: an env whose ``error`` is under
    ``resample_threshold`` at the step gets a fresh position AND orientation from the same
    ranges, every other env holds; a threshold of 0 holds always and draws nothing (the
    training default). The step runs before the observation wave, once the error of the
    current state is known.

    Inputs:
        error: (N,) object-to-goal error.

    State:
        object_goal: (N, 3) env-frame goal position.
        goal_quat: (N, 4) xyzw goal orientation.
    """

    def __init__(self, cfg: ResamplingGoalNodeCfg, *, error: Ref) -> None:
        self._box = tuple(tuple(map(float, getattr(cfg, f))) for f in _POS_FIELDS)
        self._rpy = tuple(tuple(map(float, getattr(cfg, f))) for f in _RPY_FIELDS)
        self._threshold = float(cfg.resample_threshold)
        self.error = error
        self.object_goal = OutTensor(shape=(self.info.num_envs, 3))
        self.goal_quat = OutTensor(shape=(self.info.num_envs, 4))

    def _sample(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Position before orientation keeps reset and resample draw order consistent."""
        pos = sample_goal_pos(n, *self._box, self.info.device)
        quat = sample_goal_quat(n, *self._rpy, self.info.device)
        return pos, quat

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.object_goal, self.goal_quat = self._sample(self.info.num_envs)
        else:
            pos, quat = self._sample(env_ids.shape[0])
            self.object_goal[env_ids] = pos
            self.goal_quat[env_ids] = quat

    def step(self) -> None:
        if self._threshold <= 0.0:
            return
        hit = _hit(self.error, self._threshold).unsqueeze(-1)
        pos, quat = self._sample(self.info.num_envs)
        self.object_goal = torch.where(hit, pos, self.object_goal)
        self.goal_quat = torch.where(hit, quat, self.goal_quat)


@dataclass(kw_only=True)
class ResamplingGoalNodeCfg(NodeCfg):
    class_type = ResamplingGoalNode
    x_range: Range  # env-frame metres; (v, v) pins the goal x coordinate
    y_range: Range  # env-frame metres; (v, v) pins the goal y coordinate
    z_range: Range  # env-frame metres; (v, v) pins the goal height
    roll_range: Range  # radians; (v, v) pins the goal roll
    pitch_range: Range  # radians; (v, v) pins the goal pitch
    yaw_range: Range  # radians; (v, v) pins the goal yaw
    resample_threshold: float  # goal error in metres below which to redraw; 0.0 = hold

    def __post_init__(self) -> None:
        super().__post_init__()
        for field in (*_POS_FIELDS, *_RPY_FIELDS):
            _check_range(self, field)
        _threshold(self)


def _threshold(cfg: NodeCfg) -> float:
    value = cfg.resample_threshold
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(
            f"{type(cfg).__name__}.resample_threshold must be a finite number (0.0 = hold); got {value!r}"
        )
    return float(value)


def _hit(error: torch.Tensor, threshold: float) -> torch.Tensor:
    """``(N,)`` bool: the envs whose error is under the threshold. An error of any other
    rank would broadcast silently against the ``(N, k)`` goal."""
    if error.dim() != 1:
        raise ValueError(
            f"resampling goal owners read a (N,) error; got shape {tuple(error.shape)}"
        )
    return error < threshold


# ── gravity curriculum ───────────────────────────────────────────────────────


class GravitySim(Protocol):
    """``GravityAnnealNode``'s simulator write, one per physics backend (``GRAVITY_SIMS``)."""

    def set_gravity(self, node: GravityAnnealNode) -> None:
        """Make the node's owned ``gravity_z`` the simulator's gravity z."""


class PhysxGravity:
    """``GravitySim`` on PhysX: every call pushes a
    ``carb.Float3`` into the physics sim view, one host read of the scalar."""

    def set_gravity(self, node: GravityAnnealNode) -> None:
        node._ensure_setup()
        node._sim_view.set_gravity(node._carb_float3(0.0, 0.0, float(node.gravity_z.item())))


class NewtonGravity:
    """``GravitySim`` on Newton: the model's gravity
    buffer takes the scalar on device, no host read, and the manager propagates the change
    to MJWarp before its next physics replay. The scalar changes only at a reset, so the
    write and its model change happen once per reset pass, not per
    step: each model change re-packs MJWarp's contact fast path."""

    def __init__(self) -> None:
        self._gravity = None

    def set_gravity(self, node: GravityAnnealNode) -> None:
        if not node._reseeded:
            return
        if self._gravity is None:
            import warp as wp
            from isaaclab.sim import SimulationContext
            from newton import ModelFlags

            self._manager = SimulationContext.instance().backend_manager
            self._model_properties = ModelFlags.MODEL_PROPERTIES
            self._gravity = wp.to_torch(self._manager.backend.model.gravity)
        self._gravity[:, 2].copy_(node.gravity_z)
        self._manager.add_model_change(self._model_properties)
        node._reseeded = False


# Each backend's gravity write (resolve_sim_io).
GRAVITY_SIMS = {PhysicsBackend.PHYSX: PhysxGravity, PhysicsBackend.NEWTON: NewtonGravity}


class GravityAnnealNode(IdempotentPrivilegedNode):
    """Owns ``gravity_z``, the ADR-scheduled gravity in m/s². ``reset()`` seeds it from the
    curriculum's device scalar — no host sync on the stage path. The simulator write is
    ``set_gravity()``, a driver method the family calls at the head of every step (the
    shape of ``ArticulationSourceNode.set_joint_targets``), through ``sim_io`` (a
    ``GravitySim``; None = the backend's, ``GRAVITY_SIMS``): PhysX takes a ``carb.Float3``
    each call, Newton's model buffer takes the value once per reset pass. The robot's
    articulation disables its own gravity, so the push effectively moves the object alone.

    Inputs:
        z_component: 0-d ADR gravity z component (``adr.gravity_z_component``).

    State:
        gravity_z: 0-d float32, the value last seeded by ``reset()``. Before the first
            reset, ``set_gravity()`` is refused by the engine on PhysX; on Newton it
            writes nothing, leaving the configured simulator gravity unchanged.
    """

    def __init__(
        self, cfg: GravityAnnealNodeCfg, env, *, z_component: Ref, sim_io: GravitySim | None = None
    ) -> None:
        self.z_component = z_component
        self.gravity_z = OutTensor()
        self._sim_view = None
        self._reseeded = False
        self._sim_io = resolve_sim_io(type(self).__name__, sim_io, GravitySim, GRAVITY_SIMS, env)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self.gravity_z = self.z_component.reshape(()).to(torch.float32)
        self._reseeded = True

    def adopt(self) -> None:
        """Swap-continuity seed (the PBT program swap): seed the owned scalar from the
        carried curriculum WITHOUT a PhysX push — live gravity stays what the outgoing
        program set until the next reset pass pushes again. With the push a driver method,
        the seed is ``reset()`` itself (the engine resolves an input only inside a stage);
        the name stays the swap's entry point."""
        self.reset()

    def _ensure_setup(self) -> None:
        if self._sim_view is not None:
            return
        import carb
        import isaaclab.sim as sim_utils

        self._sim_view = sim_utils.SimulationContext.instance().physics_sim_view
        self._carb_float3 = carb.Float3

    def set_gravity(self) -> None:
        """Driver method, called at the head of every step: PhysX pushes ``gravity_z``
        on every call; Newton writes it once per reset pass. Before the first ``reset()``,
        PhysX refuses the unseeded scalar and Newton leaves simulator gravity unchanged.
        """
        self._sim_io.set_gravity(self)


@dataclass(kw_only=True)
class GravityAnnealNodeCfg(NodeCfg):
    class_type = GravityAnnealNode


# ── contact-gated reward terms ───────────────────────────────────────────────


class ContactGatedReposingRewardNode(ComputeNode):
    """The contact gate and its two reward terms: the gate is on when the thumb and at least one
    other finger press the object harder than ``contact_gate_threshold`` (strict, on the
    force norm); ``good_contact_reward = good_contact_weight · gate``;
    ``object_to_goal_reward_gated = object_to_goal_reward · gate``. The family's composer
    sums them with the other terms.

    Inputs:
        object_to_goal_reward: (N,) the raw object-to-goal term.
        thumb_force: (N, 3) the thumb's contact force.
        other_forces: list of (N, 3) contact forces of the other fingers.

    Outputs:
        contact_gate: (N,) float 0/1.
        good_contact_reward: (N,).
        object_to_goal_reward_gated: (N,).
    """

    def __init__(
        self,
        cfg: ContactGatedReposingRewardNodeCfg,
        *,
        object_to_goal_reward: Ref,
        thumb_force: Ref,
        other_forces: list[Ref],
    ) -> None:
        # an empty other_forces is refused by the engine (an empty sequence is no binding)
        self._threshold = float(cfg.contact_gate_threshold)
        self._weight = float(cfg.good_contact_weight)
        self.object_to_goal_reward = object_to_goal_reward
        self.thumb_force = thumb_force
        self.other_forces = other_forces
        self.contact_gate = OutTensor()
        self.good_contact_reward = OutTensor()
        self.object_to_goal_reward_gated = OutTensor()

    def compute(self) -> None:
        thumb = torch.norm(self.thumb_force, dim=-1) > self._threshold
        other = torch.zeros_like(thumb)
        for force in self.other_forces:
            other = other | (torch.norm(force, dim=-1) > self._threshold)
        gate = (thumb & other).float()
        self.contact_gate = gate
        self.good_contact_reward = self._weight * gate
        self.object_to_goal_reward_gated = self.object_to_goal_reward * gate


@dataclass(kw_only=True)
class ContactGatedReposingRewardNodeCfg(NodeCfg):
    class_type = ContactGatedReposingRewardNode
    contact_gate_threshold: float  # force norm in newtons, exceeded by each qualifying finger
    good_contact_weight: float  # reward when the thumb and another finger qualify


# ── relative-arm / absolute-hand action mapping ──────────────────────────────


class RelativeArmAbsoluteHandActionMappingNode(ComputeNode):
    """Cspace mapping with a relative arm and an absolute hand: the arm half is
    ``RelativeActionTargetsNode``'s ``prev_q + action · max_delta`` clamped to the joint
    limits, the hand half lerps the raw
    ``[-1, 1]`` action into the hand's joint limits — zero hand action is the mid-range,
    not "hold".

    Inputs:
        action: (N, num_joints) policy action.
        prev_q: (N, num_joints) the fabric's own q (a Feedback).
        lower / upper: (num_joints,) joint position limits.

    Outputs:
        arm_target: (N, num_arm_joints).
        hand_target: (N, num_joints - num_arm_joints).
    """

    def __init__(
        self,
        cfg: RelativeArmAbsoluteHandActionMappingNodeCfg,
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
        n_arm = self.cfg.num_arm_joints
        arm = self.prev_q[:, :n_arm] + self.action[:, :n_arm] * float(self.cfg.max_delta)
        self.arm_target = torch.clamp(arm, self.lower[:n_arm], self.upper[:n_arm])
        t_hand = ((self.action[:, n_arm:] + 1.0) * 0.5).clamp(0.0, 1.0)
        self.hand_target = torch.lerp(self.lower[n_arm:], self.upper[n_arm:], t_hand)


@dataclass(kw_only=True)
class RelativeArmAbsoluteHandActionMappingNodeCfg(NodeCfg):
    class_type = RelativeArmAbsoluteHandActionMappingNode
    max_delta: float  # maximum arm joint displacement in radians per step
    num_arm_joints: int  # profile's arm width; remaining action entries control the hand

    def __post_init__(self) -> None:
        super().__post_init__()
        if not math.isfinite(self.max_delta) or self.max_delta <= 0.0:
            raise ValueError(
                f"{type(self).__name__}.max_delta must be positive and finite; got {self.max_delta!r}"
            )
