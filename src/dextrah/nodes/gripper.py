"""Parallel-gripper nodes: home-centered action decoding, rewards, penalties and finger contacts.

The nodes a single-arm robot with a two-finger gripper (the Droid FR3 with a Robotiq 2F-85)
needs for a lift. Every cfg field is required: the task states each value from its knob
records. Node names are the caller's.

- ``HomeCenteredActionTargetsNode`` decodes a ``pose`` action around the profile's home: zero
  action commands the home palm pose and home gripper.
- ``GatedExpRewardNode`` is ``ExpRewardNode`` multiplied by a soft hand-engagement gate.
- ``GraspRewardNode`` pays closing the gripper at the object, plus squeeze-axis contact.
- ``ObjectSupportHeightNode`` is the object center height above the per-env table top.
- ``ActionRatePenaltyNode`` charges the squared step-to-step action change.
- ``DeadbandContactPenaltyNode`` charges a force magnitude above a deadband, with a wired scale.
- ``FingerContactSourceNode`` reads the net contact force on each finger from unfiltered Isaac
  Lab contact sensors.

Node contracts:

- `HomeCenteredActionTargetsNode` takes its limits as wired inputs, the five the `pose`-mode
  `ActionFabric` wires into its action mapping, and serves only that mapping: a profile outside
  `pose` mode or with another active arm than `arm_idx` is refused.
- `GraspRewardNode` measures closure on the profile's active arm and requires the finger
  contact forces, the FK points and the lift height.
- `ObjectSupportHeightNode` reads the table thickness through `load_fabric_table_geometry`,
  which refuses a rotated world table.
- `ActionRatePenaltyNode` carries its previous action across a behaviour swap (`get_state` /
  `set_state`), so the first step after a push charges no env its whole action.
- `FingerContactSourceNode` follows `ContactSensorSourceNode`'s source conventions: the sensor
  read goes through `sim_io`, and `reset` publishes the current reading and zeros the reset rows.
  It reads net forces only, the filtered mode being `ContactSensorSourceNode`'s. It takes exactly
  two fingers, one body each, and publishes each finger's force and `hand_forces`, the critic's
  per-finger force channel.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any, Protocol

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.fabric.world import load_fabric_table_geometry
from dextrah.physics.backend import PhysicsBackend
from dextrah.physics.reads import isaaclab_array_to_torch
from dextrah.program.bases import ComputeNode, IdempotentPrivilegedNode, ProgressiveComputeNode
from dextrah.robots.cell import active_arm
from dextrah.sensors.contact import expand_body_pattern

from .contact import ENV_PREFIX
from .scene.sim_io import backend_sim, resolve_sim_io

if TYPE_CHECKING:
    from isaaclab.sensors import ContactSensor
    from isaaclab.utils.warp import ProxyArray

    from dextrah.envs.dex_program_env import DexProgramEnv

# The fingers of a parallel gripper. ``hand_forces`` packs one (N, 3) force per finger.
NUM_GRIPPER_FINGERS = 2
# Guards the squeeze-axis normalization when the two finger points coincide.
_AXIS_NORM_EPS = 1e-6


def engagement_gate(gate_dists_nk: torch.Tensor, sharpness: float) -> torch.Tensor:
    """exp(-sharpness * max_k d_k): about 1 once every tracked hand point encloses the object."""
    return torch.exp(-sharpness * gate_dists_nk.max(dim=-1).values)


# -- action decoding --------------------------------------------------------------------------


class HomeCenteredActionTargetsNode(ComputeNode):
    """Absolute palm pose and hand joint targets, zero action at the profile's home.

    target = clamp(center + clamp(raw, -1, 1) * (upper - lower) / 2, lower, upper) per
    dimension. The arm center is the profile's ``home_palm_pose``, the hand center the home
    joint positions of arm ``arm_idx``'s hand. Centering on home rather than on the midpoint of
    the limits keeps a randomly initialized policy near the reset pose on its first step: on
    the Droid the midpoint sits 66 deg from home on joint 1 and 105 deg on joint 5. The action
    is the one active arm's pose slice followed by its hand slice, as wide as the wired limits.

    Inputs:
      action: (N, A) policy action, A = arm limit width + hand limit width.
      arm_lower: (6,) palm pose lower limits (XYZ + EulerZYX).
      arm_upper: (6,) palm pose upper limits.
      hand_lower: (H,) hand joint lower limits.
      hand_upper: (H,) hand joint upper limits.

    Outputs:
      arm_target: (N, 6) palm pose target.
      hand_target: (N, H) hand joint target.
    """

    def __init__(
        self,
        cfg: HomeCenteredActionTargetsNodeCfg,
        *,
        action: Ref,
        arm_lower: Ref | torch.Tensor,
        arm_upper: Ref | torch.Tensor,
        hand_lower: Ref | torch.Tensor,
        hand_upper: Ref | torch.Tensor,
    ) -> None:
        profile = self.profile
        name = type(self).__name__
        if profile.cfg.action_mode != "pose":
            raise ValueError(
                f"{name} decodes the action_mode 'pose' mapping; the profile's action_mode is "
                f"{profile.cfg.action_mode!r}"
            )
        if profile.active_arms != [cfg.arm_idx]:
            raise ValueError(
                f"{name}: arm_idx {cfg.arm_idx} must be the one active arm; the profile's "
                f"active arms are {profile.active_arms}"
            )
        if profile.cfg.home_palm_pose is None:
            raise ValueError(f"{name}: pose mode needs home_palm_pose on the profile")
        device = self.info.device
        home_q = torch.tensor(profile.cfg.home_position, dtype=torch.float32, device=device)
        self._arm_center = torch.tensor(
            list(profile.cfg.home_palm_pose), dtype=torch.float32, device=device
        )
        self._hand_center = home_q[profile.cfg.arm_configs[cfg.arm_idx].hand_joint_slice]
        self.action = action
        self.arm_lower = arm_lower
        self.arm_upper = arm_upper
        self.hand_lower = hand_lower
        self.hand_upper = hand_upper
        self.arm_target = OutTensor()
        self.hand_target = OutTensor()
        self._num_arm = self._arm_center.numel()
        self._widths_checked = False

    @staticmethod
    def _home_centered(
        raw_nd: torch.Tensor, lower_d: torch.Tensor, upper_d: torch.Tensor, center_d: torch.Tensor
    ) -> torch.Tensor:
        half_range_d = (upper_d - lower_d) * 0.5
        target_nd = center_d.unsqueeze(0) + raw_nd.clamp(-1.0, 1.0) * half_range_d.unsqueeze(0)
        return torch.maximum(torch.minimum(target_nd, upper_d.unsqueeze(0)), lower_d.unsqueeze(0))

    def _check_widths(self, action_na: torch.Tensor) -> None:
        """The wired limits must be as wide as the centers and the action as wide as both. Once,
        at the first compute: a limit wired as a Ref resolves there, not at make()."""
        sides = (
            ("arm", self._arm_center, self.arm_lower, self.arm_upper),
            ("hand", self._hand_center, self.hand_lower, self.hand_upper),
        )
        for side, center, lower, upper in sides:
            if lower.shape != center.shape or upper.shape != center.shape:
                raise ValueError(
                    f"{type(self).__name__}: {side} center has {center.numel()} values but the "
                    f"wired limits have {lower.numel()} and {upper.numel()}"
                )
        num_hand = self._hand_center.numel()
        if action_na.shape[-1] != self._num_arm + num_hand:
            raise ValueError(
                f"{type(self).__name__}: action has width {action_na.shape[-1]}, expected "
                f"{self._num_arm} arm + {num_hand} hand"
            )
        self._widths_checked = True

    def compute(self) -> None:
        action_na = self.action
        if not self._widths_checked:
            self._check_widths(action_na)
        num_arm = self._num_arm
        self.arm_target = self._home_centered(
            action_na[:, :num_arm], self.arm_lower, self.arm_upper, self._arm_center
        )
        self.hand_target = self._home_centered(
            action_na[:, num_arm:], self.hand_lower, self.hand_upper, self._hand_center
        )


@dataclass(kw_only=True)
class HomeCenteredActionTargetsNodeCfg(NodeCfg):
    class_type = HomeCenteredActionTargetsNode
    arm_idx: int  # the profile arm whose home hand joints center the hand target

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.arm_idx < 0:
            raise ValueError("HomeCenteredActionTargetsNodeCfg.arm_idx must be >= 0")


# -- rewards ----------------------------------------------------------------------------------


class GatedExpRewardNode(ComputeNode):
    """weight * exp(-sharpness * error), multiplied by the hand-to-object engagement gate.

    Chains the task phases: the goal term pays only once the gripper encloses the object, so
    hovering next to it caps the return at the approach reward.

    Inputs:
      error: (N,) goal error.
      weight: () reward weight.
      sharpness: () exponential sharpness.
      gate_dists: (N, P) hand point to object distances, the farthest point gates.

    Outputs:
      out: (N,) the gated reward.
    """

    def __init__(
        self,
        cfg: GatedExpRewardNodeCfg,
        *,
        error: Ref,
        weight: Ref,
        sharpness: Ref,
        gate_dists: Ref,
    ) -> None:
        self.error = error
        self.weight = weight
        self.sharpness = sharpness
        self.gate_dists = gate_dists
        self.out = OutTensor()

    def compute(self) -> None:
        error = self.error
        if error.shape != (self.info.num_envs,):
            raise ValueError(f"{type(self).__name__}: error must be (N,), got {tuple(error.shape)}")
        gate_n = engagement_gate(self.gate_dists, self.cfg.gate_sharpness)
        self.out = gate_n * self.weight * torch.exp(-self.sharpness * error)


@dataclass(kw_only=True)
class GatedExpRewardNodeCfg(NodeCfg):
    class_type = GatedExpRewardNode
    # gate = exp(-gate_sharpness * d_hand): about 0.5 at d = ln(2) / gate_sharpness.
    gate_sharpness: float


class GraspRewardNode(ComputeNode):
    """Reward closing the gripper at the object, plus a squeeze-contact term.

    reward = near_weight * gate * closure * cap + contact_weight * gate * closure * contact * lifted
    with gate the engagement gate, closure the gripper closure fraction, cap zero once closed
    past ``closure_cap``, contact the squeeze-axis load of the least loaded finger and lifted the
    height gate.

    Inputs:
      gate_dists: (N, P) hand point to object distances, the farthest point gates.
      joint_pos: (N, J) joint positions, the active arm's hand slice read as closure.
      contact_forces: list of (N, 3) net finger forces, one per finger.
      fk_pos: (N, 3K) FK points. `finger_fk_indices` names the two fingers' points.
      lifted_height: (N,) object height above its support.

    Outputs:
      out: (N,) proximity + contact.
      proximity: (N,) the closure-at-the-object term.
      contact: (N,) the squeeze-contact term.
      nongrasp_force: (N,) summed finger force orthogonal to the squeeze axis, for logging and
        the contact penalty.
    """

    def __init__(
        self,
        cfg: GraspRewardNodeCfg,
        *,
        gate_dists: Ref,
        joint_pos: Ref,
        contact_forces: list[Ref],
        fk_pos: Ref,
        lifted_height: Ref,
    ) -> None:
        self.gate_dists = gate_dists
        self.joint_pos = joint_pos
        self.contact_forces = contact_forces
        self.fk_pos = fk_pos
        self.lifted_height = lifted_height
        profile = self.profile
        self._hand_slice = profile.get_arm_config(active_arm(profile.cfg)).hand_joint_slice
        self.out = OutTensor()
        self.proximity = OutTensor()
        self.contact = OutTensor()
        self.nongrasp_force = OutTensor()

    def compute(self) -> None:
        cfg = self.cfg
        gate_n = engagement_gate(self.gate_dists, cfg.gate_sharpness)
        hand_q_nh = self.joint_pos[:, self._hand_slice]
        closure_n = (hand_q_nh / cfg.close_ref).clamp(0.0, 1.0).mean(dim=-1)
        # Closed past the cap means nothing is between the pads, so neither term pays there.
        closure_ok_n = (closure_n < cfg.closure_cap).to(closure_n.dtype)
        proximity_n = cfg.near_weight * gate_n * closure_n * closure_ok_n
        # Published raw, not gated like the terms, so the contact penalty sees it.
        nongrasp_n = torch.zeros_like(proximity_n)
        # Only the force along the finger-to-finger squeeze axis counts as grasp load, so
        # pressing the pads into a surface along the approach axis earns nothing.
        fk_nk3 = self.fk_pos.view(gate_n.shape[0], -1, 3)
        left_idx, right_idx = cfg.finger_fk_indices
        axis_n3 = fk_nk3[:, right_idx] - fk_nk3[:, left_idx]
        axis_n3 = axis_n3 / (torch.norm(axis_n3, dim=-1, keepdim=True) + _AXIS_NORM_EPS)
        squeeze = []
        for force_n3 in self.contact_forces:
            along_n1 = (force_n3 * axis_n3).sum(dim=-1, keepdim=True)
            squeeze.append(along_n1.squeeze(-1).abs())
            # Vector rejection rather than sqrt(|f|^2 - along^2), which amplifies the axis
            # normalization epsilon when the residual is near zero.
            nongrasp_n = nongrasp_n + (force_n3 - along_n1 * axis_n3).norm(dim=-1)
        squeeze_nf = torch.stack(squeeze, dim=-1)
        # Both fingers must load the object, so the least loaded finger drives the gate.
        contact_gate_n = (squeeze_nf.min(dim=-1).values / cfg.contact_force_ref).clamp(0.0, 1.0)
        contact_n = cfg.contact_weight * gate_n * closure_n * contact_gate_n * closure_ok_n
        # A pinned squeeze on the table satisfies every other gate, so the contact term
        # pays in full only once the object leaves its support. The height reads the
        # object center, so a resting cube already opens the gate to about 0.3 at
        # sharpness 15, and the floor keeps the grip-then-lift ladder paying on the
        # support while lifting stays strictly preferred.
        height_n = self.lifted_height.clamp(min=0.0)
        lifted_n = 1.0 - torch.exp(-cfg.lifted_gate_sharpness * height_n)
        floor = cfg.lifted_gate_floor
        contact_n = contact_n * (floor + (1.0 - floor) * lifted_n)
        self.out = proximity_n + contact_n
        self.proximity = proximity_n
        self.contact = contact_n
        self.nongrasp_force = nongrasp_n


@dataclass(kw_only=True)
class GraspRewardNodeCfg(NodeCfg):
    class_type = GraspRewardNode
    # Proximity term: reward for closing while enclosing the object, paid without contact.
    near_weight: float
    # Contact term: extra reward once the fingers load the object along the squeeze axis.
    contact_weight: float
    gate_sharpness: float  # engagement gate exp(-gate_sharpness * d_hand)
    close_ref: float  # gripper joint value read as fully closed, rad
    finger_fk_indices: tuple[int, int]  # the (left, right) finger points within fk_pos
    contact_force_ref: float  # per-finger squeeze force at which the contact gate saturates, N
    closure_cap: float  # closure fraction past which both terms are zero
    # lifted = floor + (1 - floor) * (1 - exp(-lifted_gate_sharpness * height)).
    lifted_gate_sharpness: float
    lifted_gate_floor: float

    def __post_init__(self) -> None:
        super().__post_init__()
        for field in ("close_ref", "contact_force_ref"):
            if getattr(self, field) <= 0.0:
                raise ValueError(f"GraspRewardNodeCfg.{field} must be > 0 (it divides)")
        if not 0.0 <= self.lifted_gate_floor <= 1.0:
            raise ValueError("GraspRewardNodeCfg.lifted_gate_floor must be in [0, 1]")


class ObjectSupportHeightNode(ComputeNode):
    """Object center height above the per-env table top, in the ``object_pos`` frame.

    The table top comes from the world-frame table center, the env origin, the robot base
    height and the table thickness in the fabrics-sim world yaml, so the reward and the
    fabric agree on where the table is. A resting object reads about its half extent, not zero.

    Inputs:
      object_pos: (N, 3) object center in the robot frame.
      table_transforms: (N, 7) world-frame table pose, position first.
      env_origins: (N, 3) world-frame env origins.

    Outputs:
      height: (N,) object center height above the table top.
    """

    def __init__(
        self,
        cfg: ObjectSupportHeightNodeCfg,
        *,
        object_pos: Ref,
        table_transforms: Ref,
        env_origins: Ref,
    ) -> None:
        self.object_pos = object_pos
        self.table_transforms = table_transforms
        self.env_origins = env_origins
        _, table_size = load_fabric_table_geometry(cfg.world_yaml_name)
        self._half_thickness_m = table_size[2] / 2.0
        self._robot_height_m = float(self.profile.cfg.robot_base_pos[2])
        self.height = OutTensor()

    def compute(self) -> None:
        table_top_z_n = (
            self.table_transforms[:, 2]
            - self.env_origins[:, 2]
            - self._robot_height_m
            + self._half_thickness_m
        )
        self.height = self.object_pos[:, 2] - table_top_z_n


@dataclass(kw_only=True)
class ObjectSupportHeightNodeCfg(NodeCfg):
    class_type = ObjectSupportHeightNode
    world_yaml_name: str  # the fabrics-sim world whose table the object rests on


# -- penalties --------------------------------------------------------------------------------


class ActionRatePenaltyNode(ProgressiveComputeNode):
    """weight * ||a_t - a_{t-1}||^2, a positive penalty on step-to-step action change.

    The task steps it once per control cycle after the policy action is set. The
    previous-action buffer is allocated on the first step so that reset never reads the
    action input.

    Inputs:
      action: (N, A) policy action.

    Outputs:
      out: (N,) the penalty, zero for a reset env until its next step.

    State:
      _prev_action_na: (N, A) the previous step's action, zeroed for reset envs and carried
        across a behaviour swap.
    """

    def __init__(self, cfg: ActionRatePenaltyNodeCfg, *, action: Ref) -> None:
        self.action = action
        self.out = OutTensor(shape=(self.info.num_envs,))
        self._prev_action_na: torch.Tensor | None = None

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            if self._prev_action_na is not None:
                self._prev_action_na.zero_()
            self.out = torch.zeros(self.info.num_envs, device=self.info.device)
        else:
            if self._prev_action_na is not None:
                self._prev_action_na[env_ids] = 0.0
            self.out[env_ids] = 0.0

    def step(self) -> None:
        action_na = self.action
        if self._prev_action_na is None:
            self._prev_action_na = torch.zeros_like(action_na)
        prev_action_na = self._prev_action_na
        delta_na = action_na - prev_action_na
        self.out = self.cfg.weight * (delta_na * delta_na).sum(dim=-1)
        prev_action_na.copy_(action_na)

    # Swap-continuity carry, as LastActionsNode's: a fresh buffer would charge every env its
    # whole action on the first step after a push.
    def get_state(self) -> dict[str, torch.Tensor] | None:
        if self._prev_action_na is None:
            return None
        return {"prev_action": self._prev_action_na.detach().cpu().clone()}

    def set_state(self, blob: dict[str, torch.Tensor]) -> None:
        carried = blob["prev_action"]
        current = self._prev_action_na
        if current is not None and tuple(carried.shape) != tuple(current.shape):
            raise ValueError(
                f"ActionRatePenaltyNode.set_state: shape mismatch {tuple(carried.shape)} vs "
                f"{tuple(current.shape)} (the carried cohort differs)"
            )
        self._prev_action_na = carried.to(self.info.device).clone()


@dataclass(kw_only=True)
class ActionRatePenaltyNodeCfg(NodeCfg):
    class_type = ActionRatePenaltyNode
    weight: float


class DeadbandContactPenaltyNode(ComputeNode):
    """scale * max(force - deadband, 0): a positive penalty on contact force above a deadband.

    Contact below the deadband is free. The positive sign composes with
    ``RewardAggregatorNode``'s ``penalties`` subtraction. The scale is wired so an ADR group can
    ramp it with the curriculum.

    Inputs:
      contact_force: (N,) force magnitude, N (the grasp reward's ``nongrasp_force``).
      scale: () penalty per newton above the deadband.

    Outputs:
      out: (N,) the penalty.
    """

    def __init__(
        self, cfg: DeadbandContactPenaltyNodeCfg, *, contact_force: Ref, scale: Ref
    ) -> None:
        self.contact_force = contact_force
        self.scale = scale
        self.out = OutTensor()

    def compute(self) -> None:
        force_n, scale = self.contact_force, self.scale
        if force_n.shape != (self.info.num_envs,):
            raise ValueError(f"contact_force must have shape (N,), got {tuple(force_n.shape)}")
        if scale.shape != ():
            raise ValueError(f"scale must be a scalar, got shape {tuple(scale.shape)}")
        self.out = (force_n - self.cfg.force_deadband_n).clamp(min=0.0) * scale


@dataclass(kw_only=True)
class DeadbandContactPenaltyNodeCfg(NodeCfg):
    class_type = DeadbandContactPenaltyNode
    force_deadband_n: float  # force subtracted before scaling, N

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.force_deadband_n < 0.0:
            raise ValueError("DeadbandContactPenaltyNodeCfg.force_deadband_n must be >= 0")


# -- finger contacts --------------------------------------------------------------------------


class FingerContactSim(Protocol):
    """The simulator side of ``FingerContactSourceNode``: ``read_sim`` at reset (before the node
    zeroes the reset rows) and at refresh. It serves the node it is given."""

    def read_sim(self, node: FingerContactSourceNode) -> None:
        """One read of every finger sensor into the node's published channels."""


class IsaacFingerContactSensor:
    """Newton's net contact forces, including tangential friction."""

    force_field = "net_forces_w"

    def net_forces(self, sensor: ContactSensor) -> ProxyArray | None:
        """Read the world-frame net forces, shaped (N, B, 3)."""
        return sensor.data.net_forces_w

    def read_sim(self, node: FingerContactSourceNode) -> None:
        node._read_channels()


class PhysxFingerContactSensor(IsaacFingerContactSensor):
    """Normal-only forces: Droid's grasp and contact penalties are calibrated to these."""

    force_field = "net_normal_forces_w"

    def net_forces(self, sensor: ContactSensor) -> ProxyArray | None:
        return sensor.data.net_normal_forces_w


FINGER_CONTACT_SIMS = {
    PhysicsBackend.PHYSX: PhysxFingerContactSensor,
    PhysicsBackend.NEWTON: IsaacFingerContactSensor,
}


class FingerContactSourceNode(IdempotentPrivilegedNode):
    """Net contact force on each gripper finger from unfiltered Isaac Lab contact sensors.

    One sensor per concrete finger body (``expand_body_pattern``), no filter, so the force
    counts every contact (object, table, the other finger). ``refresh`` re-reads the sensors.
    ``reset`` publishes the current reading for every env and then zeros the reset rows, as
    ``ContactSensorSourceNode.reset`` does and for its reasons. The sensor read goes through
    ``sim_io`` (a ``FingerContactSim``, None = the backend's from ``FINGER_CONTACT_SIMS``).

    It is not an unfiltered mode of ``ContactSensorSourceNode``: that node reads the filtered
    force matrix, which needs a filter, and its cfg requires the object path and filter counts
    its outputs (fingertip magnitudes, the in-contact count, the object-target and receptacle
    forces) are built from. An unfiltered mode would make those fields and outputs conditional.
    PhysX reads ``net_normal_forces_w``; Newton reads ``net_forces_w``. The node publishes
    the two fingers' forces and ``hand_forces``.

    Its scene sensors are keyed `finger_contact_<finger>_<index>`, a prefix of their own so
    they never share a key with the `contact_<finger>_<index>` sensors of the filtered
    `ContactSensorSourceNode`.

    Outputs:
      contact_force_<finger>: (N, 3) world-frame net force, one per ``finger_bodies`` entry.
      hand_forces: (N, 6) the two fingers' net forces, concatenated in ``finger_bodies`` order.
    """

    post_clone_setup = False  # sensors bind regex paths, their views resolve at sim.reset

    def __init__(
        self,
        cfg: FingerContactSourceNodeCfg,
        env: DexProgramEnv,
        *,
        sim_io: FingerContactSim | None = None,
    ) -> None:
        self._sim_io = resolve_sim_io(
            type(self).__name__, sim_io, FingerContactSim, FINGER_CONTACT_SIMS, env
        )
        self.env = env
        for finger in cfg.finger_bodies:
            setattr(self, f"contact_force_{finger}", OutTensor())
        self.hand_forces = OutTensor()
        self._finger_sensors: dict[str, list[Any]] = {}
        self._channels: tuple[str, ...] = ()
        self._setup_done = False

    def setup_scene(self) -> None:
        """Create one unfiltered contact sensor per concrete finger body (pre-clone)."""
        # Isaac Lab is a training-host import: the module also serves the Kit-free robot.
        from isaaclab.sensors import ContactSensor, ContactSensorCfg

        cfg = self.cfg
        sensors = self.env.scene.sensors
        for finger, body in cfg.finger_bodies.items():
            group = []
            for index, concrete in enumerate(expand_body_pattern(body)):
                key = f"finger_contact_{finger}_{index}"
                if key in sensors:
                    # A replaced sensor stops updating while its first reader still reads it.
                    raise RuntimeError(
                        f"{type(self).__name__}: scene sensor {key!r} is already registered "
                        "(another contact source with this finger name)"
                    )
                sensor = ContactSensor(
                    ContactSensorCfg(
                        prim_path=f"{ENV_PREFIX}{cfg.robot_prim_name}/{concrete}",
                        update_period=0.0,
                        history_length=1,
                        debug_vis=False,
                        filter_prim_paths_expr=[],
                    )
                )
                sensors[key] = sensor
                group.append(sensor)
            self._finger_sensors[finger] = group

    @cached_property
    def _backend(self) -> IsaacFingerContactSensor:
        """Real sensor fields follow the env backend; replay replaces only read_sim."""
        return backend_sim(type(self).__name__, FingerContactSim, FINGER_CONTACT_SIMS, self.env)

    def _net_forces(self, sensor: Any, label: str) -> torch.Tensor:
        """One sensor's net forces as ``(N, B, 3)``. A tensor of another batch size would
        broadcast silently, so it is refused."""
        forces = isaaclab_array_to_torch(
            self._backend.net_forces(sensor),
            name=f"contact sensor {label!r} {self._backend.force_field}",
        )
        num_envs = self.info.num_envs
        if (
            forces.ndim != 3
            or forces.shape[0] != num_envs
            or forces.shape[-1] != 3
            or 0 in forces.shape
        ):
            raise RuntimeError(
                f"Contact sensor {label!r} returned {self._backend.force_field} with shape "
                f"{tuple(forces.shape)}; expected (N, B, 3) for {num_envs} envs with no "
                "empty axis."
            )
        return forces

    def _ensure_setup(self) -> None:
        """First-reset allocation, after checking that every finger sensor resolved one body per
        env: its force is read as that body's."""
        if self._setup_done:
            return
        for finger, group in self._finger_sensors.items():
            for index, sensor in enumerate(group):
                bodies = self._net_forces(sensor, f"{finger}:{index}").shape[1]
                if bodies != 1:
                    raise RuntimeError(
                        f"Contact sensor {finger}:{index}: {sensor.cfg.prim_path!r} resolved to "
                        f"{bodies} bodies per environment, expected 1; their forces would be "
                        "summed as one finger's. Give one rigid body per pattern."
                    )
        num_envs = self.info.num_envs
        num_fingers = len(self.cfg.finger_bodies)
        shapes: dict[str, tuple[int, ...]] = {
            **{f"contact_force_{finger}": (num_envs, 3) for finger in self.cfg.finger_bodies},
            "hand_forces": (num_envs, 3 * num_fingers),
        }
        for name, shape in shapes.items():
            setattr(self, name, torch.zeros(shape, device=self.info.device))
        self._channels = tuple(shapes)
        self._setup_done = True

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self._ensure_setup()
        self._sim_io.read_sim(self)
        ids = slice(None) if env_ids is None else env_ids
        for name in self._channels:
            getattr(self, name)[ids] = 0.0

    def refresh(self) -> None:
        self._ensure_setup()
        self._sim_io.read_sim(self)

    def _read_channels(self) -> None:
        """One read of every finger sensor into the published channels, in place (the channels
        ``_ensure_setup`` allocated, so a read allocates nothing),
        ``IsaacFingerContactSensor.read_sim``."""
        if not self._finger_sensors:
            raise RuntimeError(
                f"{type(self).__name__}: read before setup_scene created its sensors"
            )
        hand_forces = self.hand_forces
        for slot, (finger, group) in enumerate(self._finger_sensors.items()):
            force_n3 = getattr(self, f"contact_force_{finger}")
            force_n3.zero_()
            for index, sensor in enumerate(group):
                force_n3 += self._net_forces(sensor, f"{finger}:{index}").sum(dim=1)
            hand_forces[:, 3 * slot : 3 * slot + 3].copy_(force_n3)


@dataclass(kw_only=True)
class FingerContactSourceNodeCfg(NodeCfg):
    class_type = FingerContactSourceNode
    finger_bodies: dict[str, str]  # the cell's contacts.bodies, in hand_forces order
    robot_prim_name: str  # the articulation's entity_name

    def __post_init__(self) -> None:
        super().__post_init__()
        name = type(self).__name__
        if len(self.finger_bodies) != NUM_GRIPPER_FINGERS:
            raise ValueError(
                f"{name}.finger_bodies: a parallel gripper has {NUM_GRIPPER_FINGERS} fingers, "
                f"got {len(self.finger_bodies)}"
            )
        for finger, body in self.finger_bodies.items():
            if not finger or not body:
                raise ValueError(
                    f"{name}.finger_bodies: finger {finger!r} has body {body!r}; every finger "
                    "needs a name and a body name"
                )
