"""Gripper lift rewards: a parallel gripper's finger contacts and the lift's rewards and
penalties for it.

Registers (in order): ``contacts``, ``object_to_goal_reward``, ``lift_reward``,
``hand_to_object_reward``, ``finger_curl_penalty``, ``object_support_height``, ``grasp_reward``,
``action_rate_penalty``, ``contact_penalty``. The block does not sum them: ``terms()`` and
``penalties()`` hand the program the refs its own reward aggregator takes.

The block is the Droid lift's reward shaping. A program builds it after its success chain and
registers its reward aggregator right after the block. The hand's contact rig and idle pose come
from the cell, the gripper's closed value from the profile's joint limits. The curriculum values
the terms read arrive as `LiftRewardWeights`, so a program that must not drift across the
curriculum serves them statically. The block reads nothing off the env cfg.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from dextrah.nodes.contact import ENV_PREFIX
from dextrah.nodes.gripper import (
    ActionRatePenaltyNodeCfg,
    DeadbandContactPenaltyNodeCfg,
    FingerContactSourceNodeCfg,
    GatedExpRewardNodeCfg,
    GraspRewardNodeCfg,
    ObjectSupportHeightNodeCfg,
)
from dextrah.program.contract import arm_output
from dextrah.program.specs.gripper_lift import GraspSpec
from dextrah.robots.cell import active_arm

from .nodes.rewards import ExpRewardNodeCfg, QuadPenaltyNodeCfg

if TYPE_CHECKING:
    from dex_tensors.engine import ExternalInput, Ref, Tick

    from dextrah.envs.dex_program_env import DexProgramEnv
    from dextrah.nodes.gripper import FingerContactSim
    from dextrah.robots.base import RobotProfile
    from dextrah.robots.cell import HandRigCfg

    from .nodes.adr import ADRValueProviderNode
    from .nodes.params import StaticParameterNode
    from .robot_rig import SceneSources
    from .robot_sensing import RobotSensing


@dataclass(frozen=True)
class LiftRewardWeights:
    """The curriculum values the block's terms read, one ref each.

    `from_curriculum` is the Droid lift's selection, which anneals the goal sharpness, the lift
    weight and the finger-curl weight on the ADR. A program that keeps the weights fixed builds
    the record from the static parameters.
    """

    object_to_goal_weight: Ref
    object_to_goal_sharpness: Ref
    lift_weight: Ref
    lift_sharpness: Ref
    hand_to_object_weight: Ref
    hand_to_object_sharpness: Ref
    finger_curl_weight: Ref
    # The contact penalty per newton above its deadband, ramped by its own ADR group.
    contact_penalty_scale: Ref

    @classmethod
    def from_curriculum(
        cls, adr: ADRValueProviderNode, static: StaticParameterNode
    ) -> LiftRewardWeights:
        """The Droid lift's selection: the goal sharpness, lift weight, finger-curl weight and
        contact penalty scale from the ADR, the other weights and sharpnesses static."""
        return cls(
            object_to_goal_weight=static.object_to_goal_weight,
            object_to_goal_sharpness=adr.reward_weights_object_to_goal_sharpness,
            lift_weight=adr.reward_weights_lift_weight,
            lift_sharpness=static.lift_sharpness,
            hand_to_object_weight=static.hand_to_object_weight,
            hand_to_object_sharpness=static.hand_to_object_sharpness,
            finger_curl_weight=adr.reward_weights_finger_curl_reg,
            contact_penalty_scale=adr.contact_penalty_scale,
        )


class GripperLiftRewards:
    """A parallel gripper's contacts, lift rewards and penalties.

    Args:
        env: the Isaac Lab env (the contact source is privileged).
        tick: the sim tick the contact source refreshes on.
        profile: the robot profile (the active arm's FK bodies, hand joints and limits).
        hand: the active hand's rig: its two contact fingers in ``contacts.order`` (the order
            ``hand_forces`` packs them in), both among the primary FK bodies, and its idle pose.
            Its gripper has one joint, open at its lower limit (about 0) and closed at its upper.
        robot_prim_path: the articulation's prim path, under ``ENV_PREFIX``.
        world_yaml_name: the fabric world whose table the object rests on.
        scene: the program's scene (joint positions, env origins, table poses).
        sensing: the robot sensing (the clean FK points, the object position). The part
            applies no FK point offsets: the squeeze axis runs between the clean FK's finger
            points as built, so a program builds `RobotSensing` with the hand's
            `fk_point_offsets` to get the offset finger points.
        goal_error / vertical_error: the object's distance to its goal, whole and vertical.
        hand2obj_dists: the hand points' distances to the object, the engagement gates' input.
        policy_actions: the policy-action external the action-rate penalty charges.
        weights: the curriculum values the terms read.
        grasp: the grasp reward's task knobs.
        action_rate_weight: the scale of the squared step-to-step action change.
        goal_gate_sharpness: the steepness of the goal reward's engagement gate, 1/m.
        lifted_gate_sharpness: the steepness of the grasp contact term's lift gate, 1/m.
        contact_penalty_deadband_n: the non-grasp finger force charged nothing, N.
        contacts_io: the contact source's ``sim_io``; None = the real sim.
    """

    def __init__(
        self,
        env: DexProgramEnv,
        *,
        tick: Tick,
        profile: RobotProfile,
        hand: HandRigCfg,
        robot_prim_path: str,
        world_yaml_name: str,
        scene: SceneSources,
        sensing: RobotSensing,
        goal_error: Ref,
        vertical_error: Ref,
        hand2obj_dists: Ref,
        policy_actions: ExternalInput,
        weights: LiftRewardWeights,
        grasp: GraspSpec,
        action_rate_weight: float,
        goal_gate_sharpness: float,
        lifted_gate_sharpness: float,
        contact_penalty_deadband_n: float,
        contacts_io: FingerContactSim | None = None,
    ) -> None:
        if not isinstance(grasp, GraspSpec):
            raise TypeError(
                f"GripperLiftRewards: grasp must be a GraspSpec; got {type(grasp).__name__}"
            )
        if hand.contacts is None:
            raise ValueError("GripperLiftRewards: the active hand declares no contact fingers")
        if not robot_prim_path.startswith(ENV_PREFIX):
            raise ValueError(
                f"GripperLiftRewards: robot_prim_path={robot_prim_path!r} is not under "
                f"{ENV_PREFIX!r}; the contact sensors bind the finger bodies below it"
            )
        arm = profile.get_arm_config(active_arm(profile.cfg))
        primary = arm.fk_body_names["primary"]
        # The contact fingers in the cell's order, the order hand_forces packs them in.
        finger_bodies = {finger: hand.contacts.bodies[finger] for finger in hand.contacts.order}
        unsensed = sorted(set(finger_bodies.values()) - set(primary))
        if unsensed:
            raise ValueError(
                f"GripperLiftRewards: contact finger bodies {unsensed} are not among the primary "
                f"FK bodies {primary}; the grasp's squeeze axis runs between their FK points"
            )
        # The gripper reads fully closed at its joint's upper limit, the Robotiq 2F-85's 0.8 rad.
        joint_lower, joint_upper = profile.joint_position_limits
        hand_lower = list(joint_lower[arm.hand_joint_slice])
        hand_upper = list(joint_upper[arm.hand_joint_slice])
        if len(hand_upper) != 1:
            raise ValueError(
                f"GripperLiftRewards drives a one-joint gripper; the hand has {len(hand_upper)} "
                "joints"
            )
        # The grasp reads closure as q over the upper limit, which an inverted gripper (open at
        # its upper limit) would report as closed while open.
        idle_q = hand.idle_q[0]
        if abs(idle_q - hand_lower[0]) >= abs(idle_q - hand_upper[0]):
            raise ValueError(
                "GripperLiftRewards reads closure as q over the gripper's upper limit, so the "
                f"gripper must open at its lower limit: the hand's open pose idle_q={hand.idle_q} "
                f"is not nearer the lower limit {hand_lower[0]} than the upper {hand_upper[0]}"
            )
        articulation = scene.articulation
        object_pos = sensing.object_state.object_pos
        fk_pos = arm_output(sensing.fk_clean, sensing.arm, "pos")
        # Net forces of the fingers, the grasp's contact gate and the critic's hand_forces.
        self.contacts = FingerContactSourceNodeCfg(
            finger_bodies=finger_bodies,
            robot_prim_name=robot_prim_path.removeprefix(ENV_PREFIX),
        ).make(env, refresh_on=tick.tick, sim_io=contacts_io)
        # Pays the goal pull only once the gripper encloses the object, never for a knocked object.
        self.object_to_goal_reward = GatedExpRewardNodeCfg(gate_sharpness=goal_gate_sharpness).make(
            error=goal_error,
            weight=weights.object_to_goal_weight,
            sharpness=weights.object_to_goal_sharpness,
            gate_dists=hand2obj_dists,
        )
        self.lift_reward = ExpRewardNodeCfg().make(
            error=vertical_error, weight=weights.lift_weight, sharpness=weights.lift_sharpness
        )
        self.hand_to_object_reward = ExpRewardNodeCfg(reduce="max").make(
            error=hand2obj_dists,
            weight=weights.hand_to_object_weight,
            sharpness=weights.hand_to_object_sharpness,
        )
        # Pulls the gripper open, its idle pose, always on.
        self.finger_curl_penalty = QuadPenaltyNodeCfg(
            hand_slice=(arm.hand_joint_slice.start, arm.hand_joint_slice.stop),
            target_q=hand.idle_q,
            gate_min_dist=None,
        ).make(env, joint_pos=articulation.joint_pos, weight=weights.finger_curl_weight)
        # The grasp's lifted gate reads the height over the table top, not the goal's vertical
        # error, which would tax a descent.
        self.object_support_height = ObjectSupportHeightNodeCfg(
            world_yaml_name=world_yaml_name
        ).make(
            object_pos=object_pos,
            table_transforms=scene.table.table_transforms,
            env_origins=articulation.env_origins,
        )
        self.grasp_reward = GraspRewardNodeCfg(
            near_weight=grasp.near_weight,
            contact_weight=grasp.contact_weight,
            gate_sharpness=grasp.gate_sharpness,
            close_ref=float(hand_upper[0]),
            # The squeeze axis runs between the contact fingers' FK points.
            finger_fk_indices=tuple(primary.index(body) for body in finger_bodies.values()),
            contact_force_ref=grasp.contact_force_ref,
            closure_cap=grasp.closure_cap,
            lifted_gate_sharpness=lifted_gate_sharpness,
            lifted_gate_floor=grasp.lifted_gate_floor,
        ).make(
            gate_dists=hand2obj_dists,
            joint_pos=articulation.joint_pos,
            contact_forces=[getattr(self.contacts, f"contact_force_{f}") for f in finger_bodies],
            fk_pos=fk_pos,
            lifted_height=self.object_support_height.height,
        )
        # Damps policy jitter by charging the step-to-step action change.
        self.action_rate_penalty = ActionRatePenaltyNodeCfg(weight=action_rate_weight).make(
            action=policy_actions
        )
        # Charges the non-grasp finger force (pads into the table, shoving the object), ramped
        # by its ADR group so the pressure to be gentle grows with the curriculum.
        self.contact_penalty = DeadbandContactPenaltyNodeCfg(
            force_deadband_n=contact_penalty_deadband_n
        ).make(contact_force=self.grasp_reward.nongrasp_force, scale=weights.contact_penalty_scale)

    def terms(self) -> tuple[Ref, ...]:
        """The goal, lift, hand-to-object, finger-curl and grasp terms, in the order a program's
        reward aggregator sums them."""
        return (
            self.object_to_goal_reward.out,
            self.lift_reward.out,
            self.hand_to_object_reward.out,
            self.finger_curl_penalty.out,
            self.grasp_reward.out,
        )

    def penalties(self) -> tuple[Ref, ...]:
        """The action-rate and contact penalties, in the order a program's reward aggregator
        subtracts them."""
        return (self.action_rate_penalty.out, self.contact_penalty.out)

    def step(self) -> None:
        """The pre-physics progression, once per control cycle after the action is set: the
        action-rate penalty charges a_t against a_{t-1}."""
        self.action_rate_penalty.step()

    def extras(self) -> dict[str, torch.Tensor]:
        """The batch means of the block's terms, by their ``get_rewards`` extras names."""
        return {
            "object_to_goal_reward": self.object_to_goal_reward.out.mean(),
            "lift_reward": self.lift_reward.out.mean(),
            "hand_to_object_reward": self.hand_to_object_reward.out.mean(),
            "finger_curl_penalty": self.finger_curl_penalty.out.mean(),
            "grasp_reward": self.grasp_reward.out.mean(),
            "grasp_reward_proximity": self.grasp_reward.proximity.mean(),
            "grasp_reward_contact": self.grasp_reward.contact.mean(),
            "action_rate_penalty": self.action_rate_penalty.out.mean(),
            "contact_penalty": self.contact_penalty.out.mean(),
        }
