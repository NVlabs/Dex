"""Action fabric: the policy's action mapping, the action memory, the fabric,
its target readback and the palm pose — the robot's control chain.

``cspace_arm`` is the arm config this block's cspace branch drives: it refuses a robot
whose joints are not exactly that arm and its hand. ``pose_pca`` and ``pose`` build on the sensed arm of
any profile; the fabric adapter still takes one target per fabric arm part, so a two-arm
fabric is not driven.

Registers (in order): ``action_mapping``, ``last_actions``, ``fabric``, ``palm_pose``,
``fabric_targets``. The action mapping follows the
profile's ``action_mode``: absolute palm-pose + hand-PCA targets (``pose_pca``),
absolute palm-pose + hand-joint targets (``pose``), or
relative joint targets off the fabric's own state (``cspace``); any other mode is a
construction error. The palm pose follows the mode too: under ``pose_pca`` or ``pose`` it is the
measured FK palm position ++ the commanded palm orientation (``PalmPoseNode``); under
``cspace`` no commanded palm orientation exists, so it is the measured FK palm position
++ the measured orientation of the fabric's palm control frame as Euler ZYX
(``PalmPoseFromFKNode``; the frame is read from the fabric's robot config by
``fabric_palm_control_frame``) — the convention the fabric's own palm pose and the
pose_pca targets use, so the two modes' ``palm_pose`` agree. The fabric state Feedbacks are
created and connected here.
"""

from __future__ import annotations

import importlib.resources
from typing import TYPE_CHECKING

import torch
import yaml
from dex_tensors.engine import Feedback

from dextrah.nodes.fabric import (
    FabricNodeCfg,
    FabricTargetsNodeCfg,
    global_fabric_timing,
)
from dextrah.nodes.kinematics import PalmPoseFromFKNodeCfg, PalmPoseNodeCfg
from dextrah.nodes.reposing import RelativeArmAbsoluteHandActionMappingNodeCfg
from dextrah.program.contract import arm_output

from .nodes.actions import (
    LastActionsNodeCfg,
    PoseActionTargetsNodeCfg,
    RelativeActionTargetsNodeCfg,
)

if TYPE_CHECKING:
    from dex_tensors.engine import ExternalInput, NodeCfg

    from dextrah.fabric.world import CameraCollisionSpecs
    from dextrah.robots.base import ActionLayout, ArmConfig, RobotProfile

    from .nodes.adr import ADRValueProviderNode
    from .robot_rig import SceneSources
    from .robot_sensing import RobotSensing


def fabric_palm_control_frame(robot_config: str) -> str:
    """The URDF link whose rotation the fabric's palm pose is expressed in: the first
    ``palm_control_point_frames`` entry of the robot config's single arm part (the
    GlobalFabric builds its palm rotation from that frame's axis points). Read from the
    fabrics-sim yaml the fabric itself consumes, so the name has one source."""
    config_path = (
        importlib.resources.files("fabrics_sim") / "robot_configs" / (robot_config + ".yaml")
    )
    with open(str(config_path)) as f:
        arms = [bp for bp in yaml.safe_load(f)["robot"]["body_parts"] if bp["type"] == "arm"]
    if len(arms) != 1:
        raise ValueError(
            f"fabric_palm_control_frame: robot config {robot_config!r} declares {len(arms)} arm "
            f"parts; the palm pose is one arm's"
        )
    frames = arms[0].get("palm_control_point_frames") or []
    if not frames:
        raise ValueError(
            f"fabric_palm_control_frame: robot config {robot_config!r} arm {arms[0]['name']!r} "
            f"declares no palm_control_point_frames"
        )
    return frames[0]


def cspace_arm(profile: RobotProfile, arm: int) -> ArmConfig:
    """The config of ``arm``, the arm a cspace action chain drives. The cspace mappings act
    on the whole joint vector, split at the arm's ``num_arm_joints`` into the arm and then
    its hand, so a robot whose joints are not exactly that arm and its hand is a
    construction error."""
    arm_cfg = profile.get_arm_config(arm)
    first, _, end = arm_cfg.joint_range
    if first != 0 or end != profile.num_joints:
        raise ValueError(
            f"arm {arm_cfg.name!r} spans joints {first}:{end} of {profile.cfg.name!r}'s "
            f"{profile.num_joints}; a cspace action chain drives a robot whose joints are "
            f"exactly one arm and its hand"
        )
    return arm_cfg


class ActionFabric:
    """Policy actions → fabric targets, with the fabric integrating in-graph.

    Args:
        profile: the robot profile (action mode, the sensed arm's config, joint limits);
            under ``cspace`` its joints must be exactly that arm and its hand, else a
            construction error.
        action_layout: the profile's action layout (pose / PCA limits).
        device: the torch device the limit tensors live on.
        policy_actions: the policy-action external.
        home_target: the arm cspace home-target external (the fabric's home attractor).
        scene: the program's scene (table transforms, env origins).
        sensing: the robot sensing (noisy q seeds the fabric and feeds the cspace palm FK;
            the FK palm position).
        adr: the curriculum's value provider (fabric gains, speed scales, velocity factor).
        hand_pca_eigenvectors / hand_pca_offset: the hand's PCA basis (cell facts); None
            under ``pose``, which refuses a basis.
        palm_body_name: the cell's palm FK body; its index in the profile's primary FK
            list picks the palm point of the FK output (``palm_pose``).
        camera_collisions: fabric collision specs around the camera mounts, or None.
        eager: run the fabric substep loop raw (no CUDA-graph self-capture).
        robot_config: the fabric's robot config name.
        world_name: the fabric world.
        policy_period: the task's policy period (``sim.dt * decimation``), from which
            the fabric's curve-clock timing derives (``global_fabric_timing``).
        max_delta: the relative action mapping's per-step joint delta, required under
            ``cspace`` and read by no pose mode.
        hand_absolute: cspace only — the hand half of the action is an absolute joint
            target lerped into the hand's limits, the arm half stays relative; refused under
            `pose_pca` and `pose`, whose arm half is already an absolute palm pose.
        action_mapping_cfg: replaces the pose modes' default mapping cfg
            (`PoseActionTargetsNodeCfg`) and is refused under `cspace`. Its node keeps the name
            `action_mapping` and is made with the default's wiring: `action, arm_lower,
            arm_upper, hand_lower, hand_upper` (the limits as tensors). The chain reads its
            `arm_target`, the 6-D XYZ+EulerZYX palm pose target, and its `hand_target`.
    """

    def __init__(
        self,
        *,
        profile: RobotProfile,
        action_layout: ActionLayout,
        device: str,
        policy_actions: ExternalInput,
        home_target: ExternalInput,
        scene: SceneSources,
        sensing: RobotSensing,
        adr: ADRValueProviderNode,
        hand_pca_eigenvectors: list[list[float]] | None,
        hand_pca_offset: list[tuple[int, float]] | None,
        palm_body_name: str,
        camera_collisions: CameraCollisionSpecs | None,
        eager: bool,
        robot_config: str,
        world_name: str,
        policy_period: float,
        max_delta: float | None = None,
        hand_absolute: bool = False,
        action_mapping_cfg: NodeCfg | None = None,
    ) -> None:
        self.fabric_q = Feedback()
        arm_cfg = profile.get_arm_config(sensing.arm)
        action_mode = profile.cfg.action_mode
        if hand_absolute and action_mode != "cspace":
            raise ValueError(
                f"hand_absolute is a cspace mapping (relative arm, absolute hand joints); "
                f"action_mode {action_mode!r} has no relative arm half"
            )
        if action_mapping_cfg is not None and action_mode == "cspace":
            raise ValueError(
                "action_mapping_cfg replaces a pose mode's default mapping: action_mode 'cspace' takes none"
            )
        if action_mode in ("pose_pca", "pose"):
            # the layout lists the active arms alone: the one active arm is its first
            arm_layout = action_layout.get_arm_layout(0)
            hand_kind = "PCA" if action_mode == "pose_pca" else "hand joint"
            if not (arm_layout.arm_limits and arm_layout.hand_limits):
                raise ValueError(f"{action_mode} requires pose/{hand_kind} limits on the profile")
            if action_mode == "pose" and (
                hand_pca_eigenvectors is not None or hand_pca_offset is not None
            ):
                # the adapter expands PCA targets under pose_pca alone: a basis would be inert
                raise ValueError(
                    "pose maps the hand half to absolute joint targets: pass no hand PCA basis"
                )
            pose_lower, pose_upper = (
                torch.tensor(v, dtype=torch.float32, device=device) for v in arm_layout.arm_limits
            )
            hand_lower, hand_upper = (
                torch.tensor(v, dtype=torch.float32, device=device) for v in arm_layout.hand_limits
            )
            mapping_cfg = (
                PoseActionTargetsNodeCfg() if action_mapping_cfg is None else action_mapping_cfg
            )
            self.action_mapping = mapping_cfg.make(
                action=policy_actions,
                arm_lower=pose_lower,
                arm_upper=pose_upper,
                hand_lower=hand_lower,
                hand_upper=hand_upper,
            )
        elif action_mode == "cspace":
            if max_delta is None:
                raise ValueError(
                    "action_mode 'cspace' needs max_delta, the relative mapping's per-step delta"
                )
            lower, upper = (
                torch.as_tensor(v, dtype=torch.float32, device=device)
                for v in profile.joint_position_limits
            )
            mapping = (
                RelativeArmAbsoluteHandActionMappingNodeCfg
                if hand_absolute
                else RelativeActionTargetsNodeCfg
            )
            self.action_mapping = mapping(
                max_delta=max_delta, num_arm_joints=cspace_arm(profile, sensing.arm).num_arm_joints
            ).make(action=policy_actions, prev_q=self.fabric_q, lower=lower, upper=upper)
        else:
            # a typo'd mode must not silently train relative-cspace
            raise ValueError(
                f"unknown action_mode {action_mode!r}: the action chain supports 'pose_pca', 'pose' and 'cspace'"
            )
        self.last_actions = LastActionsNodeCfg().make(action=policy_actions)
        timing = global_fabric_timing(policy_period)
        self.fabric = FabricNodeCfg(
            robot_config=robot_config,
            **timing,
            world_name=world_name,
            camera_collisions=camera_collisions,
            hand_pca_eigenvectors=hand_pca_eigenvectors,
            hand_pca_offset=hand_pca_offset,
            eager=eager,
        ).make(
            arm_targets=[self.action_mapping.arm_target],
            hand_targets=[self.action_mapping.hand_target],
            arm_home_targets=[home_target],
            damping=adr.fabric_params_damping_gain,
            arm_speed_scale=adr.fabric_params_arm_speed_scale,
            hand_speed_scale=adr.fabric_params_hand_speed_scale,
            seed_from=sensing.noise_q.out,
            table_transforms=scene.table.table_transforms,
            env_origins=scene.articulation.env_origins,
        )
        primary = arm_cfg.fk_body_names["primary"]
        if palm_body_name not in primary:
            raise ValueError(
                f"ActionFabric: palm_body_name={palm_body_name!r} is not one of the profile's "
                f"primary FK bodies {primary}"
            )
        palm_index = primary.index(palm_body_name)
        palm_fk_pos = arm_output(sensing.fk_palm, sensing.arm, "pos")
        if action_mode in ("pose_pca", "pose"):
            self.palm_pose = PalmPoseNodeCfg(palm_index=palm_index).make(
                fk_pos=palm_fk_pos, arm_target=self.action_mapping.arm_target
            )
        elif action_mode == "cspace":
            # no commanded palm orientation exists: publish the measured one, in the frame
            # the fabric's palm pose is expressed in
            self.palm_pose = PalmPoseFromFKNodeCfg(
                palm_index=palm_index, control_frame=fabric_palm_control_frame(robot_config)
            ).make(fk_pos=palm_fk_pos, joint_pos=sensing.noise_q.out)
        else:
            raise ValueError(
                f"unknown action_mode {action_mode!r}: the palm pose supports 'pose_pca', 'pose' and 'cspace'"
            )
        self.fabric_q.connect(self.fabric.fabric_q)
        self.fabric_targets = FabricTargetsNodeCfg(time_dilation=timing["time_dilation"]).make(
            fabric_q=self.fabric.fabric_q,
            fabric_qd=self.fabric.fabric_qd,
            vel_factor=adr.pd_targets_velocity_target_factor,
        )

    def step(self) -> None:
        """The pre-physics progression: a_t into the action memory, then THE fabric
        integration off this cycle's action. The caller writes the targets to the
        articulation afterwards."""
        self.last_actions.step()
        self.fabric.step()
