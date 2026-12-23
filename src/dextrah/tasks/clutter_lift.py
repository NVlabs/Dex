"""Lift from clutter: pick the target object among several and hold it at a goal above the
table.

The teacher reads every object's state, target first. The robot, its sensing, the fabric
action chain, the curriculum and the success chain are the lift's shared parts; the scene's
object source, the goal and the object observations are this task's.

``InstructedClutterLiftTask`` is what the tasks that see the scene through a camera share:
the instruction that names the target, the scene's look and the deployment plan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import torch
from dex_tensors import engine
from dex_tensors.engine import Tick

from dextrah.assets.object_nouns import OBJECT_NOUNS_FILE, instruction_vocabulary, load_object_nouns
from dextrah.envs.program_env_cfg import OBJECT_ASSET
from dextrah.fabric.world import load_fabric_table_geometry
from dextrah.nodes.camera_rig import resolve_camera_rig
from dextrah.nodes.clutter import (
    ClutterStateNodeCfg,
    TableRelativeGoalNodeCfg,
    TargetMeshDistanceNodeCfg,
    check_placement_region,
    finite_mean,
    table_reach_region,
)
from dextrah.nodes.kinematics import ConstantsNodeCfg
from dextrah.nodes.language import InstructionCodeNodeCfg, LanguageInstructionNodeCfg
from dextrah.nodes.scene.clutter_objects import ClutterObjectSourceNodeCfg
from dextrah.nodes.scene.sim_io import scene_renderer_type
from dextrah.nodes.scene.table import TableSourceNodeCfg
from dextrah.nodes.scene.visual_randomization import VisualRandomizationNodeCfg
from dextrah.program.bases import Info
from dextrah.program.contract import (
    AUX,
    NODE,
    PORT,
    PROCESS,
    arm_output,
    arm_port,
    image_port,
    raw_image_port,
)
from dextrah.program.deploy import NO_DEPLOY, Commanded, Frozen, Process, validate_deployment
from dextrah.program.obs_layout import check_observation_annealing
from dextrah.program.registry import register_program_builder
from dextrah.robots import robot_cell
from dextrah.robots.base import create_action_layout
from dextrah.robots.cell import active_arm, active_hand, table_world

from .action_fabric import ActionFabric
from .curriculum import Curriculum
from .deploy_plan import deployment_build, robot_fabric_process, robot_sim_complement
from .nodes.episode import SuccessStreakNodeCfg
from .nodes.params import WrenchNodeCfg
from .nodes.rewards import (
    ExpRewardNodeCfg,
    QuadPenaltyNodeCfg,
    RewardAggregatorNodeCfg,
    TrueObjectiveNodeCfg,
)
from .nodes.success import NonFiniteStateNodeCfg
from .observations.geometry import CenterGoalDistanceNodeCfg, Hand2ObjectObsNodeCfg
from .robot_rig import RobotRig
from .robot_sensing import RobotSensing
from .success_chain import SuccessChain
from .table_workspace import TableWorkspace, declared_table_pose

if TYPE_CHECKING:
    from dex_tensors.engine import Graph, Program, ProgressiveStatefulNode, Ref, TensorRef

    from dextrah.envs.dex_program_env import DexProgramEnv
    from dextrah.envs.program_env_cfg import ProgramEnvCfg
    from dextrah.nodes.frozen_vision_encoder import FoveatedEncoderNode, ImageEncoderNode
    from dextrah.nodes.scene.camera import CameraSourceNode
    from dextrah.program.deploy import ComplementProcess
    from dextrah.program.obs_layout import RoleObs
    from dextrah.sensors.camera import CameraRecord
    from dextrah.sensors.tactile import TactileRecord

CLUTTER_LIFT_PROGRAM = "clutter_lift"


def region_center(region: tuple[float, float]) -> float:
    """The midpoint of a (low, high) pair."""
    return 0.5 * (region[0] + region[1])


def nominal_table(profile_name: str) -> tuple[tuple[float, float], tuple[float, float, float]]:
    """The unjittered table of a robot's cell.

    Returns:
        Its centre's x and y [m] in the env frame, where the table source places it, and its
        half sizes [m] along its own x, y and z.
    """
    position, size = load_fabric_table_geometry(
        table_world(robot_cell(profile_name)).world_yaml_name
    )
    half = (float(size[0]) / 2.0, float(size[1]) / 2.0, float(size[2]) / 2.0)
    return (float(position[0]), float(position[1])), half


def clutter_region(
    cfg: ProgramEnvCfg, table_slack: float
) -> tuple[tuple[float, float], tuple[float, float]]:
    """The x and y ranges [m] of object centres, env frame, on a table whose every edge may
    have come in by ``table_slack`` [m] from its nominal place."""
    center, half = nominal_table(cfg.profile_cfg.name)
    return table_reach_region(
        tuple(cfg.clutter.reach_x),
        tuple(cfg.clutter.reach_y),
        center,
        half[:2],
        cfg.clutter.table_edge_margin,
        table_slack,
    )


def table_pose_slack(cfg: ProgramEnvCfg) -> float:
    """How far a table edge can come in from its nominal place [m]: the translation jitter
    plus the swing of the table's farthest corner under the yaw jitter."""
    _, half = nominal_table(cfg.profile_cfg.name)
    return cfg.table.max_trans + math.hypot(half[0], half[1]) * math.sin(cfg.table.max_z_rotation)


class ClutterLiftScene:
    """The task's scene sources. Registers (in order): ``ground``, ``lighting``,
    ``articulation`` (the shared ``RobotRig``), then ``table``, ``obj``."""

    def __init__(
        self, env: DexProgramEnv, *, tick: Tick, curriculum: Curriculum, ground_visible: bool
    ) -> None:
        cfg = env.cfg
        rig = table_world(robot_cell(env.profile.cfg.name))
        robot_rig = RobotRig(
            env,
            tick=tick,
            adr=curriculum.adr,
            reset_robots_on_first_only=cfg.reset_robots_on_first_only,
            robot_cfg=cfg.robot_cfg,
            renderer_type=scene_renderer_type(cfg),
            joint_rand_lower=cfg.joint_reset.lower,
            joint_rand_upper=cfg.joint_reset.upper,
            dome_light_per_env=cfg.dome_light_per_env,
            ground_visible=ground_visible,
        )
        self.ground, self.lighting, self.articulation = (
            robot_rig.ground,
            robot_rig.lighting,
            robot_rig.articulation,
        )
        _, table_half = nominal_table(env.profile.cfg.name)
        clutter = cfg.clutter
        # The objects must fit on the part of the reach rectangle every table pose leaves.
        check_placement_region(
            *clutter_region(cfg, table_pose_slack(cfg)),
            clutter.num_objects,
            clutter.min_separation,
        )
        # The table registers first: the objects are placed on its pose at their reset.
        self.table = TableSourceNodeCfg(
            world_yaml_name=rig.world_yaml_name,
            table_usd=rig.table_usd,
            max_trans=cfg.table.max_trans,
            max_z_rotation=cfg.table.max_z_rotation,
            declared_pose=declared_table_pose(cfg),
        ).make(env)
        self.obj = ClutterObjectSourceNodeCfg(
            entity_name=OBJECT_ASSET,
            num_objects=clutter.num_objects,
            seed=cfg.seed,
            color=tuple(clutter.color),
            reach_x=tuple(clutter.reach_x),
            reach_y=tuple(clutter.reach_y),
            table_edge_margin=clutter.table_edge_margin,
            table_half_extents=table_half,
            min_separation=clutter.min_separation,
            density=clutter.density,
        ).make(
            env,
            refresh_on=tick.tick,
            spawn_rotation=curriculum.adr.object_spawn_rotation,
            table_transforms=self.table.table_transforms,
        )


class ClutterLiftTask:
    """Register the clutter lift inside an engine build block and expose its five env hooks.

    The observation hook emits each of ``ROLES`` as its layout names it in ``obs``: every name
    is looked up in ``observation_channels``.
    """

    deployment_plan = NO_DEPLOY
    deployment_regions = None
    ROLES: tuple[str, ...] = ("policy", "critic")
    # A task that renders runs the fabric eagerly: the fabric's own CUDA graph capture
    # conflicts with a live renderer.
    RENDERS = False

    def __init__(self, env: DexProgramEnv, obs: RoleObs) -> None:
        cfg, profile = env.cfg, env.profile
        hand = active_hand(profile.cfg)
        if hand.pca is None:
            raise ValueError("ClutterLiftTask requires the active hand to declare a PCA basis")
        rig = table_world(robot_cell(profile.cfg.name))
        self.profile = profile
        self.world_yaml_name = rig.world_yaml_name
        robot_base = profile.cfg.robot_base_pos
        robot_base_z = float(robot_base[2])
        self._decimation = cfg.decimation
        check_observation_annealing(cfg.adr_custom_cfg_dict)
        arm_index = active_arm(profile.cfg)
        arm = profile.get_arm_config(arm_index)
        layout = create_action_layout(profile)
        num_envs = cfg.scene.num_envs
        self.policy_actions = engine.external(
            "policy_actions", shape=(num_envs, layout.total_dim + cfg.non_robot_action_dim())
        )
        robot_actions = self.robot_actions(layout.total_dim)
        self.home_target = engine.external("home_target", shape=(num_envs, arm.num_arm_joints))
        self.sim_tick = Tick()

        # The curriculum advances as soon as the population holds success for a few steps,
        # not once per several episodes: picking from clutter is learnt level by level, and
        # waiting out episodes at a level the policy has mastered teaches it nothing.
        sustained_success = engine.Feedback()
        curriculum = Curriculum(
            env,
            tick=self.sim_tick,
            adr_custom_cfg_dict=cfg.adr_custom_cfg_dict,
            num_adr_increments=cfg.num_adr_increments,
            static_params_dict=cfg.static_params_dict,
            log_linear_paths=("fabric_params",),
            sustained_success=sustained_success,
        )
        self.adr = curriculum.adr
        adr, static, noise_params = self.adr, curriculum.static, curriculum.noise_params
        # A task that renders sees its dome light where the ground would be, on every
        # renderer.
        scene = ClutterLiftScene(
            env, tick=self.sim_tick, curriculum=curriculum, ground_visible=not self.RENDERS
        )
        self.articulation, self.obj, self.table = scene.articulation, scene.obj, scene.table
        self.constants = ConstantsNodeCfg().make()
        self.sensing = sensing = RobotSensing(
            scene=scene,
            curriculum=curriculum,
            constants=self.constants,
            profile=profile,
            arm=arm_index,
            robot_height=robot_base_z,
            object_rot_noise_mode=cfg.object_rot_noise_mode,
            fk_point_offsets=hand.fk_point_offsets,
        )
        self.noise_q, self.fk_noisy = sensing.noise_q, sensing.fk_noisy
        self.object_state = sensing.object_state
        self.proprio_clean = sensing.proprio_clean
        self.nominal_delta_clean = sensing.nominal_delta_clean
        self.nominal_delta_noisy = sensing.nominal_delta_noisy

        region_x, region_y = clutter_region(cfg, 0.0)
        (table_x_center, table_y_center), _ = nominal_table(profile.cfg.name)
        # The goal is held over the middle of the clutter, which the node takes in the robot
        # base frame.
        self.goal = TableRelativeGoalNodeCfg(
            x_center=region_center(region_x) - float(robot_base[0]),
            y_center=region_center(region_y) - float(robot_base[1]),
            table_x_center=table_x_center,
            table_y_center=table_y_center,
            height_above_table=cfg.goal.height_above_table,
            robot_height=robot_base_z,
        ).make(
            env,
            table_transforms=self.table.table_transforms,
            table_half_extents=self.table.table_half_extents,
            env_origins=self.articulation.env_origins,
        )
        self.clutter_state = ClutterStateNodeCfg(robot_height=robot_base_z).make(
            env,
            all_object_root_pos=self.obj.all_object_root_pos,
            all_object_root_quat=self.obj.all_object_root_quat,
            all_object_root_vel=self.obj.all_object_root_vel,
            target_object_index=self.obj.target_object_index,
            env_origins=self.articulation.env_origins,
            pos_noise_bias=noise_params.object_pos_noise_bias,
            pos_noise_width=noise_params.object_pos_noise_width,
            rot_noise_bias=noise_params.object_rot_noise_bias,
            rot_noise_width=noise_params.object_rot_noise_width,
        )
        object_goal_distance = CenterGoalDistanceNodeCfg().make(
            object_pos=self.object_state.object_pos, object_goal=self.goal.object_goal
        )
        hand2obj_dist = TargetMeshDistanceNodeCfg(max_depth=2.0, robot_height=robot_base_z).make(
            env,
            fk_all_pos=arm_output(sensing.fk_clean, sensing.arm, "all_pos"),
            all_object_root_pos=self.obj.all_object_root_pos,
            all_object_root_quat=self.obj.all_object_root_quat,
            target_object_index=self.obj.target_object_index,
            env_origins=self.articulation.env_origins,
            object_source=self.obj,
        )
        # The channel keeps the primary bodies, which lead the FK bodies and so the columns.
        self.hand2object_obs = Hand2ObjectObsNodeCfg(
            num_points_per_arm=len(arm.fk_body_names["primary"])
        ).make(per_arm_dists=[hand2obj_dist.dists])
        self.wrench = WrenchNodeCfg(dist_threshold=0.3, trigger_every=60).make(
            env,
            object_pos=self.object_state.object_pos,
            per_arm_fk=[arm_output(sensing.fk_clean, sensing.arm, "pos")],
            object_mass=self.obj.object_mass,
            episode_step_count=curriculum.episode.episode_step_count,
            max_linear_accel=adr.object_wrench_max_linear_accel,
        )
        step_dt = cfg.sim.dt * cfg.decimation
        self.camera_rig = resolve_camera_rig(
            profile.cfg.name,
            cfg.cameras,
            fabric_camera_mounts=cfg.fabric_camera_mounts,
            renderer_cfg=cfg.renderer_cfg,
        )
        self.control = ActionFabric(
            profile=profile,
            action_layout=layout,
            device=cfg.sim.device,
            policy_actions=robot_actions,
            home_target=self.home_target,
            scene=scene,
            sensing=sensing,
            adr=adr,
            hand_pca_eigenvectors=hand.pca.eigenvectors,
            hand_pca_offset=hand.pca.offset,
            palm_body_name=hand.palm_body,
            camera_collisions=self.camera_rig.collision_specs,
            eager=self.RENDERS,
            robot_config=profile.cfg.name,
            world_name=rig.world_yaml_name,
            policy_period=step_dt,
            max_delta=0.1,
        )
        self.last_actions, self.fabric = self.control.last_actions, self.control.fabric
        self.fabric_targets = self.control.fabric_targets
        reach_x, reach_y = cfg.clutter.reach_x, cfg.clutter.reach_y
        workspace = TableWorkspace.from_world(
            rig.world_yaml_name,
            table_max_trans=cfg.table.max_trans,
            table_max_z_rotation=cfg.table.max_z_rotation,
            # Objects spawn nowhere outside the reach rectangle, wherever the table lies.
            spawn_center_xy=(region_center(reach_x), region_center(reach_y)),
            left_right_offset=0.0,
            active_arms=profile.active_arms,
            spawn_widths_xy=(reach_x[1] - reach_x[0], reach_y[1] - reach_y[0]),
        )
        declared = declared_table_pose(cfg)
        if declared is not None:
            workspace = workspace.at_declared_pose(declared, robot_base_z=robot_base_z)
        # A world whose solver diverged stays non-finite until its env resets, and a reset
        # brings it back, so its episode ends, with no reward for the step. The robot's
        # joints and every object's pose and velocity: one solve couples them, and each
        # feeds an observation.
        self.non_finite_world = NonFiniteStateNodeCfg().make(
            states=[
                self.articulation.joint_pos,
                self.articulation.joint_vel,
                self.obj.all_object_root_pos,
                self.obj.all_object_root_quat,
                self.obj.all_object_root_vel,
            ],
            name=NODE.NON_FINITE_WORLD,
        )
        self.success = SuccessChain(
            error=object_goal_distance.object_to_goal_error,
            tolerance=cfg.goal.tolerance,
            object_pos=self.object_state.object_pos,
            workspace=workspace,
            step_dt=step_dt,
            success_timeout=2.0,
            truncate_on_success=bool(cfg.truncate_episodes_on_success),
            episode_timeout=curriculum.episode.episode_timeout,
            mean_success=curriculum.mean_success,
            non_finite=self.non_finite_world.non_finite,
        )
        self.in_success, self.terminations = self.success.in_success, self.success.terminations
        self.success_streak = SuccessStreakNodeCfg(
            threshold=cfg.success_for_adr,
            steps=cfg.min_steps_for_dr_change,
            num_adr_increments=cfg.num_adr_increments,
            advancement=cfg.enable_adr and cfg.enable_adr_advancement,
        ).make(
            in_region=self.in_success.in_success_region,
            adr_level=curriculum.adr_stepper.adr_level,
        )
        sustained_success.connect(self.success_streak.sustained)
        self.object_to_goal_reward = ExpRewardNodeCfg().make(
            error=object_goal_distance.object_to_goal_error,
            weight=static.object_to_goal_weight,
            sharpness=adr.reward_weights_object_to_goal_sharpness,
        )
        self.lift_reward = ExpRewardNodeCfg().make(
            error=object_goal_distance.object_vertical_error,
            weight=adr.reward_weights_lift_weight,
            sharpness=static.lift_sharpness,
        )
        self.hand_to_object_reward = ExpRewardNodeCfg(reduce="max").make(
            error=hand2obj_dist.dists,
            weight=static.hand_to_object_weight,
            sharpness=static.hand_to_object_sharpness,
        )
        gate_min_dist = cfg.finger_curl_gate.min_dist
        self.finger_curl_penalty = QuadPenaltyNodeCfg(
            hand_slice=(arm.hand_joint_slice.start, arm.hand_joint_slice.stop),
            target_q=hand.idle_q,
            gate_min_dist=gate_min_dist,
        ).make(
            env,
            joint_pos=self.articulation.joint_pos,
            weight=adr.reward_weights_finger_curl_reg,
            gate_dists=None if gate_min_dist is None else hand2obj_dist.dists,
        )
        self.reward_agg = RewardAggregatorNodeCfg().make(
            terms=[
                self.object_to_goal_reward.out,
                self.lift_reward.out,
                self.hand_to_object_reward.out,
                self.finger_curl_penalty.out,
            ],
            non_finite=self.non_finite_world.non_finite,
        )
        self.true_objective = TrueObjectiveNodeCfg(
            max_adr_level=float(cfg.num_adr_increments - 1)
        ).make(
            adr_level=curriculum.adr_stepper.adr_level,
            in_success_region=self.in_success.in_success_region,
            total_reward=self.reward_agg.total_reward,
        )
        self.obs = obs

    def robot_actions(self, robot_action_dim: int) -> Ref:
        """The part of ``policy_actions`` that drives the robot: here, all of it.

        Args:
            robot_action_dim: The width of the robot's action layout.
        """
        return self.policy_actions

    def pre_physics_step(self, actions: torch.Tensor) -> None:
        self.policy_actions.set(actions)
        self.control.step()
        self.articulation.set_joint_targets(
            self.fabric_targets.joint_pos_target, self.fabric_targets.joint_vel_target
        )

    def apply_action(self) -> None:
        self.wrench.step()
        self.obj.apply_wrench(self.wrench.wrench_force, self.wrench.wrench_torque)
        # Leave sources dirty for the post-physics observation and reward waves.
        self.sim_tick.step()

    def get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.success.step()
        self.success_streak.step()
        terminated = self.terminations.terminated
        # Sustained success ends every episode at once, and that reset of every env is
        # where the curriculum advances.
        truncated = self.terminations.truncated | (self.success_streak.sustained & ~terminated)
        return terminated, truncated

    def get_rewards(self) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        extras = {
            "adr_num_increments": self.adr.adr_num_increments.float().mean(),
            "in_success_region": self.in_success.in_success_region.float().mean(),
            # A diverged world's terms are not numbers: the means skip them.
            "object_to_goal_reward": finite_mean(self.object_to_goal_reward.out),
            "lift_reward": finite_mean(self.lift_reward.out),
            "hand_to_object_reward": finite_mean(self.hand_to_object_reward.out),
            "finger_curl_penalty": finite_mean(self.finger_curl_penalty.out),
            "true_objective_mean": self.true_objective.true_objective_mean.clone(),
            "true_objective": self.true_objective.true_objective.clone(),
            # The share of envs whose world diverged this step.
            "non_finite_share": self.non_finite_world.non_finite.float().mean(),
        }
        return self.reward_agg.total_reward, extras

    def observation_channels(self) -> dict[str, tuple[object, str]]:
        """Every channel a clutter lift layout may name, as the ``(node, output)`` the hook
        reads."""
        arm = active_arm(self.profile.cfg)
        return {
            "joint_pos_noisy": (self.noise_q, "out"),
            arm_port(arm, "fk_pos_noisy"): (self.fk_noisy, arm_port(arm, "pos")),
            "clutter_object_states_noisy": (self.clutter_state, "clutter_object_states_noisy"),
            "object_goal": (self.goal, "object_goal"),
            "hand2object": (self.hand2object_obs, "out"),
            "last_actions": (self.last_actions, "last_actions"),
            "fabric_q": (self.fabric, "fabric_q"),
            "nominal_delta_noisy": (self.nominal_delta_noisy, "out"),
            "proprio": (self.proprio_clean, "out"),
            "measured_joint_torque": (self.articulation, "measured_joint_torque"),
            "clutter_object_states": (self.clutter_state, "clutter_object_states"),
            "nominal_delta": (self.nominal_delta_clean, "out"),
        }

    @cached_property
    def _obs_reads(self) -> dict[str, tuple[tuple[str, object, str], ...]]:
        """Per role in ``ROLES``, its layout's ``(name, node, output)`` reads in layout order."""
        channels = self.observation_channels()
        reads = {}
        for role in self.ROLES:
            layout = self.obs.roles.get(role)
            if layout is None:
                continue
            unknown = [name for name in layout.names if name not in channels]
            if unknown:
                raise ValueError(
                    f"layout {layout.name!r} (role {role!r}) names {unknown}, which "
                    f"{type(self).__name__} does not emit; its channels: {sorted(channels)}"
                )
            reads[role] = tuple((name, *channels[name]) for name in layout.names)
        return reads

    def get_observations(
        self,
    ) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, torch.Tensor]]:
        return {
            role: {name: getattr(node, output) for name, node, output in reads}
            for role, reads in self._obs_reads.items()
        }, {"object_pos": self.object_state.object_pos}

    def expected_steps(self) -> dict[ProgressiveStatefulNode, int]:
        return {self.sim_tick: self._decimation, self.wrench: self._decimation}

    def program(self, g: Graph) -> Program:
        if self.deployment_plan and not g.is_deploy_build:
            self.deployment_regions = validate_deployment(g, self.deployment_plan)
        program = g.program(
            pre_physics_step=self.pre_physics_step,
            apply_action=self.apply_action,
            get_dones=self.get_dones,
            get_rewards=self.get_rewards,
            get_observations=self.get_observations,
            expected_steps=self.expected_steps(),
            deployment=self.deployment_plan,
            regions=self.deployment_regions,
        )
        self.obs.check(program.observation_refs())
        return program


@dataclass(frozen=True)
class CameraView:
    """What an instructed clutter lift's policy sees the scene through."""

    # The source that renders the scene, which the visual randomization writes textures through.
    camera: CameraSourceNode
    raw_image: Ref  # the frames the policy process takes, (num_envs, H, W, 3) uint8
    record: CameraRecord  # the camera stream those frames are, for the deployment plan
    # The image the encoder reads, (num_envs, H, W, 3) uint8, and its name in the aux images.
    image_name: str
    image: TensorRef
    # The frozen encoder of that image: its ``vision_tokens`` are (num_envs, T, D).
    encoder: FoveatedEncoderNode | ImageEncoderNode


class InstructedClutterLiftTask(ClutterLiftTask):
    """The clutter lift a policy does from a camera's image, told which object to pick.

    The policy observes a frozen encoder's tokens of its camera's image and the instruction's
    place in the task's vocabulary in place of the objects' states. A task states its camera and
    encoder (``build_view``); the scene's look, the instruction, the deployment plan and the
    observation channels are shared.

    The task deploys on the sim plant: its policy process takes the camera's image and the
    episode's instruction, beside the standard robot's fabric process. The sim keeps the
    camera and the node that draws the instruction.
    """

    RENDERS = True

    def __init__(self, env: DexProgramEnv, obs: RoleObs) -> None:
        super().__init__(env, obs)
        cfg = env.cfg
        self.view = self.build_view(env)
        # Each episode re-draws the table's material and, where the renderer can, the
        # robot's. The rig's dome light is the background (the one every env shares, or each
        # env's own with ``dome_light_per_env``), and its HDR texture (at
        # ``dome_light_texture_width_px``), turn and intensity are re-drawn too. The objects
        # keep the clutter's colour.
        renderer_type = scene_renderer_type(cfg)
        rig = table_world(robot_cell(env.profile.cfg.name))
        visual_randomization = VisualRandomizationNodeCfg(
            renderer_type=renderer_type,
            robot_shader_subpaths=rig.robot_shader_subpaths,
            table_shader_subpath=rig.table_shader_subpath,
            allow_partial_newton=cfg.visual_dr.allow_partial_newton,
            texture_curriculum_full_from_start=cfg.visual_dr.texture_curriculum_full_from_start,
            num_adr_increments=cfg.num_adr_increments,
            randomize_dome_light=True,
            dome_light_per_env=cfg.dome_light_per_env,
            dome_light_texture_width_px=cfg.dome_light_texture_width_px,
            randomize_sphere_light=False,
            randomize_object_materials=False,
        )
        visual_randomization.validate_renderer(renderer_type, node_name="visual_randomization")
        self.visual_randomization = visual_randomization.make(
            env, adr_increments=self.adr.adr_num_increments, camera=self.view.camera
        )
        self.instruction = LanguageInstructionNodeCfg().make(
            env, target_object_index=self.obj.target_object_index, object_source=self.obj
        )
        self.instruction_code = InstructionCodeNodeCfg().make(
            instruction_index=self.instruction.instruction_index
        )
        # What the standard robot's fabric process reads off a task.
        self.action_mapping, self.palm_pose = self.control.action_mapping, self.control.palm_pose

    def build_view(self, env: DexProgramEnv) -> CameraView:
        """Register the task's camera, the frozen encoder of its image (named
        ``NODE.FROZEN_VISION_ENCODER``) and whatever else reads the camera. Called once the
        clutter lift's own nodes exist."""
        raise NotImplementedError

    def robot_plan(self) -> list[Process | ComplementProcess]:
        """The policy process, then the standard robot's fabric and sim processes. Read inside
        the build block, once the task has registered every node: the plan captures node refs."""
        record = self.view.record
        return [
            Process(
                PROCESS.POLICY,
                inputs=self.policy_inputs(),
                # the network reads the joints and the fabric readback as channels
                observed=(PORT.Q, PORT.FABRIC_Q),
                outputs=self.policy_outputs(),
                camera_records={raw_image_port(record["stream"]): record},
                tactile_record=self.tactile_record(),
            ),
            robot_fabric_process(self),
            robot_sim_complement(self),
        ]

    def tactile_record(self) -> TactileRecord | None:
        """The policy process's TacMap record: a task without touch streams none."""
        return None

    def policy_inputs(self) -> dict[str, Ref | Frozen | Commanded]:
        arm = self.sensing.arm
        return {
            # device: the robot's joints, the camera's image and the episode's instruction
            PORT.Q: self.noise_q.out,
            PORT.QD: self.sensing.noise_qd.out,
            raw_image_port(self.view.record["stream"]): self.view.raw_image,
            PORT.INSTRUCTION_INDEX: Commanded(
                self.instruction.instruction_index,
                choices=instruction_vocabulary(load_object_nouns(OBJECT_NOUNS_FILE)),
                stated_as=AUX.INSTRUCTION_VOCABULARY_DIGEST,
            ),
            # per-run constants (tiled identical rows): snapshot
            PORT.NOMINAL_Q: Frozen(arm_output(self.constants, arm, "nominal_joint_pos")),
            PORT.NOMINAL_FK: Frozen(arm_output(self.sensing.fk_nominal, arm, "nominal_pos")),
            # readback transport from the fabric process
            PORT.FABRIC_Q: self.fabric.fabric_q,
            # the policy network output (driver-side)
            PORT.POLICY_ACTIONS: self.policy_actions,
        }

    def policy_outputs(self) -> dict[str, Ref]:
        arm = active_arm(self.profile.cfg)
        return {
            # the network's inputs (driver-side reads)
            PORT.VISION_TOKENS: self.view.encoder.vision_tokens,
            PORT.INSTRUCTION_CODE: self.instruction_code.instruction_code,
            arm_port(arm, "fk_pos_noisy"): arm_output(self.fk_noisy, arm, "pos"),
            PORT.LAST_ACTIONS: self.last_actions.last_actions,
            PORT.NOMINAL_DELTA_NOISY: self.nominal_delta_noisy.out,
            # to the fabric process
            PORT.ARM_TARGET: self.action_mapping.arm_target,
            PORT.HAND_TARGET: self.action_mapping.hand_target,
        }

    def observation_channels(self) -> dict[str, tuple[object, str]]:
        return {
            **super().observation_channels(),
            "vision_tokens": (self.view.encoder, "vision_tokens"),
            "instruction_code": (self.instruction_code, "instruction_code"),
        }

    def get_observations(
        self,
    ) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, torch.Tensor]]:
        obs, extras = super().get_observations()
        image = self.view.image
        return obs, {
            **extras,
            AUX.INSTRUCTION_VOCABULARY_DIGEST: self.instruction.instruction_vocabulary_digest,
            # The camera renders only when the env asks for a frame, so reading its image here
            # on every control step costs no render.
            image_port(self.view.image_name): getattr(image.node, image.attr),
        }


@register_program_builder(CLUTTER_LIFT_PROGRAM)
def build_clutter_lift_program(env: DexProgramEnv, obs: RoleObs) -> Program:
    """Build the state teacher with the task's cell and role layouts."""
    cfg = env.cfg
    with engine.build(
        CLUTTER_LIFT_PROGRAM,
        profile=env.profile,
        info=Info(cfg.scene.num_envs, cfg.sim.device),
        deploy=deployment_build(cfg),
    ) as graph:
        task = ClutterLiftTask(env, obs)
    return task.program(graph)
