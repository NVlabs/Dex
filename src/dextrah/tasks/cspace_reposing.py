"""Reposing programs with ordered Dict observation channels.

The Kuka-Allegro and Rizon-Sharpa teachers manipulate a primitive object or an
FMB mesh peg toward a goal in the spawn footprint. ReposingSpec owns keypoint
or centre rewards, gravity annealing, contact gating and force penalties; the
indexed robot cell supplies the hand, collision world and table. Variants are
spec values, and the registered cfg supplies the spec and role layouts.

Each role selects channels from channel_widths() in layout order. Missing
channels and width mismatches fail at construction. Teacher tables contain no
noisy velocities, fabric velocities or accelerations, or zero hand forces;
the build requires observation annealing (0, 0).

TableWorkspace derives the out-of-bounds envelope from the table's worst-case
pose and the spawn footprint. Every ADR entry must have a reader. Gravity
updates at pre_physics_step from the value seeded at reset, and contact forces
clear on reset. The keypoint error uses a fixed cube of half extent 0.15 m
regardless of the primitive's shape and scale. The true_objective reward extra
is the objective used to rank reposing PBT members.

The peg-lift students expose policy and teacher roles without a critic. Their
TeacherRecord fixes the trained teacher's hand mode and policy layout.
Shared stereo, tactile, auxiliary-label and
deployment wiring lives in tasks/student_parts.py. Fabric runs eagerly when
the cfg declares cameras. Tactile sources target the mesh source's peg and
clear reset rows so labels cannot retain another episode.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from dex_tensors import engine
from dex_tensors.engine import Feedback, Tick

from dextrah.nodes.camera_rig import renders_rgb, resolve_camera_rig
from dextrah.nodes.contact import (
    ENV_PREFIX,
    ContactForcePenaltyNodeCfg,
    ContactForcesObsNodeCfg,
    ContactSensorSourceNodeCfg,
    fingertip_force_penalty_extras,
)
from dextrah.nodes.keypoint import (
    KeypointFlatNodeCfg,
    KeypointGoalDistanceNodeCfg,
    KeypointNodeCfg,
    PerEnvKeypointNodeCfg,
    PointcloudMeshNodeCfg,
)
from dextrah.nodes.kinematics import ConstantsNodeCfg
from dextrah.nodes.reposing import (
    ContactGatedReposingRewardNodeCfg,
    GravityAnnealNodeCfg,
    ResamplingGoalNodeCfg,
    goal_box,
)
from dextrah.nodes.scene.mesh_object import (
    MESH_OBJECT_PRIM_TEMPLATE,
    MeshObjectSourceNodeCfg,
)
from dextrah.nodes.scene.primitive_object import (
    PRIMITIVE_SHAPES,
    PrimitiveObjectSourceNodeCfg,
)
from dextrah.nodes.scene.sim_io import scene_renderer_type
from dextrah.nodes.scene.table import TableSourceNodeCfg
from dextrah.program.bases import Info
from dextrah.program.contract import arm_output, arm_port
from dextrah.program.deploy import NO_DEPLOY, validate_deployment
from dextrah.program.mesh_colliders import AuthoredMeshHull
from dextrah.program.obs_layout import (
    ACTION_DIM,
    OBSERVATION_ANNEALING,
    check_observation_annealing,
)
from dextrah.program.registry import register_program_builder
from dextrah.program.specs.reposing import REPOSING_STATIC, SPHERES_ONLY_SHAPES
from dextrah.robots import robot_cell
from dextrah.robots.base import create_action_layout
from dextrah.robots.cell import active_arm, active_hand, table_world

from .action_fabric import ActionFabric
from .curriculum import Curriculum
from .deploy_plan import deployment_build
from .nodes.params import WrenchNodeCfg
from .nodes.rewards import (
    ExpRewardNodeCfg,
    QuadPenaltyNodeCfg,
    RewardAggregatorNodeCfg,
    TrueObjectiveNodeCfg,
)
from .observations.geometry import CenterGoalDistanceNodeCfg, PointDistanceNodeCfg
from .robot_rig import RobotRig
from .robot_sensing import RobotSensing, noise_graph_suffix
from .student_parts import TactileStudent, VisionStudent
from .success_chain import SuccessChain
from .table_workspace import TableWorkspace, declared_table_pose, widest_spawn_width

if TYPE_CHECKING:
    from dex_tensors.engine import Graph, Program, ProgressiveStatefulNode, Ref

    from dextrah.envs.dex_program_env import DexProgramEnv
    from dextrah.envs.program_env_cfg import ProgramEnvCfg
    from dextrah.nodes.contact import ContactSensorSim
    from dextrah.nodes.scene.adr_stepper import ADRStepperSim
    from dextrah.nodes.scene.articulation import ArticulationSim
    from dextrah.nodes.scene.mesh_object import MeshObjectSim
    from dextrah.nodes.scene.table import TableSim
    from dextrah.program.obs_layout import ObsLayout, RoleObs
    from dextrah.program.specs.reposing import ReposingSpec, TeacherRecord
    from dextrah.robots.cell import RobotCellCfg, TableWorldCfg

    from .nodes.adr import ADRValueProviderNode


# Contact filter matched to the primitive source's spawn path by a test.
PRIMITIVE_OBJECT_CONTACT_PATH = "/World/envs/env_.*/object/reposing_obj"
# Number and sampling seed of object-local points exposed in pc_obs.
POINTCLOUD_NUM_POINTS = 64
POINTCLOUD_SEED = 42
# Force threshold in newtons for contact detection.
CONTACT_FORCE_THRESHOLD = 0.1
# The ADR level the true objective counts success at: the lift's.
MAX_ADR_LEVEL = 49.0
# Dwell in seconds before a success truncation.
SUCCESS_TIMEOUT_S = 2.0
# A single arm centres the object and table on the spawn centre, with no lateral offset.
SINGLE_ARM_OFFSET = 0.0
# Contact-gated rewards require these two curriculum ranges to remain zero.
_GATE_ZEROED = ("finger_curl_reg", "lift_weight")
# The peg-lift students' top-two label: two of the aux box's corners, in
# box_corner_offsets' order.
PEG_AUX_TOP2_CORNERS = (4, 6)


def reposing_graph_name(spec: ReposingSpec) -> str:
    """The graph name ``check_contract`` selects the node set by: ``reposing`` plus one
    suffix per optional block the spec builds, in a fixed order (the builders append a
    student's suffix, then ``noise_graph_suffix``)."""
    suffixes = (
        ("_center", spec.error.measure == "center"),
        ("_gravity_anneal", spec.gravity_anneal is not None),
        ("_contact_gated", spec.contact_gate is not None),
        ("_force_penalty", spec.fingertip_force_penalty is not None),
    )
    return "reposing" + "".join(suffix for suffix, built in suffixes if built)


@dataclass(frozen=True)
class ReposingSimIO:
    """The reposing's simulator dependencies, one per sim-touching source; None = the
    real sim. ``mesh_object`` is the FMB peg's mesh source's (the primitive source takes
    no sim_io)."""

    articulation: ArticulationSim | None = None
    table: TableSim | None = None
    mesh_object: MeshObjectSim | None = None
    adr: ADRStepperSim | None = None
    contact: ContactSensorSim | None = None


class ReposingScene:
    """The scene sources, in the lift's ``LiftScene`` order and under its node names: the shared
    ``RobotRig`` (ground, lighting, the articulation at the spec's start band), the spec's
    object and the table, plus the ``workspace`` the success chain's out-of-bounds box is
    derived from. ``LiftScene`` cannot carry the reposing object's shape set, point cloud,
    keypoints or peg USD, so the family composes its object and table itself."""

    def __init__(
        self,
        env: DexProgramEnv,
        *,
        spec: ReposingSpec,
        rig: TableWorldCfg,
        tick: Tick,
        adr: ADRValueProviderNode,
        sim_io: ReposingSimIO,
        robot_base_z: float,
    ) -> None:
        cfg = env.cfg
        spawn, start = spec.spawn, spec.start
        robot_rig = RobotRig(
            env,
            tick=tick,
            adr=adr,
            reset_robots_on_first_only=cfg.reset_robots_on_first_only,
            robot_cfg=cfg.robot_cfg,
            renderer_type=scene_renderer_type(cfg),
            joint_rand_lower=None if start.joint_pos_lower is None else list(start.joint_pos_lower),
            joint_rand_upper=None if start.joint_pos_upper is None else list(start.joint_pos_upper),
            ground_visible=not renders_rgb(cfg.cameras),
            sim_io=sim_io.articulation,
        )
        self.ground, self.lighting, self.articulation = (
            robot_rig.ground,
            robot_rig.lighting,
            robot_rig.articulation,
        )
        object_cfg = dict(
            object_scale_min=spawn.scale_min,
            object_scale_max=spawn.scale_max,
            pointcloud_num_points=POINTCLOUD_NUM_POINTS,
            pointcloud_seed=POINTCLOUD_SEED,
            keypoint_half_extent=spec.error.keypoint_half_extent_m,
        )
        object_wiring = dict(
            refresh_on=tick.tick,
            spawn_x_width=adr.object_spawn_x_width_spawn,
            spawn_y_width=adr.object_spawn_y_width_spawn,
            spawn_rotation=adr.object_spawn_rotation,
        )
        if spec.object.kind == "fmb_peg":
            # Apply spawn noise over the peg's base flip and enable contact reporting.
            peg = spec.object.peg_physics
            self.obj = MeshObjectSourceNodeCfg(
                usd_path=spec.object.fmb_peg_usd_path,
                usd_subprim_path="",
                newton_collider=AuthoredMeshHull(),
                objects_dir=None,  # the spec's peg USD is the object
                spawn_objects_per_env=cfg.spawns_objects_per_env(),
                renderer_type=scene_renderer_type(cfg),
                x_center=spawn.x_center_m,
                y_center=spawn.y_center_m,
                left_right_offset=SINGLE_ARM_OFFSET,
                height_above_table=spawn.height_above_table_m,
                lift_base_quat=spec.object.peg_base_quat_xyzw,
                object_contact_offset=peg.contact_offset,
                linear_damping=peg.linear_damping,
                angular_damping=peg.angular_damping,
                solver_position_iterations=peg.solver_position_iterations,
                solver_velocity_iterations=peg.solver_velocity_iterations,
                stabilization_threshold=peg.stabilization_threshold,
                max_depenetration_velocity=peg.max_depenetration_velocity,
                max_linear_velocity=peg.max_linear_velocity,
                max_angular_velocity=peg.max_angular_velocity,
                **object_cfg,
            ).make(env, **object_wiring, sim_io=sim_io.mesh_object)
            self.object_contact_path = MESH_OBJECT_PRIM_TEMPLATE.format(".*")
        else:
            self.obj = PrimitiveObjectSourceNodeCfg(
                primitive_shapes=SPHERES_ONLY_SHAPES
                if spec.object.spheres_only
                else PRIMITIVE_SHAPES,
                x_center=spawn.x_center_m,
                y_center=spawn.y_center_m,
                left_right_offset=SINGLE_ARM_OFFSET,
                height_above_table=spawn.height_above_table_m,
                spawn_z=spawn.height_above_table_m,
                **object_cfg,
            ).make(env, **object_wiring)
            self.object_contact_path = PRIMITIVE_OBJECT_CONTACT_PATH
        # The deploy plant's table pose, read as the lift reads it (an absent field or None
        # is no declared pose): the table source places it and the workspace is published at it.
        declared = declared_table_pose(cfg)
        self.table = TableSourceNodeCfg(
            world_yaml_name=rig.world_yaml_name,
            table_usd=rig.table_usd,
            max_trans=cfg.table.max_trans,
            max_z_rotation=cfg.table.max_z_rotation,
            declared_pose=declared,
        ).make(env, sim_io=sim_io.table)
        widths = cfg.adr_custom_cfg_dict["object_spawn"]
        self.workspace = TableWorkspace.from_world(
            rig.world_yaml_name,
            table_max_trans=cfg.table.max_trans,
            table_max_z_rotation=cfg.table.max_z_rotation,
            spawn_center_xy=(spawn.x_center_m, spawn.y_center_m),
            left_right_offset=SINGLE_ARM_OFFSET,
            active_arms=env.profile.active_arms,
            spawn_widths_xy=(
                widest_spawn_width(widths["x_width_spawn"]),
                widest_spawn_width(widths["y_width_spawn"]),
            ),
        )
        if declared is not None:
            self.workspace = self.workspace.at_declared_pose(declared, robot_base_z=robot_base_z)


class CspaceReposingTask:
    """Register the reposing inside an engine build block and expose its five env hooks.

    ``obs`` is the role layout table; its roles must be ``ROLES``. ``spec`` holds the task
    facts and selects the optional blocks; ``sim_io`` hands each source its simulator
    dependency (the CPU recorders); None = the real sim. The policy reads the simulator's
    contact forces, point cloud and object pose, which no robot sensor supplies: no
    deployment plan.
    """

    ROLES = ("policy", "critic")
    deployment_plan = NO_DEPLOY

    def __init__(
        self,
        env: DexProgramEnv,
        obs: RoleObs,
        *,
        spec: ReposingSpec,
        sim_io: ReposingSimIO | None = None,
    ) -> None:
        if sim_io is None:
            sim_io = ReposingSimIO()
        elif not isinstance(sim_io, ReposingSimIO):
            raise TypeError(
                f"CspaceReposingTask: sim_io must be a ReposingSimIO; got {type(sim_io).__name__}"
            )
        if sim_io.mesh_object is not None and spec.object.kind != "fmb_peg":
            raise ValueError(
                f"CspaceReposingTask: sim_io.mesh_object is set but spec.object.kind="
                f"{spec.object.kind!r}; the primitive source takes no sim_io, so it would reach "
                "nothing"
            )
        if set(obs.roles) != set(self.ROLES):
            raise ValueError(
                f"{type(self).__name__} emits the roles {self.ROLES}; the layout table declares {tuple(obs.roles)}"
            )
        cfg, profile = env.cfg, env.profile
        cell = robot_cell(profile.cfg.name)
        hand = active_hand(profile.cfg)
        rig = table_world(cell)
        if hand.pca is None:
            raise ValueError("CspaceReposingTask requires the active hand to declare a PCA basis")
        robot_base_z = _check_task(cfg, profile, cell, spec)
        robot_prim = cfg.robot_cfg.prim_path
        self.profile = profile
        self._decimation = cfg.decimation
        self._adr_table = cfg.adr_custom_cfg_dict
        check_observation_annealing(self._adr_table)
        arm_index = active_arm(profile.cfg)
        arm = profile.get_arm_config(arm_index)
        layout = create_action_layout(profile)
        num_envs = cfg.scene.num_envs
        self.policy_actions = engine.external("policy_actions", shape=(num_envs, layout.total_dim))
        self.home_target = engine.external("home_target", shape=(num_envs, arm.num_arm_joints))
        self.sim_tick = Tick()

        curriculum = Curriculum(
            env,
            tick=self.sim_tick,
            adr_custom_cfg_dict=cfg.adr_custom_cfg_dict,
            num_adr_increments=cfg.num_adr_increments,
            static_params_dict=cfg.static_params_dict,
            log_linear_paths=("fabric_params",),
            adr_io=sim_io.adr,
        )
        self.adr = curriculum.adr
        adr, static = self.adr, curriculum.static
        # A wiring ref captured inside the build block: the dead-entry check names the
        # provider's reads by its node name once the graph is built.
        self._adr_ref = adr.adr_num_increments
        scene = ReposingScene(
            env,
            spec=spec,
            rig=rig,
            tick=self.sim_tick,
            adr=adr,
            sim_io=sim_io,
            robot_base_z=robot_base_z,
        )
        self.articulation, self.table, self.obj = scene.articulation, scene.table, scene.obj
        # The goal node owns the resampled target.
        self.constants = ConstantsNodeCfg(produce_object_goal=False).make()
        # One filtered sensor per contact body against the object; no object-target sensor.
        self.contact_sensors = ContactSensorSourceNodeCfg(
            finger_bodies=dict(hand.contacts.bodies),
            robot_prim_name=robot_prim.removeprefix(ENV_PREFIX),
            manipulated_object_contact_path=scene.object_contact_path,
            target_object_contact_path=None,
            contact_force_threshold=CONTACT_FORCE_THRESHOLD,
            expected_manipulated_object_filter_count=1,
        ).make(env, refresh_on=self.sim_tick.tick, sim_io=sim_io.contact)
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
        self.object_state = sensing.object_state
        self.proprio_clean = sensing.proprio_clean
        object_pos, object_rot = self.object_state.object_pos, self.object_state.object_rot

        # The goal ↔ error cycle: the error reads the goal's owned state through feedbacks
        # (seeded at reset), and the goal's resample reads the error.
        goal_pos = Feedback()
        if spec.error.measure == "keypoint":
            # Compare the object's cube keypoints with their goal-pose images.
            goal_quat = Feedback()
            offsets = self.obj.object_keypoint_offsets_local
            self.object_keypoints = PerEnvKeypointNodeCfg().make(
                offsets=offsets, pos=object_pos, rot=object_rot
            )
            self.goal_keypoints = PerEnvKeypointNodeCfg().make(
                offsets=offsets, pos=goal_pos, rot=goal_quat
            )
            self.object_goal_distance = KeypointGoalDistanceNodeCfg().make(
                object_keypoints=self.object_keypoints.keypoints,
                goal_keypoints=self.goal_keypoints.keypoints,
                object_pos=object_pos,
                object_goal=goal_pos,
            )
        else:
            goal_quat = None
            self.object_goal_distance = CenterGoalDistanceNodeCfg().make(
                object_pos=object_pos, object_goal=goal_pos
            )
        goal = spec.goal
        if goal.kind == "sampled":
            # The spawn footprint at the ADR table's end widths,
            # pulled in by the inset, within the spec's z band.
            spawn_widths = cfg.adr_custom_cfg_dict["object_spawn"]
            x_range, y_range, z_range = goal_box(
                center_xy=(spec.spawn.x_center_m, spec.spawn.y_center_m),
                spawn_widths_xy=(
                    spawn_widths["x_width_spawn"][1],
                    spawn_widths["y_width_spawn"][1],
                ),
                goal_inset=goal.inset_m,
                z_range=goal.z_range_m,
            )
        else:
            x_range, y_range, z_range = ((v, v) for v in goal.fixed_position_m)
        self.goal = ResamplingGoalNodeCfg(
            x_range=x_range,
            y_range=y_range,
            z_range=z_range,
            roll_range=goal.roll_range_rad,
            pitch_range=goal.pitch_range_rad,
            yaw_range=goal.yaw_range_rad,
            resample_threshold=goal.resample_threshold_m,
        ).make(error=self.object_goal_distance.object_to_goal_error)
        goal_pos.connect(self.goal.object_goal)
        if goal_quat is not None:
            goal_quat.connect(self.goal.goal_quat)

        # Clean FK body positions to the object centre.
        hand2obj_dist = PointDistanceNodeCfg().make(
            fk_all_pos=arm_output(sensing.fk_clean, sensing.arm, "all_pos"), object_pos=object_pos
        )
        # Each cfg states the wrench distance threshold and re-sampling period.
        self.wrench = WrenchNodeCfg(
            dist_threshold=cfg.wrench.dist_threshold, trigger_every=cfg.wrench.trigger_every
        ).make(
            env,
            object_pos=object_pos,
            per_arm_fk=[arm_output(sensing.fk_clean, sensing.arm, "pos")],
            object_mass=self.obj.object_mass,
            episode_step_count=curriculum.episode.episode_step_count,
            max_linear_accel=adr.object_wrench_max_linear_accel,
        )
        self.camera_rig = resolve_camera_rig(
            profile.cfg.name,
            cfg.cameras,
            fabric_camera_mounts=cfg.fabric_camera_mounts,
            renderer_cfg=cfg.renderer_cfg,
        )
        step_dt = cfg.sim.dt * cfg.decimation  # the policy period
        self.control = ActionFabric(
            profile=profile,
            action_layout=layout,
            device=cfg.sim.device,
            policy_actions=self.policy_actions,
            home_target=self.home_target,
            scene=scene,
            sensing=sensing,
            adr=adr,
            hand_pca_eigenvectors=hand.pca.eigenvectors,
            hand_pca_offset=hand.pca.offset,
            palm_body_name=hand.palm_body,
            # a camera rig runs the fabric eagerly, as the lift's does
            **self.camera_rig.fabric_kwargs,
            # The profile name is fabrics-sim's robot config name (as the lift's).
            robot_config=profile.cfg.name,
            world_name=rig.world_yaml_name,
            policy_period=step_dt,
            max_delta=spec.action.max_delta_rad,
            hand_absolute=spec.action.hand_absolute,
        )
        self.last_actions, self.fabric_targets = (
            self.control.last_actions,
            self.control.fabric_targets,
        )
        self.success = SuccessChain(
            error=self.object_goal_distance.object_to_goal_error,
            tolerance=cfg.goal.tolerance,
            object_pos=object_pos,
            workspace=scene.workspace,
            step_dt=step_dt,
            success_timeout=SUCCESS_TIMEOUT_S,
            truncate_on_success=bool(cfg.truncate_episodes_on_success),
            episode_timeout=curriculum.episode.episode_timeout,
            mean_success=curriculum.mean_success,
        )
        self.in_success, self.dwell = self.success.in_success, self.success.dwell
        self.terminations = self.success.terminations

        # Rewards use the reposing curriculum weights.
        self.object_to_goal_reward = ExpRewardNodeCfg().make(
            error=self.object_goal_distance.object_to_goal_error,
            weight=static.object_to_goal_weight,
            sharpness=adr.reward_weights_object_to_goal_sharpness,
        )
        self.lift_reward = ExpRewardNodeCfg().make(
            error=self.object_goal_distance.object_vertical_error,
            weight=adr.reward_weights_lift_weight,
            sharpness=static.lift_sharpness,
        )
        self.hand_to_object_reward = ExpRewardNodeCfg(reduce="max").make(
            error=hand2obj_dist.dists,
            weight=static.hand_to_object_weight,
            sharpness=static.hand_to_object_sharpness,
        )
        self.finger_curl_penalty = QuadPenaltyNodeCfg(
            hand_slice=(arm.hand_joint_slice.start, arm.hand_joint_slice.stop),
            target_q=hand.idle_q,
        ).make(
            env, joint_pos=self.articulation.joint_pos, weight=adr.reward_weights_finger_curl_reg
        )
        terms = [
            self.object_to_goal_reward.out,
            self.lift_reward.out,
            self.hand_to_object_reward.out,
            self.finger_curl_penalty.out,
        ]
        self.contact_gated_reward = None
        if spec.contact_gate is not None:
            gate = spec.contact_gate
            self.contact_gated_reward = ContactGatedReposingRewardNodeCfg(
                contact_gate_threshold=gate.threshold_n,
                good_contact_weight=gate.good_contact_weight,
            ).make(
                object_to_goal_reward=self.object_to_goal_reward.out,
                thumb_force=self._contact_force(gate.thumb),
                other_forces=[self._contact_force(f) for f in gate.other_fingers],
            )
            # Keep the summation order stable for floating-point reproducibility.
            terms = [
                self.hand_to_object_reward.out,
                self.contact_gated_reward.object_to_goal_reward_gated,
                self.finger_curl_penalty.out,
                self.lift_reward.out,
                self.contact_gated_reward.good_contact_reward,
            ]
        penalties = {}
        self.fingertip_force_penalty = None
        if spec.fingertip_force_penalty is not None:
            penalty = spec.fingertip_force_penalty
            # The max over the fingertips (the palm is no fingertip) of the
            # squared excess, ramped over ADR levels and capped; subtracted.
            self.fingertip_force_penalty = ContactForcePenaltyNodeCfg(
                force_input_kind="vector",
                aggregation="max",
                force_threshold=penalty.threshold,
                final_scale=penalty.scale,
                adr_start=penalty.adr_start,
                adr_end=penalty.adr_end,
                max_penalty=penalty.max,
            ).make(
                adr_level=curriculum.adr_stepper.adr_level,
                forces=[self._contact_force(f) for f in hand.contacts.order],
            )
            penalties = {"penalties": [self.fingertip_force_penalty.penalty]}
        self.reward_agg = RewardAggregatorNodeCfg().make(terms=terms, **penalties)
        self.true_objective = TrueObjectiveNodeCfg(max_adr_level=MAX_ADR_LEVEL).make(
            adr_level=curriculum.adr_stepper.adr_level,
            in_success_region=self.in_success.in_success_region,
            total_reward=self.reward_agg.total_reward,
        )
        self.gravity_anneal = None
        if spec.gravity_anneal is not None:
            # Push the ADR's gravity z before each physics step.
            self.gravity_anneal = GravityAnnealNodeCfg().make(
                env, z_component=adr.gravity_z_component
            )

        # Observation-only channels.
        self.contact_forces = ContactForcesObsNodeCfg(finger_order=tuple(hand.contacts.order)).make(
            **{finger: self._contact_force(finger) for finger in hand.contacts.order}
        )
        self.pointcloud = PointcloudMeshNodeCfg().make(
            object_pc_local=self.obj.object_pc_local, object_pos=object_pos, object_rot=object_rot
        )

        pool = channel_widths(self, sensing, profile)
        self._channels = self._bind_roles(
            obs, {**pool, **self.student_channels(env, cell, spec)}, action_dim=layout.total_dim
        )
        self.obs = obs

    def student_channels(
        self, env: DexProgramEnv, cell: RobotCellCfg, spec: ReposingSpec
    ) -> dict[str, tuple[object, str, int | None]]:
        """A student's own nodes, built before the roles bind, and the channels they add to
        the pool as ``(node, attr, width)``: the teachers add none."""
        return {}

    def _contact_force(self, finger: str) -> Ref:
        return getattr(self.contact_sensors, f"contact_force_{finger}")

    @staticmethod
    def _bind_roles(
        obs: RoleObs,
        pool: dict[str, tuple[object, str, int]],
        *,
        action_dim: int,
    ) -> dict[str, tuple[tuple[str, object, str], ...]]:
        """Each role's ``(channel, node, attr)`` in layout order; a channel outside the pool
        or at another width than its producer's is refused here."""
        channels = {}
        for role, layout in obs.roles.items():
            bound = []
            for part in layout.parts:
                if part.name not in pool:
                    raise KeyError(
                        f"layout {layout.name!r} (role {role!r}) declares channel {part.name!r}, "
                        f"which the reposing task does not produce; it produces {sorted(pool)}"
                    )
                node, attr, built = pool[part.name]
                declared = action_dim if part.width == ACTION_DIM else part.width
                if declared != built:
                    raise ValueError(
                        f"layout {layout.name!r} (role {role!r}) declares channel {part.name!r} "
                        f"{declared} wide; its producer emits {built}"
                    )
                bound.append((part.name, node, attr))
            channels[role] = tuple(bound)
        return channels

    def pre_physics_step(self, actions: torch.Tensor) -> None:
        if self.gravity_anneal is not None:
            self.gravity_anneal.set_gravity()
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
        return self.terminations.terminated, self.terminations.truncated

    def get_rewards(self) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # Metrics reduce across envs; the true objective also keeps its per-env values.
        extras = {
            "adr_num_increments": self.adr.adr_num_increments.float().mean(),
            "in_success_region": self.in_success.in_success_region.float().mean(),
            "object_to_goal_error": self.object_goal_distance.object_to_goal_error.float().mean(),
            "time_in_success": self.dwell.time_in_success.float().mean(),
            "object_to_goal_reward": self.object_to_goal_reward.out.mean(),
            "lift_reward": self.lift_reward.out.mean(),
            "hand_to_object_reward": self.hand_to_object_reward.out.mean(),
            "finger_curl_penalty": self.finger_curl_penalty.out.mean(),
            "true_objective_mean": self.true_objective.true_objective_mean.clone(),
            "true_objective": self.true_objective.true_objective.clone(),
        }
        if self.gravity_anneal is not None:
            extras["gravity_z"] = self.gravity_anneal.gravity_z.clone()
        if self.contact_gated_reward is not None:
            gated = self.contact_gated_reward
            extras["contact_gate"] = gated.contact_gate.mean()
            extras["good_contact_reward"] = gated.good_contact_reward.mean()
            extras["object_to_goal_reward_gated"] = gated.object_to_goal_reward_gated.mean()
        if self.fingertip_force_penalty is not None:
            extras.update(
                fingertip_force_penalty_extras(
                    self.fingertip_force_penalty,
                    self.contact_sensors.num_fingers_in_contact,
                )
            )
        total = self.reward_agg.total_reward
        # Resample after this step's error is known and before observations read the goal.
        self.goal.step()
        return total, extras

    def get_observations(
        self,
    ) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, torch.Tensor]]:
        return {
            role: {name: getattr(node, attr) for name, node, attr in channels}
            for role, channels in self._channels.items()
        }, {"object_pos": self.object_state.object_pos}

    def expected_steps(self) -> dict[ProgressiveStatefulNode, int]:
        return {self.sim_tick: self._decimation, self.wrench: self._decimation}

    def program(self, g: Graph) -> Program:
        _check_adr_entries_read(g, self._adr_ref, self._adr_table)
        program = g.program(
            pre_physics_step=self.pre_physics_step,
            apply_action=self.apply_action,
            get_dones=self.get_dones,
            get_rewards=self.get_rewards,
            get_observations=self.get_observations,
            expected_steps=self.expected_steps(),
            deployment=self.deployment_plan,
        )
        self.obs.check(program.observation_refs())
        return program


class DistillReposingTask(CspaceReposingTask):
    """The BC base replaces the critic with the reposing teacher's trained
    input channels. ``teacher`` is that teacher, whose hand mode the
    spec must act in and whose policy layout the teacher role must be.
    ``robot_plan`` is the seam a vision student overrides with its plan; this base deploys
    nothing."""

    ROLES = ("policy", "teacher")

    def __init__(
        self,
        env: DexProgramEnv,
        obs: RoleObs,
        *,
        spec: ReposingSpec,
        teacher: TeacherRecord,
        sim_io: ReposingSimIO | None = None,
    ) -> None:
        name = type(self).__name__
        if teacher.hand_action_mode != spec.action.hand_action_mode:
            raise ValueError(
                f"{name}: teacher mismatch — the teacher acts in {teacher.hand_action_mode!r}, "
                f"spec {spec.name!r} in {spec.action.hand_action_mode!r}"
            )
        super().__init__(env, obs, spec=spec, sim_io=sim_io)
        # The one check of the teacher role against the teacher's input. It sits here because
        # the build knows the action width marked by ``ACTION_DIM``, and it runs
        # per channel because dex-rl compares only the total width when it loads the teacher,
        # so a reordered teacher role of the same width would otherwise feed it permuted inputs.
        layout = obs.roles["teacher"]
        action_dim = create_action_layout(self.profile).total_dim
        given = _resolved_channels(layout, action_dim)
        expected = _resolved_channels(teacher.policy_layout, action_dim)
        if given != expected:
            i = next(
                (k for k, (a, b) in enumerate(zip(given, expected)) if a != b),
                min(len(given), len(expected)),
            )
            raise ValueError(
                f"{name}: the teacher role ({layout.name!r}) differs from the teacher's input "
                f"({teacher.policy_layout.name!r}) at channel {i}: "
                f"{given[i] if i < len(given) else 'nothing'} vs "
                f"{expected[i] if i < len(expected) else 'nothing'}"
            )
        self.deployment_plan = self.robot_plan()

    def robot_plan(self):
        return NO_DEPLOY


class VisionDistillReposingTask(VisionStudent, DistillReposingTask):
    """Stereo vision student on the FMB peg: the BC base's graph with
    the fixed stereo pair (``cfg.cameras``, through ``Vision``), the fabric's camera
    collision boxes, auxiliary labels and the robot's deployment plan. The policy
    role reads the images and the robot-side state its layout names; the teacher role is the
    BC base's.

    **Aux labels:** ``object_pos``, ``object_rot_6d``, ``peg_aux_keypoints_flat`` — the
    spec's auxiliary box (``aux_keypoint_half_extents_m``) on the clean pose, unscaled —
    ``peg_aux_top2_center_keypoints_flat`` (corners 4 and 6 and the centre),
    ``pc_obs`` (the teacher's point cloud) and
    ``fingertip_contact_binary`` (threshold 0.1 N), plus the image masks the background
    augmentation reads. FMB-only labels (board, object target) have no reposing
    producer and are not published.
    """

    def student_channels(
        self, env: DexProgramEnv, cell: RobotCellCfg, spec: ReposingSpec
    ) -> dict[str, tuple[object, str, int | None]]:
        box = spec.object.aux_keypoint_half_extents_m
        if spec.object.kind != "fmb_peg" or box is None:
            raise ValueError(
                f"{type(self).__name__}: the peg-lift labels read "
                f"spec.object.aux_keypoint_half_extents_m; spec {spec.name!r} has a "
                f"{spec.object.kind!r} object with {box!r}"
            )
        teacher = super().student_channels(env, cell, spec)
        # the handles the robot's plan reads (tasks/deploy_plan.py StandardRobotTask)
        self.world_yaml_name = table_world(cell).world_yaml_name
        images = self.vision_channels(env, cell, board=None)
        object_pos, object_rot = self.object_state.object_pos, self.object_state.object_rot
        self.peg_aux_keypoints = KeypointNodeCfg(half_extents=box).make(
            pos=object_pos, rot=object_rot
        )
        self.peg_aux_keypoints_flat = KeypointFlatNodeCfg().make(
            keypoints=self.peg_aux_keypoints.keypoints
        )
        self.peg_aux_top2_center_keypoints_flat = KeypointFlatNodeCfg(
            keypoint_indices=PEG_AUX_TOP2_CORNERS
        ).make(keypoints=self.peg_aux_keypoints.keypoints, center=object_pos)
        self.fingertip_contact_label()
        self._aux = (
            ("object_rot_6d", self.object_rot_6d, "object_rot_6d"),
            ("peg_aux_keypoints_flat", self.peg_aux_keypoints_flat, "out"),
            (
                "peg_aux_top2_center_keypoints_flat",
                self.peg_aux_top2_center_keypoints_flat,
                "out",
            ),
            ("pc_obs", self.pointcloud, "pc_obs"),
            ("fingertip_contact_binary", self.fingertip_contact_binary, "contact_binary"),
        )
        return {**teacher, **images}

    def program(self, g: Graph) -> Program:
        # A deploy build holds one process's members, the rest inert: both whole-graph checks
        # ran on this cfg at the training build.
        regions = None
        if not g.is_deploy_build:
            _check_adr_entries_read(g, self._adr_ref, self._adr_table)
            regions = validate_deployment(g, self.deployment_plan)
        program = g.program(
            pre_physics_step=self.pre_physics_step,
            apply_action=self.apply_action,
            get_dones=self.get_dones,
            get_rewards=self.get_rewards,
            get_observations=self.get_observations,
            expected_steps=self.expected_steps(),
            deployment=self.deployment_plan,
            regions=regions,
        )
        self.obs.check(program.observation_refs())
        return program


class VisuotactileDistillReposingTask(TactileStudent, VisionDistillReposingTask):
    """Visuotactile student on the FMB peg: the vision student
    plus the cell's TacMap rig (``tasks/student_parts.py`` ``TactileStudent``) on the peg
    where the mesh source authors it. The sensor's ``tactile.resolution_step`` is
    the cfg's."""


def _check_task(cfg, profile, cell: RobotCellCfg, spec: ReposingSpec) -> float:
    """The construction checks: the spec's blocks against the cell and the ADR table.
    Returns the robot base height (0)."""
    hand = active_hand(profile.cfg)
    if not spec.contact_sensing:
        raise ValueError(
            "CspaceReposingTask: spec.contact_sensing=False; reposing requires contact "
            "sensors because its layouts observe them"
        )
    if hand.contacts is None:
        raise ValueError(
            f"CspaceReposingTask: hand.contacts is None — cell {cell.profile_cfg.name!r} records no "
            "contact rig, and the reposing's contact sensors need one"
        )
    # The reward weights are the curricula's one dict: the cfg's feeds the static node.
    if cfg.static_params_dict != REPOSING_STATIC:
        raise ValueError(
            f"cfg.static_params_dict={cfg.static_params_dict!r} disagrees with the curricula's "
            f"REPOSING_STATIC {REPOSING_STATIC!r}"
        )
    # The goal is env-frame; object_state.object_pos is the env frame lowered by the robot
    # base height, so the two compare only for a base at z = 0.
    robot_base_z = float(profile.cfg.robot_base_pos[2])
    if robot_base_z != 0.0:
        raise ValueError(
            f"CspaceReposingTask: robot_base_pos z={robot_base_z}; the goal is env-frame and the "
            "object position is base-frame, which agree only for a base at z = 0"
        )
    robot_prim = cfg.robot_cfg.prim_path
    if not robot_prim.startswith(ENV_PREFIX):
        raise ValueError(
            f"cfg.robot_cfg.prim_path={robot_prim!r} is not under {ENV_PREFIX!r}; the contact "
            "sensors bind the finger bodies below it"
        )
    start = spec.start
    if start.joint_pos_lower is not None and len(start.joint_pos_lower) != profile.num_joints:
        raise ValueError(
            f"spec.start joint band has {len(start.joint_pos_lower)} entries; the profile has "
            f"{profile.num_joints} joints"
        )
    adr_table = cfg.adr_custom_cfg_dict
    bodies = hand.contacts.bodies
    if spec.contact_gate is not None:
        gate = spec.contact_gate
        missing = [f for f in (gate.thumb, *gate.other_fingers) if f not in bodies]
        if missing:
            raise ValueError(
                f"spec.contact_gate names fingers {missing} that cell {cell.profile_cfg.name!r} "
                f"has no contact body for; it has {sorted(bodies)}"
            )
        weights = adr_table["reward_weights"]
        live = {p: tuple(weights[p]) for p in _GATE_ZEROED if tuple(weights[p]) != (0.0, 0.0)}
        if live:
            raise ValueError(
                "the contact gate zeroes curl and lift; adr_custom_cfg_dict "
                + ", ".join(f"reward_weights.{p}={v!r}" for p, v in live.items())
            )
    if spec.gravity_anneal is not None:
        table_z = tuple(adr_table["gravity"]["z_component"])
        if table_z != tuple(spec.gravity_anneal.z_component):
            raise ValueError(
                f"spec.gravity_anneal.z_component={spec.gravity_anneal.z_component!r} disagrees "
                f"with adr_custom_cfg_dict gravity.z_component={table_z!r}"
            )
    return robot_base_z


def channel_widths(
    task: CspaceReposingTask, sensing: RobotSensing, profile
) -> dict[str, tuple[object, str, int]]:
    """Map reposing channels to ``(node, attr, width)`` using each producer's dimensions."""
    hand = active_hand(profile.cfg)
    arm = profile.get_arm_config(sensing.arm)
    joints = profile.num_joints
    bodies = len(arm.fk_body_names["primary"])
    return {
        # q, qd, then each primary body's FK position and velocity
        "proprio": (sensing.proprio_clean, "out", 2 * joints + 6 * bodies),
        # The students' robot-side state.
        "joint_pos_noisy": (sensing.noise_q, "out", joints),
        arm_port(sensing.arm, "fk_pos_noisy"): (
            sensing.fk_noisy,
            arm_port(sensing.arm, "pos"),
            3 * bodies,
        ),
        "object_state": (sensing.task_obs_clean, "object_state", 13),
        "object_pos_noisy": (sensing.noise_op, "out", 3),
        "object_rot_noisy": (sensing.noise_orot, "out", 4),
        "measured_joint_torque": (task.articulation, "measured_joint_torque", joints),
        # one action wide
        "last_actions": (
            task.last_actions,
            "last_actions",
            create_action_layout(profile).total_dim,
        ),
        "fabric_q": (task.control.fabric, "fabric_q", joints),
        "object_goal": (task.goal, "object_goal", 3),  # the goal node's sampled position
        "object_goal_quat": (task.goal, "goal_quat", 4),  # and its xyzw orientation
        # one force per finger in the cell's order
        "contact_forces_obs": (
            task.contact_forces,
            "contact_forces_obs",
            3 * len(hand.contacts.order),
        ),
        # each contact body's own force (RS observes its palm's)
        **{
            f"contact_force_{body}": (task.contact_sensors, f"contact_force_{body}", 3)
            for body in hand.contacts.bodies
        },
        "pc_obs": (task.pointcloud, "pc_obs", 3 * POINTCLOUD_NUM_POINTS),
        # the object source's one-hot over the object set and its per-env scale
        "multi_object_idx_onehot": (task.obj, "multi_object_idx_onehot", 1),
        "object_scale": (task.obj, "object_scale", 1),
    }


def _resolved_channels(layout: ObsLayout, action_dim: int) -> tuple[tuple[str, int], ...]:
    """``layout``'s ``(channel, width)`` pairs in order, the action width supplied by the build."""
    return tuple(
        (part.name, action_dim if part.width == ACTION_DIM else part.width) for part in layout.parts
    )


def _check_adr_entries_read(g: Graph, adr_ref: Ref, table: dict[str, dict[str, object]]) -> None:
    """Refuse an ADR table entry no node of the built graph reads, naming each as
    ``group.param``; ``adr_ref`` is any output of the value provider. The observation
    annealing entry is exempt: every task states it, the teacher reads it in no node, and
    the build checks its value instead (``check_observation_annealing``)."""
    node = g.owner_of(adr_ref)
    read = set().union(*(g.reads(name) for name in g.nodes))
    dead = [
        f"{group}.{param}"
        for group, params in table.items()
        for param in params
        if f"{node}.{group}_{param}" not in read and (group, param) != OBSERVATION_ANNEALING
    ]
    if dead:
        raise ValueError(
            f"adr_custom_cfg_dict declares {dead}, which no node of the reposing graph reads; "
            "declare only the entries the task reads"
        )


def _no_deployment(cfg: ProgramEnvCfg) -> None:
    """The reposing teachers declare no deployment plan, so a host's ``cfg.deploy_build``
    would select members of a plan that does not exist."""
    if (build := deployment_build(cfg)) is not None:
        raise ValueError(
            f"the reposing teachers declare no deployment plan (NO_DEPLOY); got cfg.deploy_build={build!r}"
        )


@register_program_builder("cspace_reposing")
def build_reposing_program(
    env: DexProgramEnv,
    *,
    spec: ReposingSpec,
    obs: RoleObs,
) -> Program:
    """Build the teacher (roles ``policy`` / ``critic``) with the task's cell, spec and
    role layouts, under the spec's graph name (``reposing_graph_name`` +
    ``noise_graph_suffix``)."""
    cfg = env.cfg
    _no_deployment(cfg)
    with engine.build(
        reposing_graph_name(spec) + noise_graph_suffix(cfg.object_rot_noise_mode),
        profile=env.profile,
        info=Info(cfg.scene.num_envs, cfg.sim.device),
    ) as graph:
        task = CspaceReposingTask(env, obs, spec=spec)
    return task.program(graph)


@register_program_builder("cspace_reposing_vision_distill")
def build_reposing_vision_distill_program(
    env: DexProgramEnv,
    *,
    spec: ReposingSpec,
    obs: RoleObs,
    teacher: TeacherRecord,
) -> Program:
    """Build the stereo vision student (graph ``reposing_graph_name(spec)`` +
    ``_distill_vision`` + ``noise_graph_suffix``) imitating ``teacher``; the host's
    ``cfg.deploy_build`` selects one process of its plan."""
    return _build_student_program(
        VisionDistillReposingTask, "_distill_vision", env, spec=spec, obs=obs, teacher=teacher
    )


@register_program_builder("cspace_reposing_visuotactile_distill")
def build_reposing_visuotactile_distill_program(
    env: DexProgramEnv,
    *,
    spec: ReposingSpec,
    obs: RoleObs,
    teacher: TeacherRecord,
) -> Program:
    """Build the visuotactile student (graph ``reposing_graph_name(spec)`` +
    ``_distill_visuotactile`` + ``noise_graph_suffix``) imitating ``teacher``; the
    host's ``cfg.deploy_build`` selects one process of its plan."""
    return _build_student_program(
        VisuotactileDistillReposingTask,
        "_distill_visuotactile",
        env,
        spec=spec,
        obs=obs,
        teacher=teacher,
    )


def _build_student_program(
    task_type: type[VisionDistillReposingTask],
    suffix: str,
    env: DexProgramEnv,
    *,
    spec: ReposingSpec,
    obs: RoleObs,
    teacher: TeacherRecord,
) -> Program:
    cfg = env.cfg
    with engine.build(
        reposing_graph_name(spec) + suffix + noise_graph_suffix(cfg.object_rot_noise_mode),
        profile=env.profile,
        info=Info(cfg.scene.num_envs, cfg.sim.device),
        deploy=deployment_build(cfg),
    ) as graph:
        task = task_type(env, obs, spec=spec, teacher=teacher)
    return task.program(graph)
