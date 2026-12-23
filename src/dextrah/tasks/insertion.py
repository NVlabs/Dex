"""Insertion programs with ordered Dict observation channels.

The Kuka-Allegro and Rizon-Sharpa teachers share an InsertionScene: one fixture and
one mesh object in the spec's seat relation, a goal annealed from spawn to seat,
keypoint and grasp-frame rewards, and a fixture contact penalty. InsertionSpec
owns task facts; the indexed robot cell supplies the hand, collision world and
table. The registered cfg supplies the spec and role layouts.

Each role selects channels from channel_widths() in layout order. Widths derive
from the profile, action layout, cell contact order and point count. A missing
channel or a width mismatch fails at construction. Every ADR table entry must
have a reader; the build itself reads observation annealing.

Keypoints and goal offsets scale with object and board scale. TableWorkspace
derives the out-of-bounds envelope from the table's worst-case pose and the
spawn footprint. Spawn ranges interpolate at level / num_adr_increments. The
goal orientation composes the fixture and seat rotations in the env frame.
goal_path selects annealing or a seated goal; a held step requires annealing
and must lie in 0 ..= max_increment. scene_spawn.full_from_start must agree
with the authored spawn-range table. Texture curriculum is selected separately.

BC students expose policy and trained reposing-teacher roles without a critic. Vision
students use the trimmed FMB teacher and add images, auxiliary labels and a
robot deployment plan. Visuotactile students add the cell's TacMap rig. Contact
and tactile sources clear reset rows so labels cannot retain another episode.
Auxiliary labels do not feed rewards or terminations. Fabric runs eagerly when
the cfg declares cameras. Shared camera, tactile and label wiring lives in
tasks/student_parts.py.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import torch
from dex_tensors import engine
from dex_tensors.engine import Tick

from dextrah.assets.tree_paths import local_path
from dextrah.nodes.camera_rig import renders_rgb, resolve_camera_rig
from dextrah.nodes.contact import (
    ENV_PREFIX,
    ContactBinaryNodeCfg,
    ContactForcePenaltyNodeCfg,
    ContactForcesObsNodeCfg,
    ContactPenaltyNodeCfg,
    ContactSensorSourceNodeCfg,
    fingertip_force_penalty_extras,
    fixture_contact_path,
)
from dextrah.nodes.goal import HeldPathFractionNodeCfg, InsertionGoalNodeCfg
from dextrah.nodes.keypoint import (
    GraspFrameNodeCfg,
    KeypointFlatNodeCfg,
    KeypointGoalDistanceNodeCfg,
    KeypointNodeCfg,
    PointcloudMeshNodeCfg,
    PoseConcatNodeCfg,
)
from dextrah.nodes.kinematics import ConstantsNodeCfg
from dextrah.nodes.scene.mesh_object import MESH_OBJECT_PRIM_TEMPLATE
from dextrah.nodes.scene.sim_io import scene_renderer_type
from dextrah.program.bases import Info
from dextrah.program.contract import (
    INSERTION_PENALTY_BLOCKS,
    NODE,
    arm_output,
    arm_port,
)
from dextrah.program.deploy import NO_DEPLOY, validate_deployment
from dextrah.program.obs_layout import (
    ACTION_DIM,
    OBSERVATION_ANNEALING,
    check_observation_annealing,
)
from dextrah.program.registry import register_program_builder
from dextrah.program.specs.insertion import goal_offset_in_env_frame, seat_in_env_frame
from dextrah.robots import robot_cell
from dextrah.robots.base import create_action_layout
from dextrah.robots.cell import active_arm, active_hand, table_world
from dextrah.sensors.contact import resolve_rigid_body_filter_paths_from_usd

from .action_fabric import ActionFabric
from .curriculum import Curriculum
from .deploy_plan import deployment_build
from .insertion_scene import BOARD_ENTITY, InsertionScene
from .nodes.adr import ADRFractionNodeCfg
from .nodes.params import WrenchNodeCfg
from .nodes.rewards import (
    ExpRewardNodeCfg,
    QuadPenaltyNodeCfg,
    RewardAggregatorNodeCfg,
    TrueObjectiveNodeCfg,
)
from .observations.geometry import PointDistanceNodeCfg
from .robot_sensing import RobotSensing, noise_graph_suffix
from .student_parts import (
    AUX_CONTACT_THRESHOLD,
    TactileStudent,
    VisionStudent,
)
from .success_chain import SuccessChain
from .table_workspace import declared_table_pose

if TYPE_CHECKING:
    from dex_tensors.engine import Graph, Program, ProgressiveStatefulNode, Ref

    from dextrah.envs.dex_program_env import DexProgramEnv
    from dextrah.envs.program_env_cfg import ProgramEnvCfg
    from dextrah.nodes.contact import ContactSensorSim
    from dextrah.nodes.fixture import FixtureSim
    from dextrah.nodes.scene.adr_stepper import ADRStepperSim
    from dextrah.nodes.scene.articulation import ArticulationSim
    from dextrah.nodes.scene.mesh_object import MeshObjectSim
    from dextrah.nodes.scene.table import TableSim
    from dextrah.program.obs_layout import RoleObs
    from dextrah.program.specs.insertion import InsertionGoalSpec, InsertionSpec
    from dextrah.robots.cell import RobotCellCfg


# Number and sampling seed of object-local points exposed in pc_obs.
POINTCLOUD_NUM_POINTS = 64
POINTCLOUD_SEED = 42
# Force threshold in newtons for contact detection.
CONTACT_FORCE_THRESHOLD = 0.1
# The ADR level at which the true objective counts success.
MAX_ADR_LEVEL = 49.0


@dataclass(frozen=True)
class InsertionSimIO:
    """The insertion's simulator dependencies, one per sim-touching source; None = the
    real sim."""

    articulation: ArticulationSim | None = None
    table: TableSim | None = None
    fixture: FixtureSim | None = None
    mesh_object: MeshObjectSim | None = None
    adr: ADRStepperSim | None = None
    contact: ContactSensorSim | None = None


class InsertionTask:
    """Register the insertion inside an engine build block and expose its five env hooks.

    ``obs`` is the role layout table; its roles must be ``ROLES``. ``spec`` holds the task
    facts; ``sim_io`` hands each source its simulator dependency (the CPU recorders); None
    = the real sim. The policy reads the simulator's contact forces, board pose and point
    cloud, which no robot sensor supplies: no deployment plan.
    """

    ROLES = ("policy", "critic")
    deployment_plan = NO_DEPLOY

    def __init__(
        self,
        env: DexProgramEnv,
        obs: RoleObs,
        *,
        spec: InsertionSpec,
        sim_io: InsertionSimIO | None = None,
    ) -> None:
        if sim_io is None:
            sim_io = InsertionSimIO()
        elif not isinstance(sim_io, InsertionSimIO):
            raise TypeError(
                f"InsertionTask: sim_io must be an InsertionSimIO; got {type(sim_io).__name__}"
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
            raise ValueError("InsertionTask requires the active hand to declare a PCA basis")
        # The reward weights are the spec's: the cfg's dict feeds the static node, so it
        # must be exactly the spec's (one source, held at construction).
        spec_static = {"reward_weights": asdict(spec.reward)}
        if cfg.static_params_dict != spec_static:
            raise ValueError(
                f"cfg.static_params_dict={cfg.static_params_dict!r} disagrees with the spec's "
                f"reward weights {spec_static!r}"
            )
        # The goal anchors are env-frame; object_state.object_pos is the env frame lowered
        # by the robot base height, so the two compare only for a base at z = 0.
        robot_base_z = float(profile.cfg.robot_base_pos[2])
        if robot_base_z != 0.0:
            raise ValueError(
                f"InsertionTask: robot_base_pos z={robot_base_z}; the goal is env-frame and the "
                "object position is base-frame, which agree only for a base at z = 0"
            )
        if hand.contacts is None:
            raise ValueError(
                f"InsertionTask: cell {cell.profile_cfg.name!r} records no contact rig"
            )
        robot_prim = cfg.robot_cfg.prim_path
        if not robot_prim.startswith(ENV_PREFIX):
            raise ValueError(
                f"cfg.robot_cfg.prim_path={robot_prim!r} is not under {ENV_PREFIX!r}; the contact "
                "sensors bind the finger bodies below it"
            )
        self.profile = profile
        self._decimation = cfg.decimation
        adr_table = cfg.adr_custom_cfg_dict
        check_observation_annealing(adr_table)
        self._adr_table = adr_table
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
            adr_custom_cfg_dict=adr_table,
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
        scene = InsertionScene(
            env,
            spec=spec,
            tick=self.sim_tick,
            adr=adr,
            reset_robots_on_first_only=cfg.reset_robots_on_first_only,
            robot_cfg=cfg.robot_cfg,
            renderer_type=scene_renderer_type(cfg),
            joint_rand_lower=cfg.joint_reset.lower,
            joint_rand_upper=cfg.joint_reset.upper,
            ground_visible=not renders_rgb(cfg.cameras),
            objects_dir=None,  # the spec's USD is the object
            spawn_objects_per_env=cfg.objects.spawn_per_env,
            world_yaml_name=rig.world_yaml_name,
            table_usd=rig.table_usd,
            table_max_trans=cfg.table.max_trans,
            table_max_z_rotation=cfg.table.max_z_rotation,
            # The deploy plant's table pose, read as the lift reads it (an absent field or
            # None is no declared pose); the scene publishes its workspace at that pose.
            declared_table_pose=declared_table_pose(cfg),
            spawn_at_max=cfg.scene_spawn.full_from_start,
            pointcloud_num_points=POINTCLOUD_NUM_POINTS,
            pointcloud_seed=POINTCLOUD_SEED,
            articulation_io=sim_io.articulation,
            table_io=sim_io.table,
            fixture_io=sim_io.fixture,
            object_io=sim_io.mesh_object,
        )
        self.articulation, self.table = scene.articulation, scene.table
        self.board, self.obj = scene.board, scene.obj
        # The goal node owns the annealed target.
        self.constants = ConstantsNodeCfg(produce_object_goal=False).make()
        # One filtered sensor per contact body against the object,
        # the object-target sensor on the board, and the board's unwanted-contact sensor
        # only at a non-zero receptacle scale: it filters on every robot body, a per-step
        # sensor cost the task skips while that penalty is off.
        penalty = spec.penalty
        object_contact_path = MESH_OBJECT_PRIM_TEMPLATE.format(".*")
        receptacle = {}
        if penalty.receptacle_contact_penalty_built:
            # Every rigid body of the robot's USD plus the peg: exact paths, so the sensor
            # filters on exactly that many bodies.
            receptacle_filter = (
                *resolve_rigid_body_filter_paths_from_usd(
                    local_path(cfg.robot_cfg.spawn.usd_path), robot_prim
                ),
                object_contact_path,
            )
            receptacle = {
                "compute_receptacle_unwanted_contact": True,
                "receptacle_contact_filter_paths": receptacle_filter,
                "expected_receptacle_filter_count": len(receptacle_filter),
            }
        self.contact_sensors = ContactSensorSourceNodeCfg(
            finger_bodies=dict(hand.contacts.bodies),
            robot_prim_name=robot_prim.removeprefix(ENV_PREFIX),
            manipulated_object_contact_path=object_contact_path,
            target_object_contact_path=fixture_contact_path(BOARD_ENTITY, BOARD_ENTITY),
            contact_force_threshold=CONTACT_FORCE_THRESHOLD,
            expected_manipulated_object_filter_count=1,
            **receptacle,
        ).make(env, refresh_on=self.sim_tick.tick, sim_io=sim_io.contact)
        sensing = RobotSensing(
            scene=scene,
            curriculum=curriculum,
            constants=self.constants,
            profile=profile,
            arm=arm_index,
            robot_height=robot_base_z,
            object_rot_noise_mode=cfg.object_rot_noise_mode,
            fk_point_offsets=hand.fk_point_offsets,
        )
        self.sensing = sensing
        self.object_state = sensing.object_state
        self.proprio_clean = sensing.proprio_clean

        # The goal: the object's spawn → above the seat → the seat.
        self.adr_fraction = ADRFractionNodeCfg(num_adr_increments=cfg.num_adr_increments).make(
            adr_level=curriculum.adr_stepper.adr_level
        )
        goal = spec.goal
        path_fraction = None
        if cfg.goal_path.step_override is not None:
            _check_goal_path_step(cfg, goal)
            self.goal_path = HeldPathFractionNodeCfg(
                path_step=cfg.goal_path.step_override, num_adr_increments=cfg.num_adr_increments
            ).make()
            path_fraction = self.goal_path.path_fraction
        self.goal = InsertionGoalNodeCfg(
            final_goal_offset=goal_offset_in_env_frame(spec.relation, spec.fixture.quat_xyzw),
            goal_quat=seat_in_env_frame(
                spec.relation, spec.fixture.position_m, spec.fixture.quat_xyzw
            )[1],
            above_height=goal.above_height,
            initial_goal_height=goal.initial_goal_height,
            midpoint_increment=goal.midpoint_increment,
            max_increment=goal.max_increment,
            num_adr_increments=cfg.num_adr_increments,
            tolerance_initial=goal.tolerance_initial,
            tolerance_final=goal.tolerance_final,
            anneal_goal_path=cfg.goal_path.anneal,
        ).make(
            object_reset_pos=self.obj.object_reset_pos,
            board_reset_pos=self.board.board_reset_pos,
            adr_fraction=self.adr_fraction.adr_fraction,
            path_fraction=path_fraction,
            board_scale=self.board.board_scale,
        )
        object_pos, object_rot = self.object_state.object_pos, self.object_state.object_rot
        half_extents = spec.object.physical_half_extents_m
        self.peg_keypoints = KeypointNodeCfg(half_extents=half_extents).make(
            pos=object_pos, rot=object_rot, scale=self.obj.object_scale
        )
        self.goal_keypoints = KeypointNodeCfg(half_extents=half_extents).make(
            pos=self.goal.object_goal, rot=self.goal.goal_quat, scale=self.obj.object_scale
        )
        self.object_goal_distance = KeypointGoalDistanceNodeCfg().make(
            object_keypoints=self.peg_keypoints.keypoints,
            goal_keypoints=self.goal_keypoints.keypoints,
            object_pos=object_pos,
            object_goal=self.goal.object_goal,
        )
        # The hand reward targets a frame along the peg's axis.
        self.grasp_frame = GraspFrameNodeCfg(
            base_rotation=spec.object.spawn_quat_xyzw, z_offset=spec.object.grasp_offset_m
        ).make(object_pos=object_pos, object_rot=object_rot)
        hand2obj_dist = PointDistanceNodeCfg().make(
            fk_all_pos=arm_output(sensing.fk_clean, sensing.arm, "all_pos"),
            object_pos=self.grasp_frame.object_grasp_pos,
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
            max_delta=0.1,
        )
        self.last_actions, self.fabric_targets = (
            self.control.last_actions,
            self.control.fabric_targets,
        )
        self.success = SuccessChain(
            error=self.object_goal_distance.object_to_goal_error,
            tolerance=self.goal.goal_tolerance,
            object_pos=object_pos,
            workspace=scene.workspace,
            step_dt=step_dt,
            success_timeout=goal.success_timeout,
            truncate_on_success=bool(cfg.truncate_episodes_on_success),
            episode_timeout=curriculum.episode.episode_timeout,
            mean_success=curriculum.mean_success,
        )
        self.in_success, self.dwell = self.success.in_success, self.success.dwell
        self.terminations = self.success.terminations

        # Rewards use the insertion curriculum weights.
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
        # Positive, subtracted by the aggregator. The receptacle
        # and fingertip penalties are built only at a non-zero scale, so a task without
        # them carries no node, sensor or extras key for them.
        self.contact_penalty = ContactPenaltyNodeCfg(
            scale=penalty.contact_penalty_scale,
            use_shaped=True,
            rich_region_size=penalty.contact_penalty_rich_region_size,
            reduction_scalar=penalty.reduction_scalar,
        ).make(
            contact_force=self.contact_sensors.object_target_contact_scalar,
            object_pos=object_pos,
            goal_pos=self.goal.object_goal,
        )
        penalties = [self.contact_penalty.penalty]
        # The robot's and the peg's contact with the board, unshaped: any touch of the board
        # is penalised alike, wherever the peg is.
        self.receptacle_contact_penalty = None
        if penalty.receptacle_contact_penalty_built:
            self.receptacle_contact_penalty = ContactPenaltyNodeCfg(
                scale=penalty.receptacle_contact_penalty_scale, use_shaped=False
            ).make(
                contact_force=self.contact_sensors.receptacle_unwanted_contact_scalar,
                object_pos=object_pos,
                goal_pos=self.goal.object_goal,
            )
            penalties.append(self.receptacle_contact_penalty.penalty)
        # The max over the fingertips of the squared excess, ramped over ADR levels and
        # capped when the spec sets a cap. It reads the contact order, so an order that holds
        # the palm (Kuka-Allegro's) is refused.
        self.fingertip_force_penalty = None
        if penalty.fingertip_force_penalty_built:
            if "palm" in hand.contacts.order:
                raise ValueError(
                    f"spec {spec.name!r} sets fingertip_force_penalty_scale="
                    f"{penalty.fingertip_force_penalty_scale}, but the cell's contact order "
                    f"{hand.contacts.order} holds the palm; the penalty takes the max over "
                    "the fingertips only"
                )
            self.fingertip_force_penalty = ContactForcePenaltyNodeCfg(
                force_input_kind="vector",
                aggregation="max",
                force_threshold=penalty.fingertip_force_penalty_threshold,
                final_scale=penalty.fingertip_force_penalty_scale,
                adr_start=penalty.fingertip_force_penalty_adr_start,
                adr_end=penalty.fingertip_force_penalty_adr_end,
                max_penalty=penalty.fingertip_force_penalty_max,
            ).make(
                adr_level=curriculum.adr_stepper.adr_level,
                forces=[
                    getattr(self.contact_sensors, f"contact_force_{finger}")
                    for finger in hand.contacts.order
                ],
            )
            penalties.append(self.fingertip_force_penalty.penalty)
        self.reward_agg = RewardAggregatorNodeCfg().make(
            terms=[
                self.object_to_goal_reward.out,
                self.lift_reward.out,
                self.hand_to_object_reward.out,
                self.finger_curl_penalty.out,
            ],
            penalties=penalties,
        )
        self.true_objective = TrueObjectiveNodeCfg(max_adr_level=MAX_ADR_LEVEL).make(
            adr_level=curriculum.adr_stepper.adr_level,
            in_success_region=self.in_success.in_success_region,
            total_reward=self.reward_agg.total_reward,
        )

        # Observation-only channels.
        self.contact_forces = ContactForcesObsNodeCfg(finger_order=tuple(hand.contacts.order)).make(
            **{
                finger: getattr(self.contact_sensors, f"contact_force_{finger}")
                for finger in hand.contacts.order
            }
        )
        self.pointcloud = PointcloudMeshNodeCfg().make(
            object_pc_local=self.obj.object_pc_local, object_pos=object_pos, object_rot=object_rot
        )
        self.board_pose = PoseConcatNodeCfg().make(
            pos=self.board.board_pos, rot=self.board.board_quat
        )

        pool = channel_widths(self, sensing, profile)
        self._channels = self._bind_roles(
            obs, {**pool, **self.student_channels(env, cell, spec)}, action_dim=layout.total_dim
        )
        self.obs = obs

    def student_channels(
        self, env: DexProgramEnv, cell: RobotCellCfg, spec: InsertionSpec
    ) -> dict[str, tuple[object, str, int | None]]:
        """A student's own nodes, built before the roles bind, and the channels they add to
        the pool as ``(node, attr, width)``: the teacher and the BC base add none."""
        return {}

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
                        f"which the insertion task does not produce; it produces {sorted(pool)}"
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
        distance = self.object_goal_distance
        extras = {
            "adr_num_increments": self.adr.adr_num_increments.float().mean(),
            "in_success_region": self.in_success.in_success_region.float().mean(),
            "object_to_goal_error": distance.object_to_goal_error.float().mean(),
            "object_vertical_error": distance.object_vertical_error.float().mean(),
            "goal_tolerance": self.goal.goal_tolerance.float().mean(),
            "time_in_success": self.dwell.time_in_success.float().mean(),
            "success_truncated": self.success.success_trunc.success_truncated.float().mean(),
            "object_to_goal_reward": self.object_to_goal_reward.out.mean(),
            "lift_reward": self.lift_reward.out.mean(),
            "hand_to_object_reward": self.hand_to_object_reward.out.mean(),
            "finger_curl_penalty": self.finger_curl_penalty.out.mean(),
            "contact_penalty": self.contact_penalty.penalty.mean(),
            "true_objective_mean": self.true_objective.true_objective_mean.clone(),
            "true_objective": self.true_objective.true_objective.clone(),
        }
        if self.receptacle_contact_penalty is not None:
            extras["receptacle_contact_penalty"] = self.receptacle_contact_penalty.penalty.mean()
        if self.fingertip_force_penalty is not None:
            extras.update(
                fingertip_force_penalty_extras(
                    self.fingertip_force_penalty,
                    self.contact_sensors.num_fingers_in_contact,
                )
            )
        return self.reward_agg.total_reward, extras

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


class DistillInsertionTask(InsertionTask):
    """The BC base replaces the critic with the reposing teacher's trained
    input channels. ``robot_plan`` is the seam a vision student
    overrides with its plan; this base deploys nothing."""

    ROLES = ("policy", "teacher")

    def __init__(
        self,
        env: DexProgramEnv,
        obs: RoleObs,
        *,
        spec: InsertionSpec,
        sim_io: InsertionSimIO | None = None,
    ) -> None:
        super().__init__(env, obs, spec=spec, sim_io=sim_io)
        self.deployment_plan = self.robot_plan()

    def robot_plan(self):
        return NO_DEPLOY


class VisionDistillInsertionTask(VisionStudent, DistillInsertionTask):
    """Stereo vision student: the
    BC base's graph with the fixed stereo pair (``cfg.cameras``, through ``Vision``), the
    fabric's camera collision boxes, auxiliary labels and the robot's deployment
    plan. The policy role reads the images and the robot-side state its layout names; the
    teacher role reads the FMB teacher's trimmed table.

    **Aux labels:** ``object_pos``, ``object_rot_6d``, ``peg_keypoints_flat``,
    ``peg_tight_keypoints_flat`` (the spec's ``aux_keypoint_half_extents_m`` box), ``board_pos``, and
    the contact labels ``fingertip_contact_forces``, ``fingertip_contact_binary``,
    ``object_target_contact_force``, ``object_target_contact_binary`` (threshold
    0.1 N), plus the image masks the background augmentation reads.
    """

    def student_channels(
        self, env: DexProgramEnv, cell: RobotCellCfg, spec: InsertionSpec
    ) -> dict[str, tuple[object, str, int | None]]:
        # the handles the robot's plan reads (tasks/deploy_plan.py StandardRobotTask)
        self.world_yaml_name = table_world(cell).world_yaml_name
        images = self.vision_channels(env, cell, board=self.board)
        object_pos, object_rot = self.object_state.object_pos, self.object_state.object_rot
        self.peg_keypoints_flat = KeypointFlatNodeCfg().make(keypoints=self.peg_keypoints.keypoints)
        self.peg_tight_keypoints = KeypointNodeCfg(
            half_extents=spec.object.aux_keypoint_half_extents_m
        ).make(pos=object_pos, rot=object_rot, scale=self.obj.object_scale)
        self.peg_tight_keypoints_flat = KeypointFlatNodeCfg().make(
            keypoints=self.peg_tight_keypoints.keypoints
        )
        sensors = self.contact_sensors
        self.fingertip_contact_label()
        self.object_target_contact_binary = ContactBinaryNodeCfg(
            threshold=AUX_CONTACT_THRESHOLD
        ).make(forces=sensors.object_target_contact_scalar)
        self._aux = (
            ("object_rot_6d", self.object_rot_6d, "object_rot_6d"),
            ("peg_keypoints_flat", self.peg_keypoints_flat, "out"),
            ("peg_tight_keypoints_flat", self.peg_tight_keypoints_flat, "out"),
            ("board_pos", self.board, "board_pos"),
            ("fingertip_contact_forces", sensors, "fingertip_contact_forces"),
            ("fingertip_contact_binary", self.fingertip_contact_binary, "contact_binary"),
            ("object_target_contact_force", sensors, "object_target_contact_force"),
            ("object_target_contact_binary", self.object_target_contact_binary, "contact_binary"),
        )
        return images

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


class VisuotactileDistillInsertionTask(TactileStudent, VisionDistillInsertionTask):
    """The vision student plus the cell's TacMap rig: the sensor on the peg,
    per-finger anchors from FK of the noisy joints and byte maps' float preprocessing.
    The policy may read
    ``sharpa_tactile_deform`` and ``sharpa_tactile_anchor_xyz``; the five per-finger summaries
    are aux labels. The robot's TacMap bytes enter the policy process raw.

    The cfg controls the sensor's ``tactile.resolution_step``; the family fixes its
    target (the peg's ``MESH_OBJECT_PRIM_TEMPLATE``) and byte threshold
    (``TACTILE_CONTACT_THRESHOLD_UINT8``).
    """


def channel_widths(
    task: InsertionTask, sensing: RobotSensing, profile
) -> dict[str, tuple[object, str, int]]:
    """Map FMB channel names to ``(node, attr, width)`` using each producer's dimensions."""
    hand = active_hand(profile.cfg)
    arm = profile.get_arm_config(sensing.arm)
    joints = profile.num_joints
    bodies = len(arm.fk_body_names["primary"])
    return {
        # q, qd, then each primary body's FK position and velocity
        "proprio": (sensing.proprio_clean, "out", 2 * joints + 6 * bodies),
        "joint_pos_noisy": (sensing.noise_q, "out", joints),
        arm_port(sensing.arm, "fk_pos_noisy"): (
            sensing.fk_noisy,
            arm_port(sensing.arm, "pos"),
            3 * bodies,
        ),
        # the arm unit's joints, then the primary bodies' positions
        "proprio_nominal_delta": (sensing.nominal_delta_clean, "out", arm.num_joints + 3 * bodies),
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
        "object_goal": (task.goal, "object_goal", 3),
        "object_goal_quat": (task.goal, "goal_quat", 4),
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
        "object_target_contact_force": (
            task.contact_sensors,
            "object_target_contact_force",
            3,
        ),
        "pc_obs": (task.pointcloud, "pc_obs", 3 * POINTCLOUD_NUM_POINTS),
        "board_pose": (task.board_pose, "pose", 7),
        # the one flat USD's one-hot, the per-env scale
        "multi_object_idx_onehot": (task.obj, "multi_object_idx_onehot", 1),
        "object_scale": (task.obj, "object_scale", 1),
    }


def _check_adr_entries_read(g: Graph, adr_ref: Ref, table: dict[str, dict[str, object]]) -> None:
    """Refuse an ADR table entry no node of the built graph reads, naming ``group.param``;
    ``adr_ref`` is any output of the value provider. The build itself reads the observation
    annealing entry (``check_observation_annealing``)."""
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
            f"adr_custom_cfg_dict declares {dead}, which no node of the insertion graph reads; "
            "declare only the entries the task reads"
        )


def _check_goal_path_step(cfg: ProgramEnvCfg, goal: InsertionGoalSpec) -> None:
    """Require an annealed path and a held step in ``0 ..= max_increment``."""
    step = cfg.goal_path.step_override
    if not cfg.goal_path.anneal:
        raise ValueError(
            f"cfg.goal_path.step_override={step} holds a step of the annealed goal path, but "
            "cfg.goal_path.anneal is False: the goal is the seat at every level"
        )
    if not 0 <= step <= goal.max_increment:
        raise ValueError(
            f"cfg.goal_path.step_override={step} is not a step of the goal path "
            f"(0 ..= max_increment={goal.max_increment})"
        )


def _no_deployment(cfg: ProgramEnvCfg) -> None:
    """The insertion programs declare no deployment plan, so a host's ``cfg.deploy_build``
    would select members of a plan that does not exist."""
    if (build := deployment_build(cfg)) is not None:
        raise ValueError(
            f"the insertion programs declare no deployment plan (NO_DEPLOY); got cfg.deploy_build={build!r}"
        )


def insertion_graph_name(name: str, spec: InsertionSpec) -> str:
    """The graph name ``check_contract`` selects the node set by: the builder's ``name``
    plus one suffix per penalty the spec builds, in a fixed order (the builders then append
    ``noise_graph_suffix``)."""
    built = {
        NODE.RECEPTACLE_CONTACT_PENALTY: spec.penalty.receptacle_contact_penalty_built,
        NODE.FINGERTIP_FORCE_PENALTY: spec.penalty.fingertip_force_penalty_built,
    }
    return name + "".join(suffix for suffix, node in INSERTION_PENALTY_BLOCKS if built[node])


@register_program_builder("insertion")
def build_insertion_program(
    env: DexProgramEnv,
    *,
    spec: InsertionSpec,
    obs: RoleObs,
) -> Program:
    """Build the teacher (roles ``policy`` / ``critic``) with the task's cell, spec and
    role layouts, under the spec's graph name (``insertion_graph_name`` +
    ``noise_graph_suffix``)."""
    cfg = env.cfg
    _no_deployment(cfg)
    with engine.build(
        insertion_graph_name("insertion", spec) + noise_graph_suffix(cfg.object_rot_noise_mode),
        profile=env.profile,
        info=Info(cfg.scene.num_envs, cfg.sim.device),
    ) as graph:
        task = InsertionTask(env, obs, spec=spec)
    return task.program(graph)


@register_program_builder("insertion_distill")
def build_insertion_distill_program(
    env: DexProgramEnv,
    *,
    spec: InsertionSpec,
    obs: RoleObs,
) -> Program:
    """Build the BC base (roles ``policy`` / ``teacher``; graph ``insertion_distill`` +
    ``noise_graph_suffix``): the insertion graph with the trained reposing teacher's channels."""
    cfg = env.cfg
    _no_deployment(cfg)
    with engine.build(
        insertion_graph_name("insertion_distill", spec)
        + noise_graph_suffix(cfg.object_rot_noise_mode),
        profile=env.profile,
        info=Info(cfg.scene.num_envs, cfg.sim.device),
    ) as graph:
        task = DistillInsertionTask(env, obs, spec=spec)
    return task.program(graph)


@register_program_builder("insertion_vision_distill")
def build_insertion_vision_distill_program(
    env: DexProgramEnv,
    *,
    spec: InsertionSpec,
    obs: RoleObs,
) -> Program:
    """Build the stereo vision student (graph
    ``insertion_graph_name("insertion_distill_vision", spec)`` + ``noise_graph_suffix``); the
    host's ``cfg.deploy_build`` selects one process of its plan."""
    return _build_student_program(
        VisionDistillInsertionTask, "insertion_distill_vision", env, spec=spec, obs=obs
    )


@register_program_builder("insertion_visuotactile_distill")
def build_insertion_visuotactile_distill_program(
    env: DexProgramEnv,
    *,
    spec: InsertionSpec,
    obs: RoleObs,
) -> Program:
    """Build the visuotactile student (graph
    ``insertion_graph_name("insertion_distill_visuotactile", spec)`` + ``noise_graph_suffix``);
    the host's ``cfg.deploy_build`` selects one process of its plan."""
    return _build_student_program(
        VisuotactileDistillInsertionTask, "insertion_distill_visuotactile", env, spec=spec, obs=obs
    )


def _build_student_program(
    task_type: type[VisionDistillInsertionTask],
    name: str,
    env: DexProgramEnv,
    *,
    spec: InsertionSpec,
    obs: RoleObs,
) -> Program:
    cfg = env.cfg
    with engine.build(
        insertion_graph_name(name, spec) + noise_graph_suffix(cfg.object_rot_noise_mode),
        profile=env.profile,
        info=Info(cfg.scene.num_envs, cfg.sim.device),
        deploy=deployment_build(cfg),
    ) as graph:
        task = task_type(env, obs, spec=spec)
    return task.program(graph)
