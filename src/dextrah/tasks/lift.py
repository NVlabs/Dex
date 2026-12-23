"""Lift programs with ordered Dict observation channels.

The Kuka-Allegro cspace and pose/PCA teachers and the Rizon-Sharpa teacher share the
fixed-goal reward and success chains; the cell supplies the active hand, collision world,
table asset and robot material shaders.
The distillation variant adds stereo observations and the standard robot's deployment
plan; the mono-depth student renders the left eye's depth alone and the state student
reads the teacher's privileged channels, so neither declares a plan. The registered env
cfg supplies the role layouts and its profile names the indexed cell.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import torch
from dex_tensors import engine
from dex_tensors.engine import Tick

from dextrah.nodes.camera_rig import NoCameraMaskCfg, renders_rgb, resolve_camera_rig
from dextrah.nodes.kinematics import ConstantsNodeCfg
from dextrah.nodes.scene.mesh_object import MeshObjectSourceNodeCfg
from dextrah.nodes.scene.primitive_object import PrimitiveObjectSourceNodeCfg
from dextrah.nodes.scene.sim_io import scene_renderer_type
from dextrah.nodes.scene.table import TableSourceNodeCfg
from dextrah.program.bases import Info
from dextrah.program.contract import LIFT_DISTILL_RIGS, arm_output, arm_port
from dextrah.program.deploy import NO_DEPLOY, validate_deployment
from dextrah.program.mesh_colliders import AuthoredMeshHull
from dextrah.program.obs_layout import check_observation_annealing
from dextrah.program.registry import register_program_builder
from dextrah.robots import robot_cell
from dextrah.robots.base import create_action_layout
from dextrah.robots.cell import active_arm, active_hand, table_world

from .action_fabric import ActionFabric
from .curriculum import Curriculum
from .deploy_plan import deployment_build, standard_robot_plan
from .nodes.params import WrenchNodeCfg
from .nodes.rewards import (
    ExpRewardNodeCfg,
    QuadPenaltyNodeCfg,
    RewardAggregatorNodeCfg,
    TrueObjectiveNodeCfg,
)
from .observations.geometry import (
    CenterGoalDistanceNodeCfg,
    Hand2ObjectObsNodeCfg,
    MeshPointDistanceNodeCfg,
    PointDistanceNodeCfg,
)
from .robot_rig import RobotRig
from .robot_sensing import RobotSensing, noise_graph_suffix
from .success_chain import SuccessChain
from .table_workspace import TableWorkspace, declared_table_pose, widest_spawn_width
from .vision import Vision

if TYPE_CHECKING:
    from collections.abc import Sequence

    from dex_tensors.engine import Graph, Program, ProgressiveStatefulNode
    from isaaclab.assets import ArticulationCfg

    from dextrah.envs.dex_program_env import DexProgramEnv
    from dextrah.nodes.scene.adr_stepper import ADRStepperSim
    from dextrah.nodes.scene.articulation import ArticulationSim
    from dextrah.nodes.scene.camera import CameraSim
    from dextrah.nodes.scene.mesh_object import MeshObjectSim
    from dextrah.nodes.scene.table import TableSim
    from dextrah.program.deploy import ComplementProcess, Process
    from dextrah.program.obs_layout import RoleObs

    from .nodes.adr import ADRValueProviderNode
    from .observations.geometry import MeshQuery


@dataclass(frozen=True)
class PrimitiveSpawnFrame:
    """The primitive object source's spawn frame: setup pose and reset centre.

    ``x_center`` / ``y_center`` / ``spawn_z`` are the one-time ``setup_scene`` pose;
    ``x_center`` / ``y_center`` plus the arm-side ``left_right_offset`` centre every
    reset's draw, ``height_above_table`` over the live table top — the source's four
    spawn-centre knobs.
    """

    x_center: float
    y_center: float
    left_right_offset: float
    spawn_z: float
    height_above_table: float


@dataclass(frozen=True)
class MeshSpawnCentre:
    """The mesh object source's lift spawn centre: the four knobs every reset draws
    about at the ADR widths — ``x_center`` / ``y_center`` plus the arm-side
    ``left_right_offset``; ``height_above_table`` over the live table top. Not the
    FMB peg's ``MeshSpawnFrame`` (a fixed pose): the lift keeps the source's
    ``spawn_frame`` None.
    """

    x_center: float
    y_center: float
    left_right_offset: float
    height_above_table: float


class LiftScene:
    """The lift's scene sources, all privileged (they own Isaac Lab scene objects).

    Registers (in order): ``ground``, ``lighting``, ``articulation`` (the shared
    ``RobotRig``), then ``obj``, ``table``.
    The object source is the mesh library or the primitive set on ``use_mesh_objects``;
    both carry the same wiring and the same node name.

    Each source's spawn centre is the lift's, passed as the active branch's frame; the
    other branch's frame is refused (it would reach nothing) and a missing one fails:

    - primitive — a ``PrimitiveSpawnFrame``: ``x_center`` / ``y_center`` / ``spawn_z`` set
      the one-time ``setup_scene`` pose and ``x_center`` / ``y_center`` /
      ``left_right_offset`` / ``height_above_table`` are the source's four spawn-centre
      knobs, so a reset's centre is the frame's.
    - mesh — a ``MeshSpawnCentre``: ``x_center`` / ``y_center`` / ``left_right_offset`` /
      ``height_above_table`` are the source's four spawn-centre knobs (required with its
      ``spawn_frame`` None, which the lift keeps: its ADR-width spawn, not the FMB peg's
      ``MeshSpawnFrame``).

    The scene nodes read no ``env.cfg``: the builders resolve every value above onto the node
    cfgs (DESIGN.md, *Nodes read wires, not the env*).

    Args:
        env: the Isaac Lab env.
        tick: the sim tick the sources refresh on.
        adr: the curriculum's value provider (spawn-noise and spawn-width ranges).
        reset_robots_on_first_only: the env cfg's flag, passed to the ``RobotRig``.
        robot_cfg / renderer_type: the env cfg's robot asset and renderer
            (``scene_renderer_type``, None = headless), passed to the ``RobotRig``; the
            renderer also to the mesh source.
        joint_rand_lower / joint_rand_upper: per-joint reset bounds, or None.
        ground_visible: whether the ``RobotRig``'s ground draws: False for a task whose
            cameras render RGB.
        use_mesh_objects: the visdex mesh library (True) or the primitive set.
        objects_dir / spawn_objects_per_env: the env cfg's mesh library and scene-setup
            mode (``objects.dir`` / ``objects.spawn_per_env``), passed to the mesh source.
        object_scale_min / object_scale_max: the object scale range.
        primitive_spawn: the primitive source's spawn frame, required when
            ``use_mesh_objects`` is False and refused when it is True.
        mesh_spawn: the mesh source's spawn centre, required when
            ``use_mesh_objects`` is True and refused when it is False.
        world_yaml_name: the fabric world the table pose comes from.
        table_usd: the table asset.
        table_max_trans / table_max_z_rotation: the env cfg's table jitter (metres;
            radians), passed to the table source.
        declared_table_pose: the deploy host's declared table pose
            (``declared_table_pose(cfg)``), or None; passed to the table source.
        articulation_io / object_io / table_io: the sources' ``sim_io``; None =
            the real sim. ``object_io`` is the mesh source's and is refused when
            ``use_mesh_objects`` is False.
    """

    def __init__(
        self,
        env: DexProgramEnv,
        *,
        tick: Tick,
        adr: ADRValueProviderNode,
        reset_robots_on_first_only: bool,
        robot_cfg: ArticulationCfg,
        renderer_type: str | None,
        joint_rand_lower: list[float] | None,
        joint_rand_upper: list[float] | None,
        ground_visible: bool,
        use_mesh_objects: bool,
        objects_dir: str | None,
        spawn_objects_per_env: bool,
        object_scale_min: float,
        object_scale_max: float,
        primitive_spawn: PrimitiveSpawnFrame | None,
        mesh_spawn: MeshSpawnCentre | None,
        world_yaml_name: str,
        table_usd: str,
        table_max_trans: float,
        table_max_z_rotation: float,
        declared_table_pose: Sequence[Sequence[float]] | None,
        articulation_io: ArticulationSim | None = None,
        object_io: MeshObjectSim | None = None,
        table_io: TableSim | None = None,
    ) -> None:
        if not use_mesh_objects and object_io is not None:
            raise ValueError(
                f"LiftScene: use_mesh_objects=False but object_io={object_io!r}; only the "
                "primitive source is built and it takes no sim_io, so it would reach nothing"
            )
        if use_mesh_objects:
            if primitive_spawn is not None:
                raise ValueError(
                    f"LiftScene: use_mesh_objects=True but primitive_spawn={primitive_spawn!r}; "
                    "only the mesh source is built, so a primitive frame would reach nothing"
                )
            if mesh_spawn is None:
                raise ValueError(
                    "LiftScene: use_mesh_objects=True needs mesh_spawn (a MeshSpawnCentre); got None"
                )
        else:
            if mesh_spawn is not None:
                raise ValueError(
                    f"LiftScene: use_mesh_objects=False but mesh_spawn={mesh_spawn!r}; "
                    "only the primitive source is built, so a mesh spawn centre would reach nothing"
                )
            if primitive_spawn is None:
                raise ValueError(
                    "LiftScene: use_mesh_objects=False needs primitive_spawn (a PrimitiveSpawnFrame); got None"
                )
        robot_rig = RobotRig(
            env,
            tick=tick,
            adr=adr,
            reset_robots_on_first_only=reset_robots_on_first_only,
            robot_cfg=robot_cfg,
            renderer_type=renderer_type,
            joint_rand_lower=joint_rand_lower,
            joint_rand_upper=joint_rand_upper,
            ground_visible=ground_visible,
            sim_io=articulation_io,
        )
        self.ground, self.lighting, self.articulation = (
            robot_rig.ground,
            robot_rig.lighting,
            robot_rig.articulation,
        )
        object_wiring = dict(
            refresh_on=tick.tick,
            spawn_x_width=adr.object_spawn_x_width_spawn,
            spawn_y_width=adr.object_spawn_y_width_spawn,
            spawn_rotation=adr.object_spawn_rotation,
        )
        if use_mesh_objects:
            self.obj = MeshObjectSourceNodeCfg(
                x_center=mesh_spawn.x_center,
                y_center=mesh_spawn.y_center,
                left_right_offset=mesh_spawn.left_right_offset,
                height_above_table=mesh_spawn.height_above_table,
                usd_subprim_path="",
                newton_collider=AuthoredMeshHull(),
                objects_dir=objects_dir,
                spawn_objects_per_env=spawn_objects_per_env,
                renderer_type=renderer_type,
                object_scale_min=object_scale_min,
                object_scale_max=object_scale_max,
            ).make(env, **object_wiring, sim_io=object_io)
        else:
            self.obj = PrimitiveObjectSourceNodeCfg(
                x_center=primitive_spawn.x_center,
                y_center=primitive_spawn.y_center,
                left_right_offset=primitive_spawn.left_right_offset,
                height_above_table=primitive_spawn.height_above_table,
                spawn_z=primitive_spawn.spawn_z,
                object_scale_min=object_scale_min,
                object_scale_max=object_scale_max,
            ).make(env, **object_wiring)
        self.table = TableSourceNodeCfg(
            world_yaml_name=world_yaml_name,
            table_usd=table_usd,
            max_trans=table_max_trans,
            max_z_rotation=table_max_z_rotation,
            declared_pose=declared_table_pose,
        ).make(env, sim_io=table_io)


@dataclass(frozen=True)
class LiftSimIO:
    """The lift's simulator dependencies, one per sim-touching source; None = the real sim.
    ``mesh_object`` and ``mesh_query`` serve the mesh-library build only; ``camera`` the
    vision student's cameras only (``DistillLiftTask``)."""

    articulation: ArticulationSim | None = None
    mesh_object: MeshObjectSim | None = None
    table: TableSim | None = None
    adr: ADRStepperSim | None = None
    mesh_query: MeshQuery | None = None
    camera: CameraSim | None = None


class LiftTask:
    """Register the lift inside an engine build block and expose its five env hooks.

    ``finger_curl_gate_min_dist`` gates the finger-curl penalty on the hand's distance to
    the object; ``None`` keeps the penalty always on. ``sim_io`` hands each source
    its simulator dependency; None selects the real simulator.

    The observation hook emits each of ``ROLES`` as its layout names it in ``obs`` (the
    cfg's table): every name is looked up in ``observation_channels``, so a layout that
    drops or reorders channels needs no hook of its own.
    """

    deployment_plan = NO_DEPLOY
    deployment_regions = None
    # The roles the hook emits; RoleObs.check refuses a table that declares any other set.
    ROLES: tuple[str, ...] = ("policy", "critic")

    def __init__(
        self,
        env: DexProgramEnv,
        obs: RoleObs,
        *,
        finger_curl_gate_min_dist: float | None = None,
        sim_io: LiftSimIO | None = None,
    ) -> None:
        if sim_io is None:
            sim_io = LiftSimIO()
        elif not isinstance(sim_io, LiftSimIO):
            raise TypeError(f"LiftTask: sim_io must be a LiftSimIO; got {type(sim_io).__name__}")
        cfg, profile = env.cfg, env.profile
        cell = robot_cell(profile.cfg.name)
        if not cfg.objects.use_mesh and sim_io.mesh_query is not None:
            raise ValueError(
                f"LiftTask: objects.use_mesh=False but sim_io.mesh_query={sim_io.mesh_query!r}; "
                "the centre-distance node takes no sim_io, so it would reach nothing"
            )
        if not cfg.cameras and sim_io.camera is not None:
            raise ValueError(
                f"LiftTask: the cfg declares no cameras but sim_io.camera={sim_io.camera!r}; it would reach nothing"
            )
        hand = active_hand(profile.cfg)
        rig = table_world(cell)
        if hand.pca is None:
            raise ValueError("LiftTask requires the active hand to declare a PCA basis")
        self.profile = profile
        self.rig = rig
        self.world_yaml_name = rig.world_yaml_name
        self._robot_base_z = float(profile.cfg.robot_base_pos[2])
        self._decimation = cfg.decimation
        check_observation_annealing(cfg.adr_custom_cfg_dict)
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
        scene = LiftScene(
            env,
            tick=self.sim_tick,
            adr=adr,
            reset_robots_on_first_only=cfg.reset_robots_on_first_only,
            robot_cfg=cfg.robot_cfg,
            renderer_type=scene_renderer_type(cfg),
            joint_rand_lower=cfg.joint_reset.lower,
            joint_rand_upper=cfg.joint_reset.upper,
            ground_visible=not renders_rgb(cfg.cameras),
            use_mesh_objects=cfg.objects.use_mesh,
            objects_dir=cfg.objects.dir,
            spawn_objects_per_env=cfg.objects.spawn_per_env,
            object_scale_min=cfg.objects.scale_min,
            object_scale_max=cfg.objects.scale_max,
            primitive_spawn=None
            if cfg.objects.use_mesh
            else PrimitiveSpawnFrame(
                x_center=cfg.spawn.x_center,
                y_center=cfg.spawn.y_center,
                left_right_offset=cfg.spawn.left_right_offset,
                spawn_z=0.4,
                height_above_table=cfg.spawn.height_above_table,
            ),
            mesh_spawn=MeshSpawnCentre(
                x_center=cfg.spawn.x_center,
                y_center=cfg.spawn.y_center,
                left_right_offset=cfg.spawn.left_right_offset,
                height_above_table=cfg.spawn.height_above_table,
            )
            if cfg.objects.use_mesh
            else None,
            world_yaml_name=rig.world_yaml_name,
            table_usd=rig.table_usd,
            table_max_trans=cfg.table.max_trans,
            table_max_z_rotation=cfg.table.max_z_rotation,
            declared_table_pose=declared_table_pose(cfg),
            articulation_io=sim_io.articulation,
            object_io=sim_io.mesh_object,
            table_io=sim_io.table,
        )
        self.articulation, self.obj, self.table = scene.articulation, scene.obj, scene.table
        self.constants = ConstantsNodeCfg(
            produce_object_goal=True, object_goal=tuple(cfg.goal.position)
        ).make()
        sensing = RobotSensing(
            scene=scene,
            curriculum=curriculum,
            constants=self.constants,
            profile=profile,
            arm=arm_index,
            robot_height=self._robot_base_z,
            object_rot_noise_mode=cfg.object_rot_noise_mode,
            fk_point_offsets=hand.fk_point_offsets,
        )
        self.noise_q, self.noise_qd = sensing.noise_q, sensing.noise_qd
        self.fk_noisy = sensing.fk_noisy
        self.object_state, self.fk_nominal = sensing.object_state, sensing.fk_nominal
        self.proprio_clean = sensing.proprio_clean
        self.nominal_delta_clean = sensing.nominal_delta_clean
        self.nominal_delta_noisy = sensing.nominal_delta_noisy
        self.task_obs_clean, self.task_obs_noisy = sensing.task_obs_clean, sensing.task_obs_noisy
        object_goal_distance = CenterGoalDistanceNodeCfg().make(
            object_pos=self.object_state.object_pos, object_goal=self.constants.object_goal
        )
        if cfg.objects.use_mesh:
            hand2obj_dist = MeshPointDistanceNodeCfg(max_depth=cfg.mesh_distance_max_m).make(
                env,
                fk_all_pos=arm_output(sensing.fk_clean, sensing.arm, "all_pos"),
                object_pos=self.obj.object_root_pos,
                object_quat=self.obj.object_root_quat,
                env_origins=self.articulation.env_origins,
                object_source=self.obj,
                sim_io=sim_io.mesh_query,
            )
        else:
            hand2obj_dist = PointDistanceNodeCfg().make(
                fk_all_pos=arm_output(sensing.fk_clean, sensing.arm, "all_pos"),
                object_pos=self.object_state.object_pos,
            )
        # The channel keeps the primary bodies, which lead ``all_fk_body_names`` and so the
        # distance columns.
        self.num_hand2object_points = len(arm.fk_body_names["primary"])
        self.hand2object_obs = Hand2ObjectObsNodeCfg(
            num_points_per_arm=self.num_hand2object_points
        ).make(per_arm_dists=[hand2obj_dist.dists])
        # Re-sample directions every 60 steps; the hand-near-object radius is 0.3 m.
        self.wrench = WrenchNodeCfg(dist_threshold=0.3, trigger_every=60).make(
            env,
            object_pos=self.object_state.object_pos,
            per_arm_fk=[arm_output(sensing.fk_clean, sensing.arm, "pos")],
            object_mass=self.obj.object_mass,
            episode_step_count=curriculum.episode.episode_step_count,
            max_linear_accel=adr.object_wrench_max_linear_accel,
        )
        # Fixed eyes and unrendered fixed mounts contribute collision boxes; robot spheres
        # cover a hand-mounted eye.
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
            **self.camera_rig.fabric_kwargs,
            # The profile name also identifies fabrics-sim's robot config.
            robot_config=profile.cfg.name,
            world_name=rig.world_yaml_name,
            policy_period=step_dt,
            max_delta=0.1,
        )
        self.action_mapping, self.last_actions = (
            self.control.action_mapping,
            self.control.last_actions,
        )
        self.fabric = self.control.fabric
        self.palm_pose, self.fabric_targets = self.control.palm_pose, self.control.fabric_targets
        spawn = cfg.adr_custom_cfg_dict["object_spawn"]
        workspace = TableWorkspace.from_world(
            self.world_yaml_name,
            table_max_trans=cfg.table.max_trans,
            table_max_z_rotation=cfg.table.max_z_rotation,
            spawn_center_xy=(cfg.spawn.x_center, cfg.spawn.y_center),
            left_right_offset=cfg.spawn.left_right_offset,
            active_arms=profile.active_arms,
            # The ADR interpolates each pair from [0] to [1] and the spawn nodes scale a signed
            # width about the centre, so the widest spawn is the pair's largest magnitude.
            spawn_widths_xy=(
                widest_spawn_width(spawn["x_width_spawn"]),
                widest_spawn_width(spawn["y_width_spawn"]),
            ),
        )
        # The deploy plant declares the cell's table pose on the cfg (deployment/program/sim_worker.py).
        # ``declared_table_pose`` reads that one fact — an absent field or None is "no declared
        # pose" — and spells the key, for the table source (the scene above) and the box alike.
        # The table node places a declared pose exactly; the box carries the training envelope
        # to it.
        declared = declared_table_pose(cfg)
        if declared is not None:
            workspace = workspace.at_declared_pose(declared, robot_base_z=self._robot_base_z)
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
        )
        self.in_success, self.dwell = self.success.in_success, self.success.dwell
        self.success_metric, self.terminations = (
            self.success.success_metric,
            self.success.terminations,
        )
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
        self.finger_curl_penalty = QuadPenaltyNodeCfg(
            hand_slice=(arm.hand_joint_slice.start, arm.hand_joint_slice.stop),
            target_q=hand.idle_q,
            gate_min_dist=finger_curl_gate_min_dist,
        ).make(
            env,
            joint_pos=self.articulation.joint_pos,
            weight=adr.reward_weights_finger_curl_reg,
            gate_dists=None if finger_curl_gate_min_dist is None else hand2obj_dist.dists,
        )
        # Σ terms (in this order) → total_reward; success-at-full-ADR → true_objective
        self.reward_agg = RewardAggregatorNodeCfg().make(
            terms=[
                self.object_to_goal_reward.out,
                self.lift_reward.out,
                self.hand_to_object_reward.out,
                self.finger_curl_penalty.out,
            ]
        )
        self.true_objective = TrueObjectiveNodeCfg(max_adr_level=49.0).make(
            adr_level=curriculum.adr_stepper.adr_level,
            in_success_region=self.in_success.in_success_region,
            total_reward=self.reward_agg.total_reward,
        )
        self.obs = obs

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
        extras = {
            "adr_num_increments": self.adr.adr_num_increments.float().mean(),
            "in_success_region": self.in_success.in_success_region.float().mean(),
            "object_to_goal_reward": self.object_to_goal_reward.out.mean(),
            "lift_reward": self.lift_reward.out.mean(),
            "hand_to_object_reward": self.hand_to_object_reward.out.mean(),
            "finger_curl_penalty": self.finger_curl_penalty.out.mean(),
            "true_objective_mean": self.true_objective.true_objective_mean.clone(),
            "true_objective": self.true_objective.true_objective.clone(),
        }
        return self.reward_agg.total_reward, extras

    def observation_channels(self) -> dict[str, tuple[object, str]]:
        """Every channel a lift layout may name, as the ``(node, output)`` the hook reads.
        ``RoleObs.check`` requires each name to identify one tensor."""
        arm = active_arm(self.profile.cfg)
        return {
            "joint_pos_noisy": (self.noise_q, "out"),
            arm_port(arm, "fk_pos_noisy"): (self.fk_noisy, arm_port(arm, "pos")),
            "object_state_noisy": (self.task_obs_noisy, "object_state_noisy"),
            "object_goal": (self.constants, "object_goal"),
            "hand2object": (self.hand2object_obs, "out"),
            # Student policies read hand2object, the teacher's name: DAgger surgery seeds policy
            # normalizers by name. It never name-matches the critic, so the student critic
            # layouts keep this name (KA 5pt_hand2object, RS 6pt_hand2object).
            f"{self.num_hand2object_points}pt_hand2object": (self.hand2object_obs, "out"),
            "last_actions": (self.last_actions, "last_actions"),
            "fabric_q": (self.fabric, "fabric_q"),
            "nominal_delta_noisy": (self.nominal_delta_noisy, "out"),
            "proprio": (self.proprio_clean, "out"),
            "measured_joint_torque": (self.articulation, "measured_joint_torque"),
            "object_state": (self.task_obs_clean, "object_state"),
            "nominal_delta": (self.nominal_delta_clean, "out"),
            "proprio_nominal_delta": (self.nominal_delta_clean, "out"),
        }

    @cached_property
    def _obs_reads(self) -> dict[str, tuple[tuple[str, object, str], ...]]:
        """Per role in ``ROLES`` that ``obs`` declares, its layout's ``(name, node, output)``
        reads in layout order, resolved at the first observation (in ``program()``, the
        build's capture); a role the table lacks is left for ``RoleObs.check`` to name."""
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


class DistillLiftTask(LiftTask):
    """Vision student with the teacher's state channels and the standard robot's plan, on the
    camera rig ``cfg.cameras`` declares (``LIFT_DISTILL_RIGS``; each image at its own render
    size, in declaration order).
    ``finger_curl_gate_min_dist`` is the student cfg's ``finger_curl_gate.min_dist`` (``None`` =
    always on); it
    need not be the teacher's (the RS students train always on beside a gated teacher).
    ``sim_io`` is the lift's, its ``camera`` making the cameras' sensors."""

    ROLES = ("policy", "critic", "teacher")

    def __init__(
        self,
        env: DexProgramEnv,
        obs: RoleObs,
        *,
        finger_curl_gate_min_dist: float | None = None,
        sim_io: LiftSimIO | None = None,
    ) -> None:
        super().__init__(
            env, obs, finger_curl_gate_min_dist=finger_curl_gate_min_dist, sim_io=sim_io
        )
        cfg = env.cfg
        self.vision = Vision(
            env,
            tick=self.sim_tick,
            rig=self.camera_rig,
            allow_partial_newton=cfg.visual_dr.allow_partial_newton,
            texture_curriculum_full_from_start=cfg.visual_dr.texture_curriculum_full_from_start,
            num_adr_increments=cfg.num_adr_increments,
            adr_increments=self.adr.adr_num_increments,
            robot_shader_subpaths=self.rig.robot_shader_subpaths,
            table_shader_subpath=self.rig.table_shader_subpath,
            board=None,
            randomize_board_materials=cfg.visual_dr.randomize_board_materials,
            articulation=self.articulation,
            sim_io=None if sim_io is None else sim_io.camera,
        )
        self.raw_images, self.images = self.vision.raw_images, self.vision.images
        self.deployment_plan = self.robot_plan()

    def robot_plan(self) -> list[Process | ComplementProcess]:
        """The standard robot's plan: its sensors and cameras feed every student input."""
        return standard_robot_plan(self)

    def observation_channels(self) -> dict[str, tuple[object, str]]:
        """The teacher's channels and the policy images."""
        images = {name: (ref.node, ref.attr) for name, ref in self.vision.images.items()}
        return {**super().observation_channels(), **images}

    def pre_physics_step(self, actions: torch.Tensor) -> None:
        """Advance the cameras' delay rings at the cycle's start (``Vision.step``)."""
        self.vision.step()
        super().pre_physics_step(actions)

    def get_observations(
        self,
    ) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, torch.Tensor]]:
        obs, extras = super().get_observations()
        return obs, {**extras, **self.vision.policy_masks()}


class DepthDistillLiftTask(DistillLiftTask):
    """Mono-depth student: the left fixed eye renders depth alone (the cfg's camera selects
    the rig) and the policy reads that image beside the stereo student's state channels.
    No robot publishes a depth image today, so it declares no plan."""

    def __init__(self, env: DexProgramEnv, obs: RoleObs) -> None:
        cameras = env.cfg.cameras
        if (
            tuple(cameras) != ("left",)
            or tuple(cameras["left"].data_types) != ("depth",)
            or not isinstance(cameras["left"].mask, NoCameraMaskCfg)
        ):
            raise ValueError("the depth student requires only a left depth camera without masks")
        super().__init__(env, obs)

    def robot_plan(self):
        return NO_DEPLOY


class StateDistillLiftTask(LiftTask):
    """State student: the teacher's privileged policy channels under the teacher's names
    (DAgger surgery seeds each normalizer from the teacher's), the vision students' critic,
    and the teacher's policy channels as its teacher role. It reads the simulated object
    pose no robot sensor supplies, so like the teacher it declares no plan; its graph is the
    teacher's (only the observation roles differ)."""

    ROLES = ("policy", "critic", "teacher")


@register_program_builder("lift")
def build_lift_program(
    env: DexProgramEnv,
    obs: RoleObs,
    *,
    finger_curl_gate_min_dist: float | None = None,
) -> Program:
    """Build the teacher with the task's cell and role layouts, for the process
    ``deployment_build`` names; ``finger_curl_gate_min_dist`` is the cfg's
    ``finger_curl_gate.min_dist`` (``None`` = always on). The graph is ``lift`` +
    ``noise_graph_suffix``."""
    cfg = env.cfg
    deploy_build = deployment_build(cfg)
    with engine.build(
        "lift" + noise_graph_suffix(cfg.object_rot_noise_mode),
        profile=env.profile,
        info=Info(cfg.scene.num_envs, cfg.sim.device),
        deploy=deploy_build,
    ) as graph:
        task = LiftTask(env, obs, finger_curl_gate_min_dist=finger_curl_gate_min_dist)
    return task.program(graph)


@register_program_builder("lift_distill")
def build_lift_distill_program(
    env: DexProgramEnv,
    obs: RoleObs,
    *,
    finger_curl_gate_min_dist: float | None = None,
) -> Program:
    """Build the vision student, for the process ``deployment_build`` names;
    ``finger_curl_gate_min_dist`` is the cfg's ``finger_curl_gate.min_dist`` (``None`` = always
    on). The graph is the declared rig's (``LIFT_DISTILL_RIGS``, keyed by ``cfg.cameras``'
    stream names in order) + ``noise_graph_suffix`` (``check_contract`` keys on it).

    Raises:
        ValueError: ``cfg.cameras`` is no declared rig.
    """
    cfg = env.cfg
    streams = tuple(cfg.cameras)
    if streams not in LIFT_DISTILL_RIGS:
        raise ValueError(
            f"the lift vision student's cameras {list(streams)} are no declared rig; the "
            f"declared rigs are {[list(rig) for rig in LIFT_DISTILL_RIGS]}"
        )
    deploy_build = deployment_build(cfg)
    with engine.build(
        LIFT_DISTILL_RIGS[streams] + noise_graph_suffix(cfg.object_rot_noise_mode),
        profile=env.profile,
        info=Info(cfg.scene.num_envs, cfg.sim.device),
        deploy=deploy_build,
    ) as graph:
        task = DistillLiftTask(
            env,
            obs,
            finger_curl_gate_min_dist=finger_curl_gate_min_dist,
        )
    return task.program(graph)


@register_program_builder("lift_state_distill")
def build_lift_state_distill_program(env: DexProgramEnv, obs: RoleObs) -> Program:
    """Build the state student on the teacher's graph (``lift`` + ``noise_graph_suffix``:
    the same nodes, only the observation roles differ, so ``check_contract`` holds it to
    the teacher's set)."""
    cfg = env.cfg
    deploy_build = deployment_build(cfg)
    with engine.build(
        "lift" + noise_graph_suffix(cfg.object_rot_noise_mode),
        profile=env.profile,
        info=Info(cfg.scene.num_envs, cfg.sim.device),
        deploy=deploy_build,
    ) as graph:
        task = StateDistillLiftTask(env, obs)
    return task.program(graph)


@register_program_builder("lift_depth_distill")
def build_lift_depth_distill_program(env: DexProgramEnv, obs: RoleObs) -> Program:
    """Build the mono-depth student (graph ``lift_distill_depth`` + ``noise_graph_suffix``:
    the teacher's nodes and
    the camera, nothing re-coloured or preprocessed)."""
    cfg = env.cfg
    deploy_build = deployment_build(cfg)
    with engine.build(
        "lift_distill_depth" + noise_graph_suffix(cfg.object_rot_noise_mode),
        profile=env.profile,
        info=Info(cfg.scene.num_envs, cfg.sim.device),
        deploy=deploy_build,
    ) as graph:
        task = DepthDistillLiftTask(env, obs)
    return task.program(graph)
