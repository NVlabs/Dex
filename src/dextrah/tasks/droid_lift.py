"""The Droid lift: pick a cube and lift it to a fixed goal with the Droid FR3's parallel gripper.

The teacher composes the shared parts in their order (``Curriculum``, the program's
``DroidLiftScene`` on ``RobotRig``, ``RobotSensing``, ``ActionFabric``, ``SuccessChain``,
``GripperLiftRewards``). The last holds the finger contacts, the engagement-gated goal reward,
the grasp reward with its contact and lift gates, the action-rate penalty and the deadband contact
penalty. The program sums them in its own ``reward_agg``. It drives the profile's ``pose`` mode
through the home-centred mapping on the primitive fabric. The cell supplies the gripper, its
contact fingers and FK point offsets, the fabric world, the table asset and the material shaders.
The registered cfg supplies the role layouts, the grasp spec (`GraspSpec`) and the contact
penalty's deadband knob, and its module states the action-rate weight and the two gate
sharpnesses as task facts (`ACTION_RATE_WEIGHT`, `GOAL_GATE_SHARPNESS`, `LIFTED_GATE_SHARPNESS`).
The stereo student adds the cell's left and right cameras and the standard robot's plan, the
fabric coming up at the home palm pose with the gripper open.

Registers (in order): ``Tick``, the curriculum, the scene, ``constants``, the sensing,
``object_goal_distance``, ``hand2obj_dist``, ``hand2object_obs``, ``wrench``, the action fabric,
the success chain, the gripper lift rewards, ``reward_agg``, ``true_objective``. The student then
registers its cameras, their preprocessing and ``visual_randomization``.

Declared behaviour:

- The out-of-bounds box is derived from the droid_fr3_boxes world and the spawn hull
  (`TableWorkspace.from_world`). At the cfg's 0.05 m and 5 deg table jitter it is
  x (-1.407, 0.027), y +-0.581, z_min -0.08. Termination only.
- The critic's `hand_forces` is the two fingers' net contact forces. Policy, eval and deploy
  do not read the channel.
- The finger FK points widen the profile joints to the mimic joint angles (`mimic_expansion`),
  so the finger columns of `proprio`, `3pt_hand2object` and the nominal delta, and the rewards
  that read them (the hand-to-object reward, the goal and grasp engagement gates and the grasp's
  squeeze axis), follow the fingers the simulator moves. The nominal FK stays at the body
  origins, without the point offsets, the reference the nominal delta is measured from.
- The policy's nominal delta channel is `nominal_delta_noisy`, the name of the policy process's
  output port that the deploy host matches the agent yaml's channels against.
- The home-centred mapping commands the gripper in [0, 0.4] rad, half its 0.8 rad range, so the
  grasp's closure (q over the 0.8 rad limit) reaches about 0.5 on air and the 0.6 closure cap only
  acts on overshoot.
- The spawn draws its joint noise over the 13 simulated joints and writes the 8 actuated ones.
- A reset env observes zero finger forces on its reset step.
- The grasp is always contact-gated.
- The contact penalty is always built. Its ADR `contact_penalty/scale` ramp is the one switch,
  and a zero ramp turns it off.
- The fabric comes up alone at the home palm pose with the gripper open.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import torch
from dex_tensors import engine
from dex_tensors.engine import Tick

from dextrah.nodes.camera_rig import renders_rgb, resolve_camera_rig
from dextrah.nodes.gripper import HomeCenteredActionTargetsNodeCfg
from dextrah.nodes.kinematics import ConstantsNodeCfg
from dextrah.nodes.scene.mesh_object import MeshObjectSourceNodeCfg
from dextrah.nodes.scene.sim_io import scene_renderer_type
from dextrah.nodes.scene.table import TableSourceNodeCfg
from dextrah.program.bases import Info
from dextrah.program.contract import arm_output, arm_port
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
from .gripper_lift_rewards import GripperLiftRewards, LiftRewardWeights
from .nodes.params import WrenchNodeCfg
from .nodes.rewards import RewardAggregatorNodeCfg, TrueObjectiveNodeCfg
from .observations.geometry import (
    CenterGoalDistanceNodeCfg,
    Hand2ObjectObsNodeCfg,
    MeshPointDistanceNodeCfg,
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
    from dextrah.nodes.gripper import FingerContactSim
    from dextrah.nodes.scene.adr_stepper import ADRStepperSim
    from dextrah.nodes.scene.articulation import ArticulationSim
    from dextrah.nodes.scene.camera import CameraSim
    from dextrah.nodes.scene.mesh_object import MeshObjectSim
    from dextrah.nodes.scene.table import TableSim
    from dextrah.program.obs_layout import RoleObs
    from dextrah.program.specs.gripper_lift import GraspSpec

    from .nodes.adr import ADRValueProviderNode
    from .observations.geometry import MeshQuery

# The student's rig: the cell's stereo pair, the left eye first.
STEREO_STREAMS = ("left", "right")


class DroidLiftScene:
    """The Droid lift's scene sources, all privileged (they own Isaac Lab scene objects).

    Registers (in order): ``ground``, ``lighting``, ``articulation`` (the shared ``RobotRig``),
    then ``obj`` (the mesh library), ``table``. A reset draws the object about the spawn centre
    at the ADR widths, ``height_above_table`` over the live table top. The scene nodes read no
    ``env.cfg``: the task resolves every value below onto their cfgs.

    Args:
        env: the Isaac Lab env.
        tick: the sim tick the sources refresh on.
        adr: the curriculum's value provider (spawn-noise and spawn-width ranges).
        reset_robots_on_first_only / robot_cfg / renderer_type / joint_rand_lower /
            joint_rand_upper / ground_visible: the ``RobotRig``'s. The renderer is also the
            mesh source's.
        objects_dir / spawn_objects_per_env / object_scale_min / object_scale_max: the mesh
            library, its scene-setup mode and its scale range.
        x_center / y_center / left_right_offset / height_above_table: the spawn centre.
        world_yaml_name / table_usd: the cell's fabric world and table asset.
        table_max_trans / table_max_z_rotation: the table jitter, in metres and radians.
        declared_table_pose: the deploy host's declared table pose, or None.
        articulation_io / object_io / table_io: the sources' ``sim_io``, None for the real sim.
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
        objects_dir: str,
        spawn_objects_per_env: bool,
        object_scale_min: float,
        object_scale_max: float,
        x_center: float,
        y_center: float,
        left_right_offset: float,
        height_above_table: float,
        world_yaml_name: str,
        table_usd: str,
        table_max_trans: float,
        table_max_z_rotation: float,
        declared_table_pose: Sequence[Sequence[float]] | None,
        articulation_io: ArticulationSim | None = None,
        object_io: MeshObjectSim | None = None,
        table_io: TableSim | None = None,
    ) -> None:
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
        self.ground, self.lighting = robot_rig.ground, robot_rig.lighting
        self.articulation = robot_rig.articulation
        self.obj = MeshObjectSourceNodeCfg(
            x_center=x_center,
            y_center=y_center,
            left_right_offset=left_right_offset,
            height_above_table=height_above_table,
            usd_subprim_path="",
            newton_collider=AuthoredMeshHull(),
            objects_dir=objects_dir,
            spawn_objects_per_env=spawn_objects_per_env,
            renderer_type=renderer_type,
            object_scale_min=object_scale_min,
            object_scale_max=object_scale_max,
        ).make(
            env,
            refresh_on=tick.tick,
            spawn_x_width=adr.object_spawn_x_width_spawn,
            spawn_y_width=adr.object_spawn_y_width_spawn,
            spawn_rotation=adr.object_spawn_rotation,
            sim_io=object_io,
        )
        self.table = TableSourceNodeCfg(
            world_yaml_name=world_yaml_name,
            table_usd=table_usd,
            max_trans=table_max_trans,
            max_z_rotation=table_max_z_rotation,
            declared_pose=declared_table_pose,
        ).make(env, sim_io=table_io)


@dataclass(frozen=True)
class DroidLiftSimIO:
    """The Droid lift's simulator dependencies, one per sim-touching source, None for the real
    sim. ``camera`` serves the stereo student's cameras only (``DroidLiftDistillTask``)."""

    articulation: ArticulationSim | None = None
    mesh_object: MeshObjectSim | None = None
    table: TableSim | None = None
    adr: ADRStepperSim | None = None
    mesh_query: MeshQuery | None = None
    contacts: FingerContactSim | None = None
    camera: CameraSim | None = None


class DroidLiftTask:
    """Register the Droid lift inside an engine build block and expose its five env hooks.

    `grasp` holds the grasp reward's task knobs, `action_rate_weight` scales the squared
    step-to-step action change, `goal_gate_sharpness` and `lifted_gate_sharpness` set the
    steepness of the goal reward's engagement gate and the grasp's lift gate, 1/m, and
    `contact_penalty_deadband_n` is the non-grasp finger force charged nothing, N. The contact
    penalty's scale is the curriculum's `contact_penalty/scale`. `sim_io` hands each source its
    simulator dependency, None for the real sim. The observation hook emits each of `ROLES` as
    its layout in `obs` names it.
    """

    deployment_plan = NO_DEPLOY
    deployment_regions = None
    # The roles the hook emits. RoleObs.check refuses a table that declares any other set.
    ROLES: tuple[str, ...] = ("policy", "critic")

    def __init__(
        self,
        env: DexProgramEnv,
        obs: RoleObs,
        *,
        grasp: GraspSpec,
        action_rate_weight: float,
        goal_gate_sharpness: float,
        lifted_gate_sharpness: float,
        contact_penalty_deadband_n: float,
        sim_io: DroidLiftSimIO | None = None,
    ) -> None:
        if sim_io is None:
            sim_io = DroidLiftSimIO()
        elif not isinstance(sim_io, DroidLiftSimIO):
            raise TypeError(
                f"DroidLiftTask: sim_io must be a DroidLiftSimIO; got {type(sim_io).__name__}"
            )
        cfg, profile = env.cfg, env.profile
        if not cfg.objects.use_mesh:
            raise ValueError(
                "DroidLiftTask spawns the objects.dir mesh library: objects.use_mesh must be True"
            )
        if not cfg.cameras and sim_io.camera is not None:
            raise ValueError(
                f"DroidLiftTask: the cfg declares no cameras but sim_io.camera={sim_io.camera!r}; "
                "it would reach nothing"
            )
        cell = robot_cell(profile.cfg.name)
        hand = active_hand(profile.cfg)
        rig = table_world(cell)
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
        adr = self.adr
        scene = DroidLiftScene(
            env,
            tick=self.sim_tick,
            adr=adr,
            reset_robots_on_first_only=cfg.reset_robots_on_first_only,
            robot_cfg=cfg.robot_cfg,
            renderer_type=scene_renderer_type(cfg),
            joint_rand_lower=cfg.joint_reset.lower,
            joint_rand_upper=cfg.joint_reset.upper,
            ground_visible=not renders_rgb(cfg.cameras),
            objects_dir=cfg.objects.dir,
            spawn_objects_per_env=cfg.objects.spawn_per_env,
            object_scale_min=cfg.objects.scale_min,
            object_scale_max=cfg.objects.scale_max,
            x_center=cfg.spawn.x_center,
            y_center=cfg.spawn.y_center,
            left_right_offset=cfg.spawn.left_right_offset,
            height_above_table=cfg.spawn.height_above_table,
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
        self.fk_noisy, self.arm = sensing.fk_noisy, sensing.arm
        self.object_state, self.fk_nominal = sensing.object_state, sensing.fk_nominal
        self.proprio_clean = sensing.proprio_clean
        self.nominal_delta_clean = sensing.nominal_delta_clean
        self.nominal_delta_noisy = sensing.nominal_delta_noisy
        self.task_obs_clean, self.task_obs_noisy = sensing.task_obs_clean, sensing.task_obs_noisy
        object_goal_distance = CenterGoalDistanceNodeCfg().make(
            object_pos=self.object_state.object_pos, object_goal=self.constants.object_goal
        )
        hand2obj_dist = MeshPointDistanceNodeCfg(max_depth=cfg.mesh_distance_max_m).make(
            env,
            fk_all_pos=arm_output(sensing.fk_clean, sensing.arm, "all_pos"),
            object_pos=self.obj.object_root_pos,
            object_quat=self.obj.object_root_quat,
            env_origins=self.articulation.env_origins,
            object_source=self.obj,
            sim_io=sim_io.mesh_query,
        )
        # The channel keeps the primary bodies, which lead `all_fk_body_names` and so the
        # distance columns: the TCP and the two inner fingers.
        self.num_hand2object_points = len(arm.fk_body_names["primary"])
        self.hand2object_obs = Hand2ObjectObsNodeCfg(
            num_points_per_arm=self.num_hand2object_points
        ).make(per_arm_dists=[hand2obj_dist.dists])
        # The Kuka-Allegro and Rizon-Sharpa lift's re-roll cadence (lift.py), a task fact.
        self.wrench = WrenchNodeCfg(dist_threshold=0.3, trigger_every=60).make(
            env,
            object_pos=self.object_state.object_pos,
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
            # The gripper's one joint is commanded directly: pose mode takes no synergy basis.
            hand_pca_eigenvectors=None,
            hand_pca_offset=None,
            palm_body_name=hand.palm_body,
            **self.camera_rig.fabric_kwargs,
            # The profile name is fabrics-sim's robot config name (droid_fr3.yaml).
            robot_config=profile.cfg.name,
            world_name=rig.world_yaml_name,
            policy_period=step_dt,
            # Zero action is the home palm pose and the home gripper.
            action_mapping_cfg=HomeCenteredActionTargetsNodeCfg(arm_idx=arm_index),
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
            spawn_widths_xy=(
                widest_spawn_width(spawn["x_width_spawn"]),
                widest_spawn_width(spawn["y_width_spawn"]),
            ),
        )
        # A deploy plant's declared table pose carries the training envelope to that table.
        declared = declared_table_pose(cfg)
        if declared is not None:
            workspace = workspace.at_declared_pose(declared, robot_base_z=self._robot_base_z)
        self.success = SuccessChain(
            error=object_goal_distance.object_to_goal_error,
            tolerance=cfg.goal.tolerance,
            object_pos=self.object_state.object_pos,
            workspace=workspace,
            step_dt=step_dt,
            # Seconds in the goal region before a success truncation, as in lift.py.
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
        self.rewards = GripperLiftRewards(
            env,
            tick=self.sim_tick,
            profile=profile,
            hand=hand,
            robot_prim_path=cfg.robot_cfg.prim_path,
            world_yaml_name=rig.world_yaml_name,
            scene=scene,
            sensing=sensing,
            goal_error=object_goal_distance.object_to_goal_error,
            vertical_error=object_goal_distance.object_vertical_error,
            hand2obj_dists=hand2obj_dist.dists,
            policy_actions=self.policy_actions,
            weights=LiftRewardWeights.from_curriculum(adr, curriculum.static),
            grasp=grasp,
            action_rate_weight=action_rate_weight,
            goal_gate_sharpness=goal_gate_sharpness,
            lifted_gate_sharpness=lifted_gate_sharpness,
            contact_penalty_deadband_n=contact_penalty_deadband_n,
            contacts_io=sim_io.contacts,
        )
        self.reward_agg = RewardAggregatorNodeCfg().make(
            terms=list(self.rewards.terms()), penalties=list(self.rewards.penalties())
        )
        self.contacts = self.rewards.contacts
        # The ADR ramp's top level, as in lift.py.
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
        self.rewards.step()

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
            **self.rewards.extras(),
            "true_objective_mean": self.true_objective.true_objective_mean.clone(),
            "true_objective": self.true_objective.true_objective.clone(),
        }
        return self.reward_agg.total_reward, extras

    def observation_channels(self) -> dict[str, tuple[object, str]]:
        """Every channel a Droid lift layout may name, as the `(node, output)` the hook reads,
        by the layouts' channel names."""
        return {
            "joint_pos_noisy": (self.noise_q, "out"),
            arm_port(self.arm, "fk_pos_noisy"): (self.fk_noisy, arm_port(self.arm, "pos")),
            "object_state_noisy": (self.task_obs_noisy, "object_state_noisy"),
            "object_goal": (self.constants, "object_goal"),
            f"{self.num_hand2object_points}pt_hand2object": (self.hand2object_obs, "out"),
            "last_actions": (self.last_actions, "last_actions"),
            "fabric_q": (self.fabric, "fabric_q"),
            "nominal_delta_noisy": (self.nominal_delta_noisy, "out"),
            "proprio": (self.proprio_clean, "out"),
            "hand_forces": (self.contacts, "hand_forces"),
            "measured_joint_torque": (self.articulation, "measured_joint_torque"),
            "object_state": (self.task_obs_clean, "object_state"),
            "proprio_nominal_delta": (self.nominal_delta_clean, "out"),
        }

    @cached_property
    def _obs_reads(self) -> dict[str, tuple[tuple[str, object, str], ...]]:
        """Per role in ``ROLES`` that ``obs`` declares, its layout's ``(name, node, output)``
        reads in layout order, resolved at the first observation (in ``program()``, the
        build's capture). A role the table lacks is left for ``RoleObs.check`` to name."""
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


class DroidLiftDistillTask(DroidLiftTask):
    """The stereo student: the teacher's graph, the cell's left and right cameras (``cfg.cameras``
    must declare exactly ``STEREO_STREAMS``) and the standard robot's plan. The fabric comes up
    alone at the zero action's targets, the home palm pose and the open gripper. The ``teacher``
    role is the teacher's policy input, for DAgger."""

    ROLES = ("policy", "critic", "teacher")

    def __init__(
        self,
        env: DexProgramEnv,
        obs: RoleObs,
        *,
        grasp: GraspSpec,
        action_rate_weight: float,
        goal_gate_sharpness: float,
        lifted_gate_sharpness: float,
        contact_penalty_deadband_n: float,
        sim_io: DroidLiftSimIO | None = None,
    ) -> None:
        cfg = env.cfg
        if tuple(cfg.cameras) != STEREO_STREAMS:
            raise ValueError(
                f"the Droid lift student renders the cell's stereo pair {list(STEREO_STREAMS)}; "
                f"cfg.cameras declares {list(cfg.cameras)}"
            )
        super().__init__(
            env,
            obs,
            grasp=grasp,
            action_rate_weight=action_rate_weight,
            goal_gate_sharpness=goal_gate_sharpness,
            lifted_gate_sharpness=lifted_gate_sharpness,
            contact_penalty_deadband_n=contact_penalty_deadband_n,
            sim_io=sim_io,
        )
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
        self.deployment_plan = standard_robot_plan(self)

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


def _build(
    graph_base: str,
    task_type: type[DroidLiftTask],
    env: DexProgramEnv,
    obs: RoleObs,
    *,
    grasp: GraspSpec,
    action_rate_weight: float,
    goal_gate_sharpness: float,
    lifted_gate_sharpness: float,
    contact_penalty_deadband_n: float,
) -> Program:
    """Build ``task_type`` under ``graph_base`` + ``noise_graph_suffix``, the name
    ``check_contract`` keys on, for the process ``deployment_build`` names."""
    cfg = env.cfg
    with engine.build(
        graph_base + noise_graph_suffix(cfg.object_rot_noise_mode),
        profile=env.profile,
        info=Info(cfg.scene.num_envs, cfg.sim.device),
        deploy=deployment_build(cfg),
    ) as graph:
        task = task_type(
            env,
            obs,
            grasp=grasp,
            action_rate_weight=action_rate_weight,
            goal_gate_sharpness=goal_gate_sharpness,
            lifted_gate_sharpness=lifted_gate_sharpness,
            contact_penalty_deadband_n=contact_penalty_deadband_n,
        )
    return task.program(graph)


@register_program_builder("droid_lift")
def build_droid_lift_program(
    env: DexProgramEnv,
    obs: RoleObs,
    *,
    grasp: GraspSpec,
    action_rate_weight: float,
    goal_gate_sharpness: float,
    lifted_gate_sharpness: float,
    contact_penalty_deadband_n: float,
) -> Program:
    """Build the teacher, graph ``droid_lift`` + ``noise_graph_suffix``."""
    return _build(
        "droid_lift",
        DroidLiftTask,
        env,
        obs,
        grasp=grasp,
        action_rate_weight=action_rate_weight,
        goal_gate_sharpness=goal_gate_sharpness,
        lifted_gate_sharpness=lifted_gate_sharpness,
        contact_penalty_deadband_n=contact_penalty_deadband_n,
    )


@register_program_builder("droid_lift_distill")
def build_droid_lift_distill_program(
    env: DexProgramEnv,
    obs: RoleObs,
    *,
    grasp: GraspSpec,
    action_rate_weight: float,
    goal_gate_sharpness: float,
    lifted_gate_sharpness: float,
    contact_penalty_deadband_n: float,
) -> Program:
    """Build the stereo student, graph ``droid_lift_distill`` + ``noise_graph_suffix``."""
    return _build(
        "droid_lift_distill",
        DroidLiftDistillTask,
        env,
        obs,
        grasp=grasp,
        action_rate_weight=action_rate_weight,
        goal_gate_sharpness=goal_gate_sharpness,
        lifted_gate_sharpness=lifted_gate_sharpness,
        contact_penalty_deadband_n=contact_penalty_deadband_n,
    )
