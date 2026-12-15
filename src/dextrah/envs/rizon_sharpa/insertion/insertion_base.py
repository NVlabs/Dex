"""Shared Rizon-Sharpa insertion simulation and curriculum settings.

Task cfgs supply their table, scene-spawn curriculum, success truncation, spec
and observation tables. Geometry, USDs, goal and penalty facts belong to the
spec. Contact sensing is required; tactile students explicitly add their rig.
"""

from __future__ import annotations

from dataclasses import asdict

from dextrah.compat.isaaclab_cfg import (
    ArticulationCfg,
    InteractiveSceneCfg,
    RigidBodyMaterialCfg,
    SimulationCfg,
    configclass,
)
from dextrah.envs.physics_cfg import DextrahPhysicsCfg
from dextrah.envs.program_env_cfg import (
    GoalPathCfg,
    JointResetCfg,
    ObjectSpawnCfg,
    PhysicsDRCfg,
    ProgramEnvCfg,
    SceneSpawnCfg,
    WrenchCfg,
    physics_dr_initial_ranges,
)
from dextrah.envs.renderer_cfg import DextrahRendererCfg
from dextrah.envs.rizon_sharpa.common import RS_PHYSICS_DR
from dextrah.envs.rizon_sharpa.insertion.spec import POSTTRAIN_GOAL
from dextrah.program.specs.insertion import (
    FMB_REWARD,
    SCENE_SPAWN_ADR_GROUP,
    Range1,
    SceneSpawnSpec,
    spawn_adr_table,
    spawn_table_at_max,
)
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL


def rs_insertion_adr_cfg(
    spawn: SceneSpawnSpec, *, object_to_goal_sharpness: float
) -> dict[str, dict[str, Range1]]:
    """Build the insertion ADR pairs with spec-derived scene-spawn offsets.

    Object orientation noise starts at its full range. The scene validates the
    spawn bounds so the curriculum and geometry cannot diverge."""
    return {
        "object_wrench": {"max_linear_accel": (0.0, 0.0)},
        "object_spawn": {"rotation": (1.0, 1.0)},
        "object_state_noise": {
            "object_pos_noise": (0.0, 0.03),
            "object_pos_bias": (0.0, 0.02),
            "object_rot_noise": (0.0, 0.1),
            "object_rot_bias": (0.0, 0.08),
        },
        "robot_spawn": {
            "joint_pos_noise": (0.0, 0.0),
            "joint_vel_noise": (0.0, 0.0),
        },
        "robot_state_noise": {
            "robot_joint_pos_noise": (0.0, 0.08),
            "robot_joint_pos_bias": (0.0, 0.08),
            "robot_joint_vel_noise": (0.0, 0.18),
            "robot_joint_vel_bias": (0.0, 0.08),
        },
        "reward_weights": {
            "finger_curl_reg": (0.0, 0.0),
            "object_to_goal_sharpness": (object_to_goal_sharpness, object_to_goal_sharpness),
            "lift_weight": (0.0, 0.0),
        },
        "pd_targets": {"velocity_target_factor": (1.0, 1.0)},
        "fabric_params": {
            "damping_gain": (10.0, 10.0),
            "arm_speed_scale": (1.0, 0.5),
            "hand_speed_scale": (1.0, 1.0),
        },
        "observation_annealing": {"coefficient": (0.0, 0.0)},
        SCENE_SPAWN_ADR_GROUP: spawn_table_at_max(spawn_adr_table(spawn)),
    }


@configclass
class RizonSharpaInsertionProgramEnvCfg(ProgramEnvCfg):
    """One object into one fixture, cspace (29-D) relative actions: the fixture and the object
    follow the table, the object spawns free at the spec's offsets (their full range from level
    0), the goal sits at the seat (the BC bases anneal it along the lift-to-insert path), and
    keypoint success at the spec's annealed tolerance, with contact sensing on the five
    fingertips and the palm.
    """

    # ── Timing ──
    sim_dt = 1 / 120.0
    # Physics steps per policy action; together with sim_dt sets the control period.
    decimation = 2
    # Episode horizon in seconds, converted to control steps by the env.
    episode_length_s = 10.0
    # Minimum env steps between reset-time physics randomizations.
    physics_reset_dwell = 0

    # ── Cameras: a teacher renders none ──
    cameras = {}

    # ── Simulation ──
    sim: SimulationCfg = SimulationCfg(
        dt=sim_dt,
        render_interval=4,
        physics_material=RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        physics=DextrahPhysicsCfg(),
    )

    # ── Scene ──
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4096, env_spacing=2.5, replicate_physics=False
    )
    # ClonePlan shared-prototype spawn: one object USD, homogeneous scale.
    objects: ObjectSpawnCfg = ObjectSpawnCfg(spawn_per_env=False)

    # ── Renderer (Hydra-overridable via presets) ──
    renderer_cfg: DextrahRendererCfg = DextrahRendererCfg()

    # ── Robot ──
    profile_cfg = RIZON_SHARPA_CELL.profile_cfg.replace(action_mode="cspace")
    # Contact sensors on.
    robot_cfg: ArticulationCfg = RIZON_SHARPA_CELL.robot_cfg.replace(
        prim_path="/World/envs/env_.*/Robot",
        spawn=RIZON_SHARPA_CELL.robot_cfg.spawn.replace(activate_contact_sensors=True),
    )
    # No per-episode joint-pose randomization (randomize_robot_joint_pos False):
    # the articulation resets to the home pose plus the robot_spawn ADR noise.
    joint_reset: JointResetCfg = JointResetCfg(lower=None, upper=None)

    # ── Object disturbance ──
    # Within 0.3 m of the object, every 60 control steps.
    # Inert while the object_wrench ADR pair is (0, 0); built all the same.
    wrench: WrenchCfg = WrenchCfg(dist_threshold=0.3, trigger_every=60)

    # ── ADR / curriculum ──
    num_adr_increments: int = 50
    # Success-rate threshold for advancing the ADR curriculum.
    success_for_adr: float = 0.4
    # Minimum control steps between ADR changes, independent of episode timing.
    min_steps_for_dr_change = 1000
    # PPO and vision students start with the seated goal; BC cfgs select an annealed path.
    goal_path: GoalPathCfg = GoalPathCfg(anneal=False, step_override=None)
    # Scene-spawn offsets begin at their full range.
    scene_spawn: SceneSpawnCfg = SceneSpawnCfg(full_from_start=True)

    # The physics_dr terms' own ranges at ADR level 0.
    physics_adr_initial_ranges = physics_dr_initial_ranges(RS_PHYSICS_DR)
    # Terminal windows for robot and object physics randomization.
    physics_adr_ranges = {
        "robot_physics_material": {
            "static_friction_range": (0.5, 1.2),
            "dynamic_friction_range": (0.3, 1.0),
            "restitution_range": (0.8, 1.0),
        },
        "robot_joint_stiffness_and_damping": {
            "stiffness_distribution_params": (0.5, 2.0),
            "damping_distribution_params": (0.5, 2.0),
        },
        "robot_joint_friction": {
            "friction_distribution_params": (0.0, 5.0),
        },
        "robot_joint_armature": {
            "armature_distribution_params": (0.01, 1.0),
        },
        "object_physics_material": {
            "static_friction_range": (0.5, 1.2),
            "dynamic_friction_range": (0.3, 1.0),
            "restitution_range": (0.8, 1.0),
        },
        "object_scale_mass": {
            "mass_distribution_params": (0.5, 3.0),
        },
    }

    # The FMB kit's static reward weights, which every task of the family trains
    # with; the task refuses any other.
    static_params_dict = {"reward_weights": asdict(FMB_REWARD)}

    def spawns_objects_per_env(self) -> bool:
        return self.objects.spawn_per_env

    def physics_dr(self) -> dict[str, PhysicsDRCfg]:
        # Robot and object physics share the RS reset-mode event terms.
        return RS_PHYSICS_DR

    PROGRAM: str = "insertion"


RS_POSTTRAIN_BC_GOAL_PATH = GoalPathCfg(anneal=POSTTRAIN_GOAL.anneal_goal_path, step_override=None)
"""The post-training flavours' BC bases' goal path: the shared post-training goal's annealed
path, no held increment. Every BC base also holds the curriculum (``enable_adr_advancement``
off) where its recipe stage starts it, as every BC recipe stage of the RS insertion ids sets."""
