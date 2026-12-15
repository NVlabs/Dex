"""Kuka-Allegro peg-in-board teacher and state-distillation cfgs.

The FMB spec owns peg, board, seat, spawn, goal and reward facts. These cfgs
select simulation, robot, table and curriculum settings for the insertion
program. Geometry overrides belong to the spec, not parallel cfg fields.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from dextrah.assets.kuka_allegro.kuka_allegro import kuka_allegro_biotac_usd_path
from dextrah.compat.isaaclab_cfg import (
    ArticulationCfg,
    InteractiveSceneCfg,
    RigidBodyMaterialCfg,
    SimulationCfg,
    configclass,
)
from dextrah.envs.kuka_allegro.common import KA_PHYSICS_DR, KA_STEREO_CAMERAS
from dextrah.envs.kuka_allegro.insertion.fmb.obs_layouts import (
    KA_FMB_BC,
    KA_FMB_TEACHER,
    KA_FMB_VISION_STUDENT,
)
from dextrah.envs.kuka_allegro.insertion.fmb.spec import KUKA_ALLEGRO_FMB_INSERTION
from dextrah.envs.physics_cfg import DextrahPhysicsCfg
from dextrah.envs.program_env_cfg import (
    GoalPathCfg,
    JointResetCfg,
    ObjectSpawnCfg,
    PhysicsDRCfg,
    ProgramEnvCfg,
    SceneSpawnCfg,
    SphereLightVisualDRCfg,
    TableCfg,
    WrenchCfg,
    physics_dr_initial_ranges,
)
from dextrah.envs.renderer_cfg import DextrahRendererCfg
from dextrah.program.obs_layout import RoleObs
from dextrah.program.specs.insertion import SCENE_SPAWN_ADR_GROUP, scene_spawn_adr_table
from dextrah.robots.kuka_allegro.cell import KUKA_ALLEGRO_CELL


@configclass
class DextrahKukaAllegroCspaceFMBProgramEnvCfg(ProgramEnvCfg):
    """Peg insertion with 23-dimensional relative joint actions.

    A fixed board, the peg spawned free on the table at the spec's ADR-widened offsets,
    the lift-to-insert goal held at the seat (no goal-path annealing), keypoint success
    at the spec's annealed tolerance, the static table (no jitter), contact sensing on
    the fingers' ``*_link_3`` frames and the palm, and the plain PPO teacher's channels.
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
    # ClonePlan shared-prototype spawn: one peg USD, homogeneous scale.
    objects: ObjectSpawnCfg = ObjectSpawnCfg(spawn_per_env=False)

    # ── Renderer (Hydra-overridable via presets) ──
    renderer_cfg: DextrahRendererCfg = DextrahRendererCfg()

    # ── Robot ──
    profile_cfg = KUKA_ALLEGRO_CELL.profile_cfg.replace(action_mode="cspace")
    # Contact sensors on, convex-decomposition biotac fingertips: the USD is the
    # task's asset choice, the one robot_cfg override beyond prim path and sensors.
    robot_cfg: ArticulationCfg = KUKA_ALLEGRO_CELL.robot_cfg.replace(
        prim_path="/World/envs/env_.*/Robot",
        spawn=KUKA_ALLEGRO_CELL.robot_cfg.spawn.replace(
            activate_contact_sensors=True,
            usd_path=kuka_allegro_biotac_usd_path,
        ),
    )
    # No per-episode joint-pose band: the articulation resets to the home pose
    # plus the robot_spawn ADR noise.
    joint_reset: JointResetCfg = JointResetCfg(lower=None, upper=None)

    # ── Object disturbance ──
    # The FMB wrench gate: within 0.10 m of the peg, every 60 steps. Inert while the
    # object_wrench ADR pair below is (0, 0); built all the same.
    wrench: WrenchCfg = WrenchCfg(dist_threshold=0.10, trigger_every=60)

    # ── Table: fixed, the board does not follow a jittered table, which would
    # leave it sunken or floating ──
    table: TableCfg = TableCfg(max_trans=0.0, max_z_rotation=0.0)

    # ── ADR / curriculum ──
    num_adr_increments: int = 50
    # Success-rate threshold for advancing the ADR curriculum.
    success_for_adr: float = 0.4
    # Minimum control steps between ADR changes, independent of episode timing.
    min_steps_for_dr_change = 1000
    # End successful episodes according to the task spec; launch overrides may change this.
    truncate_episodes_on_success: bool = KUKA_ALLEGRO_FMB_INSERTION.goal.truncate_on_success
    # The spec's goal path at the default (post-training can select the seated goal), no
    # held increment.
    goal_path: GoalPathCfg = GoalPathCfg(
        anneal=KUKA_ALLEGRO_FMB_INSERTION.goal.anneal_goal_path, step_override=None
    )
    # Whether scene offset randomization starts at its terminal range.
    scene_spawn: SceneSpawnCfg = SceneSpawnCfg(full_from_start=False)

    # The physics_dr terms' own ranges at ADR level 0.
    physics_adr_initial_ranges = physics_dr_initial_ranges(KA_PHYSICS_DR)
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

    # Scalar ADR pairs for the insertion nodes; scene-spawn offsets derive from the spec.
    # The scene validates those bounds so cfg and geometry cannot diverge.
    adr_custom_cfg_dict = {
        "object_wrench": {"max_linear_accel": (0.0, 0.0)},
        "object_spawn": {"rotation": (1.0, 1.0)},
        "object_state_noise": {
            "object_pos_noise": (0.0, 0.03),
            "object_pos_bias": (0.0, 0.02),
            "object_rot_noise": (0.0, 0.1),
            "object_rot_bias": (0.0, 0.08),
        },
        "robot_spawn": {"joint_pos_noise": (0.0, 0.0), "joint_vel_noise": (0.0, 0.0)},
        "robot_state_noise": {
            "robot_joint_pos_noise": (0.0, 0.08),
            "robot_joint_pos_bias": (0.0, 0.08),
            "robot_joint_vel_noise": (0.0, 0.18),
            "robot_joint_vel_bias": (0.0, 0.08),
        },
        "reward_weights": {
            "finger_curl_reg": (0.0, 0.0),
            "object_to_goal_sharpness": (15.0, 15.0),
            "lift_weight": (0.0, 0.0),
        },
        "pd_targets": {"velocity_target_factor": (1.0, 1.0)},
        "fabric_params": {
            "damping_gain": (10.0, 10.0),
            "arm_speed_scale": (1.0, 0.5),
            "hand_speed_scale": (1.0, 1.0),
        },
        "observation_annealing": {"coefficient": (0.0, 0.0)},
        SCENE_SPAWN_ADR_GROUP: scene_spawn_adr_table(KUKA_ALLEGRO_FMB_INSERTION),
    }

    # The spec's static reward weights; the task refuses any other.
    static_params_dict = {"reward_weights": asdict(KUKA_ALLEGRO_FMB_INSERTION.reward)}

    def spawns_objects_per_env(self) -> bool:
        return self.objects.spawn_per_env

    def physics_dr(self) -> dict[str, PhysicsDRCfg]:
        # Robot and object physics share the KA reset-mode event terms.
        return KA_PHYSICS_DR

    PROGRAM: str = "insertion"

    def obs_layouts(self) -> RoleObs:
        return KA_FMB_TEACHER

    def program_inputs(self) -> dict[str, Any]:
        return {
            "spec": KUKA_ALLEGRO_FMB_INSERTION,
            "obs": self.obs_layouts(),
        }


@configclass
class DextrahKukaAllegroCspaceFMBBCProgramEnvCfg(DextrahKukaAllegroCspaceFMBProgramEnvCfg):
    """State BC with the reposing teacher's observation channels.

    The curriculum holds where the recipe's BC stage starts it, and the goal path anneals where
    the teacher's spec seats it: every BC recipe stage of this id sets both, so a bare launch
    runs what those stages run."""

    # Hold the configured curriculum level throughout distillation.
    enable_adr_advancement = False
    # Insertion goal-path curriculum and optional held increment.
    goal_path: GoalPathCfg = GoalPathCfg(anneal=True, step_override=None)

    PROGRAM: str = "insertion_distill"

    def obs_layouts(self) -> RoleObs:
        return KA_FMB_BC


@configclass
class DextrahKukaAllegroCspaceFMBDistillVisionProgramEnvCfg(
    DextrahKukaAllegroCspaceFMBProgramEnvCfg
):
    """Stereo student of the KA FMB teacher, at its checkpoint's ADR level.

    The teacher's scene, goal and physics curriculum stay intact. The policy observes
    the cell's stereo pair and robot state; insertion keypoints supervise an auxiliary head.
    """

    cameras = KA_STEREO_CAMERAS
    # The cameras see the lighting, the board and the scene textures, so the student
    # randomizes all three, accepting Newton's reduced set. The curriculum holds at the
    # teacher's level, where a level-grown texture pool would never grow: the full pool
    # is sampled from the start.
    visual_dr: SphereLightVisualDRCfg = SphereLightVisualDRCfg(
        allow_partial_newton=True,
        randomize_sphere_light=True,
        randomize_board_materials=True,
        texture_curriculum_full_from_start=True,
    )
    enable_adr_advancement = False

    def __post_init__(self) -> None:
        super().__post_init__()
        # Render on every control step so camera reads follow the physics cadence.
        self.sim.render_interval = self.decimation

    PROGRAM: str = "insertion_vision_distill"

    def obs_layouts(self) -> RoleObs:
        return KA_FMB_VISION_STUDENT
