"""KA lift task family on the env-program engine.

Task cfgs subclass ``ProgramEnvCfg`` for the shared curriculum and runtime
assembly, and declare their sim, scene, robot and task values here.

The program contract: ``build_program`` (the method the generic
``DexProgramEnv`` driver dispatches to) plus the fields the builder reads.
``dextrah.envs.finalize_env_cfg`` checks ``isinstance(env_cfg, ProgramEnvCfg)``. The program
env exposes ordered Dict channels under ``policy``/``critic`` (plus ``teacher`` for
distillation); the shipped dex-rl agent yamls (``agents/dex_rl_ppo_cfg.yaml`` and the three DAgger students'
``agents/dex_rl_dagger{,_state,_depth}_cfg.yaml``) name those channels. Deployment uses
the program's explicit plan; the teachers and the state and depth students declare none.
"""

from __future__ import annotations

import math
from typing import Any

from dextrah.compat.isaaclab_cfg import (
    ArticulationCfg,
    InteractiveSceneCfg,
    RigidBodyMaterialCfg,
    SimulationCfg,
    configclass,
)
from dextrah.envs.kuka_allegro.common import KA_PHYSICS_DR, KA_STEREO_CAMERAS
from dextrah.envs.kuka_allegro.lift.obs_layouts import (
    KA_LIFT_DEPTH_STUDENT,
    KA_LIFT_STATE_STUDENT,
    KA_LIFT_STUDENT,
    KA_LIFT_TEACHER,
)
from dextrah.envs.physics_cfg import DextrahPhysicsCfg
from dextrah.envs.program_env_cfg import (
    FixedGoalCfg,
    JointResetCfg,
    ObjectSetCfg,
    PhysicsDRCfg,
    ProgramEnvCfg,
    SpawnCenterCfg,
    TableCfg,
    VisualDRCfg,
    physics_dr_initial_ranges,
)
from dextrah.envs.renderer_cfg import DextrahRendererCfg
from dextrah.nodes.camera_rig import NoCameraMaskCfg
from dextrah.program.obs_layout import RoleObs
from dextrah.program.specs import LIFT_MESH_DISTANCE_MAX_M
from dextrah.robots.kuka_allegro.cell import KUKA_ALLEGRO_CELL

# The depth student observes the left eye alone, depth only, with no mask augmentation.
_KA_DEPTH_CAMERAS = {
    "left": KA_STEREO_CAMERAS["left"].replace(data_types=("depth",), mask=NoCameraMaskCfg()),
}

# The cspace teacher's objects: a single primitive (use_mesh False; the pose variants spawn the
# visdex mesh library) on the ClonePlan shared-prototype spawn path.
KA_LIFT_OBJECTS = ObjectSetCfg(
    spawn_per_env=False, dir="visdex_objects", use_mesh=False, scale_min=1.0, scale_max=1.0
)
# The spawn box centre; no offset for a single arm.
KA_LIFT_SPAWN = SpawnCenterCfg(
    x_center=-0.55, y_center=0.1, left_right_offset=0.0, height_above_table=0.4
)


@configclass
class DextrahKukaAllegroLiftProgramEnvCfg(ProgramEnvCfg):
    """Lift-to-target on the program path, cspace (23D) actions.

    Fixed goal point, center-distance success at the default 0.1
    tolerance, the ADR/static curriculum (lift reward annealed 5→0,
    nonzero finger-curl regularization), wrench perturbations on, no
    gravity annealing, no reorient-style joint-pose randomization.
    Observation roles expose ordered Dict channels. Fabric stepping retains
    the existing program cadence.
    Table jitter is identical on both physics backends.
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

    # ── Renderer (Hydra-overridable via presets) ──
    # DextrahRendererCfg is a PresetCfg with default RTX plus alternate
    # leaves such as newton_renderer and ovrtx. Hydra resolves the
    # selected leaf before overrides, so RTX quality settings live on
    # env.renderer_cfg.global_settings.* after preset resolution.
    renderer_cfg: DextrahRendererCfg = DextrahRendererCfg()
    # Texture, lighting and material randomization consumed by the scene sources.
    visual_dr: VisualDRCfg = VisualDRCfg(
        allow_partial_newton=True,
        texture_curriculum_full_from_start=False,
        randomize_board_materials=False,
    )

    # ── Robot ──
    profile_cfg = KUKA_ALLEGRO_CELL.profile_cfg.replace(action_mode="cspace")
    # No contact sensors — the lift task has no contact obs.
    robot_cfg: ArticulationCfg = KUKA_ALLEGRO_CELL.robot_cfg.replace(
        prim_path="/World/envs/env_.*/Robot"
    )
    # No per-episode joint-pose randomization: the home pose plus the robot_spawn ADR
    # noise. A run that wants it states the KA reposing task's band
    # (KUKA_ALLEGRO_REPOSING.start.joint_pos_lower / joint_pos_upper).
    joint_reset: JointResetCfg = JointResetCfg(lower=None, upper=None)

    # ── Fabric ──
    # The program path runs the unified GlobalFabric in monolithic mode
    # (integrating inside the program via capture_fabric); its plant knobs
    # (impl, decimation, inverse impl, cuda-graph) are fixed by the fabric
    # node cfgs, NOT declared here — a knob this cfg cannot honor is a
    # silently-wrong config waiting to burn GPU-days.

    # ── Task geometry / object spawning ──
    goal: FixedGoalCfg = FixedGoalCfg(tolerance=0.1, position=(-0.5, 0.0, 0.75))
    mesh_distance_max_m: float = LIFT_MESH_DISTANCE_MAX_M
    # Object library, geometry and scaling consumed by the task scene.
    objects: ObjectSetCfg = KA_LIFT_OBJECTS
    # Object spawn distribution consumed by the task scene.
    spawn: SpawnCenterCfg = KA_LIFT_SPAWN

    # ── Table pose jitter: metres and radians, on both physics backends ──
    table: TableCfg = TableCfg(max_trans=0.05, max_z_rotation=5.0 * (math.pi / 180.0))

    # ── ADR / curriculum ──
    num_adr_increments: int = 50
    # Success-rate threshold for advancing the ADR curriculum.
    success_for_adr: float = 0.4
    # Five 10 s episodes of env steps (decimation 2 at 120 Hz).
    min_steps_for_dr_change = 3000

    # The physics_dr terms' own ranges at ADR level 0.
    physics_adr_initial_ranges = physics_dr_initial_ranges(KA_PHYSICS_DR)
    # Max ranges for scene physics randomization (friction, mass,
    # stiffness), interpolated as ADR advances. Hydra-overridable.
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

    # Scalar ADR curriculum: how noise, reward weights, fabric params, and
    # spawn ranges interpolate as ADR advances. Hydra-overridable.
    adr_custom_cfg_dict = {
        "object_wrench": {"max_linear_accel": (0.0, 10.0)},
        "object_spawn": {
            "x_width_spawn": (0.0, 0.5),
            "y_width_spawn": (0.0, 0.8),
            "rotation": (0.0, 1.0),
        },
        "object_state_noise": {
            "object_pos_noise": (0.0, 0.03),
            "object_pos_bias": (0.0, 0.02),
            "object_rot_noise": (0.0, 0.1),
            "object_rot_bias": (0.0, 0.08),
        },
        "robot_spawn": {"joint_pos_noise": (0.0, 0.35), "joint_vel_noise": (0.0, 1.0)},
        "robot_state_noise": {
            "robot_joint_pos_noise": (0.0, 0.08),
            "robot_joint_pos_bias": (0.0, 0.08),
            "robot_joint_vel_noise": (0.0, 0.18),
            "robot_joint_vel_bias": (0.0, 0.08),
        },
        "reward_weights": {
            "finger_curl_reg": (0.01, 0.005),
            "object_to_goal_sharpness": (15.0, 20.0),
            "lift_weight": (5.0, 0.0),
        },
        # Velocities are transmitted at every ADR level; the fabric's speed
        # control is the ADR-annealed velocity-cap scales (arm slows to
        # 0.5x at max ADR, hand stays at full speed)
        "pd_targets": {"velocity_target_factor": (1.0, 1.0)},
        "fabric_params": {
            "damping_gain": (10.0, 10.0),
            "arm_speed_scale": (1.0, 0.5),
            "hand_speed_scale": (1.0, 1.0),
        },
        "observation_annealing": {"coefficient": (0.0, 0.0)},
        # Inert here: the lift program has no gravity node.
        "gravity": {"z_component": (0.0, -9.81)},
    }

    # ── Rewards ──
    static_params_dict = {
        "reward_weights": {
            "object_to_goal_weight": 5.0,
            "lift_sharpness": 8.5,
            "hand_to_object_weight": 1.0,
            "hand_to_object_sharpness": 10.0,
        },
    }

    def spawns_objects_per_env(self) -> bool:
        return self.objects.spawn_per_env

    def physics_dr(self) -> dict[str, PhysicsDRCfg]:
        return KA_PHYSICS_DR

    PROGRAM: str = "lift"

    def obs_layouts(self) -> RoleObs:
        return KA_LIFT_TEACHER

    def program_inputs(self) -> dict[str, Any]:
        return {
            "obs": self.obs_layouts(),
        }


@configclass
class DextrahKukaAllegroLiftPoseProgramEnvCfg(DextrahKukaAllegroLiftProgramEnvCfg):
    """Lift visdex meshes with 11-D palm-pose and PCA actions.

    Goal, curriculum and rewards are inherited from the cspace lift cfg;
    the layout derives last_actions width from the selected action mode.
    """

    # The cell profile selects palm-pose and PCA actions.
    profile_cfg = KUKA_ALLEGRO_CELL.profile_cfg

    # Mesh objects start 0.1 m above the table.
    objects = KA_LIFT_OBJECTS.replace(use_mesh=True)
    # Object spawn distribution consumed by the task scene.
    spawn = KA_LIFT_SPAWN.replace(height_above_table=0.1)


@configclass
class DextrahKukaAllegroLiftDistillProgramEnvCfg(DextrahKukaAllegroLiftPoseProgramEnvCfg):
    """Stereo vision distillation: the pose lift task + the student obs chain
    (camera → image preproc) and the student deployment plan —
    ``DistillLiftTask``. get_observations returns
    PER-KEY dict-mode obs; the student agent yaml's obs_groups maps them;
    the ``teacher`` role carries the state teacher's ordered Dict channels."""

    # the robot's vetted stereo pair (DistillLiftTask reads it); cameras
    # also switch the fabric to the raw eager substep loop
    # (the adapter's CUDA-graph self-capture segfaults with the RTX
    # renderer live on the device)
    cameras = KA_STEREO_CAMERAS
    # Students restart at success to sample another demonstration; teachers run to the horizon.
    truncate_episodes_on_success = True

    def __post_init__(self) -> None:
        super().__post_init__()
        # 60Hz camera rendering to match decimation=2 (and the real
        # RealSense fps). The base render_interval=4 (30Hz)
        # cadence crashes the distill run at the first student forward:
        # an async fault in the renderer/camera output path (SIGSEGV on
        # 8 GPU, wedge on 1 GPU). Identical config trains with
        # render_interval=2 and dies with 4.
        self.sim.render_interval = 2

    PROGRAM: str = "lift_distill"

    def obs_layouts(self) -> RoleObs:
        return KA_LIFT_STUDENT


@configclass
class DextrahKukaAllegroLiftDistillStateProgramEnvCfg(DextrahKukaAllegroLiftPoseProgramEnvCfg):
    """State distillation on the program path: the pose lift task, no camera (the
    teacher's render cadence), and a DAgger student observing the pose teacher's policy
    channels under their names (``KA_LIFT_STATE_STUDENT``, the ``obs`` group of
    ``lift/agents/dex_rl_dagger_state_cfg.yaml``) with the same channels as its
    ``teacher`` role — ``StateDistillLiftTask``, which declares no deployment plan."""

    PROGRAM: str = "lift_state_distill"

    def obs_layouts(self) -> RoleObs:
        return KA_LIFT_STATE_STUDENT


@configclass
class DextrahKukaAllegroLiftDistillDepthProgramEnvCfg(DextrahKukaAllegroLiftDistillProgramEnvCfg):
    """Mono-depth distillation on the program path: the stereo student's task (its 60 Hz
    render cadence included) with the left eye rendering depth alone, and a DAgger student
    observing that depth image and the stereo student's state channels
    (``KA_LIFT_DEPTH_STUDENT``) — ``DepthDistillLiftTask``, which declares no deployment
    plan."""

    # Left depth stream consumed by the mono-depth student observation chain.
    cameras = _KA_DEPTH_CAMERAS

    PROGRAM: str = "lift_depth_distill"

    def obs_layouts(self) -> RoleObs:
        return KA_LIFT_DEPTH_STUDENT
