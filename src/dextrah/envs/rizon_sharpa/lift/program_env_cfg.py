"""Rizon-Sharpa lift teacher and stereo/left-wrist vision students.

The teacher declares simulation, scene, robot, reward and curriculum settings.
Students add explicit camera streams and select their observation tables. The
cell owns calibration and mounting geometry; each stream owns rendering, mask,
jitter and delay choices. Fabric plant settings live in the program node cfgs.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from dextrah.compat.isaaclab_cfg import (
    ArticulationCfg,
    InteractiveSceneCfg,
    RigidBodyMaterialCfg,
    SimulationCfg,
    configclass,
)
from dextrah.envs.physics_cfg import DextrahPhysicsCfg
from dextrah.envs.program_env_cfg import (
    FingerCurlGateCfg,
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
from dextrah.envs.rizon_sharpa.common import (
    RS_LEFT_CAMERA,
    RS_PHYSICS_DR,
    RS_RIGHT_ON_LEFT_CAMERA,
)
from dextrah.envs.rizon_sharpa.lift.obs_layouts import RS_LIFT_TEACHER, rs_lift_student
from dextrah.nodes.camera_rig import (
    CameraStreamCfg,
    DepthCameraMaskCfg,
    NoCameraMaskCfg,
    RobotLinkCameraParentCfg,
)
from dextrah.program.specs import LIFT_MESH_DISTANCE_MAX_M
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL

if TYPE_CHECKING:
    from dextrah.program.obs_layout import RoleObs

# The mounted Basler renders at its native 16:10 aspect; the source cfg validates overrides
# against the cell's calibration. Pose jitter is in the mount-link frame.
RS_WRIST_CAMERA = CameraStreamCfg(
    camera="wrist",
    fabric_obstacle=False,
    parent=RobotLinkCameraParentCfg(),
    pair_with=None,
    img_width=160,
    img_height=100,
    data_types=("rgb",),
    flip="none",
    depth_clip_far=2.0,
    mask=DepthCameraMaskCfg(threshold_m=1.9),
    rand_rot_range_deg=1.0,
    rand_pos_range_m=0.005,
    delay_steps=(0, 0),
    delay_fraction=(0.0, 0.0),
    pair_skew_fraction=(0.0, 0.0),
)


@configclass
class DextrahRizonSharpaLiftProgramEnvCfg(ProgramEnvCfg):
    """Lift to a fixed point using palm-pose and grasp-synergy actions.

    Center-distance success uses a 0.1 m tolerance. ADR anneals lift reward and
    finger-curl regularization, whose teacher proximity gate exempts a closing grasp.
    The task applies wrench perturbations without gravity annealing or a joint-pose
    reset band. Observation roles expose ordered Dict channels."""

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
    renderer_cfg: DextrahRendererCfg = DextrahRendererCfg()
    # Texture, lighting and material randomization consumed by the scene sources.
    visual_dr: VisualDRCfg = VisualDRCfg(
        allow_partial_newton=True,
        texture_curriculum_full_from_start=False,
        randomize_board_materials=False,
    )

    # ── Robot ──
    # pose_pca is the profile default and the robot's only action mode.
    profile_cfg = RIZON_SHARPA_CELL.profile_cfg
    # No contact sensors — the lift task has no contact obs.
    robot_cfg: ArticulationCfg = RIZON_SHARPA_CELL.robot_cfg.replace(
        prim_path="/World/envs/env_.*/Robot"
    )
    # No per-episode joint-pose randomization: the
    # articulation resets to the home pose plus the robot_spawn ADR noise.
    joint_reset: JointResetCfg = JointResetCfg(lower=None, upper=None)

    # ── Fabric ──
    # The program path runs the unified GlobalFabric in monolithic mode; its
    # plant knobs (impl, decimation, inverse impl, cuda-graph) are
    # fixed by the fabric node cfgs, NOT declared here.

    # ── Task geometry / object spawning ──
    # Fixed env-frame goal and metre success tolerance.
    goal: FixedGoalCfg = FixedGoalCfg(tolerance=0.1, position=(0.55, 0.0, 0.75))
    mesh_distance_max_m: float = LIFT_MESH_DISTANCE_MAX_M
    # Share a cloned VisDex mesh prototype across envs with a common scale.
    objects: ObjectSetCfg = ObjectSetCfg(
        spawn_per_env=False, dir="visdex_objects", use_mesh=True, scale_min=1.0, scale_max=1.0
    )
    # Env-frame spawn center and metre clearance above the table.
    spawn: SpawnCenterCfg = SpawnCenterCfg(
        x_center=0.65, y_center=0.0, left_right_offset=0.0, height_above_table=0.1
    )
    # Penalize finger curl only beyond this metre hand-object distance, exempting a grasp.
    # Students set None to keep the penalty active at every distance.
    finger_curl_gate: FingerCurlGateCfg = FingerCurlGateCfg(min_dist=0.10)

    # ── Table pose ──
    table: TableCfg = TableCfg(max_trans=0.05, max_z_rotation=5.0 * (math.pi / 180.0))

    # ── ADR / curriculum ──
    num_adr_increments: int = 50
    # Success-rate threshold for advancing the ADR curriculum.
    success_for_adr: float = 0.4
    # Five 10 s episodes of env steps (decimation 2 at 120 Hz).
    min_steps_for_dr_change = 3000

    # The physics_dr terms' own ranges at ADR level 0.
    physics_adr_initial_ranges = physics_dr_initial_ranges(RS_PHYSICS_DR)
    # Max ranges for scene physics randomization, interpolated
    # as ADR advances. Hydra-overridable.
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

    # Scalar ADR curriculum: how noise, reward weights, fabric
    # params, and spawn ranges interpolate as ADR advances. Hydra-overridable.
    adr_custom_cfg_dict = {
        "object_wrench": {"max_linear_accel": (0.0, 10.0)},
        # RS spawn envelope: the robot is at the origin, the object in front.
        "object_spawn": {
            "x_width_spawn": (0.0, 0.4),
            "y_width_spawn": (0.0, 0.5),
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
        "pd_targets": {"velocity_target_factor": (1.0, 1.0)},
        # Terminal arm slowdown 0.5: the RS lift teachers and their stereo
        # students are trained and validated at 0.5.
        "fabric_params": {
            "damping_gain": (10.0, 10.0),
            "arm_speed_scale": (1.0, 0.5),
            "hand_speed_scale": (1.0, 1.0),
        },
        "observation_annealing": {"coefficient": (0.0, 0.0)},
        # The lift program has no gravity node consuming this range.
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
        return RS_PHYSICS_DR

    def obs_layouts(self) -> RoleObs:
        return RS_LIFT_TEACHER

    PROGRAM: str = "lift"

    def program_inputs(self) -> dict[str, Any]:
        return {
            "obs": self.obs_layouts(),
            "finger_curl_gate_min_dist": self.finger_curl_gate.min_dist,
        }


@configclass
class DextrahRizonSharpaLiftDistillProgramEnvCfg(DextrahRizonSharpaLiftProgramEnvCfg):
    """Stereo vision student with the state teacher's ordered observation channels.

    The paired eyes render RGB at 160x120 with depth masks for agent-side background
    augmentation. Rendering runs at the 60 Hz control cadence."""

    # The measured stereo pair (DistillLiftTask reads it; the fixed pair also feeds the
    # Fabric camera collision boxes). Cameras switch Fabric to the raw
    # eager substep loop, as on the KA student.
    cameras = {"left": RS_LEFT_CAMERA, "right": RS_RIGHT_ON_LEFT_CAMERA}
    # The student keeps the finger-curl penalty active at every hand-object distance.
    finger_curl_gate = FingerCurlGateCfg(min_dist=None)
    # End at success to sample another teacher demonstration.
    truncate_episodes_on_success = True

    def __post_init__(self) -> None:
        super().__post_init__()
        # Render at the 60 Hz control cadence and real-camera frame rate.
        self.sim.render_interval = 2

    def obs_layouts(self) -> RoleObs:
        """The table derived from the declared cameras (``rs_lift_student``): every rig
        subclass sets only its ``cameras``."""
        return rs_lift_student(tuple(self.cameras))

    PROGRAM: str = "lift_distill"


@configclass
class DextrahRizonSharpaLiftDistillLeftWristProgramEnvCfg(
    DextrahRizonSharpaLiftDistillProgramEnvCfg
):
    """Vision student using the fixed left eye and a hand-mounted wrist camera.

    The wrist stream uses its native 160x100 aspect without a letterbox canvas.
    Fabric's robot spheres cover the wrist mount, so it adds no camera obstacle."""

    # The fixed left eye retains its calibration and jitter; the wrist stream is independent.
    cameras = {"left": RS_LEFT_CAMERA, "wrist": RS_WRIST_CAMERA}


@configclass
class DextrahRizonSharpaLiftDistillFisheyeWristProgramEnvCfg(
    DextrahRizonSharpaLiftDistillProgramEnvCfg
):
    """Unrectified fixed Basler fisheye and rectified wrist RGB, atomically delivered.

    Both images render at their 16:10 sensor aspect. Fisheye depth masks are unsupported, so
    the matching agent disables background replacement for both images. Both RealSense eyes
    stay mounted beside the Basler, so their mounts remain Fabric obstacles.
    """

    cameras = {
        "left": RS_LEFT_CAMERA.replace(
            camera="basler_center", img_height=100, mask=NoCameraMaskCfg()
        ),
        "wrist": RS_WRIST_CAMERA.replace(pair_with="left", mask=NoCameraMaskCfg()),
    }
    # Cell camera keys, not stream names: these are the RealSense eyes, while the stream
    # named "left" renders basler_center.
    fabric_camera_mounts = ("left", "center")
