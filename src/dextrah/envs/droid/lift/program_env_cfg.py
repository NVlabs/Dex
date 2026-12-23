"""Droid FR3 lift task family on the env-program engine.

The teacher cfg subclasses `ProgramEnvCfg` and declares its sim, scene, robot and task values
here. The stereo student subclasses it and adds the camera pair.

The teacher builds `droid_lift` (`DroidLiftTask`: 7-D pose actions, a 6-D palm pose and the
gripper) on `DROID_LIFT_TEACHER` (policy 62, critic 99). The student builds
`droid_lift_distill` (`DroidLiftDistillTask`) on `DROID_LIFT_STUDENT`.

The cfgs state the following:

- The grasp shaping, the contact penalty's deadband and the arm PD gains are knob records
  (`grasp`, `contact_penalty`, `arm_gains`). `derive_task_cfg` writes the arm gains onto the
  robot's arm actuators.
- The robot and object material ranges stay at (1.0, 1.0) at every ADR level
  (`physics_adr_ranges`): friction and restitution are not randomized unless a recipe widens
  them.
- The finger contacts and the contact penalty are always built. The penalty's peak is the top
  of the `contact_penalty/scale` ADR range, and a (0, 0) range switches it off.
- Newton replicates one prototype per object USD, so a Newton run sets
  `env.objects.spawn_per_env=false` with equal scales in its recipe.
- The student states its 60 Hz render cadence and its truncation at success.
"""

from __future__ import annotations

import math
from dataclasses import MISSING, asdict
from typing import Any

from dextrah.compat.isaaclab_cfg import (
    ArticulationCfg,
    InteractiveSceneCfg,
    RigidBodyMaterialCfg,
    SimulationCfg,
    configclass,
    mdp,
)
from dextrah.envs.droid.lift.obs_layouts import DROID_LIFT_STUDENT, DROID_LIFT_TEACHER
from dextrah.envs.physics_cfg import DextrahPhysicsCfg
from dextrah.envs.program_env_cfg import (
    OBJECT_ASSET,
    ROBOT_ASSET,
    FixedGoalCfg,
    JointResetCfg,
    KnobRecord,
    ObjectSetCfg,
    PhysicsDRCfg,
    ProgramEnvCfg,
    SpawnCenterCfg,
    TableCfg,
    VisualDRCfg,
    physics_dr_initial_ranges,
)
from dextrah.envs.renderer_cfg import DextrahRendererCfg
from dextrah.nodes.camera_rig import (
    CameraStreamCfg,
    CameraStreamParentCfg,
    NoCameraMaskCfg,
    RobotBaseCameraParentCfg,
)
from dextrah.program.obs_layout import RoleObs
from dextrah.program.specs import LIFT_MESH_DISTANCE_MAX_M
from dextrah.program.specs.gripper_lift import GraspSpec
from dextrah.robots.droid import constants
from dextrah.robots.droid.camera_calibration import IMAGE_HEIGHT, IMAGE_WIDTH
from dextrah.robots.droid.cell import DROID_FR3_CELL

# The weight on the squared step-to-step action change, a task fact rather than a cfg knob.
ACTION_RATE_WEIGHT = 0.1
# The goal reward's engagement gate, exp(-sharpness * d_hand), 1/m. It is about 0.5 at 5.8 cm,
# set for a small object of about 5 cm resting on the table.
GOAL_GATE_SHARPNESS = 12.0
# The grasp contact term's lift gate, 1 - exp(-sharpness * height), 1/m. The height reads the
# object center, so a 5 cm object resting on the table already opens it to about 0.3.
LIFTED_GATE_SHARPNESS = 15.0


@configclass
class GraspRewardCfg(KnobRecord):
    """The grasp reward's task knobs, by ``GraspSpec``'s field names (the builder's spec)."""

    near_weight: float = MISSING  # the proximity term's scale
    contact_weight: float = MISSING  # the contact term's scale
    gate_sharpness: float = MISSING  # the engagement gate's steepness, 1/m
    contact_force_ref: float = MISSING  # the per-finger squeeze force that saturates, N
    closure_cap: float = MISSING  # the closure fraction past which neither term pays
    lifted_gate_floor: float = MISSING  # the contact term's fraction on the table


@configclass
class ContactPenaltyCfg(KnobRecord):
    """The non-grasp finger force penalty. Its scale is the ``contact_penalty/scale`` ADR
    range."""

    deadband_n: float = MISSING  # the force charged nothing, N


@configclass
class ArmGainsCfg(KnobRecord):
    """The arm's joint PD gains, one per arm joint in profile order."""

    stiffness: tuple[float, ...] = MISSING  # N*m/rad, per arm joint
    damping: tuple[float, ...] = MISSING  # N*m*s/rad, per arm joint


# The cell's stereo pair as the Droid students render it: RGB at 160x120 with the 2 m far clip
# and no background mask, since the student's background replacement is off, so the eyes render
# no depth pass. The left eye sits in the robot base frame and jitters
# 3 deg / 0.03 m there. The right eye is fixed on it at the cell's camera-in-camera pose,
# rendered upside down as it is mounted, and jitters 2 deg / 0.003 m on top of it in the left
# eye's frame. Frames are read at their render step, with no observation delay.
DROID_LIFT_STEREO_CAMERAS = {
    "left": CameraStreamCfg(
        camera="left",
        fabric_obstacle=True,
        parent=RobotBaseCameraParentCfg(),
        pair_with=None,
        img_width=IMAGE_WIDTH,
        img_height=IMAGE_HEIGHT,
        data_types=("rgb",),
        flip="none",
        depth_clip_far=2.0,
        mask=NoCameraMaskCfg(),
        rand_rot_range_deg=3.0,
        rand_pos_range_m=0.03,
        mount_jitter="parent_euler",
        delay_steps=(0, 0),
        delay_fraction=(0.0, 0.0),
        pair_skew_fraction=(0.0, 0.0),
    ),
    "right": CameraStreamCfg(
        camera="right",
        fabric_obstacle=True,
        parent=CameraStreamParentCfg(stream="left"),
        pair_with="left",
        img_width=IMAGE_WIDTH,
        img_height=IMAGE_HEIGHT,
        data_types=("rgb",),
        flip="rotate180",
        depth_clip_far=2.0,
        mask=NoCameraMaskCfg(),
        rand_rot_range_deg=2.0,
        rand_pos_range_m=0.003,
        mount_jitter="parent_euler",
        delay_steps=(0, 0),
        delay_fraction=(0.0, 0.0),
        pair_skew_fraction=(0.0, 0.0),
    ),
}

# The reset-mode event terms at their initial ranges, which physics_adr_ranges below widens. The
# Droid declares no armature range, so it has no armature term.
DROID_LIFT_PHYSICS_DR: dict[str, PhysicsDRCfg] = {
    "robot_physics_material": PhysicsDRCfg(
        func=mdp.randomize_rigid_body_material,
        asset=ROBOT_ASSET,
        body_names=".*",
        params={
            "static_friction_range": (1.0, 1.0),
            "dynamic_friction_range": (1.0, 1.0),
            "restitution_range": (1.0, 1.0),
            "num_buckets": 250,
        },
    ),
    "robot_joint_stiffness_and_damping": PhysicsDRCfg(
        func=mdp.randomize_actuator_gains,
        asset=ROBOT_ASSET,
        joint_names=".*",
        params={
            "stiffness_distribution_params": (1.0, 1.0),
            "damping_distribution_params": (1.0, 1.0),
            "operation": "scale",
            "distribution": "uniform",
        },
    ),
    "robot_joint_friction": PhysicsDRCfg(
        func=mdp.randomize_joint_parameters,
        asset=ROBOT_ASSET,
        joint_names=".*",
        params={
            "friction_distribution_params": (0.0, 0.0),
            "operation": "scale",
            "distribution": "uniform",
        },
    ),
    "object_physics_material": PhysicsDRCfg(
        func=mdp.randomize_rigid_body_material,
        asset=OBJECT_ASSET,
        body_names=".*",
        params={
            "static_friction_range": (1.0, 1.0),
            "dynamic_friction_range": (1.0, 1.0),
            "restitution_range": (1.0, 1.0),
            "num_buckets": 250,
        },
    ),
    "object_scale_mass": PhysicsDRCfg(
        func=mdp.randomize_rigid_body_mass,
        asset=OBJECT_ASSET,
        params={
            "mass_distribution_params": (1.0, 1.0),
            "operation": "scale",
            "distribution": "uniform",
        },
    ),
}


@configclass
class DextrahDroidLiftProgramEnvCfg(ProgramEnvCfg):
    """Pick a cube and lift it to a fixed goal 0.5 m up with the Droid's parallel gripper.

    The Droid lift teacher: a lift curriculum with the Droid robot, the cube set, the large
    table, the grasp shaping and the deadband contact penalty. The episode runs to its horizon.
    """

    # Timing
    sim_dt = 1 / 120.0
    decimation = 2
    episode_length_s = 10.0
    # The physics randomizations re-draw at every reset, with no minimum dwell.
    physics_reset_dwell = 0

    # Simulation
    sim: SimulationCfg = SimulationCfg(
        dt=sim_dt,
        render_interval=4,
        physics_material=RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        physics=DextrahPhysicsCfg(),
    )

    # Scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4096, env_spacing=2.5, replicate_physics=False
    )

    # Renderer
    renderer_cfg: DextrahRendererCfg = DextrahRendererCfg()
    visual_dr: VisualDRCfg = VisualDRCfg(
        allow_partial_newton=True,
        texture_curriculum_full_from_start=False,
        randomize_board_materials=False,
    )

    # Robot
    # pose (a 6-D palm pose and the gripper joint) is the profile's action mode.
    profile_cfg = DROID_FR3_CELL.profile_cfg
    # The finger contact sensors read the fingers' contact reporters. The contact source's prim
    # name derives from prim_path.
    robot_cfg: ArticulationCfg = DROID_FR3_CELL.robot_cfg.replace(
        prim_path="/World/envs/env_.*/Robot",
        spawn=DROID_FR3_CELL.robot_cfg.spawn.replace(activate_contact_sensors=True),
    )
    # The franka_ros joint impedance controller's default PD gains, written onto the arm
    # actuators in derive_task_cfg.
    arm_gains: ArmGainsCfg = ArmGainsCfg(
        stiffness=constants.FRANKA_ROS_ARM_STIFFNESS, damping=constants.FRANKA_ROS_ARM_DAMPING
    )
    # No per-episode joint-pose randomization: the home pose plus the robot_spawn ADR noise,
    # which the curriculum below holds at zero.
    joint_reset: JointResetCfg = JointResetCfg(lower=None, upper=None)

    # Task geometry / object spawning
    # The goal sits 0.5 m above the table top, which is z = 0 in the robot frame.
    goal: FixedGoalCfg = FixedGoalCfg(tolerance=0.1, position=(-0.5, 0.0, 0.5))
    mesh_distance_max_m: float = LIFT_MESH_DISTANCE_MAX_M
    # The sim cubes are 5 cm at scale 1.0 and the real ones 5.5 cm, so the scales spread
    # them over 5 to 6 cm. A per-env scale needs a prim per env.
    objects: ObjectSetCfg = ObjectSetCfg(
        spawn_per_env=True, dir="cube_assets", use_mesh=True, scale_min=1.0, scale_max=1.2
    )
    # The workspace centre, 0.54 m in front of the base.
    spawn: SpawnCenterCfg = SpawnCenterCfg(
        x_center=-0.54, y_center=0.0, left_right_offset=0.0, height_above_table=0.1
    )

    # Table
    table: TableCfg = TableCfg(max_trans=0.05, max_z_rotation=5.0 * (math.pi / 180.0))

    # Grasp shaping and penalties. The sharp engagement gate keeps closure from paying before the
    # hand is at the object. The home-centred mapping commands the gripper in [0, 0.4] rad, so the
    # closure q / 0.8 reads about 0.4 on a 5 cm cube and tops out near 0.5 closing on air. The
    # 0.6 cap therefore acts only on an overshoot past the command.
    grasp: GraspRewardCfg = GraspRewardCfg(
        near_weight=2.0,
        contact_weight=2.0,
        gate_sharpness=25.0,
        contact_force_ref=0.2,
        closure_cap=0.6,
        lifted_gate_floor=0.2,
    )
    # Above the heaviest carry: the object rides on pad friction up to about 4.5 N.
    contact_penalty: ContactPenaltyCfg = ContactPenaltyCfg(deadband_n=5.0)

    # ADR / curriculum
    num_adr_increments: int = 50
    success_for_adr: float = 0.4
    # ADR advances after this many env steps of success. At 3000, five 10 s episodes as the KA
    # and RS lifts state, a Droid teacher reached level 7 of 50 in 20000 updates, at 300 level 50
    # by update 9000 (0.95 eval success).
    min_steps_for_dr_change: int = 300

    # The physics_dr terms' own ranges at ADR level 0.
    physics_adr_initial_ranges = physics_dr_initial_ranges(DROID_LIFT_PHYSICS_DR)
    # Max ranges for scene physics randomization, interpolated as ADR advances. The two material
    # groups hold (1.0, 1.0): friction and restitution stay at 1.0 at every level. The material
    # randomizer re-samples from the live ADR range, so turning friction and restitution DR on is
    # a recipe override of these ranges.
    physics_adr_ranges = {
        "robot_physics_material": {
            "static_friction_range": (1.0, 1.0),
            "dynamic_friction_range": (1.0, 1.0),
            "restitution_range": (1.0, 1.0),
        },
        "robot_joint_stiffness_and_damping": {
            "stiffness_distribution_params": (0.5, 2.0),
            "damping_distribution_params": (0.5, 2.0),
        },
        "robot_joint_friction": {
            "friction_distribution_params": (0.0, 5.0),
        },
        "object_physics_material": {
            "static_friction_range": (1.0, 1.0),
            "dynamic_friction_range": (1.0, 1.0),
            "restitution_range": (1.0, 1.0),
        },
        "object_scale_mass": {
            "mass_distribution_params": (0.5, 3.0),
        },
    }

    # Scalar ADR curriculum
    adr_custom_cfg_dict = {
        "object_wrench": {"max_linear_accel": (0.0, 10.0)},
        # The widest spawn box, 0.4 x 0.7 m, sits on the cell's 1.2 x 0.9 m bench 0.25 m from its
        # near edge, 0.55 m from its far edge and 0.1 m inside each side.
        "object_spawn": {
            "x_width_spawn": (0.0, 0.4),
            "y_width_spawn": (0.0, 0.7),
            "rotation": (0.0, 1.0),
        },
        # A wide position noise keeps the teacher robust to deploy pose error.
        "object_state_noise": {
            "object_pos_noise": (0.0, 0.05),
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
        # The gripper joint is in radians (0 open, 0.8 closed), so its keep-open weight is small.
        "reward_weights": {
            "finger_curl_reg": (0.1, 0.05),
            "object_to_goal_sharpness": (15.0, 20.0),
            "lift_weight": (5.0, 0.0),
        },
        "pd_targets": {"velocity_target_factor": (1.0, 0.0)},
        "fabric_params": {
            "damping_gain": (10.0, 10.0),
            "arm_speed_scale": (1.0, 1.0),
            "hand_speed_scale": (1.0, 1.0),
        },
        "observation_annealing": {"coefficient": (0.0, 0.0)},
        # Its own group, so the pressure to be gentle grows with the curriculum.
        "contact_penalty": {"scale": (0.0, 0.25)},
    }

    # Rewards
    static_params_dict = {
        "reward_weights": {
            "object_to_goal_weight": 5.0,
            # exp(-3.0 * 0.5) * 5 at table level keeps a vertical gradient over the lift.
            "lift_sharpness": 3.0,
            "hand_to_object_weight": 2.17,
            "hand_to_object_sharpness": 17.7,
        },
    }

    def derive_task_cfg(self) -> None:
        """Pin the robot's arm actuator gains to ``arm_gains``, the one key that moves them. The
        arm actuators are the groups whose gains the robot cfg states per arm joint (the asset's
        shoulder and forearm). The derivation runs again on a cfg it already pinned, after a
        recipe override of ``arm_gains``, so a gain that equals ``arm_gains`` is accepted as is.

        Raises:
            ValueError: ``arm_gains`` or the arm actuators do not hold one gain per arm joint,
                or an arm actuator's gain is neither ``arm_gains``' nor the one this cfg class
                declares: moved on ``robot_cfg`` itself, a second key the pin would silently
                overwrite.
        """
        super().derive_task_cfg()
        joints = constants.ARM_JOINT_NAMES
        # The robot cfg this class declares, before any override: the reference a held gain
        # that is not arm_gains' must equal (a subclass may declare other actuator gains).
        declared = type(self)().robot_cfg.actuators
        for field in ("stiffness", "damping"):
            gains = getattr(self.arm_gains, field)
            if len(gains) != len(joints):
                raise ValueError(
                    f"arm_gains.{field} holds {len(gains)} gains; the Droid arm has "
                    f"{len(joints)} joints ({', '.join(joints)})"
                )
            stated = {joint: float(gain) for joint, gain in zip(joints, gains, strict=True)}
            arm = {
                name: actuator
                for name, actuator in self.robot_cfg.actuators.items()
                if isinstance(getattr(actuator, field), dict)
                and set(getattr(actuator, field)) <= set(joints)
            }
            covered = sorted(
                joint for actuator in arm.values() for joint in getattr(actuator, field)
            )
            if covered != sorted(joints):
                raise ValueError(
                    f"robot_cfg's arm actuators {sorted(arm)} state {field} for {covered}; "
                    f"arm_gains needs exactly one per arm joint ({', '.join(joints)})"
                )
            for name, actuator in arm.items():
                held = getattr(actuator, field)
                wanted = {joint: stated[joint] for joint in held}
                if held == wanted:
                    # Already pinned: the derivation ran before on this cfg. Without this, the
                    # second run after a recipe override of arm_gains would compare the pinned
                    # gains against the declared asset gains and refuse its own write.
                    continue
                if held != getattr(declared[name], field):
                    raise ValueError(
                        f"robot_cfg.actuators.{name}.{field}={held!r} moves the arm's PD gains "
                        f"on the robot cfg; env.arm_gains.{field} is their one key"
                    )
                setattr(actuator, field, wanted)

    def spawns_objects_per_env(self) -> bool:
        return self.objects.spawn_per_env

    def physics_dr(self) -> dict[str, PhysicsDRCfg]:
        return DROID_LIFT_PHYSICS_DR

    cameras = {}

    def obs_layouts(self) -> RoleObs:
        return DROID_LIFT_TEACHER

    PROGRAM: str = "droid_lift"

    def program_inputs(self) -> dict[str, Any]:
        return {
            "obs": self.obs_layouts(),
            "grasp": GraspSpec(**asdict(self.grasp)),
            "action_rate_weight": ACTION_RATE_WEIGHT,
            "goal_gate_sharpness": GOAL_GATE_SHARPNESS,
            "lifted_gate_sharpness": LIFTED_GATE_SHARPNESS,
            "contact_penalty_deadband_n": self.contact_penalty.deadband_n,
        }


@configclass
class DextrahDroidLiftDistillProgramEnvCfg(DextrahDroidLiftProgramEnvCfg):
    """Stereo vision distillation of the Droid lift: the teacher's task plus the cell's left and
    right cameras and the standard robot's deployment plan (`DroidLiftDistillTask`). The
    `teacher` role carries the teacher's policy channels for DAgger."""

    # The cameras also switch the fabric to its eager substep loop.
    cameras = DROID_LIFT_STEREO_CAMERAS
    # An episode ends at success, as the Kuka-Allegro and Rizon-Sharpa lift students' do. The
    # teacher runs to the horizon.
    truncate_episodes_on_success = True

    def __post_init__(self) -> None:
        super().__post_init__()
        # One render per control step at decimation 2, 60 Hz like the RealSenses.
        self.sim.render_interval = 2

    def obs_layouts(self) -> RoleObs:
        return DROID_LIFT_STUDENT

    PROGRAM: str = "droid_lift_distill"
