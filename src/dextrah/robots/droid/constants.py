"""Droid FR3 robot constants: a Franka FR3 arm with a Robotiq 2F-85 gripper.

Single-arm robot: 7 revolute arm joints and the Robotiq master joint (robotiq_finger_joint).
The five Robotiq mimic joints are simulated, but they are not public degrees of freedom: the
fabric expands them inside its kinematics and the simulator ties them to the master.
"""

import math

import numpy as np

# =============================================================================
# Joint Configuration
# =============================================================================

NUM_ARM_JOINTS = 7
# The Robotiq master joint only. The five mimics are not public joints.
NUM_HAND_JOINTS = 1
NUM_JOINTS = NUM_ARM_JOINTS + NUM_HAND_JOINTS  # 8

ARM_JOINT_NAMES: list[str] = [f"panda_joint{i}" for i in range(1, NUM_ARM_JOINTS + 1)]
HAND_JOINT_NAMES: list[str] = ["robotiq_finger_joint"]
JOINT_NAMES: list[str] = ARM_JOINT_NAMES + HAND_JOINT_NAMES

# Simulated joints that follow robotiq_finger_joint through a mimic constraint.
MIMIC_JOINT_NAMES: list[str] = [
    "robotiq_right_outer_knuckle_joint",
    "robotiq_left_inner_finger_joint",
    "robotiq_right_inner_finger_joint",
    "robotiq_left_inner_finger_knuckle_joint",
    "robotiq_right_inner_finger_knuckle_joint",
]

# fabrics-sim world (worlds/droid_fr3_boxes.yaml): the real 1.2 m deep bench table.
FABRIC_WORLD_NAME = "droid_fr3_boxes"

# =============================================================================
# Nominal Configurations
# =============================================================================

# Tabletop home: the gripper points straight down with the TCP (right_gripper) 0.55 m in front
# of panda_link0 and 0.5 m above the table top. Found by fabric-settle fixed-point iteration
# (command the palm target, settle, set the cspace anchor to the result, repeat), so it is the
# fabric's null-space equilibrium: a plain IK solution to the same TCP pose is not one, and the
# elbow would reconfigure at every reset. fabrics-sim's robot_configs/droid_fr3.yaml anchors
# its cspace attractor at default_config_rad, which must equal this.
HOME_JOINT_POSITIONS: list[float] = [
    0.0,
    0.0,
    0.0,
    -1.5124,
    0.0,
    1.5157,
    0.0,
    0.0,  # robotiq_finger_joint (open)
]

# The gripper's one public joint at home (open), the pose the finger-curl regularizer pulls to.
GRIPPER_HOME_Q: tuple[float, ...] = (0.0,)

# =============================================================================
# FK Configuration
# =============================================================================

FK_BODY_NAMES = {
    "primary": [
        "right_gripper",  # tool-centre frame
        "robotiq_left_inner_finger",
        "robotiq_right_inner_finger",
    ],
    "collision": [],
}

# Distance the two inner-finger FK points move toward the TCP plane along the gripper axis. It
# moves the primary FK points, which the proprio FK columns and the grasp's squeeze axis read,
# while the hand-to-object distances read the finger link origins. From the URDF chain at home
# (gripper open) in robotiq_base_link: right_gripper sits at x = 0.130, the inner-finger origins
# at x = 0.0547 + 0.0434 = 0.0981.
FK_FINGER_POS_OFFSET: float = 0.032

# =============================================================================
# Palm Pose (action_mode="pose")
# =============================================================================
#
# A pose target is (x, y, z, euler_z, euler_y, euler_x) of right_gripper in panda_link0, the
# fabric's pose_target_frame. The URDF root is base_link, and the base_link -> panda_link0 fixed
# joint is a 180 degree yaw, so the table (at negative x in the base frame) is at positive x in
# panda_link0 and "pointing straight down" is euler_zyx ~ (0, 0, 0).

# FK(HOME_JOINT_POSITIONS) of right_gripper in base_link, a pinned urdfpy link_fk result on
# droid_fr3_robotiq.urdf, so importing this module needs no FK stack.
_T_BASE_FROM_GRIPPER_AT_HOME = np.array(
    [
        [-0.9999945551817860, 0.0, 0.0032999404210020, -0.5498720716582654],
        [0.0, -1.0, 0.0, 0.0],
        [0.0032999404210020, 0.0, 0.9999945551817860, 0.4988886077079269],
        [0.0, 0.0, 0.0, 1.0],
    ]
)

# base_link -> panda_link0, the URDF's base_link_robot fixed joint: a pure 180 degree yaw. The
# asset keeps the yaw, so it is also the robot spawn frame -> panda_link0. The profile names
# panda_link0 as its pose_target_frame, so the program's palm_pose is in this frame too.
T_BASE_FROM_LINK0 = np.array(
    [
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


def _pose_zyx_from_transform(transform: np.ndarray) -> tuple[float, ...]:
    """(x, y, z, yaw, pitch, roll) of a 4x4 rigid transform, in GlobalFabric's euler_zyx
    convention (intrinsic ZYX)."""
    rotation = transform[:3, :3]
    pitch = -math.asin(max(-1.0, min(1.0, float(rotation[2, 0]))))
    if abs(math.cos(pitch)) > 1e-6:
        roll = math.atan2(float(rotation[2, 1]), float(rotation[2, 2]))
        yaw = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
    else:  # gimbal lock
        roll = math.atan2(-float(rotation[1, 2]), float(rotation[1, 1]))
        yaw = 0.0
    x, y, z = (float(value) for value in transform[:3, 3])
    return (x, y, z, yaw, pitch, roll)


# FK(HOME_JOINT_POSITIONS) of right_gripper in panda_link0.
HOME_PALM_POSE: tuple[float, ...] = _pose_zyx_from_transform(
    np.linalg.inv(T_BASE_FROM_LINK0) @ _T_BASE_FROM_GRIPPER_AT_HOME
)

# The half-ranges are symmetric about HOME_PALM_POSE, so a zero action commands the home palm
# pose and +-1 reaches the bounds. In panda_link0, x reaches 0.10 to 1.00 m: the object spawn
# region and the near 0.9 m of the 1.2 m bench, whose top spans 0.09 to 1.29 m. y reaches 0.55 m
# either side, the 0.9 m bench width under its +-0.05 m and +-5 degree jitter. z reaches 0.2 m
# below the lowest jittered table top from the 0.5 m home height.
_PALM_X_HALF_M = 0.45
_PALM_Y_HALF_M = 0.55
_PALM_Z_HALF_M = 0.75
_PALM_ROT_HALF_RAD = math.radians(45.0)
_PALM_HALF_RANGES = (
    _PALM_X_HALF_M,
    _PALM_Y_HALF_M,
    _PALM_Z_HALF_M,
    _PALM_ROT_HALF_RAD,
    _PALM_ROT_HALF_RAD,
    _PALM_ROT_HALF_RAD,
)

PALM_POSE_LIMITS: tuple[list[float], list[float]] = (
    [home - half for home, half in zip(HOME_PALM_POSE, _PALM_HALF_RANGES, strict=True)],
    [home + half for home, half in zip(HOME_PALM_POSE, _PALM_HALF_RANGES, strict=True)],
)

# =============================================================================
# Joint Friction and Arm Gains
# =============================================================================

# Joint friction of every Robotiq joint, the master and its five mimics.
ROBOTIQ_DOF_FRICTION: float = 0.01
# One value per arm joint: the MuJoCo menagerie franka_fr3 frictionloss profile
# (https://github.com/google-deepmind/mujoco_menagerie/blob/main/franka_fr3/fr3.xml).
DOF_FRICTION: list[float] = [1.137, 1.137, 1.137, 1.137, 0.763, 0.44, 0.248]

# franka_ros effort_joint_trajectory_controller gains, panda_joint1-7:
# https://github.com/frankaemika/franka_ros/blob/4d8d39f7/franka_gazebo/config/sim_controllers.yaml
FRANKA_ROS_ARM_STIFFNESS = (600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0)
FRANKA_ROS_ARM_DAMPING = (30.0, 30.0, 30.0, 30.0, 10.0, 10.0, 5.0)

# =============================================================================
# Mounting
# =============================================================================

# The robot stands on a pedestal on the table: the table top is at robot_base_pos.z, which the
# droid_fr3_boxes world assumes (its table box top sits at z = 0 in the robot frame).
ROBOT_BASE_HEIGHT_M: float = 0.5
