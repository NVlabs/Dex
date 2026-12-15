"""Droid FR3 robot profile.

Single arm and a Robotiq 2F-85 gripper under GlobalFabric pose control: the policy commands a
6-D palm pose target for the arm and a 1-D joint target for the gripper. The arm's null space is
pinned by the fabric's cspace attractor, anchored at fabrics-sim's droid_fr3.yaml
``default_config_rad``, which equals ``HOME_JOINT_POSITIONS``.

The profile reads joint limits and FK from the URDF, not the fabric USD: that USD's kinematics
parse lists the five Robotiq mimics as joints, and a USD profile refuses joints it does not
name (``tests/program/test_droid_cell.py`` pins the eight limits to the USD instead).
"""

from dextrah.robots.base import ArmConfig, RobotProfileCfg
from dextrah.robots.droid import constants as C

DROID_FR3_PROFILE_CFG = RobotProfileCfg(
    name="droid_fr3",
    asset_tree="droid",
    urdf_dir="droid",
    urdf_model="droid_fr3_robotiq",
    joint_names=list(C.JOINT_NAMES),
    arm_configs=[
        ArmConfig(
            "primary",
            (0, C.NUM_ARM_JOINTS, C.NUM_JOINTS),
            C.FK_BODY_NAMES,
            pose_limits=C.PALM_POSE_LIMITS,
            pose_frame="right_gripper",
            # The fabric's pose_target_frame (droid_fr3.yaml), yawed 180 degrees from the URDF
            # root base_link (constants.T_BASE_FROM_LINK0).
            pose_target_frame="panda_link0",
        ),
    ],
    home_position=list(C.HOME_JOINT_POSITIONS),
    home_palm_pose=tuple(C.HOME_PALM_POSE),
    head_joint_range=None,
    # The robot stands on its pedestal on the table, whose top is at this height.
    robot_base_pos=(0.0, 0.0, C.ROBOT_BASE_HEIGHT_M),
    # The asset carries the 180 degree yaw that turns the arm toward the table.
    robot_base_rot=(0.0, 0.0, 0.0, 1.0),  # XYZW identity
    action_mode="pose",
)
