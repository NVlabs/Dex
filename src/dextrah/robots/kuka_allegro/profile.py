"""KUKA-Allegro robot profile.

Single-arm robot with KUKA LBR iiwa 7 arm and Allegro hand.
This validates that the robot-agnostic profile works for single-arm robots.
"""

from dextrah.robots.base import ArmConfig, RobotProfileCfg
from dextrah.robots.kuka_allegro import constants as C

KUKA_ALLEGRO_PROFILE_CFG = RobotProfileCfg(
    name="kuka_allegro",
    asset_tree="kuka_allegro",
    urdf_dir="kuka_allegro",
    urdf_model="kuka_allegro",
    # The composed USD fabrics-sim's kuka_allegro robot config also loads; the profile's
    # joint limits and kinematics come from it.
    usd_dir="kuka_allegro_sim",
    usd_model="kuka_allegro_fabric",
    joint_names=list(C.JOINT_NAMES),
    arm_configs=[
        ArmConfig(
            "primary",
            (0, C.NUM_ARM_JOINTS, C.NUM_JOINTS),
            C.FK_BODY_NAMES,
            pose_limits=C.PALM_POSE_LIMITS,
            pose_frame="r_palm_ctrl",
        ),
    ],
    home_position=list(C.HOME_POSITION),
    home_palm_pose=tuple(C.HOME_PALM_POSE),
    head_joint_range=None,
    robot_base_pos=(0.0, 0.0, 0.0),
    robot_base_rot=(0.0, 0.0, 0.0, 1.0),  # XYZW identity (IsaacLab 3.0)
    action_mode="pose_pca",
)
