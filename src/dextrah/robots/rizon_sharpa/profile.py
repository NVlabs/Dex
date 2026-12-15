"""Rizon4s + Sharpa robot profile.

Single-arm robot with Flexiv Rizon 4s arm and Sharpa hand.
"""

from dextrah.robots.base import ArmConfig, RobotProfileCfg
from dextrah.robots.rizon_sharpa import constants as C

RIZON_SHARPA_PROFILE_CFG = RobotProfileCfg(
    # Keep the config name aligned with fabrics-sim's robot config YAML name.
    name="rizon4s_sharpa",
    asset_tree="rizon4s_sharpa",
    urdf_dir=C.URDF_DIR,
    urdf_model=C.URDF_MODEL,
    usd_dir=C.USD_DIR,
    usd_model=C.USD_MODEL,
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
    head_joint_range=None,
    robot_base_pos=(0.0, 0.0, 0.0),
    robot_base_rot=(0.0, 0.0, 0.0, 1.0),  # XYZW identity (IsaacLab 3.0)
    action_mode="pose_pca",
)
