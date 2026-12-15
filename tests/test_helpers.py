"""Structural robot fixtures for program tests, without runtime assets."""

from dextrah.robots.base import ArmConfig, RobotProfile, RobotProfileCfg


def make_dual_arm_profile() -> RobotProfile:
    """Structural fixture for arm selection and tensor math, with no runtime assets.

    Each invented arm has two arm joints and three hand joints. Tests supply FK
    tensors directly; this profile must never load kinematics or joint limits.
    """
    arms = []
    for index, name in enumerate(("left", "right")):
        start = index * 5
        arms.append(
            ArmConfig(
                name=name,
                joint_range=(start, start + 2, start + 5),
                fk_body_names={
                    "primary": [f"{name}_point_{point}" for point in range(4)],
                    "collision": [],
                },
            )
        )
    return RobotProfile(
        RobotProfileCfg(
            name="test_dual_arm",
            urdf_dir="test_only",
            urdf_model="test_only",
            joint_names=[f"joint_{index}" for index in range(10)],
            arm_configs=arms,
            home_position=[0.0] * 10,
            robot_base_pos=(0.0, 0.0, 0.0),
            active_arms=-1,
            action_mode="cspace",
        )
    )
