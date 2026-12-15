"""RobotProfile.joint_position_limits looks up independent joints by name.

Fixture: the DROID URDF from the installed fabrics_sim, loaded through RobotProfile.load_urdf() (urchin, the production
loader): 7 Panda joints + 1 Robotiq master + 5 mimics = 13 limited revolute joints; the profile lists the 8 independent
ones. Regressions: exact 8 limits in profile order; mimics excluded; missing / duplicate / fixed-joint names refused.
"""

import pytest

from dextrah.robots.base import ArmConfig, RobotProfile, RobotProfileCfg

pytest.importorskip("fabrics_sim")
pytest.importorskip("urchin")

INDEPENDENT = [
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
    "robotiq_finger_joint",
]


def _profile(names):
    cfg = RobotProfileCfg(
        name="droid",
        asset_tree="droid",
        urdf_dir="droid",
        urdf_model="droid_robotiq",
        joint_names=list(names),
        arm_configs=[
            ArmConfig(
                "right_arm", (0, 7, len(names)), {"primary": ["right_gripper"], "collision": []}
            )
        ],
        home_position=[0.0] * len(names),
        action_mode="cspace",
    )
    profile = RobotProfile(cfg)
    profile.load_urdf()
    return profile


def test_eight_named_limits_in_profile_order_and_mimics_excluded():
    p = _profile(INDEPENDENT)
    lower, upper = p.joint_position_limits
    assert len(lower) == len(upper) == 8
    assert (lower[0], upper[0]) == (-2.8973, 2.8973)
    assert (lower[3], upper[3]) == (-3.0718, -0.0698)
    assert (lower[7], upper[7]) == (0.0, 0.8)
    # the old count-all-revolute rule would raise: 13 limited revolute joints vs 8 profile joints
    assert (
        len([j for j in p.urdf.joints if j.joint_type == "revolute" and j.limit is not None]) == 13
    )


def test_reordered_names_reorder_limits():
    lower, upper = _profile(list(reversed(INDEPENDENT))).joint_position_limits
    assert (lower[0], upper[0]) == (0.0, 0.8)
    assert (lower[-1], upper[-1]) == (-2.8973, 2.8973)


@pytest.mark.parametrize(
    "names,needle",
    [
        (INDEPENDENT[:7] + ["not_a_joint"], "missing"),
        (INDEPENDENT[:7] + ["panda_joint1"], "duplicates"),
        (INDEPENDENT[:7] + ["panda_hand_joint"], "not an actuated joint"),
    ],
)
def test_bad_names_refused(names, needle):
    p = _profile(names)
    with pytest.raises(ValueError, match=needle):
        _ = p.joint_position_limits


def test_real_droid_mimic_listed_as_independent_is_refused():
    names = INDEPENDENT[:7] + [
        "robotiq_right_outer_knuckle_joint"
    ]  # a real mimic (multiplier -1) in place of the master
    p = _profile(names)
    with pytest.raises(ValueError, match="mimic"):
        _ = p.joint_position_limits


def test_limits_require_loaded_urdf():
    cfg = RobotProfileCfg(
        name="droid",
        urdf_dir="droid",
        urdf_model="droid_robotiq",
        joint_names=list(INDEPENDENT),
        arm_configs=[
            ArmConfig("right_arm", (0, 7, 8), {"primary": ["right_gripper"], "collision": []})
        ],
        home_position=[0.0] * 8,
        action_mode="cspace",
    )
    with pytest.raises(RuntimeError):
        _ = RobotProfile(cfg).joint_position_limits


@pytest.mark.parametrize("fields", [{"usd_dir": "robot"}, {"usd_model": "robot"}])
def test_usd_dir_and_model_are_set_together(fields):
    with pytest.raises(ValueError, match="set both or neither"):
        RobotProfile(RobotProfileCfg(name="robot", **fields))
