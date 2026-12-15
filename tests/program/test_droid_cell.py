"""The Droid FR3 robot package: the Kit-free cell, the URDF profile held to its fabric USD, the
observation layouts and the asset's spawn USD.

The profile reads joint limits and FK from the URDF, while the fabric parses the droid_fr3
fabric USD, so the eight profile joints' limits are pinned to that USD here. The fabric anchors
its cspace attractor at the robot yaml's home, which must be the profile's. The layouts remove
annealed-zero columns and retain measured finger forces. The asset spawns fabrics-sim's droid_fr3
spawn USD, whose composed stage carries the FR3 plant.
"""

import dataclasses
import importlib.resources
import json
import math
import os
import subprocess
import sys

import pytest
import yaml
from fabrics_sim.utils.path_utils import get_robot_usd_path
from pxr import Gf, Usd, UsdPhysics

from dextrah.assets.droid.droid import DROID_FR3_CFG
from dextrah.assets.tree_paths import local_path, tree_reference
from dextrah.envs.droid.lift.obs_layouts import DROID_LIFT_STUDENT, DROID_LIFT_TEACHER
from dextrah.robots.base import RobotProfile, _parse_usd_joints, create_action_layout
from dextrah.robots.droid import constants
from dextrah.robots.droid.cell import DROID_FR3_CELL
from dextrah.robots.droid.profile import DROID_FR3_PROFILE_CFG

# USD stores degree limits as float32, the URDF decimal radians.
LIMIT_ATOL_RAD = 2e-7
# The USD the asset spawns: fabrics-sim's stock Droid with the FR3 plant and spawn layers.
SPAWN_USD = tree_reference(DROID_FR3_PROFILE_CFG.asset_tree, "USD/droid_sim/droid_fr3_spawn.usd")
pytestmark = pytest.mark.asset_trees(DROID_FR3_PROFILE_CFG.asset_tree)
# panda_link0..7 masses (kg) of the FR3, from franka_description's robots/fr3/inertials.yaml.
FR3_LINK_MASSES_KG = (
    2.3966,
    2.9274653454,
    2.9355370338,
    2.2449013699,
    2.6155955791,
    2.3271207594,
    1.8170376524,
    0.6271432862,
)

_KIT_ROOTS = ("isaaclab", "isaacsim", "omni", "carb", "pxr")
# Makes every Kit root (and pxr) unimportable in the interpreter that runs it.
_KIT_BLOCKER = f"""
import sys


class _KitBlocker:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {_KIT_ROOTS!r}:
            raise ImportError("BLOCKED Kit import: " + name)
        return None


sys.meta_path.insert(0, _KitBlocker())
"""
# Loads the cell and reports what the import wrote under the cache root and what the spawn cfg
# records.
_LOAD = """
import json
import os


def written():
    root = os.environ["XDG_CACHE_HOME"]
    return sorted(os.path.join(d, f) for d, _, files in os.walk(root) for f in files)


from dextrah.robots import robot_cell

cell = robot_cell("droid_fr3")
print(json.dumps({
    "profile": cell.profile_cfg.name,
    "cameras": sorted(cell.cameras),
    "usd_path": cell.robot_cfg.spawn.usd_path,
    "after_import": written(),
}))
"""


def _fabric_robot_yaml() -> dict:
    path = importlib.resources.files("fabrics_sim") / "robot_configs" / "droid_fr3.yaml"
    with open(str(path)) as f:
        return yaml.safe_load(f)["robot"]


def test_cell_loads_kit_free(tmp_path) -> None:
    """The cell loads with no Kit package and no pxr and writes nothing. Its spawn names the
    droid_fr3 spawn USD."""
    code = _KIT_BLOCKER + _LOAD
    env = dict(os.environ, XDG_CACHE_HOME=str(tmp_path))
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300
    )
    assert result.returncode == 0, result.stderr[-3000:]
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["profile"] == "droid_fr3"
    assert report["cameras"] == ["left", "right"]
    assert report["usd_path"] == SPAWN_USD
    assert report["after_import"] == []


def test_recorded_spawn_names_the_tree_usd() -> None:
    """A run's snapshot records a portable tree reference and Isaac Lab's USD spawner."""
    recorded = DROID_FR3_CFG.to_dict()["spawn"]
    assert recorded["func"].endswith(":spawn_from_usd")
    assert recorded["usd_path"] == SPAWN_USD
    assert recorded["usd_path"].endswith("droid/USD/droid_sim/droid_fr3_spawn.usd")


def test_profile_limits_match_the_fabric_usd() -> None:
    """The profile's eight joints have the limits the fabric's USD parse gives them. The Droid
    profile stays URDF-based because that parse also lists the five Robotiq mimics as joints,
    which a USD profile refuses."""
    robot = _fabric_robot_yaml()
    usd_dir, usd_model = robot["robot_dir_name"], robot["robot_name"]
    assert (usd_dir, usd_model, robot["kinematics_source"]) == (
        "droid_sim",
        "droid_fr3_fabric",
        "usd",
    )
    names, limits = _parse_usd_joints(
        os.path.abspath(get_robot_usd_path(DROID_FR3_PROFILE_CFG.asset_tree, usd_dir, usd_model))
    )
    usd_limits = dict(zip(names, limits, strict=True))
    assert set(constants.MIMIC_JOINT_NAMES) == set(names) - set(constants.JOINT_NAMES)
    profile = RobotProfile(DROID_FR3_PROFILE_CFG)
    profile.load_urdf()
    lower, upper = profile.joint_position_limits
    for name, low, high in zip(DROID_FR3_PROFILE_CFG.joint_names, lower, upper, strict=True):
        assert usd_limits[name] == pytest.approx((low, high), abs=LIMIT_ATOL_RAD), name


def test_home_matches_fabric_config() -> None:
    """The fabric anchors its cspace attractor at ``default_config_rad``: a home that differs
    snaps the arm toward the yaml's pose at every reset."""
    assert _fabric_robot_yaml()["default_config_rad"] == constants.HOME_JOINT_POSITIONS
    assert DROID_FR3_PROFILE_CFG.home_position == constants.HOME_JOINT_POSITIONS


def _pose_action_dim() -> int:
    """The action width of the profile as the Droid ships it, from its action layout."""
    profile = RobotProfile(DROID_FR3_PROFILE_CFG)
    profile.load_urdf()
    return create_action_layout(profile).total_dim


def test_profile_ships_pose_mode_over_seven_arm_joints_and_the_gripper() -> None:
    """Pose mode over the seven FR3 joints and the Robotiq master joint: a 6-D palm target and
    one gripper target, 7 actions."""
    profile = DROID_FR3_PROFILE_CFG
    assert profile.action_mode == "pose"
    assert profile.joint_names == [
        "panda_joint1",
        "panda_joint2",
        "panda_joint3",
        "panda_joint4",
        "panda_joint5",
        "panda_joint6",
        "panda_joint7",
        "robotiq_finger_joint",
    ]
    (arm,) = profile.arm_configs
    assert (arm.name, arm.joint_range) == ("primary", (0, 7, 8))
    assert _pose_action_dim() == 7


# == layouts ==

# Ordered groups shared by the layouts and agent yamls.
_TEACHER_OBS = (
    "joint_pos_noisy",
    "arm_0_fk_pos_noisy",
    "object_state_noisy",
    "object_goal",
    "3pt_hand2object",
    "last_actions",
    "fabric_q",
    "nominal_delta_noisy",
)
_STATES = (
    "proprio",
    "hand_forces",
    "measured_joint_torque",
    "object_state",
    "object_goal",
    "3pt_hand2object",
    "last_actions",
    "fabric_q",
    "proprio_nominal_delta",
)
_STUDENT_OBS = (
    "img_left",
    "img_right",
    "joint_pos_noisy",
    "arm_0_fk_pos_noisy",
    "object_goal",
    "last_actions",
    "fabric_q",
    "nominal_delta_noisy",
)


def test_lift_layouts_are_the_post_break_columns() -> None:
    """Pin v2 column order and offsets after removing only the zero velocity columns."""
    teacher, student = DROID_LIFT_TEACHER.roles, DROID_LIFT_STUDENT.roles
    assert set(teacher) == {"policy", "critic"}
    assert set(student) == {"policy", "critic", "teacher"}
    assert teacher["policy"].names == student["teacher"].names == _TEACHER_OBS
    assert teacher["critic"].names == student["critic"].names == _STATES
    assert student["policy"].names == _STUDENT_OBS
    action_dim = _pose_action_dim()
    assert teacher["policy"].name == "droid_lift_teacher_policy"
    assert teacher["critic"].name == "droid_lift_critic"
    assert student["policy"].name == "droid_lift_student_policy"
    assert teacher["policy"].offsets(action_dim=action_dim) == {
        "joint_pos_noisy": (0, 8),
        "arm_0_fk_pos_noisy": (8, 17),
        "object_state_noisy": (17, 24),
        "object_goal": (24, 27),
        "3pt_hand2object": (27, 30),
        "last_actions": (30, 37),
        "fabric_q": (37, 45),
        "nominal_delta_noisy": (45, 62),
    }
    assert teacher["critic"].offsets(action_dim=action_dim) == {
        "proprio": (0, 34),
        "hand_forces": (34, 40),
        "measured_joint_torque": (40, 48),
        "object_state": (48, 61),
        "object_goal": (61, 64),
        "3pt_hand2object": (64, 67),
        "last_actions": (67, 74),
        "fabric_q": (74, 82),
        "proprio_nominal_delta": (82, 99),
    }
    assert student["policy"].offsets(action_dim=action_dim) == {
        "joint_pos_noisy": (0, 8),
        "arm_0_fk_pos_noisy": (8, 17),
        "object_goal": (17, 20),
        "last_actions": (20, 27),
        "fabric_q": (27, 35),
        "nominal_delta_noisy": (35, 52),
    }


# == asset ==


@pytest.fixture
def droid_stage() -> Usd.Stage:
    """The composed stage the robot spawns."""
    return Usd.Stage.Open(local_path(DROID_FR3_CFG.spawn.usd_path))


def _prim(stage: Usd.Stage, path: str) -> Usd.Prim:
    prim = stage.GetPrimAtPath(f"/droid/{path}")
    assert prim.IsValid() and prim.IsDefined(), path
    return prim


def _link(stage: Usd.Stage, index: int) -> Usd.Prim:
    chain = "/".join(f"panda_link{i}" for i in range(index + 1))
    return _prim(stage, f"Geometry/base_link/{chain}")


def test_asset_spawns_the_fabrics_spawn_usd() -> None:
    """The spawn USD, not a profile composed over it: the plant the Droid has trained on."""
    assert DROID_FR3_CFG.spawn.usd_path == SPAWN_USD


def test_asset_has_the_fr3_link_masses(droid_stage: Usd.Stage) -> None:
    masses = [_link(droid_stage, i).GetAttribute("physics:mass").Get() for i in range(8)]
    assert masses == pytest.approx(list(FR3_LINK_MASSES_KG))


def test_asset_roots_the_articulation_on_the_world_joint(droid_stage: Usd.Stage) -> None:
    """The root API leaves panda_link0 for the world fixed joint, whose 180 degree yaw moves
    from the world side to the link side."""
    assert not _link(droid_stage, 0).HasAPI(UsdPhysics.ArticulationRootAPI)
    roots = [p for p in droid_stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    assert [p.GetName() for p in roots] == ["base_fixture_world_joint"]
    joint = roots[0]
    assert joint.GetAttribute("physics:localRot0").Get() == Gf.Quatf(1, 0, 0, 0)
    assert joint.GetAttribute("physics:localRot1").Get() == Gf.Quatf(0, 0, 0, 1)


def test_asset_ties_the_robotiq_mimics_to_the_master(droid_stage: Usd.Stage) -> None:
    """PhysX mimic constraints, gearing the negated URDF multiplier, on all five mimics."""
    master = "/droid/Physics/robotiq_finger_joint"
    gearing = {}
    for name in constants.MIMIC_JOINT_NAMES:
        joint = _prim(droid_stage, f"Physics/{name}")
        assert "PhysxMimicJointAPI:rotZ" in joint.GetPrimTypeInfo().GetAppliedAPISchemas()
        reference = joint.GetRelationship("physxMimicJoint:rotZ:referenceJoint").GetTargets()
        assert [str(target) for target in reference] == [master]
        gearing[name] = joint.GetAttribute("physxMimicJoint:rotZ:gearing").Get()
    assert gearing == {
        "robotiq_right_outer_knuckle_joint": 1.0,
        "robotiq_left_inner_finger_joint": 1.0,
        "robotiq_right_inner_finger_joint": -1.0,
        "robotiq_left_inner_finger_knuckle_joint": -1.0,
        "robotiq_right_inner_finger_knuckle_joint": 1.0,
    }


def test_asset_has_the_fr3_limits_of_the_profile(droid_stage: Usd.Stage) -> None:
    """The spawn USD's arm limits are the FR3 limits the profile reads from the URDF."""
    profile = RobotProfile(DROID_FR3_PROFILE_CFG)
    profile.load_urdf()
    lower, upper = profile.joint_position_limits
    for i in range(constants.NUM_ARM_JOINTS):
        joint = _prim(droid_stage, f"Physics/panda_joint{i + 1}")
        limits_deg = (
            joint.GetAttribute("physics:lowerLimit").Get(),
            joint.GetAttribute("physics:upperLimit").Get(),
        )
        assert limits_deg == pytest.approx(
            (math.degrees(lower[i]), math.degrees(upper[i])), abs=1e-3
        )


def test_asset_has_the_gripper_limit_of_the_profile(droid_stage: Usd.Stage) -> None:
    """The spawn USD's Robotiq master joint has the limit the profile reads from the URDF."""
    profile = RobotProfile(DROID_FR3_PROFILE_CFG)
    profile.load_urdf()
    lower, upper = profile.joint_position_limits
    (name,) = constants.HAND_JOINT_NAMES
    joint = _prim(droid_stage, f"Physics/{name}")
    limits_deg = (
        joint.GetAttribute("physics:lowerLimit").Get(),
        joint.GetAttribute("physics:upperLimit").Get(),
    )
    assert limits_deg == pytest.approx(
        (
            math.degrees(lower[constants.NUM_ARM_JOINTS]),
            math.degrees(upper[constants.NUM_ARM_JOINTS]),
        ),
        abs=1e-3,
    )


def test_asset_states_the_fr3_rated_arm_torques(droid_stage: Usd.Stage) -> None:
    """The arm runs at the FR3's rated 87 / 12 N m: the spawn USD's drive force limits, which the
    arm actuators leave in place."""
    max_force = [
        _prim(droid_stage, f"Physics/panda_joint{i}")
        .GetAttribute("drive:angular:physics:maxForce")
        .Get()
        for i in (1, 7)
    ]
    assert max_force == [87.0, 12.0]
    actuators = DROID_FR3_CFG.actuators
    assert actuators["panda_shoulder"].joint_effort_limit is None
    assert actuators["panda_forearm"].joint_effort_limit is None


def test_asset_leaves_the_prim_path_to_the_task() -> None:
    # configclass deepcopies MISSING, so the sentinel is recognized by type.
    assert isinstance(DROID_FR3_CFG.prim_path, type(dataclasses.MISSING))


def test_droid_robot_shaders_exist_in_the_spawn_usd() -> None:
    """Every robot shader the cell lists is an OmniPBR shader of the composed spawn USD, with
    the three inputs the visual randomization draws. The visual randomization raises on a
    missing shader at scene setup, which only a Kit run would show."""
    stage = Usd.Stage.Open(local_path(SPAWN_USD))
    robot = stage.GetDefaultPrim()
    inputs = ("reflection_roughness_constant", "metallic_constant", "specular_level")
    for subpath in DROID_FR3_CELL.world.robot_shader_subpaths:
        shader = robot.GetPrimAtPath(subpath)
        assert shader and shader.GetTypeName() == "Shader", subpath
        assert not shader.IsInstanceProxy(), subpath
        for name in inputs:
            assert shader.GetAttribute(f"inputs:{name}").HasAuthoredValue(), (subpath, name)


def test_asset_damps_the_robotiq_joints() -> None:
    """Finger armature on the master and the mimics, the asset's default 12 position iterations
    (the placement families raise them where fixtures exist), and velocity caps on the links."""
    actuators = DROID_FR3_CFG.actuators
    assert actuators["robotiq"].armature == pytest.approx(1e-3)
    assert actuators["robotiq_mimics"].armature == pytest.approx(1e-3)
    assert DROID_FR3_CFG.spawn.articulation_props.solver_position_iteration_count == 12
    assert DROID_FR3_CFG.spawn.rigid_props.max_linear_velocity == pytest.approx(10.0)
    assert DROID_FR3_CFG.spawn.rigid_props.max_angular_velocity == pytest.approx(2000.0)
