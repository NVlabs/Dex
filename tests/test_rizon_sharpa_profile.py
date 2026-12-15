"""Unit tests for the Rizon4s-Sharpa robot profile (CPU-only, no Isaac Lab).

Pins the profile's structural facts and its two runtime contracts with
fabrics-sim: USD-derived joint_position_limits and the
robot_configs YAML that GlobalFabric loads by profile name.
"""

import importlib.resources
import re
import unittest

import pytest
import yaml

from dextrah.assets.tree_paths import SCENE_OBJECTS_TREE, tree_file
from dextrah.robots.base import RobotProfile, create_action_layout
from dextrah.robots.rizon_sharpa import RIZON_SHARPA_PROFILE_CFG
from dextrah.robots.rizon_sharpa import constants as C


class TestRizonSharpaProfile(unittest.TestCase):
    """Profile structure and USD-derived facts."""

    @classmethod
    def setUpClass(cls):
        cls.profile = RobotProfile(RIZON_SHARPA_PROFILE_CFG)

    def test_joint_layout(self):
        self.assertEqual(C.NUM_JOINTS, 29)
        self.assertEqual(len(C.JOINT_NAMES), C.NUM_JOINTS)
        self.assertEqual(self.profile.num_joints, C.NUM_JOINTS)
        arm = self.profile.cfg.arm_configs[0]
        self.assertEqual(arm.num_arm_joints, C.NUM_ARM_JOINTS)
        self.assertEqual(arm.num_hand_joints, C.NUM_HAND_JOINTS)

    def test_usd_limits_resolve_in_profile_order(self):
        lower, upper = self.profile.joint_position_limits
        self.assertEqual(len(lower), C.NUM_JOINTS)
        self.assertEqual(len(upper), C.NUM_JOINTS)
        for name, lo, hi in zip(C.JOINT_NAMES, lower, upper):
            self.assertLess(lo, hi, f"degenerate USD limits for {name}")

    def test_home_position_within_usd_limits(self):
        lower, upper = self.profile.joint_position_limits
        home = self.profile.cfg.home_position
        self.assertEqual(len(home), C.NUM_JOINTS)
        for name, q, lo, hi in zip(C.JOINT_NAMES, home, lower, upper):
            self.assertTrue(lo <= q <= hi, f"home position violates {name} limits")

    def test_robot_base_rot_is_xyzw_identity(self):
        self.assertEqual(tuple(self.profile.cfg.robot_base_rot), (0.0, 0.0, 0.0, 1.0))


class TestRizonSharpaActionLayout(unittest.TestCase):
    """Action layout for the supported control modes."""

    def test_pose_pca_layout(self):
        profile = RobotProfile(RIZON_SHARPA_PROFILE_CFG)
        layout = create_action_layout(profile)
        # 6 palm pose + 22 residual offsets + 1 principal open->close coefficient
        self.assertEqual(layout.total_dim, 6 + C.NUM_HAND_JOINTS + 1)
        arm_limits = layout.get_arm_layout(0).arm_limits
        self.assertEqual(arm_limits, C.PALM_POSE_LIMITS)

    def test_cspace_layout(self):
        profile = RobotProfile(RIZON_SHARPA_PROFILE_CFG.replace(action_mode="cspace"))
        layout = create_action_layout(profile)
        self.assertEqual(layout.total_dim, C.NUM_JOINTS)


class TestRizonSharpaFabricsSimContract(unittest.TestCase):
    """The fabrics-sim robot config GlobalFabric loads by profile name."""

    def test_robot_config_yaml_matches_profile_joints(self):
        cfg_path = (
            importlib.resources.files("fabrics_sim")
            / "robot_configs"
            / (RIZON_SHARPA_PROFILE_CFG.name + ".yaml")
        )
        with open(str(cfg_path)) as f:
            robot_yaml = yaml.safe_load(f)
        yaml_joints = []
        for body_part in robot_yaml["robot"]["body_parts"]:
            yaml_joints.extend(body_part["joint_names"])
        self.assertEqual(yaml_joints, list(C.JOINT_NAMES))

    def test_palm_pose_box_centers_on_top_down_grasp(self):
        """The palm pose box centers on a palm-down orientation.

        The fabric drives the r_palm_ctrl frame with xyz + euler_zyx targets
        (GlobalFabric's convention via fabrics-sim matrix_to_euler). A zero
        action targets the box center, so that center must hold the grasp-ready
        attitude: the palm side — +z of r_palm_ctrl, the face the fingers close
        toward — pointing down at the table. The centers are FK(HOME_POSITION),
        so episodes also spawn at the center rather than at a box edge, and
        HOME's palm position must stay commandable within the xyz box.
        """
        import math

        import torch
        from fabrics_sim.utils.rotation_utils import euler_to_matrix, matrix_to_euler

        centers_deg = (C.PALM_EULER_Z_CENTER, C.PALM_EULER_Y_CENTER, C.PALM_EULER_X_CENTER)
        center_rotation = euler_to_matrix(
            torch.tensor([[math.radians(angle) for angle in centers_deg]])
        )[0]

        # The whole point of the box: a zero action commands a palm-down grasp.
        palm_axis_z = center_rotation[2, 2].item()
        self.assertLess(
            palm_axis_z,
            -0.9,
            msg=(
                "palm box center is not palm-down "
                f"(palm axis world-z {palm_axis_z:+.2f}); a zero action must "
                "pre-shape the palm toward the table"
            ),
        )

        profile = RobotProfile(RIZON_SHARPA_PROFILE_CFG)
        profile.load_urdf()
        q = dict(zip(C.JOINT_NAMES, C.HOME_POSITION))
        fk = profile.urdf.link_fk(cfg=q)
        palm_T = {link.name: t for link, t in fk.items()}["r_palm_ctrl"]
        euler_zyx = matrix_to_euler(torch.tensor(palm_T[:3, :3], dtype=torch.float32).unsqueeze(0))[
            0
        ]

        # The centers are FK(HOME) — spawning at the box center keeps the
        # policy off the clamp, where many actions map to the same pose.
        for axis, (center_deg, fk_rad) in enumerate(zip(centers_deg, euler_zyx.tolist())):
            self.assertAlmostEqual(
                center_deg,
                math.degrees(fk_rad),
                delta=0.5,
                msg=f"palm euler center {axis} drifted from FK at HOME",
            )

        lower, upper = C.PALM_POSE_LIMITS
        for axis, pos in enumerate(palm_T[:3, 3].tolist()):
            self.assertTrue(
                lower[axis] <= pos <= upper[axis],
                f"HOME palm position axis {axis} ({pos:.3f}) outside pose box",
            )

    def test_spawn_pose_is_the_home_position(self):
        """The articulation must spawn exactly where HOME_POSITION says.

        A restated spawn pose drifts from the home the rest of the stack
        resets to, and the drift is invisible: nothing fails, the arm simply
        starts somewhere unexpected. The cfg derives its joint_pos, and this
        pins that it keeps doing so.
        """
        from dextrah.assets.rizon_sharpa.rizon_sharpa import RIZON4S_SHARPA_CFG

        spawn = RIZON4S_SHARPA_CFG.init_state.joint_pos
        self.assertEqual(set(spawn), set(C.JOINT_NAMES))
        for name, home in zip(C.JOINT_NAMES, C.HOME_POSITION):
            self.assertAlmostEqual(spawn[name], home, places=9, msg=f"spawn/{name}")

    @pytest.mark.asset_trees(SCENE_OBJECTS_TREE)
    def test_table_usd_matches_fabric_collision_box(self):
        """The spawned table slab and the fabric's table box must agree.

        TableNode places the USD root at the fabric world transform, so equal
        dimensions put the physical tabletop exactly on the surface the
        fabric avoids.
        """
        world_path = (
            importlib.resources.files("fabrics_sim") / "worlds" / "rizon4s_sharpa_boxes.yaml"
        )
        with open(str(world_path)) as f:
            world_yaml = yaml.safe_load(f)
        fabric_scale = [float(x) for x in world_yaml["table"]["scaling"].split()]

        usda_path = tree_file(SCENE_OBJECTS_TREE, "rizon_sharpa_table.usda")
        match = re.search(
            r"xformOp:scale = \(([\d.]+), ([\d.]+), ([\d.]+)\)", usda_path.read_text()
        )
        assert match is not None, "table_box scale not found in rizon_sharpa_table.usda"
        usd_scale = [float(g) for g in match.groups()]

        self.assertEqual(usd_scale, fabric_scale)


if __name__ == "__main__":
    unittest.main()
