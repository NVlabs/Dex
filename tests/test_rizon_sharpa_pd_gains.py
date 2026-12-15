"""Rizon4s-Sharpa actuator PD gains match the robot-control driver configs.

Expected values are spelled out from robot-control's
config/flexiv/flexiv_pd_params.yaml (arm) and
config/sharpa/sharpa_pd_params.yaml (hand, MIT-mode impedance gains) so a
drift on either side fails here instead of silently changing sim2real
actuation.
"""

import re
import unittest

from dextrah.assets.rizon_sharpa.rizon_sharpa import RIZON4S_SHARPA_CFG
from dextrah.robots.rizon_sharpa.constants import JOINT_NAMES

# fmt: off
EXPECTED_STIFFNESS = {
    "joint1": 300.0, "joint2": 300.0, "joint3": 300.0, "joint4": 300.0,
    "joint5": 100.0, "joint6": 50.0, "joint7": 25.0,
    "right_thumb_CMC_FE": 20.0, "right_thumb_CMC_AA": 20.0,
    "right_thumb_MCP_FE": 8.0, "right_thumb_MCP_AA": 25.0,
    "right_thumb_IP": 4.0,
    "right_index_MCP_FE": 5.0, "right_index_MCP_AA": 20.0,
    "right_index_PIP": 4.0, "right_index_DIP": 1.0,
    "right_middle_MCP_FE": 5.0, "right_middle_MCP_AA": 20.0,
    "right_middle_PIP": 4.0, "right_middle_DIP": 1.0,
    "right_ring_MCP_FE": 5.0, "right_ring_MCP_AA": 20.0,
    "right_ring_PIP": 4.0, "right_ring_DIP": 1.0,
    "right_pinky_CMC": 2.0,
    "right_pinky_MCP_FE": 5.0, "right_pinky_MCP_AA": 20.0,
    "right_pinky_PIP": 4.0, "right_pinky_DIP": 1.0,
}
EXPECTED_DAMPING = {
    "joint1": 45.0, "joint2": 45.0, "joint3": 45.0, "joint4": 45.0,
    "joint5": 20.0, "joint6": 15.0, "joint7": 15.0,
    "right_thumb_CMC_FE": 0.5, "right_thumb_CMC_AA": 0.5,
    "right_thumb_MCP_FE": 0.2, "right_thumb_MCP_AA": 0.25,
    "right_thumb_IP": 0.1,
    "right_index_MCP_FE": 0.2, "right_index_MCP_AA": 0.25,
    "right_index_PIP": 0.1, "right_index_DIP": 0.01,
    "right_middle_MCP_FE": 0.2, "right_middle_MCP_AA": 0.25,
    "right_middle_PIP": 0.1, "right_middle_DIP": 0.01,
    "right_ring_MCP_FE": 0.2, "right_ring_MCP_AA": 0.25,
    "right_ring_PIP": 0.1, "right_ring_DIP": 0.01,
    "right_pinky_CMC": 0.01,
    "right_pinky_MCP_FE": 0.2, "right_pinky_MCP_AA": 0.25,
    "right_pinky_PIP": 0.1, "right_pinky_DIP": 0.01,
}
# fmt: on


def resolve_gain(pattern_dict: dict[str, float], joint_name: str) -> float:
    """Resolve a per-joint gain the way Isaac Lab matches actuator patterns."""
    matches = [
        (pattern, value)
        for pattern, value in pattern_dict.items()
        if re.fullmatch(pattern, joint_name)
    ]
    if len(matches) != 1:
        raise AssertionError(
            f"{joint_name} matched {len(matches)} gain patterns: "
            f"{[pattern for pattern, _ in matches]}"
        )
    return matches[0][1]


class TestRizonSharpaPDGains(unittest.TestCase):
    def test_stiffness_matches_robot_control(self):
        actuator = RIZON4S_SHARPA_CFG.actuators["rizon4s_sharpa_actuators"]
        for joint_name in JOINT_NAMES:
            self.assertEqual(
                resolve_gain(actuator.stiffness, joint_name),
                EXPECTED_STIFFNESS[joint_name],
                f"stiffness mismatch for {joint_name}",
            )

    def test_damping_matches_robot_control(self):
        actuator = RIZON4S_SHARPA_CFG.actuators["rizon4s_sharpa_actuators"]
        for joint_name in JOINT_NAMES:
            self.assertEqual(
                resolve_gain(actuator.damping, joint_name),
                EXPECTED_DAMPING[joint_name],
                f"damping mismatch for {joint_name}",
            )

    def test_expected_tables_cover_all_joints(self):
        self.assertEqual(len(JOINT_NAMES), 29)
        self.assertEqual(set(EXPECTED_STIFFNESS), set(JOINT_NAMES))
        self.assertEqual(set(EXPECTED_DAMPING), set(JOINT_NAMES))


if __name__ == "__main__":
    unittest.main()
