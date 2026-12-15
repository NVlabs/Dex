"""Rizon4s-Sharpa grasp-synergy action layout and expansion.

The hand action is 22 per-joint residual offsets plus a final principal
open->close coefficient, expanded by the fabric adapter as
offset + coeffs @ eigenvectors. These tests pin the layout dims and verify
the basis reproduces principal = lerp(open, closed, t) plus residuals.
"""

import unittest

import torch

from dextrah.robots import rizon_sharpa
from dextrah.robots.base import RobotProfile, create_action_layout
from dextrah.robots.rizon_sharpa import constants as C


class TestSynergyActionLayout(unittest.TestCase):
    def test_action_layout_dims(self):
        profile = RobotProfile(rizon_sharpa.RIZON_SHARPA_PROFILE_CFG)
        layout = create_action_layout(profile)
        self.assertEqual(layout.total_dim, 6 + C.NUM_HAND_JOINTS + 1)
        arm_layout = layout.get_arm_layout(0)
        self.assertEqual(arm_layout.arm_slice, slice(0, 6))
        self.assertEqual(arm_layout.hand_slice, slice(6, 6 + C.NUM_HAND_JOINTS + 1))
        self.assertEqual(arm_layout.hand_limits, (C.HAND_PCA_MINS, C.HAND_PCA_MAXS))

    def test_coefficient_limits(self):
        self.assertEqual(len(C.HAND_PCA_MINS), C.NUM_HAND_JOINTS + 1)
        self.assertEqual(len(C.HAND_PCA_MAXS), C.NUM_HAND_JOINTS + 1)
        self.assertEqual(C.HAND_PCA_MINS[:-1], [-C.HAND_RESIDUAL_LIMIT] * C.NUM_HAND_JOINTS)
        self.assertEqual(C.HAND_PCA_MAXS[:-1], [C.HAND_RESIDUAL_LIMIT] * C.NUM_HAND_JOINTS)
        # Principal coefficient t spans [0, 1]: 0 = open, 1 = closed.
        self.assertEqual(C.HAND_PCA_MINS[-1], 0.0)
        self.assertEqual(C.HAND_PCA_MAXS[-1], 1.0)


class TestSynergyExpansion(unittest.TestCase):
    """Mirror GlobalFabricAdapter._expand_pca: offset + coeffs @ eigenvectors."""

    def setUp(self):
        self.eigenvectors = torch.tensor(C.HAND_PCA_EIGENVECTORS)
        self.offset = torch.zeros(C.NUM_HAND_JOINTS)
        for idx, val in C.HAND_PCA_OFFSET:
            self.offset[idx] = val
        self.open = torch.tensor(C.SHARPA_OPEN)
        self.closed = torch.tensor(C.SHARPA_CLOSED)

    def expand(self, coeffs: torch.Tensor) -> torch.Tensor:
        return self.offset + coeffs @ self.eigenvectors

    def test_basis_shape(self):
        self.assertEqual(self.eigenvectors.shape, (C.NUM_HAND_JOINTS + 1, C.NUM_HAND_JOINTS))

    def test_principal_endpoints(self):
        coeffs = torch.zeros(2, C.NUM_HAND_JOINTS + 1)
        coeffs[0, -1] = 0.0  # open
        coeffs[1, -1] = 1.0  # closed
        targets = self.expand(coeffs)
        torch.testing.assert_close(targets[0], self.open)
        torch.testing.assert_close(targets[1], self.closed)

    def test_principal_midpoint(self):
        coeffs = torch.zeros(1, C.NUM_HAND_JOINTS + 1)
        coeffs[0, -1] = 0.5
        targets = self.expand(coeffs)
        torch.testing.assert_close(targets[0], 0.5 * (self.open + self.closed))

    def test_residuals_add_to_principal(self):
        coeffs = torch.zeros(1, C.NUM_HAND_JOINTS + 1)
        coeffs[0, -1] = 0.25
        residuals = torch.linspace(-C.HAND_RESIDUAL_LIMIT, C.HAND_RESIDUAL_LIMIT, C.NUM_HAND_JOINTS)
        coeffs[0, :-1] = residuals
        targets = self.expand(coeffs)
        principal = self.open + 0.25 * (self.closed - self.open)
        torch.testing.assert_close(targets[0], principal + residuals)


if __name__ == "__main__":
    unittest.main()
