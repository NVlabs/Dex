"""The parallel-gripper nodes (``nodes/gripper.py``) on CPU.

Every node cfg states each of its fields. The Droid-shaped profile is
spelled out here, its gripper limits read from the fabrics-sim ``droid_fr3_robotiq`` URDF. The
finger contact source runs its real ``setup_scene`` with Isaac Lab's ``ContactSensor`` replaced by
a recorder (no Kit), and the net forces are supplied per sensor key.
"""

import math
from types import SimpleNamespace

import isaaclab.sensors
import pytest
import torch
from dex_tensors.engine import GraphError, Tick, build, external

from dextrah.nodes.contact import ContactSensorSourceNodeCfg
from dextrah.nodes.gripper import (
    FINGER_CONTACT_SIMS,
    ActionRatePenaltyNodeCfg,
    DeadbandContactPenaltyNodeCfg,
    FingerContactSourceNode,
    FingerContactSourceNodeCfg,
    GatedExpRewardNodeCfg,
    GraspRewardNodeCfg,
    HomeCenteredActionTargetsNodeCfg,
    IsaacFingerContactSensor,
    ObjectSupportHeightNodeCfg,
    PhysxFingerContactSensor,
)
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.bases import Info
from dextrah.robots.base import ArmConfig, RobotProfile, RobotProfileCfg, create_action_layout

NUM_ENVS = 4
INFO = Info(NUM_ENVS, "cpu")

NUM_ARM_JOINTS = 7
NUM_JOINTS = NUM_ARM_JOINTS + 1
JOINT_NAMES = [f"panda_joint{i}" for i in range(1, NUM_ARM_JOINTS + 1)] + ["robotiq_finger_joint"]
FK_BODIES = ["right_gripper", "robotiq_left_inner_finger", "robotiq_right_inner_finger"]
# The Droid home, gripper open at its 0 rad lower limit.
HOME_Q = [0.0, 0.0, 0.0, -1.5124, 0.0, 1.5157, 0.0, 0.0]
HOME_HAND_Q = HOME_Q[NUM_ARM_JOINTS:]
# The palm pose (XYZ + EulerZYX) the decoding centers on. Its FK consistency is not under test.
HOME_PALM_POSE = (0.55, 0.0, 0.5, 0.0, 0.0, 0.0)
# Reach below and above home, unequal so that home is not the midpoint of the pose limits: a
# midpoint decoding then misses home at zero action.
POSE_REACH_BELOW = (0.2, 0.3, 0.5, math.pi / 6, math.pi / 6, math.pi / 6)
POSE_REACH_ABOVE = (0.4, 0.55, 0.75, math.pi / 4, math.pi / 4, math.pi / 4)
POSE_LIMITS = (
    [home - reach for home, reach in zip(HOME_PALM_POSE, POSE_REACH_BELOW, strict=True)],
    [home + reach for home, reach in zip(HOME_PALM_POSE, POSE_REACH_ABOVE, strict=True)],
)
ROBOT_BASE_Z_M = 0.5

DROID_PROFILE_CFG = RobotProfileCfg(
    name="droid_gripper_nodes_test",
    asset_tree="droid",
    urdf_dir="droid",
    urdf_model="droid_fr3_robotiq",
    joint_names=list(JOINT_NAMES),
    arm_configs=[
        ArmConfig(
            name="primary",
            joint_range=(0, NUM_ARM_JOINTS, NUM_JOINTS),
            fk_body_names={"primary": list(FK_BODIES), "collision": []},
            pose_limits=POSE_LIMITS,
            pose_frame="right_gripper",
        )
    ],
    home_position=list(HOME_Q),
    home_palm_pose=HOME_PALM_POSE,
    robot_base_pos=(0.0, 0.0, ROBOT_BASE_Z_M),
    active_arms=0,
    action_mode="pose",
)

# Shared grasp cfg values: each test overrides the fields it exercises.
GRASP_CFG = dict(
    near_weight=2.0,
    contact_weight=2.0,
    gate_sharpness=12.0,
    close_ref=0.8,
    finger_fk_indices=(1, 2),
    contact_force_ref=0.2,
    closure_cap=0.95,
    lifted_gate_sharpness=15.0,
    lifted_gate_floor=0.0,
)

FINGER_BODIES = {"left": "robotiq_left_inner_finger", "right": "robotiq_right_inner_finger"}


@pytest.fixture(scope="module")
def droid_profile() -> RobotProfile:
    """Droid-shaped profile with its URDF joint limits loaded."""
    profile = RobotProfile(DROID_PROFILE_CFG)
    profile.load_urdf()
    return profile


@pytest.fixture
def no_host_sync(monkeypatch):
    """Every tensor-to-host read raises: a stage that survives it performs no host sync."""

    def refused(self, *args, **kwargs):
        raise AssertionError("host sync (.item()/.cpu()/.tolist()/.numpy())")

    for name in ("item", "cpu", "tolist", "numpy"):
        monkeypatch.setattr(torch.Tensor, name, refused)


def _layout_limits(profile: RobotProfile) -> dict[str, torch.Tensor]:
    """The pose and hand limits of the profile's action layout, as ``ActionFabric`` wires them."""
    arm_layout = create_action_layout(profile).get_arm_layout(0)
    arm_lower, arm_upper = (torch.tensor(v, dtype=torch.float32) for v in arm_layout.arm_limits)
    hand_lower, hand_upper = (torch.tensor(v, dtype=torch.float32) for v in arm_layout.hand_limits)
    return dict(
        arm_lower=arm_lower, arm_upper=arm_upper, hand_lower=hand_lower, hand_upper=hand_upper
    )


class TestHomeCenteredActionTargets:
    """Home-centered absolute arm and hand targets."""

    def _make(self, profile, **limits):
        """Build the node on the Droid action layout, wired as the pose-mode ActionFabric does."""
        layout = create_action_layout(profile)
        with build("g", profile=profile, info=INFO):
            action = external("action", shape=(NUM_ENVS, layout.total_dim))
            node = HomeCenteredActionTargetsNodeCfg(arm_idx=0).make(
                action=action, **(limits or _layout_limits(profile))
            )
        return node, action, layout

    def test_zero_action_is_the_home_pose(self, droid_profile, no_host_sync):
        """Raw = 0 commands the home palm pose and gripper."""
        node, action, layout = self._make(droid_profile)
        action.set(torch.zeros(NUM_ENVS, layout.total_dim))
        home_palm = torch.tensor(list(HOME_PALM_POSE))
        assert torch.allclose(node.arm_target, home_palm.expand(NUM_ENVS, -1))
        home_hand = torch.tensor(HOME_HAND_Q)
        assert torch.allclose(node.hand_target, home_hand.expand(NUM_ENVS, -1))

    def test_full_scale_actions_clamp_to_the_limits(self, droid_profile):
        """Saturated actions stay inside the layout limits."""
        node, action, layout = self._make(droid_profile)
        a = torch.zeros(NUM_ENVS, layout.total_dim)
        a[0] = 1.0
        a[1] = -1.0
        a[2] = 5.0  # out of range clamps like +1
        action.set(a)
        arm_lower, arm_upper = (torch.tensor(v) for v in layout.get_arm_layout(0).arm_limits)
        hand_lower, hand_upper = (torch.tensor(v) for v in layout.get_arm_layout(0).hand_limits)
        assert torch.all(node.arm_target[0] <= arm_upper + 1e-6)
        assert torch.all(node.arm_target[1] >= arm_lower - 1e-6)
        assert torch.allclose(node.arm_target[2], node.arm_target[0])
        # the gripper homes at its lower limit, so +1 reaches home plus half the range and -1
        # clamps at the limit
        home_hand = torch.tensor(HOME_HAND_Q)
        assert torch.allclose(node.hand_target[0], home_hand + 0.5 * (hand_upper - hand_lower))
        assert torch.allclose(node.hand_target[1], hand_lower)

    def test_half_range_around_home(self, droid_profile):
        """Raw = 0.5 moves a quarter of the range from home."""
        node, action, layout = self._make(droid_profile)
        a = torch.zeros(NUM_ENVS, layout.total_dim)
        a[0, layout.get_arm_layout(0).hand_slice] = 0.5
        action.set(a)
        hand_lower, hand_upper = (torch.tensor(v) for v in layout.get_arm_layout(0).hand_limits)
        home_hand = torch.tensor(HOME_HAND_Q)
        expected = torch.minimum(home_hand + 0.5 * (hand_upper - hand_lower) * 0.5, hand_upper)
        assert torch.allclose(node.hand_target[0], expected)

    def test_arm_half_range_is_measured_from_home(self, droid_profile):
        """Raw = +-0.5 moves the palm a quarter of the pose range from home, not from the
        midpoint of the limits, and raw = -1 clamps at the nearer lower limit."""
        node, action, layout = self._make(droid_profile)
        arm_slice = layout.get_arm_layout(0).arm_slice
        a = torch.zeros(NUM_ENVS, layout.total_dim)
        a[0, arm_slice] = 0.5
        a[1, arm_slice] = -0.5
        a[2, arm_slice] = -1.0
        action.set(a)
        lower, upper = (torch.tensor(v) for v in layout.get_arm_layout(0).arm_limits)
        home_palm = torch.tensor(list(HOME_PALM_POSE))
        quarter = 0.25 * (upper - lower)
        assert torch.allclose(node.arm_target[0], torch.clamp(home_palm + quarter, lower, upper))
        assert torch.allclose(node.arm_target[1], torch.clamp(home_palm - quarter, lower, upper))
        assert torch.allclose(node.arm_target[2], lower)
        assert torch.allclose(node.arm_target[3], home_palm)
        assert not torch.allclose(node.arm_target[3], 0.5 * (lower + upper))

    def test_limits_wired_as_node_outputs(self, droid_profile):
        """The limits may arrive as graph inputs rather than held tensors."""
        layout = create_action_layout(droid_profile)
        limits = _layout_limits(droid_profile)
        with build("g", profile=droid_profile, info=INFO):
            action = external("action", shape=(NUM_ENVS, layout.total_dim))
            wired = {
                name: external(name, shape=tuple(value.shape)) for name, value in limits.items()
            }
            node = HomeCenteredActionTargetsNodeCfg(arm_idx=0).make(action=action, **wired)
        for name, value in limits.items():
            wired[name].set(value)
        action.set(torch.zeros(NUM_ENVS, layout.total_dim))
        home_palm = torch.tensor(list(HOME_PALM_POSE))
        assert torch.allclose(node.arm_target, home_palm.expand(NUM_ENVS, -1))
        assert torch.allclose(node.hand_target, torch.tensor(HOME_HAND_Q).expand(NUM_ENVS, -1))

    def test_limits_of_another_width_than_the_home_are_refused(self, droid_profile):
        """A hand limit of another width than the home hand joints names the mismatch."""
        limits = _layout_limits(droid_profile)
        limits.update(hand_lower=torch.zeros(2), hand_upper=torch.ones(2))
        node, action, layout = self._make(droid_profile, **limits)
        action.set(torch.zeros(NUM_ENVS, layout.total_dim))
        with pytest.raises(ValueError, match="hand center has 1 values but the wired limits"):
            _ = node.hand_target

    def test_a_profile_outside_pose_mode_is_refused(self, droid_profile):
        """The home-centered decoding is the pose-mode mapping. A cspace profile fails at make."""
        cspace = RobotProfile(DROID_PROFILE_CFG.replace(action_mode="cspace"))
        with pytest.raises(ValueError, match="action_mode 'pose'.*'cspace'"):
            with build("g", profile=cspace, info=INFO):
                action = external("action", shape=(NUM_ENVS, 7))
                HomeCenteredActionTargetsNodeCfg(arm_idx=0).make(
                    action=action, **_layout_limits(droid_profile)
                )

    def test_an_arm_that_is_not_the_one_active_arm_is_refused(self, droid_profile):
        """The action is one arm's pose and hand slices. Another arm index fails at make."""
        with pytest.raises(ValueError, match="arm_idx 1.*active arms are \\[0\\]"):
            with build("g", profile=droid_profile, info=INFO):
                action = external("action", shape=(NUM_ENVS, 7))
                HomeCenteredActionTargetsNodeCfg(arm_idx=1).make(
                    action=action, **_layout_limits(droid_profile)
                )


class TestGatedExpReward:
    """Engagement-gated exponential reward."""

    def test_gate_scales_the_exponential(self):
        """The farthest tracked hand point drives the gate."""
        with build("g", info=INFO):
            error = external("error", shape=(NUM_ENVS,))
            weight = external("weight", shape=())
            sharpness = external("sharpness", shape=())
            dists = external("dists", shape=(NUM_ENVS, 3))
            node = GatedExpRewardNodeCfg(gate_sharpness=10.0).make(
                error=error, weight=weight, sharpness=sharpness, gate_dists=dists
            )
        error.set(torch.full((NUM_ENVS,), 0.1))
        weight.set(torch.tensor(5.0))
        sharpness.set(torch.tensor(2.0))
        d = torch.zeros(NUM_ENVS, 3)
        d[1] = torch.tensor([0.0, 0.0, 0.2])  # farthest point drives the gate
        dists.set(d)
        base = 5.0 * math.exp(-0.2)
        assert node.out[0].item() == pytest.approx(base)
        assert node.out[1].item() == pytest.approx(base * math.exp(-2.0))

    def test_error_columns_are_refused(self):
        """An (N, K) error would broadcast against the (N,) gate."""
        with build("g", info=INFO):
            error = external("error", shape=(NUM_ENVS, NUM_ENVS))
            weight = external("weight", shape=())
            sharpness = external("sharpness", shape=())
            dists = external("dists", shape=(NUM_ENVS, 1))
            node = GatedExpRewardNodeCfg(gate_sharpness=12.0).make(
                error=error, weight=weight, sharpness=sharpness, gate_dists=dists
            )
        error.set(torch.zeros(NUM_ENVS, NUM_ENVS))
        weight.set(torch.tensor(1.0))
        sharpness.set(torch.tensor(1.0))
        dists.set(torch.zeros(NUM_ENVS, 1))
        with pytest.raises(ValueError, match="error must be \\(N,\\), got"):
            _ = node.out


class TestGraspReward:
    """Proximity and contact terms of the grasp reward."""

    def _make(self, droid_profile, **cfg):
        """Build the grasp reward with its contact, FK and lift wiring."""
        with build("g", profile=droid_profile, info=INFO):
            dists = external("dists", shape=(NUM_ENVS, 3))
            joint_pos = external("q", shape=(NUM_ENVS, NUM_JOINTS))
            wiring = dict(
                contact_forces=[
                    external("f_left", shape=(NUM_ENVS, 3)),
                    external("f_right", shape=(NUM_ENVS, 3)),
                ],
                fk_pos=external("fk", shape=(NUM_ENVS, 9)),
                lifted_height=external("height", shape=(NUM_ENVS,)),
            )
            node = GraspRewardNodeCfg(**{**GRASP_CFG, **cfg}).make(
                gate_dists=dists, joint_pos=joint_pos, **wiring
            )
        return node, dists, joint_pos, wiring

    @staticmethod
    def _set_unloaded(wiring) -> None:
        """Unloaded fingers on a resting object: no contact force, FK points at the origin."""
        for force in wiring["contact_forces"]:
            force.set(torch.zeros(NUM_ENVS, 3))
        wiring["fk_pos"].set(torch.zeros(NUM_ENVS, 9))
        wiring["lifted_height"].set(torch.zeros(NUM_ENVS))

    @staticmethod
    def _set_hand(joint_pos, closure: float, close_ref: float = 0.8) -> None:
        q = torch.zeros(NUM_ENVS, NUM_JOINTS)
        q[:, NUM_ARM_JOINTS] = closure * close_ref
        joint_pos.set(q)

    def test_proximity_term_pays_closing_at_the_object(self, droid_profile):
        """Half closure at the object pays half near_weight."""
        node, dists, joint_pos, wiring = self._make(
            droid_profile, near_weight=2.0, gate_sharpness=12.0
        )
        dists.set(torch.zeros(NUM_ENVS, 3))
        self._set_hand(joint_pos, closure=0.5)
        self._set_unloaded(wiring)
        assert torch.allclose(node.out, torch.full((NUM_ENVS,), 1.0))
        assert torch.allclose(node.proximity, node.out)
        assert torch.all(node.contact == 0) and torch.all(node.nongrasp_force == 0)

    def test_closure_cap_zeroes_a_closed_gripper(self, droid_profile):
        """Closing past the cap pays nothing."""
        node, dists, joint_pos, wiring = self._make(droid_profile, closure_cap=0.6)
        dists.set(torch.zeros(NUM_ENVS, 3))
        self._set_hand(joint_pos, closure=0.7)
        self._set_unloaded(wiring)
        assert torch.all(node.out == 0)

    def test_contact_term_uses_the_squeeze_axis_and_the_weaker_finger(self, droid_profile):
        """Only squeeze-axis load counts, limited by the weaker finger."""
        node, dists, joint_pos, wiring = self._make(
            droid_profile,
            near_weight=0.0,
            contact_weight=2.0,
            contact_force_ref=0.2,
        )
        dists.set(torch.zeros(NUM_ENVS, 3))
        self._set_hand(joint_pos, closure=0.5)
        fk = torch.zeros(NUM_ENVS, 3, 3)
        fk[:, 1, 0] = -0.05  # left finger
        fk[:, 2, 0] = 0.05  # right finger, squeeze axis = +x
        wiring["fk_pos"].set(fk.reshape(NUM_ENVS, 9))
        left = torch.zeros(NUM_ENVS, 3)
        right = torch.zeros(NUM_ENVS, 3)
        left[0, 0], right[0, 0] = 0.2, -0.2  # both loaded along the axis: full gate
        left[1, 0], right[1, 0] = 0.2, -0.1  # weaker finger halves the gate
        left[2, 2], right[2, 2] = 0.5, 0.5  # pressing into the table: no grasp load
        wiring["contact_forces"][0].set(left)
        wiring["contact_forces"][1].set(right)
        wiring["lifted_height"].set(torch.full((NUM_ENVS,), 10.0))  # the lifted gate fully open
        assert torch.allclose(node.contact, torch.tensor([1.0, 0.5, 0.0, 0.0]))
        assert torch.allclose(node.nongrasp_force, torch.tensor([0.0, 0.0, 1.0, 0.0]), atol=1e-4)
        assert torch.allclose(node.out, node.contact)

    def test_lifted_gate_floor(self, droid_profile):
        """The contact term pays the floor on the support and in full lifted."""
        node, dists, joint_pos, wiring = self._make(
            droid_profile,
            near_weight=0.0,
            contact_weight=2.0,
            lifted_gate_floor=0.2,
            lifted_gate_sharpness=15.0,
        )
        dists.set(torch.zeros(NUM_ENVS, 3))
        self._set_hand(joint_pos, closure=0.5)
        fk = torch.zeros(NUM_ENVS, 3, 3)
        fk[:, 1, 1], fk[:, 2, 1] = -0.05, 0.05
        wiring["fk_pos"].set(fk.reshape(NUM_ENVS, 9))
        left = torch.zeros(NUM_ENVS, 3)
        right = torch.zeros(NUM_ENVS, 3)
        left[:, 1], right[:, 1] = 1.0, -1.0
        wiring["contact_forces"][0].set(left)
        wiring["contact_forces"][1].set(right)
        wiring["lifted_height"].set(torch.tensor([0.0, 10.0, -1.0, 0.0]))
        # on the support only the floor pays, far above it the full term
        assert node.contact[0].item() == pytest.approx(0.2)
        assert node.contact[1].item() == pytest.approx(1.0)
        assert node.contact[2].item() == pytest.approx(0.2)  # penetration clamps to zero height

    def test_computes_without_host_sync(self, droid_profile, no_host_sync):
        """Every output of the fully wired reward is device math."""
        node, dists, joint_pos, wiring = self._make(droid_profile)
        dists.set(torch.zeros(NUM_ENVS, 3))
        self._set_hand(joint_pos, closure=0.5)
        wiring["fk_pos"].set(torch.rand(NUM_ENVS, 9))
        for force in wiring["contact_forces"]:
            force.set(torch.rand(NUM_ENVS, 3))
        wiring["lifted_height"].set(torch.rand(NUM_ENVS))
        for name in ("out", "proximity", "contact", "nongrasp_force"):
            assert getattr(node, name).shape == (NUM_ENVS,)


class TestObjectSupportHeight:
    """Object height above the randomized table top."""

    def test_height_above_the_randomized_table_top(self, droid_profile):
        """Height follows the per-env table offset."""
        with build("g", profile=droid_profile, info=INFO):
            obj = external("obj", shape=(NUM_ENVS, 3))
            table = external("table", shape=(NUM_ENVS, 7))
            origins = external("origins", shape=(NUM_ENVS, 3))
            node = ObjectSupportHeightNodeCfg(world_yaml_name="droid_fr3_boxes").make(
                object_pos=obj, table_transforms=table, env_origins=origins
            )
        robot_height = float(droid_profile.cfg.robot_base_pos[2])
        half_thickness = node._half_thickness_m
        obj.set(torch.tensor([[0.0, 0.0, 0.025]] * NUM_ENVS))
        t = torch.zeros(NUM_ENVS, 7)
        t[:, 2] = robot_height - half_thickness  # table top at z = 0 in the robot frame
        t[1, 2] += 0.05  # a table raised by 5 cm
        table.set(t)
        origins.set(torch.zeros(NUM_ENVS, 3))
        assert node.height[0].item() == pytest.approx(0.025, abs=1e-5)
        assert node.height[1].item() == pytest.approx(-0.025, abs=1e-5)

    def test_half_thickness_is_the_world_table_scaling(self, droid_profile):
        """The droid_fr3_boxes table is 0.03 m thick."""
        with build("g", profile=droid_profile, info=INFO):
            node = ObjectSupportHeightNodeCfg(world_yaml_name="droid_fr3_boxes").make(
                object_pos=external("obj", shape=(NUM_ENVS, 3)),
                table_transforms=external("table", shape=(NUM_ENVS, 7)),
                env_origins=external("origins", shape=(NUM_ENVS, 3)),
            )
        assert node._half_thickness_m == pytest.approx(0.015)


class TestActionRatePenalty:
    """Quadratic action-change penalty with its own history."""

    def test_penalizes_the_change_and_resets(self):
        """The penalty tracks action change and a reset zeroes the history."""
        with build("g", info=INFO):
            action = external("action", shape=(NUM_ENVS, 2))
            node = ActionRatePenaltyNodeCfg(weight=0.5).make(action=action)
        node._dx.graph.reset()
        a = torch.zeros(NUM_ENVS, 2)
        a[0] = torch.tensor([1.0, 1.0])
        action.set(a)
        node.step()
        assert torch.allclose(node.out, torch.tensor([1.0, 0.0, 0.0, 0.0]))
        node.step()  # same action again: no change, no penalty
        assert torch.all(node.out == 0)
        node._dx.graph.reset(torch.tensor([0]))
        node.step()  # the reset env compares against zero again
        assert node.out[0].item() == pytest.approx(1.0)

    def test_the_previous_action_survives_a_behaviour_swap(self):
        """A fresh node loaded with the carried state charges no change for the same action."""
        a = torch.tensor([[1.0, -1.0], [0.5, 0.0], [0.0, 0.0], [2.0, 2.0]])
        with build("old", info=INFO) as old_graph:
            old_action = external("action", shape=(NUM_ENVS, 2))
            old = ActionRatePenaltyNodeCfg(weight=0.5).make(action=old_action)
        old_graph.reset()
        assert old.get_state() is None  # nothing to carry before the first step
        old_action.set(a)
        old.step()
        with build("new", info=INFO) as new_graph:
            new_action = external("action", shape=(NUM_ENVS, 2))
            new = ActionRatePenaltyNodeCfg(weight=0.5).make(action=new_action)
        new_graph.reset()
        new.set_state(old.get_state())
        new_action.set(a)
        new.step()
        assert torch.all(new.out == 0)

    def test_a_carried_state_of_another_cohort_is_refused(self):
        with build("g", info=INFO) as graph:
            action = external("action", shape=(NUM_ENVS, 2))
            node = ActionRatePenaltyNodeCfg(weight=0.5).make(action=action)
        graph.reset()
        action.set(torch.zeros(NUM_ENVS, 2))
        node.step()
        with pytest.raises(ValueError, match="shape mismatch"):
            node.set_state({"prev_action": torch.zeros(NUM_ENVS + 1, 2)})


class TestDeadbandContactPenalty:
    """`scale * max(force - deadband, 0)`."""

    def _make(self):
        with build("g", info=INFO):
            force = external("force", shape=(NUM_ENVS,))
            scale = external("scale", shape=())
            node = DeadbandContactPenaltyNodeCfg(force_deadband_n=5.0).make(
                contact_force=force, scale=scale
            )
        return node, force, scale

    def test_charges_only_the_force_above_the_deadband(self, no_host_sync):
        """Contact below the deadband is free and the excess is scaled."""
        node, force, scale = self._make()
        force.set(torch.tensor([0.0, 4.0, 5.0, 9.0]))
        scale.set(torch.tensor(0.25))
        assert torch.allclose(node.out, torch.tensor([0.0, 0.0, 0.0, 1.0]))

    def test_the_wired_scale_moves_the_penalty(self):
        """The scale is the ADR value: zero at the start of its ramp switches the penalty off."""
        node, force, scale = self._make()
        force.set(torch.full((NUM_ENVS,), 9.0))
        scale.set(torch.tensor(0.0))
        assert torch.all(node.out == 0)
        scale.set(torch.tensor(0.5))
        assert torch.allclose(node.out, torch.full((NUM_ENVS,), 2.0))

    def test_misshaped_inputs_are_refused(self):
        """A per-env scale or an (N, 1) force would broadcast silently."""
        node, force, scale = self._make()
        force.set(torch.zeros(NUM_ENVS))
        scale.set(torch.tensor(0.25))
        with build("h", info=INFO):
            wide = external("force", shape=(NUM_ENVS, 1))
            per_env = external("scale", shape=(NUM_ENVS,))
            wide_node = DeadbandContactPenaltyNodeCfg(force_deadband_n=5.0).make(
                contact_force=wide, scale=scale
            )
            per_env_node = DeadbandContactPenaltyNodeCfg(force_deadband_n=5.0).make(
                contact_force=force, scale=per_env
            )
        wide.set(torch.zeros(NUM_ENVS, 1))
        per_env.set(torch.zeros(NUM_ENVS))
        with pytest.raises(ValueError, match="contact_force must have shape"):
            _ = wide_node.out
        with pytest.raises(ValueError, match="scale must be a scalar"):
            _ = per_env_node.out

    def test_a_negative_deadband_is_refused(self):
        with pytest.raises(ValueError, match="force_deadband_n must be >= 0"):
            DeadbandContactPenaltyNodeCfg(force_deadband_n=-1.0)


# -- the finger contact source -------------------------------------------------


class RecordingContactSensor:
    """Isaac Lab's ``ContactSensor`` stand-in: keeps the cfg, serves one net force tensor."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.data = SimpleNamespace(net_forces_w=None)


class RecordingFingerContactSim:
    """A ``FingerContactSim`` that counts its reads and publishes fixed channels."""

    def __init__(self) -> None:
        self.reads = 0

    def read_sim(self, node: FingerContactSourceNode) -> None:
        self.reads += 1
        for finger in node.cfg.finger_bodies:
            setattr(node, f"contact_force_{finger}", torch.full((NUM_ENVS, 3), 6.0))
        node.hand_forces = torch.full((NUM_ENVS, 6), 6.0)


@pytest.fixture
def recording_sensors(monkeypatch: pytest.MonkeyPatch) -> type[RecordingContactSensor]:
    monkeypatch.setattr(isaaclab.sensors, "ContactSensor", RecordingContactSensor)
    return RecordingContactSensor


OUTPUTS = ("contact_force_left", "contact_force_right", "hand_forces")
# Per-env net forces (N, 3) on each finger: both fingers loaded, one, none, a strong squeeze.
LEFT_N3 = torch.tensor([[0.3, 0.0, 0.0], [0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 2.0, 0.0]])
RIGHT_N3 = torch.tensor([[-0.4, 0.0, 0.0], [0.0, 0.0, 0.5], [0.0, 0.0, 0.0], [0.0, -2.0, 0.0]])


def _contact_cfg(finger_bodies: dict[str, str] = FINGER_BODIES) -> FingerContactSourceNodeCfg:
    return FingerContactSourceNodeCfg(finger_bodies=dict(finger_bodies), robot_prim_name="Robot")


def _contact_graph(
    cfg: FingerContactSourceNodeCfg,
    *,
    backend: PhysicsBackend = PhysicsBackend.PHYSX,
    **sim_io,
):
    """Build the source on a fake env. Without an injected sim, run its setup_scene with the
    recorder. A replay that injects one simulates no stage."""
    env = SimpleNamespace(
        num_envs=NUM_ENVS,
        device="cpu",
        physics_backend=backend,
        scene=SimpleNamespace(sensors={}),
    )
    with build("contact", info=INFO) as graph:
        tick = Tick()
        node = cfg.make(env, refresh_on=tick.tick, **sim_io)
    if not sim_io:
        node.setup_scene()
    return graph, node, tick, env.scene.sensors


def _load(sensors: dict, forces: dict[str, torch.Tensor]) -> None:
    for key, force in forces.items():
        sensors[key].data.net_forces_w = force.clone()
        sensors[key].data.net_normal_forces_w = sensors[key].data.net_forces_w


def _outputs(node: FingerContactSourceNode) -> dict[str, torch.Tensor]:
    return {name: getattr(node, name).clone() for name in OUTPUTS}


class TestFingerContactSource:
    """Net per-finger forces from unfiltered contact sensors."""

    @pytest.mark.parametrize("backend", list(PhysicsBackend))
    def test_finger_readers_preserve_backend_force_semantics(
        self, recording_sensors: type[RecordingContactSensor], backend: PhysicsBackend
    ) -> None:
        graph, node, tick, sensors = _contact_graph(_contact_cfg(), backend=backend)
        for sensor in sensors.values():
            sensor.data.net_normal_forces_w = torch.tensor([0.0, 0.0, 3.0]).repeat(NUM_ENVS, 1, 1)
            sensor.data.net_forces_w = torch.tensor([4.0, 0.0, 3.0]).repeat(NUM_ENVS, 1, 1)
        graph.reset()
        tick.step()
        expected = torch.tensor(
            [0.0, 0.0, 3.0] if backend == PhysicsBackend.PHYSX else [4.0, 0.0, 3.0]
        )
        torch.testing.assert_close(node.contact_force_left, expected.repeat(NUM_ENVS, 1))
        torch.testing.assert_close(node.contact_force_right, expected.repeat(NUM_ENVS, 1))
        torch.testing.assert_close(node.hand_forces, expected.repeat(NUM_ENVS, 2))

    def test_setup_scene_builds_one_unfiltered_sensor_per_finger_body(self, recording_sensors):
        """One sensor per concrete body under the robot, no filter, sampled every step."""
        _, _, _, sensors = _contact_graph(_contact_cfg())
        assert sorted(sensors) == ["finger_contact_left_0", "finger_contact_right_0"]
        for key, body in (
            ("finger_contact_left_0", FINGER_BODIES["left"]),
            ("finger_contact_right_0", FINGER_BODIES["right"]),
        ):
            cfg = sensors[key].cfg
            assert cfg.prim_path == f"/World/envs/env_.*/Robot/{body}"
            assert list(cfg.filter_prim_paths_expr) == []
            assert (cfg.update_period, cfg.history_length, cfg.debug_vis) == (0.0, 1, False)

    def test_refresh_publishes_forces_and_hand_forces(self, recording_sensors, no_host_sync):
        """The tick re-reads the net forces. hand_forces is the two fingers' forces in order."""
        graph, node, tick, sensors = _contact_graph(_contact_cfg())
        _load(
            sensors,
            {
                "finger_contact_left_0": LEFT_N3.unsqueeze(1),
                "finger_contact_right_0": RIGHT_N3.unsqueeze(1),
            },
        )
        graph.reset()
        tick.step()
        out = _outputs(node)
        torch.testing.assert_close(out["contact_force_left"], LEFT_N3, rtol=0, atol=0)
        torch.testing.assert_close(out["contact_force_right"], RIGHT_N3, rtol=0, atol=0)
        torch.testing.assert_close(out["hand_forces"], torch.cat((LEFT_N3, RIGHT_N3), dim=-1))
        assert out["hand_forces"].shape == (NUM_ENVS, 6)

    def test_a_taken_sensor_key_is_refused(self, recording_sensors):
        """Replacing another node's scene sensor would leave that node reading a dead sensor."""
        env = SimpleNamespace(
            num_envs=NUM_ENVS,
            device="cpu",
            physics_backend=PhysicsBackend.PHYSX,
            scene=SimpleNamespace(sensors={"finger_contact_right_0": object()}),
        )
        with build("contact", info=INFO):
            node = _contact_cfg().make(env, refresh_on=Tick().tick)
        with pytest.raises(RuntimeError, match="'finger_contact_right_0' is already registered"):
            node.setup_scene()

    @pytest.mark.parametrize(
        "finger_source_first",
        [
            pytest.param(True, id="finger_source_first"),
            pytest.param(False, id="filtered_source_first"),
        ],
    )
    def test_the_filtered_contact_source_gets_its_own_sensors(
        self, recording_sensors, finger_source_first
    ):
        """A program that builds both contact sources for the same finger names keeps all four
        sensors, in either setup order: the filtered source's `contact_<finger>_<index>` keys
        and this node's `finger_contact_<finger>_<index>` keys never overlap."""
        env = SimpleNamespace(
            num_envs=NUM_ENVS,
            device="cpu",
            physics_backend=PhysicsBackend.PHYSX,
            scene=SimpleNamespace(sensors={}),
        )
        filtered_cfg = ContactSensorSourceNodeCfg(
            finger_bodies=dict(FINGER_BODIES),
            robot_prim_name="Robot",
            manipulated_object_contact_path="/World/envs/env_.*/Object",
            contact_force_threshold=1.0,
            expected_manipulated_object_filter_count=1,
        )
        with build("contact", info=INFO):
            tick = Tick()
            finger_node = _contact_cfg().make(env, refresh_on=tick.tick)
            filtered_node = filtered_cfg.make(env, refresh_on=tick.tick)
        setups = [finger_node.setup_scene, filtered_node.setup_scene]
        for setup in setups if finger_source_first else reversed(setups):
            setup()
        sensors = env.scene.sensors
        assert sorted(sensors) == [
            "contact_left_0",
            "contact_right_0",
            "finger_contact_left_0",
            "finger_contact_right_0",
        ]
        for finger in FINGER_BODIES:
            filtered = sensors[f"contact_{finger}_0"]
            unfiltered = sensors[f"finger_contact_{finger}_0"]
            assert filtered is filtered_node._finger_sensors[finger][0]
            assert unfiltered is finger_node._finger_sensors[finger][0]
            assert list(filtered.cfg.filter_prim_paths_expr) == ["/World/envs/env_.*/Object"]
            assert list(unfiltered.cfg.filter_prim_paths_expr) == []

    def test_an_alternation_sums_its_bodies(self, recording_sensors):
        """``a_(x|y)`` builds one sensor per body and the finger's force is their sum."""
        graph, node, tick, sensors = _contact_graph(
            _contact_cfg(
                {
                    "left": FINGER_BODIES["left"],
                    "right": "robotiq_right_(inner_finger|inner_finger_pad)",
                }
            )
        )
        assert sorted(sensors) == [
            "finger_contact_left_0",
            "finger_contact_right_0",
            "finger_contact_right_1",
        ]
        right_pad = sensors["finger_contact_right_1"]
        assert right_pad.cfg.prim_path.endswith("/robotiq_right_inner_finger_pad")
        _load(
            sensors,
            {
                "finger_contact_left_0": LEFT_N3.unsqueeze(1),
                "finger_contact_right_0": RIGHT_N3.unsqueeze(1),
                "finger_contact_right_1": RIGHT_N3.unsqueeze(1),
            },
        )
        graph.reset()
        tick.step()
        torch.testing.assert_close(node.contact_force_right, 2.0 * RIGHT_N3)

    def test_reset_publishes_the_reading_then_zeros_the_reset_rows(
        self, recording_sensors, no_host_sync
    ):
        """A reset cancels the pending refresh, so it publishes the current reading for every env
        and zeros the reset rows: the sensor's own reset would refill them from the solver's last
        report (the ``ContactSensorSourceNode.reset`` contract)."""
        graph, node, tick, sensors = _contact_graph(_contact_cfg())
        forces = {
            "finger_contact_left_0": LEFT_N3.unsqueeze(1),
            "finger_contact_right_0": RIGHT_N3.unsqueeze(1),
        }
        _load(sensors, forces)
        graph.reset()
        tick.step()
        before = _outputs(node)
        # the physics step moved every sensor
        _load(sensors, {key: 3.0 * force for key, force in forces.items()})
        reset_ids, kept_ids = torch.tensor([0, 2]), torch.tensor([1, 3])
        tick.step()  # arms the refresh, nothing pulls the channels
        graph.reset(reset_ids)  # cancels it for the whole node
        after = _outputs(node)
        for name in OUTPUTS:
            assert torch.count_nonzero(after[name][reset_ids]) == 0, name
        for name in ("contact_force_left", "contact_force_right", "hand_forces"):
            torch.testing.assert_close(
                after[name][kept_ids], 3.0 * before[name][kept_ids], msg=name
            )
        graph.reset()
        for name, value in _outputs(node).items():
            assert torch.count_nonzero(value) == 0, name
        tick.step()
        torch.testing.assert_close(node.hand_forces, 3.0 * before["hand_forces"])

    def test_a_sensor_over_several_bodies_is_refused_at_first_reset(self, recording_sensors):
        """Several bodies on one finger pattern would be summed as one finger's force."""
        graph, _, _, sensors = _contact_graph(_contact_cfg())
        _load(
            sensors,
            {
                "finger_contact_left_0": torch.zeros(NUM_ENVS, 2, 3),
                "finger_contact_right_0": RIGHT_N3.unsqueeze(1),
            },
        )
        with pytest.raises(RuntimeError, match="left:0.*resolved to 2 bodies.*expected 1"):
            graph.reset()

    def test_a_net_force_of_another_batch_is_refused(self, recording_sensors):
        graph, _, _, sensors = _contact_graph(_contact_cfg())
        _load(
            sensors,
            {
                "finger_contact_left_0": torch.zeros(NUM_ENVS + 1, 1, 3),
                "finger_contact_right_0": RIGHT_N3.unsqueeze(1),
            },
        )
        with pytest.raises(
            RuntimeError, match="left:0.*net_normal_forces_w with shape \\(5, 1, 3\\)"
        ):
            graph.reset()

    def test_an_injected_sim_reads_at_reset_and_refresh(self, recording_sensors):
        """``sim_io`` replaces the sensor read (the replay and CPU-boundary seam)."""
        sim = RecordingFingerContactSim()
        graph, node, tick, _ = _contact_graph(_contact_cfg(), sim_io=sim)
        graph.reset(torch.tensor([0]))
        assert sim.reads == 1
        assert torch.count_nonzero(node.hand_forces[0]) == 0
        torch.testing.assert_close(node.hand_forces[1:], torch.full((NUM_ENVS - 1, 6), 6.0))
        tick.step()
        _ = node.hand_forces
        assert sim.reads == 2

    def test_the_default_sim_is_the_isaac_sensor_read_on_both_backends(self):
        assert FINGER_CONTACT_SIMS == {
            PhysicsBackend.PHYSX: PhysxFingerContactSensor,
            PhysicsBackend.NEWTON: IsaacFingerContactSensor,
        }

    def test_the_source_requires_the_env(self):
        with pytest.raises(GraphError, match="requires env"):
            with build("deployable", info=INFO):
                _contact_cfg().make(refresh_on=external("tick"))

    def test_a_gripper_has_two_fingers(self):
        with pytest.raises(ValueError, match="2 fingers.*got 1"):
            _contact_cfg({"left": FINGER_BODIES["left"]})
