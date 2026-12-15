"""Kinematics/constants + the fabric integrator.

FK tests require fabrics-sim kinematics and skip cleanly where it cannot
run; the fabric's state plumbing is tested with an injected fake adapter,
so the node logic is CPU-verified.
"""

import pytest
import torch
from dex_tensors.engine import build, external

from dextrah.nodes.fabric import (
    FabricNodeCfg,
    FabricTargetsNodeCfg,
    global_fabric_timing,
)
from dextrah.nodes.kinematics import (
    ConstantsNodeCfg,
    FKNominalNodeCfg,
    FKRuntimeNodeCfg,
    PalmPoseNodeCfg,
)
from dextrah.robots.base import RobotProfile
from dextrah.robots.kuka_allegro.profile import KUKA_ALLEGRO_PROFILE_CFG
from dextrah.tasks.nodes.actions import RelativeActionTargetsNodeCfg

N = 4


class Info:
    num_envs = N
    device = "cpu"


@pytest.fixture(scope="module")
def profile():
    p = RobotProfile(KUKA_ALLEGRO_PROFILE_CFG)
    p.load_urdf()
    return p


def _skip_unless_kinematics(profile):
    pytest.importorskip("fabrics_sim")
    try:
        profile.get_kinematics(N, "cpu")
    except Exception as err:  # e.g. warp requires CUDA on this host
        pytest.skip(f"kinematics unavailable on cpu: {err}")


class TestConstants:
    def test_home_and_one_hot(self, profile):
        with build("g", profile=profile, info=Info()):
            const = ConstantsNodeCfg().make()
        home = torch.tensor(list(profile.cfg.home_position))
        assert torch.allclose(const.home_joint_pos, home.unsqueeze(0).expand(N, -1))
        arm_cfg = profile.get_arm_config(0)
        assert torch.allclose(
            const.arm_0_nominal_joint_pos, home[arm_cfg.joint_slice].unsqueeze(0).expand(N, -1)
        )
        assert torch.equal(const.active_arm_one_hot[:, 0], torch.ones(N))

    def test_optional_goal(self, profile):
        with build("g", profile=profile, info=Info()):
            const = ConstantsNodeCfg(produce_object_goal=True, object_goal=(-0.5, 0.0, 0.75)).make()
        assert torch.allclose(const.object_goal, torch.tensor([-0.5, 0.0, 0.75]).expand(N, 3))


class TestFK:
    def test_runtime_and_nominal_agree_at_home(self, profile):
        _skip_unless_kinematics(profile)
        with build("g", profile=profile, info=Info()):
            q = external("q", shape=(N, profile.num_joints))
            qd = external("qd", shape=(N, profile.num_joints))
            fk = FKRuntimeNodeCfg(include_all_bodies=True, point_offsets=()).make(
                joint_pos=q, joint_vel=qd
            )
            const = ConstantsNodeCfg().make()
            nominal = FKNominalNodeCfg().make(home_joint_pos=const.home_joint_pos)
        home = torch.tensor(list(profile.cfg.home_position))
        q.set(home.unsqueeze(0).expand(N, -1).clone())
        qd.set(torch.zeros(N, profile.num_joints))
        pos = fk.arm_0_pos
        n_primary = len(profile.cfg.arm_configs[0].fk_body_names["primary"])
        assert pos.shape == (N, n_primary * 3)
        assert torch.isfinite(pos).all()
        assert torch.allclose(pos, nominal.arm_0_nominal_pos, atol=1e-5)
        assert torch.allclose(fk.arm_0_vel, torch.zeros_like(fk.arm_0_vel), atol=1e-5)
        n_all = len(profile.cfg.arm_configs[0].all_fk_body_names)
        assert fk.arm_0_all_pos.shape == (N, n_all * 3)


class FakeFabric:
    """Stands in for GlobalFabricAdapter: q' = q + dt·(mean target sign),
    records calls."""

    def __init__(self, dt):
        self.dt = dt
        self.default_damping_gain = None
        self.default_arm_speed_scale = None
        self.default_hand_speed_scale = None
        self.reset_calls = []
        self.qdd = None

    def reset(self, seed, env_ids):
        self.reset_calls.append(env_ids)

    def __call__(self, q, qd, arm_targets, hand_targets, arm_home_targets=None):
        target = torch.cat([arm_targets[0], hand_targets[0]], dim=-1)
        q_new = q + self.dt * (target - q)
        qd_new = (q_new - q) / self.dt
        self.qdd = torch.zeros_like(q_new)
        return q_new, qd_new


class TestFabric:
    def _graph(self, profile):
        J = profile.num_joints
        n_arm = profile.get_arm_config(0).num_arm_joints
        with build("g", profile=profile, info=Info()) as g:
            arm_t = external("arm_t", shape=(N, n_arm))
            hand_t = external("hand_t", shape=(N, J - n_arm))
            damping = external("damping", shape=(1,))
            arm_speed = external("arm_speed", shape=(1,))
            hand_speed = external("hand_speed", shape=(1,))
            vel_factor = external("vel_factor", shape=(1,))
            seed = external("seed", shape=(N, J))
            table = external("table", shape=(N, 7))
            origins = external("origins", shape=(N, 3))
            fabric = FabricNodeCfg(
                robot_config="kuka_allegro",
                camera_collisions=None,
                eager=False,
                world_name="kuka_allegro_boxes",
                **global_fabric_timing(1 / 60.0),
            ).make(
                arm_targets=[arm_t],
                hand_targets=[hand_t],
                damping=damping,
                arm_speed_scale=arm_speed,
                hand_speed_scale=hand_speed,
                seed_from=seed,
                table_transforms=table,
                env_origins=origins,
            )
            targets = FabricTargetsNodeCfg(time_dilation=2.0).make(
                fabric_q=fabric.fabric_q, fabric_qd=fabric.fabric_qd, vel_factor=vel_factor
            )
        fabric._fabric = FakeFabric(fabric.cfg.dt)  # inject before first reset
        return (g, fabric, targets, arm_t, hand_t, damping, arm_speed, hand_speed, vel_factor, seed)

    def test_seed_step_and_targets(self, profile):
        J = profile.num_joints
        (g, fabric, targets, arm_t, hand_t, damping, arm_speed, hand_speed, vel_factor, seed) = (
            self._graph(profile)
        )
        seed_q = torch.randn(N, J)
        seed.set(seed_q)
        arm_speed.set(torch.tensor([0.5]))
        hand_speed.set(torch.tensor([0.25]))
        g.reset()
        assert torch.allclose(fabric.fabric_q, seed_q)
        assert torch.equal(fabric.fabric_qd, torch.zeros(N, J))
        assert fabric._fabric.reset_calls  # adapter reset forwarded

        n_arm = profile.get_arm_config(0).num_arm_joints
        arm_t.set(torch.ones(N, n_arm))
        hand_t.set(torch.ones(N, J - n_arm))
        damping.set(torch.tensor([12.0]))
        vel_factor.set(torch.tensor([1.0]))

        for _ in range(3):
            _ = fabric.fabric_q  # reads never step
        assert torch.allclose(fabric.fabric_q, seed_q)

        fabric.step()
        dt = 1 / 60.0
        expected_q = seed_q + dt * (torch.ones(N, J) - seed_q)
        assert torch.allclose(fabric.fabric_q, expected_q, atol=1e-6)
        assert fabric._fabric.default_damping_gain.item() == 12.0
        assert fabric._fabric.default_arm_speed_scale == 0.5
        assert fabric._fabric.default_hand_speed_scale == 0.25
        # downstream targets recompute off the stepped state
        assert torch.allclose(targets.joint_pos_target, expected_q, atol=1e-6)
        expected_vel = fabric.fabric_qd * 2 * 1.0
        assert torch.allclose(targets.joint_vel_target, expected_vel, atol=1e-6)

    def test_partial_reset(self, profile):
        J = profile.num_joints
        (g, fabric, targets, arm_t, hand_t, damping, arm_speed, hand_speed, vel_factor, seed) = (
            self._graph(profile)
        )
        seed.set(torch.zeros(N, J))
        arm_speed.set(torch.tensor([1.0]))
        hand_speed.set(torch.tensor([1.0]))
        g.reset()
        n_arm = profile.get_arm_config(0).num_arm_joints
        arm_t.set(torch.ones(N, n_arm))
        hand_t.set(torch.ones(N, J - n_arm))
        damping.set(torch.tensor([10.0]))
        vel_factor.set(torch.tensor([1.0]))
        fabric.step()
        moved = fabric.fabric_q.clone()
        g.reset(env_ids=torch.tensor([0, 1]))
        assert torch.allclose(fabric.fabric_q[:2], torch.zeros(2, J))
        assert torch.allclose(fabric.fabric_q[2:], moved[2:])


# ── palm pose ────────────────────────────────────────────────────────────

# the controlled palm-frame FK of KA's HOME_POSITION (r_palm_ctrl XYZ + EulerZYX), spelled
# out so the node is pinned against a fixed pose rather than its own FK
_KA_TRAINING_HOME_PALM_POSE = (-0.544280, -0.130220, 0.857167, -2.028402, -0.109238, 2.586734)
# the frame the KA fabric drives with pose targets (the first palm control
# point of its robot config); spelled out here so the node's profile-declared
# frame is pinned against an independent FK of a named frame
_PALM_CONTROL_FRAME = "r_palm_ctrl"


def _angle_error(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a - b), torch.cos(a - b)).abs()


def _palm_control_euler_zyx(profile, q: torch.Tensor) -> torch.Tensor:
    """EulerZYX of the palm control frame at each row of q: an independent FK
    (urchin) through the fabric's own matrix -> Euler convention."""
    from fabrics_sim.utils.rotation_utils import matrix_to_euler

    rotations = []
    for q_row in q.tolist():
        fk = profile.urdf.link_fk(cfg=dict(zip(profile.cfg.joint_names, q_row)))
        palm_T = {link.name: t for link, t in fk.items()}[_PALM_CONTROL_FRAME]
        rotations.append(torch.tensor(palm_T[:3, :3], dtype=torch.float32))
    return matrix_to_euler(torch.stack(rotations))


class TestPalmPose:
    """palm_pose = MEASURED palm position ++ COMMANDED orientation, the
    orientation in the pose-target convention (EulerZYX of the fabric's
    palm control frame) whatever the action mode."""

    def _profile(self, action_mode):
        p = RobotProfile(KUKA_ALLEGRO_PROFILE_CFG.replace(action_mode=action_mode))
        p.load_urdf()
        return p

    def _fk_pos_width(self, profile):
        return 3 * len(profile.get_arm_config(0).fk_body_names["primary"])

    def _joint_configs(self, profile):
        """N distinct in-limit joint vectors around home (hand joints included,
        so the expected FK sees the hand the node ignores)."""
        home = torch.tensor(list(profile.cfg.home_position))
        gen = torch.Generator().manual_seed(7)
        q = home.unsqueeze(0) + 0.3 * (torch.rand(N, profile.num_joints, generator=gen) - 0.5)
        lower, upper = (torch.tensor(v, dtype=torch.float32) for v in profile.joint_position_limits)
        return torch.max(torch.min(q, upper), lower)

    def test_cspace_orientation_is_fk_at_the_commanded_arm_targets(self):
        """cspace: the selected arm target is a joint vector (the relative
        mapping's leading n_arm entries), so the published orientation must be
        the palm control frame's EulerZYX at those joints — not the joint
        angles themselves."""
        profile = self._profile("cspace")
        _skip_unless_kinematics(profile)
        arm_cfg = profile.get_arm_config(0)
        lower, upper = (torch.tensor(v, dtype=torch.float32) for v in profile.joint_position_limits)
        with build("g", profile=profile, info=Info()):
            action = external("action", shape=(N, profile.num_joints))
            prev_q = external("prev_q", shape=(N, profile.num_joints))
            fk_pos = external("fk_pos", shape=(N, self._fk_pos_width(profile)))
            mapping = RelativeActionTargetsNodeCfg(num_arm_joints=arm_cfg.num_arm_joints).make(
                action=action, prev_q=prev_q, lower=lower, upper=upper
            )
            node = PalmPoseNodeCfg(palm_index=0).make(fk_pos=fk_pos, arm_target=mapping.arm_target)
        q = self._joint_configs(profile)
        action.set(torch.zeros(N, profile.num_joints))  # zero action: target == prev_q
        prev_q.set(q.clone())
        measured = torch.randn(N, self._fk_pos_width(profile))
        fk_pos.set(measured)
        palm_pose = node.palm_pose
        assert palm_pose.shape == (N, 6)
        assert torch.equal(palm_pose[:, :3], measured[:, :3])
        expected = _palm_control_euler_zyx(profile, q)
        assert _angle_error(palm_pose[:, 3:6], expected).max() < 1e-4, (palm_pose[:, 3:6], expected)

    def test_cspace_home_reproduces_the_controlled_palm_frame_fk(self):
        """Convention pin: measured FK at HOME ++ the orientation commanded by
        HOME's arm joints equals `_KA_TRAINING_HOME_PALM_POSE` — the
        controlled palm-frame FK of HOME_POSITION (r_palm_ctrl XYZ + EulerZYX)."""
        profile = self._profile("cspace")
        _skip_unless_kinematics(profile)
        arm_cfg = profile.get_arm_config(0)
        with build("g", profile=profile, info=Info()):
            q = external("q", shape=(N, profile.num_joints))
            arm_target = external("arm_target", shape=(N, arm_cfg.num_arm_joints))
            fk = FKRuntimeNodeCfg(point_offsets=()).make(joint_pos=q)
            node = PalmPoseNodeCfg(palm_index=0).make(fk_pos=fk.arm_0_pos, arm_target=arm_target)
        home = torch.tensor(list(profile.cfg.home_position)).unsqueeze(0).expand(N, -1).clone()
        q.set(home)
        arm_target.set(home[:, arm_cfg.arm_joint_slice].clone())
        training_home = torch.tensor(_KA_TRAINING_HOME_PALM_POSE)
        palm_pose = node.palm_pose
        assert torch.allclose(palm_pose[:, :3], training_home[:3].expand(N, 3), atol=1e-5)
        assert _angle_error(palm_pose[:, 3:6], training_home[3:6].expand(N, 3)).max() < 1e-5, (
            palm_pose[:, 3:6],
            training_home[3:6],
        )

    @pytest.mark.parametrize("action_mode", ["pose_pca", "pose"])
    def test_pose_targets_pass_the_commanded_euler_through(self, action_mode):
        """pose_pca and pose: the selected arm target IS a palm pose (XYZ + EulerZYX);
        its orientation is published unchanged."""
        profile = self._profile(action_mode)
        with build("g", profile=profile, info=Info()):
            fk_pos = external("fk_pos", shape=(N, self._fk_pos_width(profile)))
            arm_target = external("arm_target", shape=(N, 6))
            node = PalmPoseNodeCfg(palm_index=0).make(fk_pos=fk_pos, arm_target=arm_target)
        measured = torch.randn(N, self._fk_pos_width(profile))
        target = torch.randn(N, 6)
        fk_pos.set(measured)
        arm_target.set(target)
        assert torch.equal(node.palm_pose, torch.cat([measured[:, :3], target[:, 3:6]], dim=-1))

    @pytest.mark.parametrize("action_mode", ["cspace_principle"])
    def test_refuses_a_mode_without_palm_target_semantics(self, action_mode):
        """A mode no program builds with must fail at construction, naming
        the mode — never fall through to either interpretation of the target."""
        profile = self._profile(action_mode)
        arm_cfg = profile.get_arm_config(0)
        with build("g", profile=profile, info=Info()):
            fk_pos = external("fk_pos", shape=(N, self._fk_pos_width(profile)))
            arm_target = external("arm_target", shape=(N, arm_cfg.num_arm_joints))
            with pytest.raises(ValueError, match=action_mode):
                PalmPoseNodeCfg(palm_index=0).make(fk_pos=fk_pos, arm_target=arm_target)
