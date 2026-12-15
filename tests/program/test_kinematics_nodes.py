"""Kinematics nodes and the explicit knob beside them.

CPU only. The FK tests run fabrics-sim kinematics on the CPU (warp CPU
kernels) and skip where that cannot run, as ``tests/test_program_nodes3.py``
does; the knob and palm-pose tests need no kinematics. The orientation
oracle is fabrics-sim itself: ``RobotKinematics.apply`` for the quaternions
(``link_transforms[..., 3:7]``, xyzw) and ``matrix_to_euler`` ∘
``quaternion_to_matrix`` (``utils/rotation_utils``, wxyz in) for the Euler
ZYX convention the fabric consumes — imported inside the test that uses it
because that module runs ``wp.init()`` at import.
"""

import math

import pytest
import torch
from dex_tensors.engine import build, external

from dextrah.geometry.transforms import EULER_POLE_EPS, quat_mul_xyzw, quat_xyzw_to_euler_zyx
from dextrah.nodes.fabric import FabricTargetsNodeCfg
from dextrah.nodes.kinematics import (
    FKBodyPoseNode,
    FKBodyPoseNodeCfg,
    FKRuntimeNodeCfg,
    PalmPoseFromFKNode,
    PalmPoseFromFKNodeCfg,
)
from dextrah.program.bases import Info
from dextrah.robots.base import RobotProfile
from dextrah.robots.kuka_allegro.profile import KUKA_ALLEGRO_PROFILE_CFG

N = 4
INFO = Info(N, "cpu")


def _euler_zyx_matrix(angles: torch.Tensor) -> torch.Tensor:
    """``Rz(z) @ Ry(y) @ Rx(x)`` for ``(…, 3)`` angles, built independently of the
    helper, so a test can check that an Euler triple rebuilds the rotation it came from."""
    z, y, x = angles.unbind(-1)
    zero, one = torch.zeros_like(x), torch.ones_like(x)
    rz = torch.stack([z.cos(), -z.sin(), zero, z.sin(), z.cos(), zero, zero, zero, one], -1)
    ry = torch.stack([y.cos(), zero, y.sin(), zero, one, zero, -y.sin(), zero, y.cos()], -1)
    rx = torch.stack([one, zero, zero, zero, x.cos(), -x.sin(), zero, x.sin(), x.cos()], -1)
    shape = (*angles.shape[:-1], 3, 3)
    return rz.view(shape) @ ry.view(shape) @ rx.view(shape)


def _axis_angle_xyzw(axis: tuple[float, float, float], angle: torch.Tensor) -> torch.Tensor:
    """Unit xyzw quaternions for rotations of ``angle`` ``(…,)`` about one fixed unit axis."""
    half = angle.unsqueeze(-1) / 2
    return torch.cat([half.sin() * torch.tensor(axis), half.cos()], -1)


def _zyx_quat(angles: torch.Tensor) -> torch.Tensor:
    """The xyzw quaternion of ``Rz(z) · Ry(y) · Rx(x)`` for ``(…, 3)`` angles."""
    z, y, x = angles.unbind(-1)
    return quat_mul_xyzw(
        quat_mul_xyzw(_axis_angle_xyzw((0.0, 0.0, 1.0), z), _axis_angle_xyzw((0.0, 1.0, 0.0), y)),
        _axis_angle_xyzw((1.0, 0.0, 0.0), x),
    )


@pytest.fixture(scope="module")
def profile():
    p = RobotProfile(KUKA_ALLEGRO_PROFILE_CFG)
    p.load_urdf()
    return p


@pytest.fixture
def kinematics(profile):
    """The profile's cached CPU kinematics, or a skip where warp cannot run here.
    Kuka-Allegro's model joint order is its profile's, so profile-order q
    feeds it directly."""
    pytest.importorskip("fabrics_sim")
    try:
        kinematics, joint_indices = profile.get_kinematics(N, "cpu")
    except Exception as err:  # e.g. warp requires CUDA on this host
        pytest.skip(f"kinematics unavailable on cpu: {err}")
    assert joint_indices is None
    return kinematics


@pytest.fixture
def no_host_sync(monkeypatch):
    """Every tensor→host read raises: a compute that survives this fixture
    performs no host sync (the pattern of ``tests/program/test_nodes.py``)."""

    def boom(self, *args, **kwargs):
        raise AssertionError("host sync (.item()/.cpu()/.tolist()/.numpy())")

    for name in ("item", "cpu", "tolist", "numpy"):
        monkeypatch.setattr(torch.Tensor, name, boom)


def _primary(profile) -> list[str]:
    return list(profile.cfg.arm_configs[0].fk_body_names["primary"])


def _joint_positions(profile) -> torch.Tensor:
    """HOME plus a seeded perturbation: a pose with no special symmetry."""
    gen = torch.Generator().manual_seed(7)
    home = torch.tensor(list(profile.cfg.home_position), dtype=torch.float32)
    return home.unsqueeze(0) + 0.2 * torch.randn(N, home.numel(), generator=gen)


def _link_transforms(q: torch.Tensor, kinematics) -> torch.Tensor:
    """The fabrics-sim oracle, (N, L, 7) = position ++ quaternion xyzw. Cloned:
    ``apply`` returns a view of the Kinematics object's workspace, which the
    next FK call on the same (shared, cached) object overwrites."""
    from fabrics_sim.taskmaps.robot_frame_origins_taskmap import RobotKinematics

    link_transforms, _ = RobotKinematics.apply(q, kinematics)
    return link_transforms.clone()


# ── FK orientation and by-name poses ────────────────────────────────────────


class TestFKOrientation:
    def test_include_orientation_matches_link_transform(self, profile, kinematics):
        with build("g", profile=profile, info=INFO):
            q = external("q", shape=(N, profile.num_joints))
            fk = FKRuntimeNodeCfg(include_orientation=True, point_offsets=()).make(joint_pos=q)
            fk_plain = FKRuntimeNodeCfg(point_offsets=()).make(joint_pos=q)
        q_val = _joint_positions(profile)
        q.set(q_val)
        primary = _primary(profile)
        quat = fk.arm_0_quat
        assert quat.shape == (N, len(primary) * 4)
        idx = torch.tensor([kinematics.get_link_index(n) for n in primary])
        expected = _link_transforms(q_val, kinematics)[:, idx, 3:7]
        assert torch.equal(quat.view(N, -1, 4), expected)
        assert torch.allclose(
            quat.view(N, -1, 4).norm(dim=-1), torch.ones(N, len(primary)), atol=1e-5
        )
        # the flag adds an output beside the positions; it moves no number
        assert torch.equal(fk.arm_0_pos, fk_plain.arm_0_pos)
        assert not hasattr(fk_plain, "arm_0_quat")

    def test_fk_body_pose_by_name_equals_indexed_fk(self, profile, kinematics):
        primary = _primary(profile)
        all_fk = set(profile.cfg.arm_configs[0].all_fk_body_names)
        others = [n for n in kinematics.link_names if n not in all_fk]
        other = others[len(others) // 2]  # a URDF link that is no FK body of the profile
        with build("g", profile=profile, info=INFO):
            q = external("q", shape=(N, profile.num_joints))
            fk = FKRuntimeNodeCfg(include_orientation=True, point_offsets=()).make(joint_pos=q)
            by_name = FKBodyPoseNodeCfg(link_names=tuple(primary)).make(joint_pos=q)
            single = FKBodyPoseNodeCfg(link_names=(other,)).make(joint_pos=q)
        q_val = _joint_positions(profile)
        q.set(q_val)
        assert isinstance(by_name, FKBodyPoseNode)
        assert by_name.pos.shape == (N, len(primary), 3)
        assert by_name.quat.shape == (N, len(primary), 4)
        assert torch.equal(by_name.pos, fk.arm_0_pos.view(N, -1, 3))
        assert torch.equal(by_name.quat, fk.arm_0_quat.view(N, -1, 4))
        # any URDF link, not only the profile's primary bodies; F = 1 for one link
        transforms = _link_transforms(q_val, kinematics)
        j = kinematics.get_link_index(other)
        assert single.pos.shape == (N, 1, 3)
        assert torch.equal(single.pos[:, 0], transforms[:, j, :3])
        assert torch.equal(single.quat[:, 0], transforms[:, j, 3:7])

    def test_fk_body_pose_refuses_unknown_link(self, profile, kinematics):
        primary = _primary(profile)
        with pytest.raises(ValueError, match="FKBodyPoseNode.*no_such_link") as err:
            with build("g", profile=profile, info=INFO):
                q = external("q", shape=(N, profile.num_joints))
                FKBodyPoseNodeCfg(link_names=(primary[0], "no_such_link")).make(joint_pos=q)
        assert primary[0] in str(err.value)  # the URDF's own names are in the message

    def test_fk_computes_without_host_sync(self, profile, kinematics, no_host_sync):
        primary = _primary(profile)
        with build("g", profile=profile, info=INFO):
            q = external("q", shape=(N, profile.num_joints))
            fk = FKRuntimeNodeCfg(include_orientation=True, point_offsets=()).make(joint_pos=q)
            by_name = FKBodyPoseNodeCfg(link_names=tuple(primary)).make(joint_pos=q)
        q.set(_joint_positions(profile))
        assert fk.arm_0_quat.shape == (N, len(primary) * 4)
        assert by_name.quat.shape == (N, len(primary), 4)


# ── Euler ZYX ───────────────────────────────────────────────────────────────


class TestEulerZYX:
    def test_quat_xyzw_to_euler_zyx_matches_fabrics_sim(self, profile, kinematics):
        from fabrics_sim.utils.rotation_utils import matrix_to_euler, quaternion_to_matrix

        gen = torch.Generator().manual_seed(0)
        q = torch.randn(256, 4, generator=gen)
        q = q / q.norm(dim=-1, keepdim=True)
        identity = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
        primary = _primary(profile)
        idx = torch.tensor([kinematics.get_link_index(n) for n in primary])
        fk_quats = _link_transforms(_joint_positions(profile), kinematics)[:, idx, 3:7]
        q = torch.cat([q, identity, fk_quats.reshape(-1, 4)])

        oracle = matrix_to_euler(quaternion_to_matrix(q[:, [3, 0, 1, 2]]))  # takes wxyz
        # Raw equality holds away from atan2's cut (|z| or |x| at pi) and outside the
        # helper's pole band (|sin y| within EULER_POLE_EPS of 1, where the helper takes its
        # pole branch and deliberately departs from the oracle — the pole tests below);
        # the seeded set is compared off them.
        clear = (oracle[:, [0, 2]].abs() < math.pi - 1e-3).all(dim=1) & (
            oracle[:, 1].abs() < math.asin(1 - EULER_POLE_EPS)
        )
        assert clear.sum() >= 200

        ours = quat_xyzw_to_euler_zyx(q)
        assert ours.shape == (q.shape[0], 3)
        assert torch.isfinite(ours).all()
        assert torch.allclose(ours[clear], oracle[clear], atol=1e-5)
        assert torch.allclose(ours[256], torch.zeros(3), atol=1e-6)  # identity → (0, 0, 0)
        # (…, 4) → (…, 3): leading dims pass through
        assert torch.equal(
            quat_xyzw_to_euler_zyx(q[:256].view(16, 16, 4)), ours[:256].view(16, 16, 3)
        )

    @pytest.mark.parametrize("sign", [1.0, -1.0])
    def test_pole_quaternion_preserves_the_rotation(self, sign):
        """Rz(90°) · Ry(±90°) as exactly representable unit quaternions.
        The oracle's formula reads (0, ±π/2, 0) here — atan2(0, 0) twice — and its Rz·Ry·Rx
        misses the true rotation on four entries (max error 1); the helper's pole branch
        rebuilds it exactly."""
        quat = torch.tensor([[-0.5 * sign, 0.5 * sign, 0.5, 0.5]])
        assert quat.square().sum() == 1.0
        expected = torch.tensor([[0.0, -1.0, 0.0], [0.0, 0.0, sign], [-sign, 0.0, 0.0]])
        angles = quat_xyzw_to_euler_zyx(quat)
        torch.testing.assert_close(_euler_zyx_matrix(angles)[0], expected, atol=1e-6, rtol=0)
        torch.testing.assert_close(angles, torch.tensor([[math.pi / 2, sign * math.pi / 2, 0.0]]))

    @pytest.mark.parametrize("sign", [1.0, -1.0])
    def test_pole_branch_folds_roll_into_yaw(self, sign):
        """At either pole, for any yaw and roll: pitch exactly ±π/2, roll exactly 0 and the yaw
        carries the combined rotation, so Rz(yaw) · Ry(±π/2) rebuilds Rz(θ) · Ry(±π/2) · Rx(φ).
        float32 rounding puts |sin pitch| as low as 1 − 1.8e-7 at an exact pole; the band
        swallows every one of these."""
        yaw = torch.linspace(-math.pi, math.pi, 181)
        roll = yaw.flip(0)
        pitch = torch.full_like(yaw, sign * math.pi / 2)
        true = torch.stack([yaw, pitch, roll], -1)
        angles = quat_xyzw_to_euler_zyx(_zyx_quat(true))
        assert torch.equal(angles[:, 1], pitch)
        assert torch.equal(angles[:, 2], torch.zeros_like(roll))
        torch.testing.assert_close(
            _euler_zyx_matrix(angles), _euler_zyx_matrix(true), atol=1e-5, rtol=0
        )

    def test_just_outside_the_pole_band_keeps_the_oracle_formula(self):
        """0.2° off the pole (1 − |sin pitch| ≈ 6e-6, outside EULER_POLE_EPS) the regular
        branch runs: roll is reported on its own and the triple still rebuilds the rotation."""
        true = torch.tensor([[0.7, math.pi / 2 - math.radians(0.2), 0.4]])
        assert 1 - true[0, 1].sin() > EULER_POLE_EPS
        angles = quat_xyzw_to_euler_zyx(_zyx_quat(true))
        torch.testing.assert_close(angles, true, atol=1e-3, rtol=0)
        torch.testing.assert_close(
            _euler_zyx_matrix(angles), _euler_zyx_matrix(true), atol=1e-4, rtol=0
        )

    def test_inside_the_pole_band_the_rotation_moves_by_at_most_the_half_width(self):
        """0.05° off the pole, inside the band, the regular formula would still resolve the
        triple; the branch replaces it anyway — pitch exactly π/2, roll exactly 0, yaw carrying
        yaw − roll — and the rotation it rebuilds is off the true one by exactly the dropped
        Ry(δ), δ = π/2 − pitch: below the band's half-width sqrt(2 · EULER_POLE_EPS) ≈ 1.41e-3 rad
        (0.081°), the declared bound on what the branch moves a rotation inside the band."""
        delta = math.radians(0.05)
        true = torch.tensor([[0.7, math.pi / 2 - delta, 0.4]])
        assert 1 - true[0, 1].sin() < EULER_POLE_EPS
        angles = quat_xyzw_to_euler_zyx(_zyx_quat(true))
        torch.testing.assert_close(
            angles, torch.tensor([[0.3, math.pi / 2, 0.0]]), atol=1e-6, rtol=0
        )
        relative = _euler_zyx_matrix(true.double()).mT @ _euler_zyx_matrix(angles.double())
        trace = relative.diagonal(dim1=-2, dim2=-1).sum(-1)
        angle = torch.acos(((trace - 1) / 2).clamp(max=1.0))
        torch.testing.assert_close(
            angle, torch.tensor([delta], dtype=torch.float64), atol=2e-6, rtol=0
        )
        assert angle.item() < math.sqrt(2 * EULER_POLE_EPS)


# ── the cspace palm pose ────────────────────────────────────────────────────

# The fabric's palm control frame: ``palm_control_point_frames[0]`` of the arm part in
# fabrics-sim's ``robot_configs/kuka_allegro.yaml``. ``GlobalFabric.get_palm_pose`` builds
# its rotation from that frame's axes, so a measured palm orientation on the palm-pose
# port must be this frame's — a fixed 18.7° rotation off ``palm_link``.
CONTROL_FRAME = "r_palm_ctrl"


class TestPalmPoseFromFK:
    """Measured palm pose for plans without a commanded palm orientation:
    FK palm position (the palm selected by its index in the primary FK list —
    never the first body by assumption) ++ the node's own FK orientation of
    the fabric's palm control frame as Euler ZYX. Both knobs are required and
    an unknown control frame is refused at construction."""

    def _graph(self, profile, palm_index, control_frame=CONTROL_FRAME):
        with build("g", profile=profile, info=INFO):
            q = external("q", shape=(N, profile.num_joints))
            fk = FKRuntimeNodeCfg(point_offsets=()).make(joint_pos=q)
            palm = PalmPoseFromFKNodeCfg(palm_index=palm_index, control_frame=control_frame).make(
                fk_pos=fk.arm_0_pos, joint_pos=q
            )
        return q, palm

    def test_indexed_palm_position_and_control_frame_orientation(self, profile, kinematics):
        q, palm = self._graph(profile, palm_index=1)
        q_val = _joint_positions(profile)
        q.set(q_val)
        assert isinstance(palm, PalmPoseFromFKNode)
        out = palm.palm_pose
        assert out.shape == (N, 6)
        assert torch.isfinite(out).all()
        transforms = _link_transforms(q_val, kinematics)
        palm_body = kinematics.get_link_index(_primary(profile)[1])
        assert torch.equal(out[:, :3], transforms[:, palm_body, :3])
        ctrl = kinematics.get_link_index(CONTROL_FRAME)
        expected = quat_xyzw_to_euler_zyx(transforms[:, ctrl, 3:7])
        assert torch.allclose(out[:, 3:6], expected, atol=1e-6)
        # ... and not the palm body's own orientation (a fixed rotation away).
        palm_link = kinematics.get_link_index(_primary(profile)[0])
        unwanted = quat_xyzw_to_euler_zyx(transforms[:, palm_link, 3:7])
        assert (out[:, 3:6] - unwanted).abs().max() > 1e-2

    def test_palm_pose_from_fk_refuses_unknown_control_frame(self, profile, kinematics):
        with pytest.raises(ValueError, match="no_such_frame") as err:
            self._graph(profile, palm_index=1, control_frame="no_such_frame")
        assert CONTROL_FRAME in str(err.value)  # the URDF's own names are in the message

    def test_computes_without_host_sync(self, profile, kinematics, no_host_sync):
        q, palm = self._graph(profile, palm_index=0)
        q.set(torch.tensor(list(profile.cfg.home_position)).unsqueeze(0).repeat(N, 1))
        out = palm.palm_pose
        assert out.shape == (N, 6)
        assert torch.isfinite(out).all()


# ── explicit knobs ──────────────────────────────────────────────────────────


class TestExplicitKnobs:
    """``FabricTargetsNodeCfg.time_dilation`` is a required field: a cfg without
    it is refused at construction, naming the cfg class and the field, and the
    stated value scales the velocity target (``qd * time_dilation * vel_factor``).
    ``WrenchNodeCfg.trigger_every`` is required the same way; the lift's call
    site states both, read back in ``test_lift_explicit_knobs.py``."""

    def _targets_inputs(self):
        fabric_q = external("fabric_q", shape=(N, 23))
        fabric_qd = external("fabric_qd", shape=(N, 23))
        vel_factor = external("vel_factor", shape=(1,))
        return fabric_q, fabric_qd, vel_factor

    def test_fabric_targets_uses_the_stated_time_dilation(self):
        with build("g", info=INFO):
            fabric_q, fabric_qd, vel_factor = self._targets_inputs()
            targets = FabricTargetsNodeCfg(time_dilation=3.0).make(
                fabric_q=fabric_q, fabric_qd=fabric_qd, vel_factor=vel_factor
            )
        q = torch.rand(N, 23)
        qd = torch.rand(N, 23)
        fabric_q.set(q)
        fabric_qd.set(qd)
        vel_factor.set(torch.tensor([0.5]))
        assert torch.equal(targets.joint_pos_target, q)
        assert torch.allclose(targets.joint_vel_target, qd * 3 * 0.5)
