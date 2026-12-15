"""FK point offsets and mimic joints on a test-only Droid profile over fabrics-sim's Droid URDF.

The Droid's URDF kinematics is 13 joints wide, its five Robotiq mimics among them, while the
profile lists 8. The FK nodes widen q and qd by the URDF mimic equations. The oracle for the
widened FK is urchin's FK of the same URDF, which applies the mimic equations itself, so it is
independent of fabrics-sim and of ``mimic_expansion``. The two inner-finger FK points then move
0.032 m along `right_gripper`'s -Z axis, toward the TCP. The oracle for that shift,
`_shift_fingers_along_gripper_axis` below, reads the gripper's -Z axis off its quaternion
by hand, independently of `quat_apply_xyzw`. A full-width
profile (Kuka-Allegro) runs the FK it ran before. CPU only: the FK runs fabrics-sim kinematics
on the CPU and skips where that cannot run, as ``tests/program/test_kinematics_nodes.py`` does.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from dex_tensors.engine import build, external
from fabrics_sim.taskmaps.robot_frame_origins_taskmap import RobotKinematics
from fabrics_sim.utils.rotation_utils import matrix_to_quaternion

from dextrah.geometry.transforms import quat_xyzw_to_euler_zyx, quat_xyzw_to_rotmat
from dextrah.nodes.kinematics import (
    ConstantsNodeCfg,
    FKBodyPoseNodeCfg,
    FKNominalNodeCfg,
    FKRuntimeNodeCfg,
    PalmPoseFromFKNodeCfg,
    PalmPoseNodeCfg,
)
from dextrah.program.bases import Info
from dextrah.robots.base import ArmConfig, RobotProfile, RobotProfileCfg, mimic_expansion
from dextrah.robots.cell import FkPointOffsetCfg
from dextrah.robots.droid import constants as droid_constants
from dextrah.robots.kuka_allegro.profile import KUKA_ALLEGRO_PROFILE_CFG
from tests.program.test_task_arm import build_sensing

N = 4
INFO = Info(N, "cpu")
DROID_JOINTS = [f"panda_joint{i}" for i in range(1, 8)] + ["robotiq_finger_joint"]
DROID_HOME = [0.0, 0.0, 0.0, -1.5124, 0.0, 1.5157, 0.0, 0.0]
DROID_PRIMARY = ["right_gripper", "robotiq_left_inner_finger", "robotiq_right_inner_finger"]
FINGERS = DROID_PRIMARY[1:]
# The Droid's FK_FINGER_POS_OFFSET, along right_gripper's -Z.
FINGER_OFFSET_M = 0.032
FINGER_OFFSETS = (
    FkPointOffsetCfg("robotiq_left_inner_finger", "right_gripper", (0.0, 0.0, -FINGER_OFFSET_M)),
    FkPointOffsetCfg("robotiq_right_inner_finger", "right_gripper", (0.0, 0.0, -FINGER_OFFSET_M)),
)
# float32 fabrics-sim FK against float64 urchin FK.
URDF_ATOL_M = 1e-5


def _shift_fingers_along_gripper_axis(
    positions: torch.Tensor, offset: float, gripper_quat_xyzw: torch.Tensor, eps: float = 1e-8
) -> None:
    """The finger shift by hand: bodies 1 and 2 of the flat `(N, 9)` primary positions move by
    `offset` along `right_gripper`'s -Z, in place."""
    x, y, z, w = gripper_quat_xyzw.unbind(-1)
    vx = -(2.0 * (x * z + y * w))
    vy = -(2.0 * (y * z - x * w))
    vz = -(1.0 - 2.0 * (x * x + y * y))
    approach = torch.stack((vx, vy, vz), dim=-1)
    approach = approach / approach.norm(dim=-1, keepdim=True).clamp_min(eps)

    num_envs, n_flat = positions.shape
    n_bodies = n_flat // 3
    delta = offset * approach
    pos_3d = positions.view(num_envs, n_bodies, 3)
    pos_3d[:, 1:, :].add_(delta.unsqueeze(1))


@pytest.fixture(scope="module")
def droid() -> RobotProfile:
    """The Droid's 8 profile joints over fabrics-sim's URDF (13 joints, the Robotiq mimics
    among them), with the Droid's primary FK points."""
    cfg = RobotProfileCfg(
        name="droid_test",
        asset_tree="droid",
        urdf_dir="droid",
        urdf_model="droid_fr3_robotiq",
        joint_names=list(DROID_JOINTS),
        arm_configs=[
            ArmConfig("primary", (0, 7, 8), {"primary": list(DROID_PRIMARY), "collision": []})
        ],
        home_position=list(DROID_HOME),
        action_mode="pose",
    )
    profile = RobotProfile(cfg)
    profile.load_urdf()
    return profile


@pytest.fixture
def kinematics(droid: RobotProfile):
    """The profile's cached CPU kinematics, or a skip where warp cannot run here. The
    model's joint order is the profile's, so profile-order q feeds it directly."""
    try:
        kinematics, joint_indices = droid.get_kinematics(N, "cpu")
    except Exception as err:  # e.g. warp requires CUDA on this host
        pytest.skip(f"kinematics unavailable on cpu: {err}")
    assert joint_indices is None
    return kinematics


def _joint_positions() -> torch.Tensor:
    """The home pose perturbed with no symmetry, the gripper part closed."""
    gen = torch.Generator().manual_seed(5)
    q = torch.tensor(DROID_HOME) + 0.3 * torch.randn(N, len(DROID_HOME), generator=gen)
    q[:, 7] = torch.linspace(0.1, 0.7, N)
    return q


def _urdf_poses(profile: RobotProfile, q: torch.Tensor, links: list[str]) -> torch.Tensor:
    """urchin's FK of ``links`` at the profile joint positions ``q``, ``(N, links, 4, 4)``."""
    rows = []
    for q_env in q.tolist():
        poses = profile.urdf.link_fk(cfg=dict(zip(DROID_JOINTS, q_env)))
        rows.append(np.stack([poses[profile.urdf.link_map[name]] for name in links]))
    return torch.tensor(np.stack(rows), dtype=torch.float32)


def _urdf_positions(profile: RobotProfile, q: torch.Tensor, links: list[str]) -> torch.Tensor:
    """urchin's positions of ``links``, flat ``(N, links * 3)`` as the FK nodes publish them."""
    return _urdf_poses(profile, q, links)[..., :3, 3].reshape(q.shape[0], -1)


def test_point_offset_moves_point_along_frame_axis(droid: RobotProfile, kinematics) -> None:
    """The finger points are the widened FK, urchin's, plus the hand-written shift along
    `right_gripper`'s -Z, and the TCP point stays at its body origin. The offsets move only
    the primary positions: the all-body positions and the velocities stay at the link origins."""
    with build("g", profile=droid, info=INFO):
        q = external("q", shape=(N, len(DROID_JOINTS)))
        qd = external("qd", shape=(N, len(DROID_JOINTS)))
        moved = FKRuntimeNodeCfg(point_offsets=FINGER_OFFSETS, include_all_bodies=True).make(
            joint_pos=q, joint_vel=qd
        )
        origins = FKRuntimeNodeCfg(point_offsets=(), include_all_bodies=True).make(
            joint_pos=q, joint_vel=qd
        )
    q_val = _joint_positions()
    qd_val = torch.randn(N, len(DROID_JOINTS), generator=torch.Generator().manual_seed(9))
    q.set(q_val)
    qd.set(qd_val)

    expected = _urdf_positions(droid, q_val, DROID_PRIMARY)
    gripper_rotation = _urdf_poses(droid, q_val, ["right_gripper"])[:, 0, :3, :3].contiguous()
    gripper_quat_xyzw = matrix_to_quaternion(gripper_rotation).roll(-1, dims=-1)
    _shift_fingers_along_gripper_axis(expected, FINGER_OFFSET_M, gripper_quat_xyzw)
    torch.testing.assert_close(moved.arm_0_pos, expected, rtol=0.0, atol=URDF_ATOL_M)
    assert torch.equal(moved.arm_0_pos[:, :3], origins.arm_0_pos[:, :3])
    assert torch.equal(moved.arm_0_all_pos, origins.arm_0_all_pos)
    assert torch.equal(moved.arm_0_vel, origins.arm_0_vel)
    shift = (moved.arm_0_pos - origins.arm_0_pos).view(N, 3, 3)[:, 1:]
    torch.testing.assert_close(shift.norm(dim=-1), torch.full((N, 2), FINGER_OFFSET_M))


def test_droid_fk_positions_are_the_urdf_fk_with_its_mimics(
    droid: RobotProfile, kinematics
) -> None:
    """The runtime FK widens the 8-wide q to the kinematics' 13 joints before the FK, so its
    positions are urchin's, and an env's FK reads its own row only."""
    assert kinematics.cspace_dim == 13
    with build("g", profile=droid, info=INFO):
        q = external("q", shape=(N, len(DROID_JOINTS)))
        fk = FKRuntimeNodeCfg(point_offsets=()).make(joint_pos=q)
    q_val = _joint_positions()
    q.set(q_val)
    positions = fk.arm_0_pos.clone()
    torch.testing.assert_close(
        positions, _urdf_positions(droid, q_val, DROID_PRIMARY), rtol=0.0, atol=URDF_ATOL_M
    )

    q.set(q_val.roll(1, dims=0))
    assert torch.equal(fk.arm_0_pos, positions.roll(1, dims=0))


def test_droid_fk_velocity_is_the_derivative_of_its_positions(
    droid: RobotProfile, kinematics
) -> None:
    """qd is widened with the mimic scales, so each point's velocity is the central difference
    of its positions along qd, mimic motion included."""
    with build("g", profile=droid, info=INFO):
        q = external("q", shape=(N, len(DROID_JOINTS)))
        qd = external("qd", shape=(N, len(DROID_JOINTS)))
        fk = FKRuntimeNodeCfg(point_offsets=()).make(joint_pos=q, joint_vel=qd)
    q_val = _joint_positions()
    qd_val = torch.randn(N, len(DROID_JOINTS), generator=torch.Generator().manual_seed(9))
    q.set(q_val)
    qd.set(qd_val)
    velocities = fk.arm_0_vel.clone()
    assert velocities.shape == (N, 3 * len(DROID_PRIMARY))

    step = 1e-3
    q.set(q_val + step * qd_val)
    ahead = fk.arm_0_pos.clone()
    q.set(q_val - step * qd_val)
    behind = fk.arm_0_pos.clone()
    torch.testing.assert_close(velocities, (ahead - behind) / (2 * step), rtol=0.0, atol=1e-3)


def test_nominal_fk_is_the_urdf_fk_at_home(droid: RobotProfile, kinematics) -> None:
    """The nominal FK widens the home pose too, and stays at the body origins."""
    with build("g", profile=droid, info=INFO):
        nominal = FKNominalNodeCfg().make(home_joint_pos=ConstantsNodeCfg().make().home_joint_pos)
    home = torch.tensor(DROID_HOME).expand(N, -1)
    torch.testing.assert_close(
        nominal.arm_0_nominal_pos,
        _urdf_positions(droid, home, DROID_PRIMARY),
        rtol=0.0,
        atol=URDF_ATOL_M,
    )


def test_body_pose_and_palm_pose_read_the_widened_fk(droid: RobotProfile, kinematics) -> None:
    """``FKBodyPoseNode`` and ``PalmPoseFromFKNode`` widen q too: the finger links' poses are
    urchin's, and a control frame on a finger link publishes that link's orientation."""
    with build("g", profile=droid, info=INFO):
        q = external("q", shape=(N, len(DROID_JOINTS)))
        fk_pos = external("fk_pos", shape=(N, 3 * len(DROID_PRIMARY)))
        body = FKBodyPoseNodeCfg(link_names=tuple(FINGERS)).make(joint_pos=q)
        palm = PalmPoseFromFKNodeCfg(palm_index=0, control_frame=FINGERS[0]).make(
            fk_pos=fk_pos, joint_pos=q
        )
    q_val = _joint_positions()
    q.set(q_val)
    fk_pos.set(torch.zeros(N, 3 * len(DROID_PRIMARY)))

    expected = _urdf_poses(droid, q_val, FINGERS)
    torch.testing.assert_close(body.pos, expected[..., :3, 3], rtol=0.0, atol=URDF_ATOL_M)
    torch.testing.assert_close(
        quat_xyzw_to_rotmat(body.quat), expected[..., :3, :3], rtol=0.0, atol=1e-5
    )
    torch.testing.assert_close(
        palm.palm_pose[:, 3:], quat_xyzw_to_euler_zyx(body.quat[:, 0]), rtol=0.0, atol=1e-6
    )


def test_cspace_palm_pose_refuses_mimic_kinematics(droid: RobotProfile, kinematics) -> None:
    """PalmPoseNode's cspace branch feeds the kinematics the profile's joints without the
    mimic widening, so a profile whose kinematics has mimic joints is refused at construction,
    the message naming cspace and the mimic joints."""
    arm = droid.cfg.arm_configs[0].replace(pose_frame="right_gripper")
    cspace = RobotProfile(droid.cfg.replace(action_mode="cspace", arm_configs=[arm]))
    cspace.load_urdf()
    mimic_joints = list(cspace.mimic_joints)
    assert mimic_joints
    with build("g", profile=cspace, info=INFO):
        fk_pos = external("fk_pos", shape=(N, 3 * len(DROID_PRIMARY)))
        arm_target = external("arm_target", shape=(N, arm.num_arm_joints))
        with pytest.raises(ValueError, match="cspace") as refusal:
            PalmPoseNodeCfg(palm_index=0).make(fk_pos=fk_pos, arm_target=arm_target)
    assert all(joint in str(refusal.value) for joint in mimic_joints)


def _with_pose_target_frame(droid: RobotProfile, frame: str) -> RobotProfile:
    arm = droid.cfg.arm_configs[0].replace(pose_target_frame=frame)
    profile = RobotProfile(droid.cfg.replace(arm_configs=[arm]))
    profile.load_urdf()
    return profile


def test_pose_palm_pose_position_is_in_the_pose_target_frame(
    droid: RobotProfile, kinematics
) -> None:
    """Under a pose mode the palm position moves from the URDF root into the arm's
    pose_target_frame, the frame of the commanded orientation it is published with. At home the
    Droid's palm_pose is HOME_PALM_POSE, in panda_link0, while the FK palm sits at negative x in
    base_link. The oracle is urchin's FK of both links."""
    profile = _with_pose_target_frame(droid, "panda_link0")
    home = torch.tensor(DROID_HOME).repeat(N, 1)
    target = torch.tensor(list(droid_constants.HOME_PALM_POSE)).repeat(N, 1)
    with build("g", profile=profile, info=INFO):
        q = external("q", shape=(N, len(DROID_JOINTS)))
        arm_target = external("arm_target", shape=(N, 6))
        fk = FKRuntimeNodeCfg(point_offsets=()).make(joint_pos=q)
        palm = PalmPoseNodeCfg(palm_index=0).make(fk_pos=fk.arm_0_pos, arm_target=arm_target)
    q.set(home)
    arm_target.set(target)
    base_from_gripper, base_from_link0 = _urdf_poses(
        droid, home, ["right_gripper", "panda_link0"]
    ).unbind(1)
    expected = torch.linalg.solve(base_from_link0, base_from_gripper)[:, :3, 3]
    torch.testing.assert_close(palm.palm_pose[:, :3], expected, rtol=0.0, atol=URDF_ATOL_M)
    torch.testing.assert_close(palm.palm_pose[:, :3], target[:, :3], rtol=0.0, atol=1e-3)
    assert fk.arm_0_pos[0, 0] < 0.0 < palm.palm_pose[0, 0]
    torch.testing.assert_close(palm.palm_pose[:, 3:], target[:, 3:], rtol=0.0, atol=0.0)


def test_a_pose_target_frame_that_moves_is_refused(droid: RobotProfile, kinematics) -> None:
    """The frame the pose targets are expressed in is read once, at make: a link the joints
    move is refused by name."""
    profile = _with_pose_target_frame(droid, "panda_link7")
    with build("g", profile=profile, info=INFO):
        fk_pos = external("fk_pos", shape=(N, 3 * len(DROID_PRIMARY)))
        arm_target = external("arm_target", shape=(N, 6))
        with pytest.raises(ValueError, match="pose_target_frame 'panda_link7' moves"):
            PalmPoseNodeCfg(palm_index=0).make(fk_pos=fk_pos, arm_target=arm_target)


def test_robot_sensing_offsets_every_runtime_fk_node(droid: RobotProfile, kinematics) -> None:
    """RobotSensing hands its offsets to each runtime FK node it builds. Its nominal FK takes
    none: the nominal delta is measured from the home bodies' origins."""
    _, sensing, _ = build_sensing(droid, 0, fk_point_offsets=FINGER_OFFSETS)
    for fk in (sensing.fk_clean, sensing.fk_noisy, sensing.fk_palm):
        assert fk.cfg.point_offsets == FINGER_OFFSETS


@pytest.mark.parametrize(
    ("offsets", "refusal"),
    [
        (
            (FkPointOffsetCfg("robotiq_left_outer_finger", "right_gripper", (0.0, 0.0, 0.1)),),
            r"FKRuntimeNode: point_offsets move \['robotiq_left_outer_finger'\]",
        ),
        (
            (FkPointOffsetCfg("robotiq_left_inner_finger", "no_such_link", (0.0, 0.0, 0.1)),),
            r"FKRuntimeNode: unknown link name\(s\) \['no_such_link'\]",
        ),
    ],
    ids=["point-not-a-primary-body", "unknown-frame"],
)
def test_offsets_refuse_unknown_bodies_at_make(
    droid: RobotProfile, kinematics, offsets, refusal
) -> None:
    with build("g", profile=droid, info=INFO):
        q = external("q", shape=(N, len(DROID_JOINTS)))
        with pytest.raises(ValueError, match=refusal):
            FKRuntimeNodeCfg(point_offsets=offsets).make(joint_pos=q)


def test_a_full_width_profile_fk_is_unchanged() -> None:
    """Kuka-Allegro's kinematics is as wide as its profile: no mimic expansion, and the FK is
    fabrics-sim's FK of q itself, positions and Jacobian velocities."""
    profile = RobotProfile(KUKA_ALLEGRO_PROFILE_CFG)
    profile.load_urdf()
    try:
        kinematics, joint_indices = profile.get_kinematics(N, "cpu")
    except Exception as err:  # e.g. warp requires CUDA on this host
        pytest.skip(f"kinematics unavailable on cpu: {err}")
    assert joint_indices is None
    assert mimic_expansion(profile, kinematics, "cpu") is None
    num_joints = profile.num_joints
    with build("g", profile=profile, info=INFO):
        q = external("q", shape=(N, num_joints))
        qd = external("qd", shape=(N, num_joints))
        fk = FKRuntimeNodeCfg(point_offsets=()).make(joint_pos=q, joint_vel=qd)
    gen = torch.Generator().manual_seed(4)
    q_val = torch.tensor(list(profile.cfg.home_position)) + 0.2 * torch.randn(
        N, num_joints, generator=gen
    )
    qd_val = torch.randn(N, num_joints, generator=gen)
    q.set(q_val)
    qd.set(qd_val)
    positions = fk.arm_0_pos.clone()
    velocities = fk.arm_0_vel.clone()

    link_transforms, jacobians = RobotKinematics.apply(q_val, kinematics)
    primary = profile.cfg.arm_configs[0].fk_body_names["primary"]
    idx = torch.tensor([kinematics.get_link_index(n) for n in primary])
    jacobian = jacobians[:, idx].transpose(2, 3).reshape(N, len(primary) * 3, num_joints)
    assert torch.equal(positions, link_transforms[:, idx, :3].reshape(N, -1))
    assert torch.equal(velocities, torch.bmm(jacobian, qd_val.unsqueeze(-1)).squeeze(-1))
