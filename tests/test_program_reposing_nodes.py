"""Reposing observation math: quaternions, keypoints, point clouds and Fabric state.

Expected outputs use independent formulas on the same inputs, including ordered
contact-force concatenation and the split Fabric readback.
"""

import pytest
import torch
from dex_tensors.engine import build, external

from dextrah.geometry.transforms import quat_apply_xyzw
from dextrah.geometry.transforms import rpy_to_quat_xyzw as rpy_to_quat
from dextrah.nodes.keypoint import (
    KeypointFlatNodeCfg,
    KeypointGoalDistanceNodeCfg,
    KeypointNodeCfg,
    box_corner_offsets,
)
from dextrah.tasks.observations.geometry import (
    PerEnvKeypointNodeCfg,
    PointcloudMeshNodeCfg,
)
from dextrah.tasks.observations.robot_state import (
    ContactForcesObsNodeCfg,
)

N = 4


class Info:
    num_envs = N
    device = "cpu"


def _quat_to_matrix_xyzw(q):
    """Convention-independent ground truth: rotation matrix from XYZW quat."""
    x, y, z, w = q.unbind(-1)
    return torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


class TestQuatMath:
    def test_quat_apply_matches_rotation_matrix(self):
        q = torch.nn.functional.normalize(torch.randn(64, 4), dim=-1)
        v = torch.randn(64, 3)
        expected = torch.einsum("nij,nj->ni", _quat_to_matrix_xyzw(q), v)
        assert torch.allclose(quat_apply_xyzw(q, v), expected, atol=1e-5)

    def test_quat_apply_matches_isaaclab_when_il3(self):
        isaaclab = pytest.importorskip("isaaclab")
        if int(getattr(isaaclab, "__version__", "0").split(".")[0]) < 3:
            pytest.skip("installed Isaac Lab predates the XYZW convention")
        from isaaclab.utils.math import quat_apply as il_quat_apply

        q = torch.nn.functional.normalize(torch.randn(64, 4), dim=-1)
        v = torch.randn(64, 3)
        assert torch.allclose(quat_apply_xyzw(q, v), il_quat_apply(q, v), atol=1e-5)

    def test_rpy_identity(self):
        q = rpy_to_quat(torch.zeros(3), torch.zeros(3), torch.zeros(3))
        assert torch.allclose(q, torch.tensor([[0.0, 0, 0, 1.0]]).expand(3, 4))


class TestKeypoints:
    def test_box_corners_rotated(self):
        half = (0.1, 0.2, 0.3)
        with build("g", info=Info()):
            pos = external("pos", shape=(N, 3))
            rot = external("rot", shape=(N, 4))
            node = KeypointNodeCfg(half_extents=half).make(pos=pos, rot=rot)
        pos.set(torch.zeros(N, 3))
        identity = torch.zeros(N, 4)
        identity[:, 3] = 1.0  # XYZW
        rot.set(identity)
        expected = box_corner_offsets(half).unsqueeze(0).expand(N, 8, 3)
        assert torch.allclose(node.keypoints, expected)
        # 90° about z: (x, y) -> (-y, x)
        quat_z90 = rpy_to_quat(torch.zeros(N), torch.zeros(N), torch.full((N,), torch.pi / 2))
        rot.set(quat_z90)
        got = node.keypoints
        assert torch.allclose(got[..., 0], -expected[..., 1], atol=1e-5)
        assert torch.allclose(got[..., 1], expected[..., 0], atol=1e-5)

    def test_scale_input_scales_offsets(self):
        half = (0.15, 0.15, 0.15)
        with build("g", info=Info()):
            pos = external("pos", shape=(N, 3))
            rot = external("rot", shape=(N, 4))
            scale = external("scale", shape=(N, 1))
            node = KeypointNodeCfg(half_extents=half).make(pos=pos, rot=rot, scale=scale)
        pos.set(torch.zeros(N, 3))
        identity = torch.zeros(N, 4)
        identity[:, 3] = 1.0
        rot.set(identity)
        scale.set(torch.full((N, 1), 2.0))
        expected = 2.0 * box_corner_offsets(half).unsqueeze(0).expand(N, 8, 3)
        assert torch.allclose(node.keypoints, expected)

    def test_per_env_and_flat_and_goal_distance(self):
        with build("g", info=Info()):
            offs = external("offs", shape=(N, 8, 3))
            pos = external("pos", shape=(N, 3))
            rot = external("rot", shape=(N, 4))
            gpos = external("gpos", shape=(N, 3))
            kp = PerEnvKeypointNodeCfg().make(offsets=offs, pos=pos, rot=rot, name="kp")
            gkp = PerEnvKeypointNodeCfg().make(offsets=offs, pos=gpos, rot=rot, name="gkp")
            flat = KeypointFlatNodeCfg(keypoint_indices=(4, 6)).make(
                keypoints=kp.keypoints, center=pos
            )
            dist = KeypointGoalDistanceNodeCfg().make(
                object_keypoints=kp.keypoints,
                goal_keypoints=gkp.keypoints,
                object_pos=pos,
                object_goal=gpos,
            )
        offs.set(torch.randn(N, 8, 3))
        identity = torch.zeros(N, 4)
        identity[:, 3] = 1.0  # XYZW
        rot.set(identity)
        pos.set(torch.zeros(N, 3))
        gpos.set(torch.ones(N, 3))
        assert torch.allclose(kp.keypoints, offs._read(), atol=1e-6)
        assert flat.out.shape == (N, 9)  # 2 corners + center, flat
        assert torch.allclose(flat.out[:, 6:], pos._read())
        # every goal keypoint is object keypoint + (1,1,1)
        expected_err = torch.full((N,), float(torch.norm(torch.ones(3))))
        assert torch.allclose(dist.object_to_goal_error, expected_err, atol=1e-5)
        assert torch.allclose(dist.object_vertical_error, torch.ones(N))

    def test_pointcloud_transform(self):
        with build("g", info=Info()):
            pc = external("pc", shape=(N, 5, 3))
            pos = external("pos", shape=(N, 3))
            rot = external("rot", shape=(N, 4))
            node = PointcloudMeshNodeCfg().make(object_pc_local=pc, object_pos=pos, object_rot=rot)
        pc.set(torch.randn(N, 5, 3))
        identity = torch.zeros(N, 4)
        identity[:, 3] = 1.0  # XYZW
        rot.set(identity)
        pos.set(torch.full((N, 3), 2.0))
        expected = (pc._read() + 2.0).reshape(N, 15)
        assert torch.allclose(node.pc_obs, expected, atol=1e-6)


class TestContacts:
    def test_contact_forces_cat(self):
        with build("g", info=Info()):
            f1 = external("f1", shape=(N, 3))
            f2 = external("f2", shape=(N, 3))
            node = ContactForcesObsNodeCfg().make(forces=[f1, f2])
        f1.set(torch.randn(N, 3))
        f2.set(torch.randn(N, 3))
        assert torch.equal(node.contact_forces_obs, torch.cat([f1._read(), f2._read()], -1))
