"""Object geometry and Fabric state observations on CPU.

Expected values use hand-computed non-identity rotations and Isaac Lab quaternion
math. Non-identity poses expose rotation errors that identity poses can hide.
"""

from __future__ import annotations

import math

import pytest
import torch
from dex_tensors.engine import build, external

from dextrah.geometry.transforms import quat_apply_xyzw, quat_mul_xyzw
from dextrah.nodes.keypoint import (
    GraspFrameNodeCfg,
    KeypointFlatNodeCfg,
    KeypointGoalDistanceNodeCfg,
    KeypointNodeCfg,
    ObjectRot6dNodeCfg,
    PerEnvKeypointNodeCfg,
    PointcloudMeshNodeCfg,
    PoseConcatNodeCfg,
    box_corner_offsets,
)
from dextrah.program.bases import Info

N = 4
INFO = Info(N, "cpu")
META_INFO = Info(N, "meta")

# A peg-sized box whose three half extents differ, so an axis swap shows.
PEG_HALF_EXTENTS = (0.05, 0.03, 0.20)
# Grasp frames: a base rotation and a grasp offset along its z axis, per robot.
KA_BASE_ROT, KA_Z_OFFSET = (1.0, 0.0, 0.0, 0.0), 0.025
RS_BASE_ROT, RS_Z_OFFSET = (0.0, 1.0, 0.0, 0.0), 0.04
HALF_SQRT2 = math.sqrt(0.5)
KA_JOINTS = 23


@pytest.fixture
def no_host_sync(monkeypatch):
    """Every tensor→host read raises: a graph stage that survives this
    fixture performs no host sync (copy of ``test_nodes.py``'s fixture)."""

    def boom(self, *args, **kwargs):
        raise AssertionError("host sync (.item()/.cpu()/.tolist()/.numpy())")

    for name in ("item", "cpu", "tolist", "numpy"):
        monkeypatch.setattr(torch.Tensor, name, boom)


def _quat(axis: tuple[float, float, float], degrees: float) -> torch.Tensor:
    """Unit axis + angle → one xyzw quaternion."""
    half = math.radians(degrees) / 2.0
    return torch.tensor([*(a * math.sin(half) for a in axis), math.cos(half)])


def _rows(q: torch.Tensor) -> torch.Tensor:
    return q.unsqueeze(0).expand(N, -1).contiguous()


def _z90(points: torch.Tensor) -> torch.Tensor:
    """A 90° rotation about z by hand: (x, y, z) → (-y, x, z)."""
    return torch.stack([-points[..., 1], points[..., 0], points[..., 2]], dim=-1)


def _random_unit_quats(n: int, seed: int) -> torch.Tensor:
    q = torch.randn(n, 4, generator=torch.Generator().manual_seed(seed))
    return q / q.norm(dim=-1, keepdim=True)


# ── helpers ──────────────────────────────────────────────────────────────────


class TestBoxCornerOffsets:
    def test_device(self):
        assert box_corner_offsets(PEG_HALF_EXTENTS, device="meta").device.type == "meta"


class TestQuaternionHelpers:
    def test_matches_isaaclab(self):
        from isaaclab.utils import math as isaaclab_math  # type: ignore[reportMissingImports]

        q1 = _random_unit_quats(N, seed=1)
        q2 = _random_unit_quats(N, seed=2)
        v = torch.randn(N, 3, generator=torch.Generator().manual_seed(3))
        torch.testing.assert_close(quat_apply_xyzw(q1, v), isaaclab_math.quat_apply(q1, v))
        torch.testing.assert_close(quat_mul_xyzw(q1, q2), isaaclab_math.quat_mul(q1, q2))

    def test_hand_rotations(self):
        x = torch.tensor([[1.0, 0.0, 0.0]])
        torch.testing.assert_close(
            quat_apply_xyzw(_quat((0, 0, 1), 90).unsqueeze(0), x), torch.tensor([[0.0, 1.0, 0.0]])
        )
        # two 90° x-rotations compose to the 180° one, applied after each other
        q = quat_mul_xyzw(_quat((1, 0, 0), 90), _quat((1, 0, 0), 90))
        torch.testing.assert_close(q, _quat((1, 0, 0), 180))


# ── keypoints ────────────────────────────────────────────────────────────────


class TestKeypointNode:
    def _graph(self, info=INFO, scale=False, **cfg):
        with build("g", info=info):
            pos = external("pos")
            rot = external("rot")
            scale_ref = external("scale") if scale else None
            node = KeypointNodeCfg(**cfg).make(pos=pos, rot=rot, scale=scale_ref)
        return pos, rot, scale_ref, node

    def test_rotation_then_translation_hand_computed(self):
        pos, rot, _, node = self._graph(half_extents=PEG_HALF_EXTENTS)
        p = torch.tensor([[0.1, -0.2, 0.3]]).expand(N, -1).contiguous()
        pos.set(p)
        rot.set(_rows(_quat((0, 0, 1), 90)))
        corners = box_corner_offsets(PEG_HALF_EXTENTS)
        torch.testing.assert_close(node.keypoints, _z90(corners).expand(N, -1, -1) + p.unsqueeze(1))

    def test_scale_column_scales_offsets_not_translation(self):
        pos, rot, scale, node = self._graph(scale=True, half_extents=PEG_HALF_EXTENTS)
        p = torch.tensor([[0.1, -0.2, 0.3]]).expand(N, -1).contiguous()
        pos.set(p)
        rot.set(_rows(_quat((0, 0, 1), 90)))
        scale.set(torch.full((N, 1), 2.0))  # the KA `object_scale` column
        corners = box_corner_offsets(PEG_HALF_EXTENTS)
        torch.testing.assert_close(
            node.keypoints, 2.0 * _z90(corners).expand(N, -1, -1) + p.unsqueeze(1)
        )

    def test_outputs_on_info_device(self):
        pos, rot, _, node = self._graph(info=META_INFO, half_extents=PEG_HALF_EXTENTS)
        pos.set(torch.zeros(N, 3, device="meta"))
        rot.set(torch.zeros(N, 4, device="meta"))
        assert node.keypoints.device.type == "meta"

    def test_without_host_sync(self, no_host_sync):
        pos, rot, scale, node = self._graph(scale=True, half_extents=PEG_HALF_EXTENTS)
        pos.set(torch.zeros(N, 3))
        rot.set(_rows(_quat((1, 0, 0), 30)))
        scale.set(torch.ones(N, 1))
        assert node.keypoints.shape == (N, 8, 3)


class TestPerEnvKeypointNode:
    def test_per_env_offsets_rotated_then_translated(self):
        with build("g", info=INFO):
            offsets = external("offsets", shape=(N, 8, 3))
            pos = external("pos", shape=(N, 3))
            rot = external("rot", shape=(N, 4))
            node = PerEnvKeypointNodeCfg().make(offsets=offsets, pos=pos, rot=rot)
        local = torch.arange(N * 8 * 3, dtype=torch.float32).reshape(N, 8, 3) * 0.01
        p = torch.tensor([[0.1, -0.2, 0.3]]).expand(N, -1).contiguous()
        offsets.set(local)
        pos.set(p)
        rot.set(_rows(_quat((0, 0, 1), 90)))
        torch.testing.assert_close(node.keypoints, _z90(local) + p.unsqueeze(1))


class TestKeypointFlatNode:
    def _graph(self, center=False, **cfg):
        with build("g", info=INFO):
            kp = external("kp", shape=(N, 8, 3))
            center_ref = external("center", shape=(N, 3)) if center else None
            node = KeypointFlatNodeCfg(**cfg).make(keypoints=kp, center=center_ref)
        return kp, center_ref, node

    def test_all_corners_flatten(self):
        kp, _, node = self._graph()
        values = torch.arange(N * 8 * 3, dtype=torch.float32).reshape(N, 8, 3)
        kp.set(values)
        assert node.out.shape == (N, 24)
        torch.testing.assert_close(node.out, values.reshape(N, -1))

    def test_indices_select_in_the_given_order(self):
        kp, _, node = self._graph(keypoint_indices=(6, 2, 4, 0))
        values = torch.arange(N * 8 * 3, dtype=torch.float32).reshape(N, 8, 3)
        kp.set(values)
        assert node.out.shape == (N, 12)
        torch.testing.assert_close(node.out, values[:, [6, 2, 4, 0]].reshape(N, -1))

    def test_center_appended_last(self):
        kp, center, node = self._graph(center=True)
        values = torch.randn(N, 8, 3, generator=torch.Generator().manual_seed(4))
        c = torch.randn(N, 3, generator=torch.Generator().manual_seed(5))
        kp.set(values)
        center.set(c)
        assert node.out.shape == (N, 27)
        torch.testing.assert_close(
            node.out, torch.cat((values, c.unsqueeze(1)), dim=1).reshape(N, -1)
        )

    @pytest.mark.parametrize(
        "indices,exc",
        [
            ((), ValueError),
            ((1, 1), ValueError),
            ((-1,), ValueError),
            ((True,), TypeError),
            ((1.5,), TypeError),
            ([0, 2], TypeError),
        ],
    )
    def test_invalid_indices_refused_at_construction(
        self, indices: tuple[int | float, ...] | list[int], exc: type[Exception]
    ) -> None:
        with pytest.raises(exc, match="KeypointFlatNodeCfg.*keypoint_indices"):
            self._graph(keypoint_indices=indices)


class TestKeypointGoalDistanceNode:
    def _graph(self, k=8):
        with build("g", info=INFO):
            obj_kp = external("obj_kp", shape=(N, k, 3))
            goal_kp = external("goal_kp", shape=(N, k, 3))
            obj_pos = external("obj_pos", shape=(N, 3))
            goal_pos = external("goal_pos", shape=(N, 3))
            node = KeypointGoalDistanceNodeCfg().make(
                object_keypoints=obj_kp,
                goal_keypoints=goal_kp,
                object_pos=obj_pos,
                object_goal=goal_pos,
            )
        return obj_kp, goal_kp, obj_pos, goal_pos, node

    def test_two_point_case(self):
        # corners at x = 1 and x = 3 off the origin → mean 2
        obj_kp, goal_kp, obj_pos, goal_pos, node = self._graph(k=2)
        goal = torch.zeros(N, 2, 3)
        goal[:, 0, 0], goal[:, 1, 0] = 1.0, 3.0
        goal_kp.set(goal)
        torch.testing.assert_close(node.object_to_goal_error, torch.full((N,), 2.0))

    def test_eight_corner_mean_and_vertical_error(self):
        obj_kp, goal_kp, obj_pos, goal_pos, node = self._graph()
        gen = torch.Generator().manual_seed(6)
        corners = box_corner_offsets(PEG_HALF_EXTENTS)
        p_obj = torch.randn(N, 3, generator=gen)
        p_goal = torch.randn(N, 3, generator=gen)
        kp_obj = quat_apply_xyzw(
            _rows(_quat((1, 0, 0), 40)).unsqueeze(1).expand(-1, 8, -1), corners.expand(N, -1, -1)
        ) + p_obj.unsqueeze(1)
        kp_goal = quat_apply_xyzw(
            _rows(_quat((0, 1, 0), -25)).unsqueeze(1).expand(-1, 8, -1), corners.expand(N, -1, -1)
        ) + p_goal.unsqueeze(1)
        obj_kp.set(kp_obj)
        goal_kp.set(kp_goal)
        obj_pos.set(p_obj)
        goal_pos.set(p_goal)
        assert node.object_to_goal_error.shape == (N,)
        torch.testing.assert_close(
            node.object_to_goal_error, torch.norm(kp_obj - kp_goal, dim=-1).mean(dim=-1)
        )
        torch.testing.assert_close(node.object_vertical_error, (p_goal[:, 2] - p_obj[:, 2]).abs())


class TestPointcloudMeshNode:
    def test_rotate_translate_flatten(self):
        k = 5
        with build("g", info=INFO):
            pc = external("pc", shape=(N, k, 3))
            pos = external("pos", shape=(N, 3))
            rot = external("rot", shape=(N, 4))
            node = PointcloudMeshNodeCfg().make(object_pc_local=pc, object_pos=pos, object_rot=rot)
        local = torch.randn(N, k, 3, generator=torch.Generator().manual_seed(7))
        p = torch.tensor([[0.1, -0.2, 0.3]]).expand(N, -1).contiguous()
        pc.set(local)
        pos.set(p)
        rot.set(_rows(_quat((0, 0, 1), 90)))
        assert node.pc_obs.shape == (N, k * 3)
        torch.testing.assert_close(node.pc_obs, (_z90(local) + p.unsqueeze(1)).reshape(N, k * 3))


# ── object pose observations ─────────────────────────────────────────────────


class TestObjectRot6dNode:
    def _graph(self):
        with build("g", info=INFO):
            rot = external("rot", shape=(N, 4))
            node = ObjectRot6dNodeCfg().make(object_rot=rot)
        return rot, node

    def test_identity_and_z90_by_hand(self):
        rot, node = self._graph()
        rot.set(_rows(_quat((0, 0, 1), 0)))
        assert node.object_rot_6d.shape == (N, 6)
        torch.testing.assert_close(
            node.object_rot_6d, torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).expand(N, -1)
        )
        rot.set(_rows(_quat((0, 0, 1), 90)))
        # R_z(90) columns: c0 = (0, 1, 0), c1 = (-1, 0, 0)
        torch.testing.assert_close(
            node.object_rot_6d, torch.tensor([0.0, 1.0, 0.0, -1.0, 0.0, 0.0]).expand(N, -1)
        )

    def test_columns_are_rotated_basis_vectors(self):
        from isaaclab.utils import math as isaaclab_math

        rot, node = self._graph()
        q = _random_unit_quats(N, seed=8)
        rot.set(q)
        x = torch.tensor([1.0, 0.0, 0.0]).expand(N, -1)
        y = torch.tensor([0.0, 1.0, 0.0]).expand(N, -1)
        expected = torch.cat(
            (isaaclab_math.quat_apply(q, x), isaaclab_math.quat_apply(q, y)), dim=-1
        )
        torch.testing.assert_close(node.object_rot_6d, expected)


class TestPoseConcatNode:
    def test_pose_is_pos_then_rot(self):
        with build("g", info=INFO):
            pos = external("pos", shape=(N, 3))
            rot = external("rot", shape=(N, 4))
            node = PoseConcatNodeCfg().make(pos=pos, rot=rot)
        gen = torch.Generator().manual_seed(9)
        p, q = torch.randn(N, 3, generator=gen), _random_unit_quats(N, seed=10)
        pos.set(p)
        rot.set(q)
        assert node.pose.shape == (N, 7)
        torch.testing.assert_close(node.pose[:, :3], p)
        torch.testing.assert_close(node.pose[:, 3:], q)


# ── grasp frame ──────────────────────────────────────────────────────────────

GRASP_CASES = {
    # base rotation, z offset, object rotation → grasp quat, world offset (by hand)
    "ka_identity": (
        KA_BASE_ROT,
        KA_Z_OFFSET,
        _quat((0, 0, 1), 0),
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, -KA_Z_OFFSET),
    ),
    "rs_identity": (
        RS_BASE_ROT,
        RS_Z_OFFSET,
        _quat((0, 0, 1), 0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, -RS_Z_OFFSET),
    ),
    # x-rotations compose: 90° after 180° = 270° about x; (0,0,-z) → (0, z, 0)
    "ka_object_x90": (
        KA_BASE_ROT,
        KA_Z_OFFSET,
        _quat((1, 0, 0), 90),
        (HALF_SQRT2, 0.0, 0.0, -HALF_SQRT2),
        (0.0, KA_Z_OFFSET, 0.0),
    ),
    # a z-rotation of the object leaves the flipped axis on -z
    "rs_object_z90": (
        RS_BASE_ROT,
        RS_Z_OFFSET,
        _quat((0, 0, 1), 90),
        (-HALF_SQRT2, HALF_SQRT2, 0.0, 0.0),
        (0.0, 0.0, -RS_Z_OFFSET),
    ),
}


class TestGraspFrameNode:
    def _graph(self, info=INFO, **cfg):
        with build("g", info=info):
            pos = external("pos")
            rot = external("rot")
            node = GraspFrameNodeCfg(**cfg).make(object_pos=pos, object_rot=rot)
        return pos, rot, node

    @pytest.mark.parametrize("case", list(GRASP_CASES))
    def test_hand_computed_poses(self, case):
        base, z, object_rot, grasp_quat, offset = GRASP_CASES[case]
        pos, rot, node = self._graph(base_rotation=base, z_offset=z)
        p = torch.tensor([[0.1, -0.2, 0.3]]).expand(N, -1).contiguous()
        pos.set(p)
        rot.set(_rows(object_rot))
        assert node.object_grasp_pos.shape == (N, 3)
        assert node.grasp_frame_quat.shape == (N, 4)
        torch.testing.assert_close(node.grasp_frame_quat, torch.tensor(grasp_quat).expand(N, -1))
        torch.testing.assert_close(node.object_grasp_pos, p + torch.tensor(offset))

    def test_constants_on_info_device(self):
        pos, rot, node = self._graph(
            info=META_INFO, base_rotation=KA_BASE_ROT, z_offset=KA_Z_OFFSET
        )
        pos.set(torch.zeros(N, 3, device="meta"))
        rot.set(torch.zeros(N, 4, device="meta"))
        assert node.object_grasp_pos.device.type == "meta"
        assert node.grasp_frame_quat.device.type == "meta"

    def test_without_host_sync(self, no_host_sync):
        pos, rot, node = self._graph(base_rotation=RS_BASE_ROT, z_offset=RS_Z_OFFSET)
        pos.set(torch.zeros(N, 3))
        rot.set(_rows(_quat((0, 1, 0), 15)))
        assert node.object_grasp_pos.shape == (N, 3)


# ── fabric states split ──────────────────────────────────────────────────────
