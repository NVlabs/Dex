"""RestPoseBank: load/merge/require and device sampling with a random yaw
about the table normal (the tilt of the rest pose is preserved)."""

import math

import numpy as np
import pytest
import torch

from dextrah.assets.rest_pose_bank import RestPoseBank
from dextrah.geometry.transforms import quat_mul_xyzw


def _bank():
    names = ["cup", "box"]
    idx = np.array([1, 0, 1, 1])
    q = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0.7071, 0.7071, 0, 0], [0, 0, 1, 0]], dtype=np.float32
    )
    h = np.array([0.05, 0.02, 0.06, 0.055], dtype=np.float32)
    return RestPoseBank(names, idx, q, h)


def test_counts_and_require():
    b = _bank()
    assert b.counts.tolist() == [1, 3]
    b.require(["box", "cup"])
    with pytest.raises(ValueError, match="no poses"):
        b.require(["box", "ball"])
    with pytest.raises(ValueError, match="fewer than"):
        b.require(["cup"], min_poses=2)


def test_sample_indexes_by_library_order_and_keeps_height():
    torch.manual_seed(0)
    t = _bank().tensors(["box", "cup"], "cpu")  # library order differs from the bank's
    q, h = t.sample(torch.tensor([0, 0, 1, 1]), random_yaw=False)
    assert all(
        abs(v - c) < 1e-6
        for v in h[:2].tolist()
        for c in [min([0.05, 0.06, 0.055], key=lambda c: abs(c - v))]
    )
    assert h[2:].tolist() == pytest.approx([0.02, 0.02])
    assert torch.allclose(q[2], torch.tensor([0.0, 1.0, 0.0, 0.0]))


def test_random_yaw_preserves_the_tilt():
    torch.manual_seed(1)
    t = _bank().tensors(["cup"], "cpu")
    q, _ = t.sample(torch.zeros(64, dtype=torch.long))
    # the body z axis after rotation: yaw about world z does not change its z component
    x, y, z, w = q.unbind(-1)
    body_z_world_z = 1.0 - 2.0 * (x * x + y * y)
    ref_q = torch.tensor([1.0, 0.0, 0.0, 0.0])  # xyzw: 180 deg about x
    ref = 1.0 - 2.0 * (ref_q[0] ** 2 + ref_q[1] ** 2)
    assert torch.allclose(body_z_world_z, torch.full((64,), float(ref)), atol=1e-5)
    assert torch.allclose(q.norm(dim=-1), torch.ones(64), atol=1e-5)


def test_rejects_invalid_inputs():
    names = ["cup", "box"]
    good_q = np.array([[0, 0, 0, 1]], dtype=np.float32)
    with pytest.raises(ValueError, match="unit"):
        RestPoseBank(names, np.array([0]), np.array([[0, 0, 0, 0.5]]), np.array([0.1]))
    with pytest.raises(ValueError, match="integer"):
        RestPoseBank(names, np.array([0.9]), good_q, np.array([0.1]))
    with pytest.raises(ValueError, match="out of range"):
        RestPoseBank(names, np.array([-1]), good_q, np.array([0.1]))
    with pytest.raises(ValueError, match="unique"):
        RestPoseBank(["cup", "cup"], np.array([0]), good_q, np.array([0.1]))
    with pytest.raises(ValueError, match="positive"):
        RestPoseBank(names, np.array([0]), good_q, np.array([0.1]), scale=np.array([0.0]))
    with pytest.raises(ValueError, match="unique"):
        _bank().tensors(["box", "box"], "cpu")


def test_load_rejects_version_1_and_pickled_names(tmp_path):
    p = tmp_path / "v1.npz"
    np.savez(
        p,
        object_names=np.array(["cup"], dtype=object),
        object_index=np.array([0]),
        quat_xyzw=np.array([[0, 0, 0, 1]], dtype=np.float32),
        height_unit=np.array([0.1], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="format version 1"):
        RestPoseBank.load(str(p))


def test_merge_and_npz_round_trip(tmp_path):
    a = _bank()
    b = RestPoseBank(
        ["ball", "cup"],
        np.array([0, 1]),
        np.array([[1, 0, 0, 0], [1, 0, 0, 0]], dtype=np.float32),
        np.array([0.03, 0.04], dtype=np.float32),
    )
    m = a.merge(b)
    assert m.names == ("cup", "box", "ball") and m.counts.tolist() == [2, 3, 1]
    p = tmp_path / "bank.npz"
    m.save(str(p))
    r = RestPoseBank.load(str(p))
    assert r.names == m.names and r.counts.tolist() == m.counts.tolist()


def test_merge_keeps_provenance():
    a = RestPoseBank(
        ["cup"],
        np.array([0]),
        np.array([[0, 0, 0, 1]], dtype=np.float32),
        np.array([0.1]),
        scale=np.array([0.8]),
        round_index=np.array([3]),
        sources=['{"task": "A"}'],
    )
    b = RestPoseBank(
        ["peg"],
        np.array([0]),
        np.array([[0, 0, 0, 1]], dtype=np.float32),
        np.array([0.2]),
        scale=np.array([1.2]),
        round_index=np.array([7]),
        sources=['{"task": "B"}'],
    )
    m = a.merge(b)
    assert m.sources == ('{"task": "A"}', '{"task": "B"}')
    assert m._source.tolist() == [0, 1] and m._round.tolist() == [3, 7]
    assert m.manifest(1) == {"task": "B"} and m._scale.tolist() == pytest.approx([0.8, 1.2])


def test_quat_mul_matches_composition():
    a = torch.tensor([[0, 0, math.sin(0.3), math.cos(0.3)]])
    b = torch.tensor([[0, 0, math.sin(0.2), math.cos(0.2)]])
    c = quat_mul_xyzw(a, b)
    assert torch.allclose(c, torch.tensor([[0, 0, math.sin(0.5), math.cos(0.5)]]), atol=1e-6)


def test_the_bank_and_the_program_package_share_one_quaternion_pair():
    from dextrah.assets import rest_pose_bank
    from dextrah.geometry import transforms
    from dextrah.nodes import keypoint as keypoint_nodes

    assert rest_pose_bank.quat_mul_xyzw is transforms.quat_mul_xyzw
    assert keypoint_nodes.quat_mul_xyzw is transforms.quat_mul_xyzw
    assert keypoint_nodes.quat_apply_xyzw is transforms.quat_apply_xyzw


def test_provenance_boundary_checks():
    q = np.array([[0, 0, 0, 1]], dtype=np.float32)
    with pytest.raises(ValueError, match="integer"):
        RestPoseBank(
            ["cup"], np.array([0]), q, np.array([0.1]), source=np.array([99.9]), sources=["{}"]
        )
    with pytest.raises(ValueError, match="JSON object"):
        RestPoseBank(["cup"], np.array([0]), q, np.array([0.1]), sources=["not-json"])
    with pytest.raises(ValueError, match="out of range"):
        RestPoseBank(
            ["cup"], np.array([0]), q, np.array([0.1]), source=np.array([1]), sources=["{}"]
        )
    a = RestPoseBank(["cup"], np.array([0]), q, np.array([0.1]), sources=['{"quat": "xyzw"}'])
    b = RestPoseBank(["peg"], np.array([0]), q, np.array([0.1]), sources=['{"quat": "wxyz"}'])
    with pytest.raises(ValueError, match="disagree"):
        a.merge(b)


def test_unspecified_provenance_gets_a_real_manifest_and_int_ranges_checked():
    q = np.array([[0, 0, 0, 1]], dtype=np.float32)
    a = RestPoseBank(["cup"], np.array([0]), q, np.array([0.1]))  # no sources given
    b = RestPoseBank(["peg"], np.array([0]), q, np.array([0.1]), sources=['{"task": "B"}'])
    m = a.merge(b)
    assert m.manifest(int(m._source[0])) == {"provenance": "unspecified"} and m.manifest(
        int(m._source[1])
    ) == {"task": "B"}
    with pytest.raises(ValueError, match="2\\*\\*31"):
        RestPoseBank(
            ["cup"], np.array([0]), q, np.array([0.1]), source=np.array([2**32]), sources=["{}"]
        )
    with pytest.raises(ValueError, match="2\\*\\*31"):
        RestPoseBank(["cup"], np.array([0]), q, np.array([0.1]), round_index=np.array([-1]))
