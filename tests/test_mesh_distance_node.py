"""MeshDistanceSourceNode : warp closest-point
distances from the hand FK points to injected meshes on CPU — one body per
env (hand-to-object) and the min over two bodies (hand-to-fixture)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp
from dex_tensors.engine import build, external

from dextrah.nodes.mesh_distance import MeshDistanceSourceNodeCfg

N, P = 3, 5


class Info:
    num_envs = N
    device = "cpu"


def _unit_cube(half: float):
    """Closed axis-aligned cube of half extent ``half`` centered at the origin."""
    h = half
    v = np.array(
        [
            [-h, -h, -h],
            [h, -h, -h],
            [h, h, -h],
            [-h, h, -h],
            [-h, -h, h],
            [h, -h, h],
            [h, h, h],
            [-h, h, h],
        ],
        dtype=np.float32,
    )
    f = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [1, 2, 6],
            [1, 6, 5],
            [0, 4, 7],
            [0, 7, 3],
        ],
        dtype=np.int32,
    )
    return wp.Mesh(
        points=wp.array(v, dtype=wp.vec3, device="cpu"),
        indices=wp.array(f.reshape(-1), dtype=wp.int32, device="cpu"),
    )


@pytest.fixture(scope="module", autouse=True)
def _warp():
    wp.init()


def _node(prim_regexes, body_shape):
    env = SimpleNamespace(num_envs=N, device="cpu")
    with build("g", info=Info()):
        q = external("q", shape=(N, P * 3))
        pos = external("pos", shape=body_shape + (3,))
        quat = external("quat", shape=body_shape + (4,))
        node = MeshDistanceSourceNodeCfg(prim_regexes=tuple(prim_regexes), max_depth=2.0).make(
            env, query_points=q, body_pos=pos, body_quat=quat
        )
    return node, q, pos, quat


def _identity_quat(*shape):
    qt = torch.zeros(*shape, 4)
    qt[..., 3] = 1.0
    return qt


def test_single_body_distances_match_analytic_cube():
    node, q, pos, quat = _node(["/World/envs/env_.*/object/grasp_object"], (N,))
    cube = _unit_cube(0.05)
    node.set_mesh_context(torch.full((N, 1), int(cube.id), dtype=torch.int64), [cube])
    # body at (0.5, 0, 0.1); query points along +z above the top face and inside
    pts = torch.zeros(N, P, 3)
    pts[:, 0] = torch.tensor([0.5, 0.0, 0.1 + 0.05 + 0.10])  # 10 cm above the top face
    pts[:, 1] = torch.tensor([0.5, 0.0, 0.1 + 0.05 + 0.01])  # 1 cm above
    pts[:, 2] = torch.tensor([0.5 + 0.05 + 0.03, 0.0, 0.1])  # 3 cm off the +x face
    pts[:, 3] = torch.tensor([0.5, 0.0, 0.1])  # inside (center) -> negative
    pts[:, 4] = torch.tensor([0.5, 0.0, 0.1 + 0.05 + 1.5])  # far -> saturates? 1.5 < 2.0 depth
    q.set(pts.reshape(N, -1))
    pos.set(torch.tensor([0.5, 0.0, 0.1]).expand(N, 3).clone())
    quat.set(_identity_quat(N))
    node.refresh()
    d = node.dists
    assert d.shape == (N, P)
    assert torch.allclose(d[:, 0], torch.full((N,), 0.10), atol=1e-4)
    assert torch.allclose(d[:, 1], torch.full((N,), 0.01), atol=1e-4)
    assert torch.allclose(d[:, 2], torch.full((N,), 0.03), atol=1e-4)
    assert (d[:, 3] < 0).all()  # inside is negative
    assert torch.allclose(d[:, 3], torch.full((N,), -0.05), atol=1e-4)
    assert torch.allclose(d[:, 4], torch.full((N,), 1.5), atol=1e-3)


def test_body_rotation_is_applied():
    node, q, pos, quat = _node(["/World/envs/env_.*/object/grasp_object"], (N,))
    # a tall box: half extents (0.01, 0.01, 0.10) built by scaling the cube's points
    v = np.array(
        [
            [-0.01, -0.01, -0.1],
            [0.01, -0.01, -0.1],
            [0.01, 0.01, -0.1],
            [-0.01, 0.01, -0.1],
            [-0.01, -0.01, 0.1],
            [0.01, -0.01, 0.1],
            [0.01, 0.01, 0.1],
            [-0.01, 0.01, 0.1],
        ],
        dtype=np.float32,
    )
    f = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [1, 2, 6],
            [1, 6, 5],
            [0, 4, 7],
            [0, 7, 3],
        ],
        dtype=np.int32,
    )
    box = wp.Mesh(
        points=wp.array(v, dtype=wp.vec3, device="cpu"),
        indices=wp.array(f.reshape(-1), dtype=wp.int32, device="cpu"),
    )
    node.set_mesh_context(torch.full((N, 1), int(box.id), dtype=torch.int64), [box])
    pts = torch.zeros(N, P, 3)
    pts[:, 0] = torch.tensor([0.0, 0.0, 0.15])  # 5 cm above the top when upright
    q.set(pts.reshape(N, -1))
    pos.set(torch.zeros(N, 3))
    quat.set(_identity_quat(N))
    node.refresh()
    assert torch.allclose(node.dists[:, 0], torch.full((N,), 0.05), atol=1e-4)
    # rotate the box 90 deg about y (xyzw): its long axis lies along x, the top face is now 1 cm high
    s = np.sin(np.pi / 4)
    quat.set(torch.tensor([0.0, s, 0.0, s], dtype=torch.float32).expand(N, 4).clone())
    node.refresh()
    assert torch.allclose(node.dists[:, 0], torch.full((N,), 0.14), atol=1e-4)


def test_min_over_two_fixture_instances_per_env():
    node, q, posx, quatx = _node(
        ["/World/envs/env_.*/board/fixture", "/World/envs/env_.*/board/fixture_1"], (N, 2)
    )
    cube = _unit_cube(0.05)
    node.set_mesh_context(torch.full((N, 2), int(cube.id), dtype=torch.int64), [cube])
    # instance 0 at x=0 (env 0: nearer), instance 1 at x=1 (env 1: nearer); env 2 parked far
    pos = torch.zeros(N, 2, 3)
    pos[:, 1, 0] = 1.0
    pos[2, :, 2] = -1.0  # env 2: both a meter below
    pts = torch.zeros(N, P, 3)
    pts[0, :, 0] = 0.05 + 0.02  # env 0 hand 2 cm off instance 0
    pts[1, :, 0] = 1.0 - 0.05 - 0.04  # env 1 hand 4 cm off instance 1
    q.set(pts.reshape(N, -1))
    posx.set(pos)
    quatx.set(_identity_quat(N, 2))
    node.refresh()
    assert torch.allclose(node.dists[0], torch.full((P,), 0.02), atol=1e-4)
    assert torch.allclose(node.dists[1], torch.full((P,), 0.04), atol=1e-4)
    assert (node.dists[2] > 0.9).all()


def test_cfg_and_input_validation():
    env = SimpleNamespace(num_envs=N, device="cpu")
    with build("g", info=Info()):
        q = external("q", shape=(N, P * 3))
        pos = external("pos", shape=(N, 3))
        quat = external("quat", shape=(N, 4))
        with pytest.raises(Exception):
            MeshDistanceSourceNodeCfg().make(env, query_points=q, body_pos=pos, body_quat=quat)
        with pytest.raises(ValueError, match="max_depth"):
            MeshDistanceSourceNodeCfg(prim_regexes=("/a",), max_depth=0.0).make(
                env, query_points=q, body_pos=pos, body_quat=quat
            )
        node = MeshDistanceSourceNodeCfg(prim_regexes=("/a", "/b")).make(
            env, query_points=q, body_pos=pos, body_quat=quat
        )
    with pytest.raises(ValueError, match=r"\(N, 2\)"):
        node.set_mesh_context(torch.zeros(N, 1, dtype=torch.int64))
    cube = _unit_cube(0.05)
    node.set_mesh_context(torch.full((N, 2), int(cube.id), dtype=torch.int64), [cube])
    q.set(torch.zeros(N, P * 3))
    pos.set(torch.zeros(N, 3))
    quat.set(_identity_quat(N))  # one body's pose for a two-body cfg
    with pytest.raises(ValueError, match="cover 1 bodies"):
        node.refresh()


def test_mesh_table_is_cached_on_the_env_across_rebuilds(monkeypatch):
    """A swapped-in graph builds a fresh node; its mesh table must come from
    the env host cache, not from another walk over every env prim (a
    ~220 s swap setup leg otherwise)."""
    from dextrah.nodes.mesh_distance import MeshDistanceSourceNode

    env = SimpleNamespace(num_envs=N, device="cpu")
    walks = []
    cube = _unit_cube(0.1)

    def fake_walk(self):
        walks.append(1)
        self._meshes = [cube]
        self._mesh_ids = torch.full((N, self.num_bodies), int(cube.id), dtype=torch.int64)
        self._mesh_scales = torch.ones(N, self.num_bodies)

    monkeypatch.setattr(MeshDistanceSourceNode, "_build_meshes_from_stage", fake_walk)

    def make(tag, regexes, k):
        with build(tag, info=Info()):
            q = external("q", shape=(N, P * 3))
            pos = external("pos", shape=(N, k, 3) if k > 1 else (N, 3))
            quat = external("quat", shape=(N, k, 4) if k > 1 else (N, 4))
            node = MeshDistanceSourceNodeCfg(prim_regexes=tuple(regexes)).make(
                env, query_points=q, body_pos=pos, body_quat=quat
            )
        q.set(torch.zeros(N, P * 3))
        pos.set(torch.zeros((N, k, 3) if k > 1 else (N, 3)))
        quat.set(_identity_quat(N, k) if k > 1 else _identity_quat(N))
        node.refresh()  # first refresh = the lazy setup
        return node

    first = make("g_first", ["/World/envs/env_.*/object"], 1)
    second = make("g_second", ["/World/envs/env_.*/object"], 1)  # the swap: same env, fresh node
    assert len(walks) == 1
    assert torch.equal(first._mesh_ids, second._mesh_ids) and second._meshes[0] is first._meshes[0]
    # a different body set is a different table
    make("g_other", ["/World/envs/env_.*/a", "/World/envs/env_.*/b"], 2)
    assert len(walks) == 2


def test_refresh_writes_into_node_held_buffers_and_allocates_nothing_per_tick():
    """The per-tick query writes into (N, P) / (N, P, K) buffers the node holds (reset to max_depth each
    call), so two refreshes reuse the same storage and still agree with the analytic cube distance."""
    node, q, pos, quat = _node(["/World/envs/env_.*/object/grasp_object"], (N,))
    cube = _unit_cube(0.05)
    node.set_mesh_context(torch.full((N, 1), int(cube.id), dtype=torch.int64), [cube])
    pts = torch.zeros(N, P, 3)
    pts[:, :] = torch.tensor([0.5, 0.0, 0.1 + 0.05 + 0.10])
    q.set(pts.reshape(N, -1))
    pos.set(torch.tensor([0.5, 0.0, 0.1]).expand(N, 3).clone())
    quat.set(_identity_quat(N))
    node.refresh()
    ptr_min, ptr_signed = node._query_buffers[0].data_ptr(), node._query_buffers[1].data_ptr()
    assert torch.allclose(node.dists, torch.full((N, P), 0.10), atol=1e-4)
    pts[:, :] = torch.tensor([0.5, 0.0, 0.1 + 0.05 + 0.03])  # the second tick moves the points
    q.set(pts.reshape(N, -1))
    node.refresh()
    assert (
        node._query_buffers[0].data_ptr() == ptr_min
        and node._query_buffers[1].data_ptr() == ptr_signed
    )
    assert torch.allclose(
        node.dists, torch.full((N, P), 0.03), atol=1e-4
    )  # fully rewritten, no stale min


def test_body_scale_is_applied_in_the_query_not_the_mesh():
    """One unit-scale mesh serves every spawned scale: the query point is read in mesh space
    (body frame / scale) and the distance scaled back, saturation included (max_depth is in
    the query frame)."""
    node, q, pos, quat = _node(["/World/envs/env_.*/object/grasp_object"], (N,))
    cube = _unit_cube(0.05)  # at scale 2 the body is a 0.10 half-extent cube
    scales = torch.tensor([[1.0], [2.0], [0.5]])
    node.set_mesh_context(
        torch.full((N, 1), int(cube.id), dtype=torch.int64), [cube], scales=scales
    )
    pts = torch.zeros(N, P, 3)
    pts[:, 0, 2] = 0.3  # 0.3 above the center
    pts[:, 1, 2] = 0.0  # center: inside by the scaled half extent
    pts[:, 2, 0] = 0.1 + 0.02  # 2 cm off the +x face of the scale-2 body
    pts[:, 3, 2] = 2.5  # beyond max_depth 2.0 for every scale
    pts[:, 4, 2] = 1.9  # inside max_depth; 1.8 / 1.9 - 0.025
    q.set(pts.reshape(N, -1))
    pos.set(torch.zeros(N, 3))
    quat.set(_identity_quat(N))
    node.refresh()
    d = node.dists
    assert torch.allclose(d[:, 0], torch.tensor([0.25, 0.20, 0.275]), atol=1e-4)
    assert torch.allclose(d[:, 1], torch.tensor([-0.05, -0.10, -0.025]), atol=1e-4)
    assert torch.allclose(d[1, 2], torch.tensor(0.02), atol=1e-4)
    assert torch.allclose(d[:, 3], torch.full((N,), 2.0), atol=1e-6)
    assert torch.allclose(d[:, 4], torch.tensor([1.85, 1.80, 1.875]), atol=1e-4)
    with pytest.raises(ValueError, match="scales must match"):
        node.set_mesh_context(
            torch.full((N, 1), int(cube.id), dtype=torch.int64), [cube], scales=torch.ones(N, 2)
        )


def test_reset_keeps_the_pending_refresh_so_the_first_read_sees_the_new_pose():
    """The object and robot resets move the geometry this node measures while its own reset()
    seeds no distances: the refresh those writes scheduled must survive the reset, or the first
    observation of the new episode reads the previous episode's distances."""
    node, q, pos, quat = _node(["/World/envs/env_.*/object/grasp_object"], (N,))
    cube = _unit_cube(0.05)
    node.set_mesh_context(torch.full((N, 1), int(cube.id), dtype=torch.int64), [cube])
    pts = torch.zeros(N, P, 3)
    pts[:, :] = torch.tensor([0.5, 0.0, 0.1 + 0.05 + 0.10])
    q.set(pts.reshape(N, -1))
    pos.set(torch.tensor([0.5, 0.0, 0.1]).expand(N, 3).clone())
    quat.set(_identity_quat(N))
    assert torch.allclose(
        node.dists, torch.full((N, P), 0.10), atol=1e-4
    )  # the read resolves the refresh
    pos.set(
        torch.tensor([0.5, 0.0, 0.1 - 0.07]).expand(N, 3).clone()
    )  # the reset moves the body 7 cm down
    node.reset()
    assert torch.allclose(node.dists, torch.full((N, P), 0.17), atol=1e-4)
