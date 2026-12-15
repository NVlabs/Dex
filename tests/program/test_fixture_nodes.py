"""Fixture-frame seats and reset-time peg/board offset sampling, without Kit."""

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from dex_tensors.engine import ExternalInput, Graph, Tick, build, external

from dextrah.nodes.fixture import (
    FixtureSourceNode,
    FixtureSourceNodeCfg,
    SceneSpawnOffsetsNode,
    SceneSpawnOffsetsNodeCfg,
)
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.bases import Info

N = 4
INFO = Info(N, "cpu")
SEAT_LOCAL = (-0.07268, 0.07098, 0.05)


@contextmanager
def no_host_sync() -> Iterator[None]:
    """Forbid explicit and implicit tensor-to-host conversions during a stage."""

    def refused(self: torch.Tensor, *args, **kwargs) -> None:
        raise AssertionError("tensor-to-host synchronization")

    with pytest.MonkeyPatch.context() as patch:
        for name in ("item", "cpu", "tolist", "numpy", "__bool__", "__float__", "__int__"):
            patch.setattr(torch.Tensor, name, refused)
        yield


class FakeRigidObject:
    """Only the simulator's pose/velocity storage and indexed writes are replaced."""

    def __init__(self, num_envs: int = N) -> None:
        self.num_instances, self.num_bodies = num_envs, 1
        self.data = SimpleNamespace(
            root_pos_w=torch.zeros(num_envs, 3),
            root_quat_w=torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(num_envs, 1),
            root_vel_w=torch.ones(num_envs, 6),
        )

    def write_root_pose_to_sim_index(
        self, *, root_pose: torch.Tensor, env_ids: torch.Tensor
    ) -> None:
        self.data.root_pos_w[env_ids] = root_pose[:, :3]
        self.data.root_quat_w[env_ids] = root_pose[:, 3:]

    def write_root_velocity_to_sim_index(
        self, *, root_velocity: torch.Tensor, env_ids: torch.Tensor
    ) -> None:
        self.data.root_vel_w[env_ids] = root_velocity


def fixture_cfg(**overrides: str | float | bool | tuple[float, ...] | None) -> FixtureSourceNodeCfg:
    values = dict(
        entity_name="board",
        board_prim_name="board",
        usd_path="board571.usd",
        usd_subprim_path="",
        board_pos=(-0.6, 0.2, 0.275),
        board_rot=(0.0, 0.0, 0.0, 1.0),
        board_scale_min=1.0,
        board_scale_max=1.0,
        collision_enabled=True,
        contact_offset=0.001,
        follow_table_translation=False,
        seat_pos_local=SEAT_LOCAL,
        seat_quat_local=(1.0, 0.0, 0.0, 0.0),
        insertion_axis_local=(0.0, 0.0, -1.0),
    )
    values.update(overrides)
    return FixtureSourceNodeCfg(**values)


def fixture_graph(
    cfg: FixtureSourceNodeCfg, *, offsets: bool = False
) -> tuple[
    Graph,
    FixtureSourceNode,
    FakeRigidObject,
    torch.Tensor,
    Tick,
    ExternalInput | None,
    ExternalInput | None,
]:
    origins = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 1.0], [2.0, 3.0, 1.0]])
    env = SimpleNamespace(
        num_envs=N,
        device="cpu",
        physics_backend=PhysicsBackend.PHYSX,
        scene=SimpleNamespace(env_origins=origins),
    )
    with build("fixture", info=INFO) as graph:
        tick = Tick()
        xy = external("xy", shape=(N, 2)) if offsets else None
        table = external("table", shape=(N, 3)) if cfg.follow_table_translation else None
        node = cfg.make(env, refresh_on=tick.tick, xy_offset=xy, table_translation=table)
    board = FakeRigidObject()
    node._board = board
    node._board_scale = torch.ones(N, 1)
    return graph, node, board, origins, tick, xy, table


def test_fixture_clone_side_requires_backend_even_with_injected_runtime() -> None:
    from dextrah.nodes.fixture import IsaacFixture

    env = SimpleNamespace(num_envs=N, device="cpu")
    with build("fixture", info=INFO):
        tick = Tick()
        node = fixture_cfg().make(env, refresh_on=tick.tick, sim_io=IsaacFixture())
    # The engine's optional-property lookup must not swallow a broken required dependency.
    with pytest.raises(ValueError, match="FixtureSourceNode.*physics_backend"):
        getattr(node, "post_clone_setup", False)


@pytest.mark.parametrize(
    "board_pos,board_rot",
    [((-0.6, 0.2, 0.275), (0.0, 0.0, 0.0, 1.0)), ((0.6, -0.2, 0.255), (0.0, 0.0, 1.0, 0.0))],
    ids=["kuka_allegro", "rizon_sharpa"],
)
def test_fixture_reset_writes_the_board_at_its_env_frame_pose(
    board_pos: tuple[float, ...], board_rot: tuple[float, ...]
) -> None:
    graph, node, board, origins, *_ = fixture_graph(
        fixture_cfg(board_pos=board_pos, board_rot=board_rot)
    )
    with no_host_sync():
        graph.reset()
    expected_pos = torch.tensor(board_pos).repeat(N, 1)
    for name, width in (
        ("board_pos", 3),
        ("board_quat", 4),
        ("board_reset_pos", 3),
        ("board_scale", 1),
        ("seated_object_pos", 3),
        ("seated_object_quat", 4),
        ("seated_insertion_axis", 3),
    ):
        assert getattr(node, name).shape == (N, width)
    torch.testing.assert_close(node.board_pos, expected_pos, rtol=0, atol=1e-6)
    torch.testing.assert_close(node.board_reset_pos, expected_pos)
    torch.testing.assert_close(board.data.root_pos_w, expected_pos + origins)
    torch.testing.assert_close(board.data.root_vel_w, torch.zeros(N, 6))
    torch.testing.assert_close(node.board_scale, torch.ones(N, 1))


@pytest.mark.parametrize("stage", ["reset", "partial_reset", "refresh"])
def test_fixture_scaled_seat_matches_authored_frame(stage: str) -> None:
    half_sqrt = 2**-0.5
    graph, node, board, origins, tick, xy, _ = fixture_graph(
        fixture_cfg(
            board_rot=(0.0, 0.0, half_sqrt, half_sqrt),
            board_scale_min=0.5,
            board_scale_max=2.0,
            insertion_axis_local=(0.0, 0.0, -2.0),
        ),
        offsets=True,
    )
    # The authoring seam supplies one uniform scale per rigid fixture.
    scales = torch.tensor([[0.5], [1.0], [1.5], [2.0]])
    node._board_scale = scales.clone()
    xy.set(torch.zeros(N, 2))
    with no_host_sync():
        graph.reset()

    expected_board = torch.tensor([-0.6, 0.2, 0.275]).repeat(N, 1)
    # Rz(90) sends (x, y, z) to (-y, x, z); seat orientation is Rz(90) Rx(180).
    rotated_seat = torch.tensor([-0.07098, -0.07268, 0.05])
    expected_quat = torch.tensor([half_sqrt, half_sqrt, 0.0, 0.0])
    expected_axis = torch.tensor([0.0, 0.0, -1.0])
    if stage == "partial_reset":
        before = node.seated_object_pos.clone()
        xy_values = torch.tensor([[0.03, 0.04], [0.05, 0.06], [0.07, 0.08], [0.09, 0.1]])
        xy.set(xy_values)
        reset_ids = torch.tensor([3, 0])
        with no_host_sync():
            graph.reset(reset_ids)
        expected_board[reset_ids, :2] += xy_values[reset_ids]
        assert torch.equal(node.seated_object_pos[[1, 2]], before[[1, 2]])
    elif stage == "refresh":
        expected_board += torch.tensor([0.1, -0.2, 0.3])
        board.data.root_pos_w[:] = expected_board + origins
        board.data.root_quat_w[:] = torch.tensor([0.0, 1.0, 0.0, 0.0])
        # Ry(180) sends (x, y, z) to (-x, y, -z), with Ry(180) Rx(180) = Rz(-180).
        rotated_seat = torch.tensor([0.07268, 0.07098, -0.05])
        expected_quat = torch.tensor([0.0, 0.0, -1.0, 0.0])
        expected_axis = torch.tensor([0.0, 0.0, 1.0])
        tick.step()

    with no_host_sync():
        seat = node.seated_object_pos.clone()
    torch.testing.assert_close(node.board_pos, expected_board, rtol=0, atol=1e-6)
    torch.testing.assert_close(node.board_scale, scales, rtol=0, atol=0)
    torch.testing.assert_close(seat, expected_board + scales * rotated_seat, rtol=0, atol=1e-6)
    torch.testing.assert_close(
        node.seated_object_quat, expected_quat.repeat(N, 1), rtol=0, atol=1e-6
    )
    torch.testing.assert_close(
        node.seated_insertion_axis, expected_axis.repeat(N, 1), rtol=0, atol=1e-6
    )


@pytest.mark.parametrize(
    "board_rot,expected_axis",
    [
        ((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, -1.0)),
        ((0.0, 0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
        ((2**-0.5, 0.0, 0.0, 2**-0.5), (0.0, 1.0, 0.0)),
    ],
    ids=["identity", "rz180", "rx90"],
)
def test_fixture_publishes_normalized_insertion_axis_in_env_frame(
    board_rot: tuple[float, ...], expected_axis: tuple[float, ...]
) -> None:
    graph, node, *_ = fixture_graph(
        fixture_cfg(board_rot=board_rot, insertion_axis_local=(0.0, 0.0, -2.0))
    )
    with no_host_sync():
        graph.reset()
        axis = node.seated_insertion_axis.clone()
    torch.testing.assert_close(axis, torch.tensor(expected_axis).repeat(N, 1), rtol=0, atol=1e-6)


def test_fixture_partial_reset_and_live_refresh_follow_board_pose() -> None:
    graph, node, board, origins, tick, xy, table = fixture_graph(
        fixture_cfg(follow_table_translation=True), offsets=True
    )
    xy_values = torch.tensor([[0.01, 0.02], [0.03, 0.04], [0.05, 0.06], [0.07, 0.08]])
    table_values = torch.tensor([[0.02, -0.01, 0.03]]).repeat(N, 1)
    xy.set(xy_values)
    table.set(table_values)
    graph.reset()
    before = node.board_pos.clone()
    reset_buffer = node.board_reset_pos
    xy.set(xy_values + 0.1)
    with no_host_sync():
        graph.reset(torch.tensor([1, 3]))
    torch.testing.assert_close(node.board_pos[[0, 2]], before[[0, 2]])
    expected = before.clone()
    expected[[1, 3], :2] += 0.1
    torch.testing.assert_close(node.board_pos, expected)
    assert node.board_reset_pos is reset_buffer

    board.data.root_pos_w += torch.tensor([0.1, -0.2, 0.3])
    board.data.root_quat_w[:] = torch.tensor([0.0, 0.0, 1.0, 0.0])
    tick.step()
    with no_host_sync():
        seat = node.seated_object_pos.clone()
    expected_live = board.data.root_pos_w - origins
    torch.testing.assert_close(seat, expected_live + torch.tensor([0.07268, -0.07098, 0.05]))
    torch.testing.assert_close(
        node.seated_object_quat, torch.tensor([0.0, 1.0, 0.0, 0.0]).repeat(N, 1)
    )
    torch.testing.assert_close(node.board_reset_pos, expected)


def test_fixture_partial_reset_publishes_the_live_pose_for_the_untouched_envs() -> None:
    """A tick arms this node's refresh and a completed reset cancels it for the whole node,
    so on a reset step where nothing pulled the board channels between the tick and the
    partial reset the untouched envs would otherwise serve the previous cycle's pose and
    seat (red at the row-wise read-back: rows 0/2 stale): ``reset()`` reads every env back
    after its write. The reset rows publish the written cfg pose, not the moved reading."""
    graph, node, board, origins, tick, *_ = fixture_graph(fixture_cfg())
    graph.reset()
    before = node.board_pos.clone()
    board.data.root_pos_w += torch.tensor([0.1, -0.2, 0.3])
    board.data.root_quat_w[:] = torch.tensor([0.0, 0.0, 1.0, 0.0])
    reset_ids, kept_ids = torch.tensor([1, 3]), torch.tensor([0, 2])
    with no_host_sync():
        tick.step()  # arms the refresh; nothing pulls the channels
        graph.reset(reset_ids)  # cancels it for the whole node
        pos = node.board_pos.clone()
        quat = node.board_quat.clone()
        seat = node.seated_object_pos.clone()

    live = board.data.root_pos_w - origins
    torch.testing.assert_close(pos, live)
    torch.testing.assert_close(pos[reset_ids], before[reset_ids])
    assert not torch.equal(pos[kept_ids], before[kept_ids])
    torch.testing.assert_close(quat[kept_ids], torch.tensor([0.0, 0.0, 1.0, 0.0]).repeat(2, 1))
    torch.testing.assert_close(quat[reset_ids], torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(2, 1))
    torch.testing.assert_close(
        seat[kept_ids], live[kept_ids] + torch.tensor([0.07268, -0.07098, 0.05])
    )
    torch.testing.assert_close(seat[reset_ids], live[reset_ids] + torch.tensor(SEAT_LOCAL))


@pytest.mark.parametrize("backend", [PhysicsBackend.PHYSX, PhysicsBackend.NEWTON])
def test_fixture_authors_on_the_side_of_the_clone_its_backend_needs(
    backend: PhysicsBackend,
) -> None:
    """PhysX authors the per-env boards post-clone, outside the cloner, as before Newton; Newton
    authors the same prims pre-clone, each env's board the prototype of its own world, because
    the Newton model never sees a post-clone prim (the GPU smoke binds the board's contact
    sensor to every env's board)."""
    env = SimpleNamespace(
        num_envs=N,
        device="cpu",
        physics_backend=backend,
        scene=SimpleNamespace(cloner_cfg=SimpleNamespace(clone_template="/World/envs/env_{}")),
    )
    with build("fixture", info=INFO):
        node = fixture_cfg().make(env, refresh_on=Tick().tick)
    paths = tuple(f"/World/envs/env_{i}/board/board" for i in range(N))
    node._board_prim_paths = paths  # setup_scene's record
    if backend is PhysicsBackend.PHYSX:
        assert node.post_clone_setup is True
        assert node.clone_groups() == []
    else:
        assert node.post_clone_setup is False
        assert node.clone_groups() == [(list(paths), "/World/envs/env_{}/board/board")]


@pytest.mark.parametrize("field", ["seat_pos_local", "seat_quat_local", "insertion_axis_local"])
def test_fixture_missing_seat_or_axis_refused_at_construction(field: str) -> None:
    with pytest.raises(
        TypeError, match=f"FixtureSourceNodeCfg.{field}: expected .*got NoneType None"
    ):
        with build("missing", info=INFO):
            fixture_cfg(**{field: None}).make(object(), refresh_on=external("tick"))


def test_fixture_without_a_subprim_choice_refused_at_construction() -> None:
    with pytest.raises(
        TypeError, match="FixtureSourceNodeCfg.usd_subprim_path: expected .*got NoneType None"
    ):
        with build("missing", info=INFO):
            fixture_cfg(usd_subprim_path=None).make(object(), refresh_on=external("tick"))


@pytest.mark.parametrize(
    "field,value",
    [
        ("insertion_axis_local", (0.0, 0.0, 0.0)),
        ("seat_quat_local", (1.0, 1.0, 0.0, 0.0)),
        ("board_rot", (0.0, 0.0, 0.0, 0.0)),
    ],
)
def test_fixture_invalid_geometry_refused(field: str, value: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match=field):
        with build("invalid", info=INFO):
            fixture_cfg(**{field: value}).make(object(), refresh_on=external("tick"))


@pytest.mark.parametrize("follow,wired", [(True, False), (False, True)])
def test_fixture_table_translation_requires_explicit_matching_wiring(
    follow: bool, wired: bool
) -> None:
    with pytest.raises(ValueError, match="table_translation"):
        with build("table", info=INFO):
            table = external("table", shape=(N, 3)) if wired else None
            fixture_cfg(follow_table_translation=follow).make(
                object(), refresh_on=external("tick"), table_translation=table
            )


def offsets_graph(
    *,
    tries: int = 32,
    peg_nominal: tuple[float, float] = (-0.55, -0.1),
    board_nominal: tuple[float, float] = (-0.6, 0.2),
    footprint: tuple[float, float] = (0.1, 0.06),
    padding: float = 0.0,
) -> tuple[Graph, SceneSpawnOffsetsNode, dict[str, ExternalInput]]:
    cfg = SceneSpawnOffsetsNodeCfg(
        peg_nominal_xy=peg_nominal,
        board_nominal_xy=board_nominal,
        peg_footprint_xy_size=footprint,
        board_footprint_xy_size=(0.18, 0.18),
        rejection_sampling_max_tries=tries,
        rejection_sampling_padding=padding,
    )
    with build("offsets", info=INFO) as graph:
        refs = {
            name: external(name, shape=())
            for name in (
                "peg_x_lo",
                "peg_x_hi",
                "peg_y_lo",
                "peg_y_hi",
                "board_x_lo",
                "board_x_hi",
                "board_y_lo",
                "board_y_hi",
            )
        }
        node = cfg.make(object(), **refs)
    for name, ref in refs.items():
        ref.set(torch.tensor(-0.025 if name.endswith("lo") else 0.025))
    return graph, node, refs


def _uniform_offsets(count: int) -> torch.Tensor:
    """The declared RNG order is all x draws followed by all y draws."""
    return torch.empty(2, count).uniform_(-0.025, 0.025).T


@pytest.mark.parametrize("seed", [0, 19, 57])
def test_offsets_initial_draws_use_axis_order(seed: int) -> None:
    graph, node, _ = offsets_graph()
    torch.manual_seed(seed)
    expected_peg = _uniform_offsets(N)
    expected_board = _uniform_offsets(N)
    torch.manual_seed(seed)
    with no_host_sync():
        graph.reset()
    assert torch.equal(node.peg_xy_offset, expected_peg)
    assert torch.equal(node.board_xy_offset, expected_board)
    assert node.rejections_exhausted.shape == ()
    assert node.rejections_exhausted.dtype == torch.int64
    assert node.rejections_exhausted == 0


def test_offsets_no_rejection_preserves_global_rng_across_partial_resets() -> None:
    graph, node, _ = offsets_graph()
    torch.manual_seed(37)
    for ids in (torch.arange(N), torch.tensor([1, 3]), torch.arange(N)):
        with torch.random.fork_rng(devices=[]):
            expected_peg = _uniform_offsets(len(ids))
            expected_board = _uniform_offsets(len(ids))
            expected_rng = torch.get_rng_state()
        with no_host_sync():
            graph.reset(ids)
        assert torch.equal(node.peg_xy_offset[ids], expected_peg)
        assert torch.equal(node.board_xy_offset[ids], expected_board)
        assert torch.equal(torch.get_rng_state(), expected_rng)


def test_offsets_first_rejection_uses_a_fresh_draw() -> None:
    graph, node, _ = offsets_graph(
        tries=1, peg_nominal=(0.0, 0.0), board_nominal=(0.0, 0.0), footprint=(10.0, 10.0)
    )
    torch.manual_seed(7)
    initial_peg = _uniform_offsets(N)
    initial_board = _uniform_offsets(N)
    torch.manual_seed(7)
    with no_host_sync():
        graph.reset()
    assert node.rejections_exhausted == N
    assert not torch.equal(node.peg_xy_offset, initial_peg)
    assert not torch.equal(node.board_xy_offset, initial_board)


def test_offsets_exhaustion_is_reproducible_and_counts_only_reset_rows() -> None:
    graph, node, _ = offsets_graph(
        peg_nominal=(0.0, 0.0), board_nominal=(0.0, 0.0), footprint=(10.0, 10.0)
    )
    torch.manual_seed(7)
    graph.reset()
    assert node.rejections_exhausted == N
    before_peg, before_board = node.peg_xy_offset.clone(), node.board_xy_offset.clone()
    torch.manual_seed(19)
    initial_peg = _uniform_offsets(2)
    initial_board = _uniform_offsets(2)
    expected_rng = torch.get_rng_state()
    torch.manual_seed(19)
    with no_host_sync():
        graph.reset(torch.tensor([1, 3]))
    assert node.rejections_exhausted == 2
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert not torch.equal(node.peg_xy_offset[[1, 3]], initial_peg)
    assert not torch.equal(node.board_xy_offset[[1, 3]], initial_board)
    for value in (node.peg_xy_offset, node.board_xy_offset):
        assert ((value >= -0.025) & (value < 0.025)).all()
    assert torch.equal(node.peg_xy_offset[[0, 2]], before_peg[[0, 2]])
    assert torch.equal(node.board_xy_offset[[0, 2]], before_board[[0, 2]])
    replay_graph, replay, _ = offsets_graph(
        peg_nominal=(0.0, 0.0), board_nominal=(0.0, 0.0), footprint=(10.0, 10.0)
    )
    torch.manual_seed(7)
    replay_graph.reset()
    torch.manual_seed(19)
    replay_graph.reset(torch.tensor([1, 3]))
    assert torch.equal(node.peg_xy_offset, replay.peg_xy_offset)
    assert torch.equal(node.board_xy_offset, replay.board_xy_offset)


def test_offsets_updated_bounds_are_read_on_reset_and_empty_reset_counts_zero() -> None:
    graph, node, refs = offsets_graph(tries=0)
    graph.reset()
    for name, ref in refs.items():
        ref.set(torch.tensor(0.5 if name.startswith("peg") else -0.5))
    with no_host_sync():
        graph.reset()
    assert torch.equal(node.peg_xy_offset, torch.full((N, 2), 0.5))
    assert torch.equal(node.board_xy_offset, torch.full((N, 2), -0.5))
    with no_host_sync():
        graph.reset(torch.empty(0, dtype=torch.long))
    assert node.rejections_exhausted == 0


def test_offsets_rejection_holds_accepted_rows_and_counts_only_remaining_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph, node, _ = offsets_graph(tries=2, peg_nominal=(0.0, 0.0), board_nominal=(0.0, 0.0))
    draws = iter(
        (
            torch.tensor([[0.0, 0.0], [0.5, 0.0], [0.02, 0.0], [0.05, 0.0]]),
            torch.tensor([[0.6, 0.0], [0.8, 0.0], [0.01, 0.0], [0.02, 0.0]]),
            torch.tensor([[0.9, 0.0], [0.9, 0.0], [0.7, 0.0], [0.03, 0.0]]),
        )
    )
    monkeypatch.setattr(node, "_draw_pair", lambda n, generator: (next(draws), torch.zeros(n, 2)))
    with no_host_sync():
        graph.reset()
    torch.testing.assert_close(
        node.peg_xy_offset, torch.tensor([[0.6, 0.0], [0.5, 0.0], [0.7, 0.0], [0.03, 0.0]])
    )
    assert torch.equal(node.board_xy_offset, torch.zeros(N, 2))
    assert node.rejections_exhausted == 1


@pytest.mark.parametrize("padding,expected", [(0.0, 2), (0.01, 4)])
def test_offsets_overlap_uses_both_axes_strict_boundary_and_padding(
    monkeypatch: pytest.MonkeyPatch, padding: float, expected: int
) -> None:
    graph, node, _ = offsets_graph(
        tries=0, peg_nominal=(0.0, 0.0), board_nominal=(0.0, 0.0), padding=padding
    )
    half_extents = (torch.tensor([0.1, 0.06]) + torch.tensor([0.18, 0.18])) * 0.5
    peg = torch.zeros(N, 2)
    peg[1, 0] = half_extents[0]
    peg[2, 1] = half_extents[1]
    peg[3] = half_extents - 0.001
    monkeypatch.setattr(node, "_draw_pair", lambda n, generator: (peg, torch.zeros(n, 2)))
    with no_host_sync():
        graph.reset()
    assert node.rejections_exhausted == expected
