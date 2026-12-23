"""Tests for a clutter of objects on the table: where the objects are placed, how their
prototypes are cloned, and the goal, the object-state observations of them and the hand's
distance to the target."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp
from dex_tensors.engine import Graph, TensorRef, build, external

from dextrah.adr.collection_material_event import collection_view_ids
from dextrah.geometry.closest_points import query_closest_points
from dextrah.nodes.clutter import (
    CLUTTER_OBJECT_STATE_DIM,
    ClutterStateNode,
    ClutterStateNodeCfg,
    TableRelativeGoalNodeCfg,
    TargetMeshDistanceNode,
    TargetMeshDistanceNodeCfg,
    TargetMeshQuery,
    WarpTargetMeshQuery,
    check_placement_region,
    clutter_state_width,
    finite_mean,
    object_origin_z_on_table,
    sample_positions_on_table,
    table_reach_region,
    target_first_permutation,
)
from dextrah.nodes.scene.clutter_objects import (
    ClutterObjectSourceNodeCfg,
    clutter_object_clone_sources,
    sample_object_orientations,
    slot_prim_path,
)
from dextrah.program.bases import Info

ENV = SimpleNamespace()
NUM_ENVS = 8192
# A table 0.74 x 1.22 m centred 0.6 m in front of the robot, and the rectangle the hand
# reaches over it.
TABLE_CENTER, TABLE_HALF = (0.6, 0.0), (0.37, 0.61)
REACH_X, REACH_Y = (0.22, 0.81), (-0.48, 0.48)
EDGE_MARGIN, NUM_OBJECTS, MIN_SEPARATION = 0.05, 5, 0.25


def test_finite_mean_skips_what_is_not_finite() -> None:
    values = torch.tensor([1.0, float("nan"), 3.0, float("inf")])

    assert float(finite_mean(values)) == pytest.approx(2.0)
    assert float(finite_mean(torch.tensor([2.0, 4.0]))) == pytest.approx(3.0)
    assert float(finite_mean(torch.tensor([float("nan")]))) == 0.0


def test_placement_region_must_have_room_for_the_objects() -> None:
    check_placement_region((0.36, 0.81), (-0.38, 0.49), 5, 0.25)
    with pytest.raises(ValueError, match="is too small for 5 objects"):
        check_placement_region((0.36, 0.40), (-0.38, 0.49), 5, 0.25)
    with pytest.raises(ValueError, match="region_y must be an increasing"):
        check_placement_region((0.36, 0.81), (0.49, -0.38), 5, 0.25)
    with pytest.raises(ValueError, match="minimum separation must be positive"):
        check_placement_region((0.36, 0.81), (-0.38, 0.49), 5, 0.0)


def test_table_reach_region_is_the_reach_rectangle_cut_to_the_inset_table() -> None:
    reach_x, reach_y = (0.2, 0.8), (-0.3, 0.9)

    region_x, region_y = table_reach_region(reach_x, reach_y, (0.6, 0.0), (0.35, 0.6), 0.05, 0.0)
    # In x the table's near edge (0.25 + 0.05) is inside the reach and its far edge is beyond
    # it; in y the reach's low side is inside the table and its high side is past the edge.
    assert region_x == pytest.approx((0.30, 0.80))
    assert region_y == pytest.approx((-0.30, 0.55))

    slack_x, slack_y = table_reach_region(reach_x, reach_y, (0.6, 0.0), (0.35, 0.6), 0.05, 0.1)
    assert slack_x == pytest.approx((0.40, 0.80))
    assert slack_y == pytest.approx((-0.30, 0.45))


def _jittered_tables(max_trans: float, max_yaw: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Table centres (NUM_ENVS, 2) and yaws (NUM_ENVS,) over the jitter, extremes included."""
    shift = max_trans * (2.0 * torch.rand(NUM_ENVS, 2) - 1.0)
    yaw = max_yaw * (2.0 * torch.rand(NUM_ENVS) - 1.0)
    signs = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    shift[:8] = max_trans * signs.repeat(2, 1)
    yaw[:8] = max_yaw * torch.tensor([-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0])
    return torch.tensor(TABLE_CENTER) + shift, yaw


def test_sampled_positions_are_on_each_env_table_within_reach_and_apart() -> None:
    torch.manual_seed(0)
    table_center, table_yaw = _jittered_tables(0.05, 0.0873)

    centres = sample_positions_on_table(
        REACH_X,
        REACH_Y,
        table_center,
        table_yaw,
        TABLE_HALF,
        EDGE_MARGIN,
        NUM_OBJECTS,
        MIN_SEPARATION,
        64,
    )

    assert centres.shape == (NUM_ENVS, NUM_OBJECTS, 2)
    assert centres[..., 0].min() >= REACH_X[0] and centres[..., 0].max() <= REACH_X[1]
    assert centres[..., 1].min() >= REACH_Y[0] and centres[..., 1].max() <= REACH_Y[1]
    # Every centre is inside its own table's edge by the margin, in that table's frame.
    offset = centres - table_center[:, None]
    cos, sin = torch.cos(table_yaw)[:, None], torch.sin(table_yaw)[:, None]
    along_x = cos * offset[..., 0] + sin * offset[..., 1]
    along_y = -sin * offset[..., 0] + cos * offset[..., 1]
    assert along_x.abs().max() <= TABLE_HALF[0] - EDGE_MARGIN + 1e-6
    assert along_y.abs().max() <= TABLE_HALF[1] - EDGE_MARGIN + 1e-6
    distances = torch.cdist(centres, centres) + torch.eye(NUM_OBJECTS) * 10.0
    assert distances.min() >= MIN_SEPARATION
    # The centres are not on a lattice: no two envs share a position.
    assert torch.unique(centres[:, 0], dim=0).shape[0] == NUM_ENVS


def test_sampled_positions_follow_the_table() -> None:
    """Objects come as near the robot as the env's own table lets them: a table moved toward
    the robot takes them nearer than one moved away, and both use their table up to its inset
    edge."""
    # The reach rectangle starts short of both tables' near edges, so the tables bound x.
    reach_x, reach_y, half, margin = (0.1, 0.8), (-0.3, 0.48), (0.35, 0.6), 0.05
    torch.manual_seed(0)
    near_edges = []
    for shift in (-0.05, 0.05):
        table_center = torch.tensor([[0.6 + shift, 0.0]]).repeat(NUM_ENVS, 1)
        centres = sample_positions_on_table(
            reach_x, reach_y, table_center, torch.zeros(NUM_ENVS), half, margin, 5, 0.25, 64
        )
        inset_edge = 0.6 + shift - half[0] + margin
        nearest = float(centres[..., 0].min())
        assert inset_edge <= nearest < inset_edge + 0.01
        near_edges.append(nearest)
    assert near_edges[1] - near_edges[0] == pytest.approx(0.1, abs=0.01)


def test_every_object_shares_one_distribution_over_the_table() -> None:
    region_x, region_y = (0.30, 0.80), (-0.30, 0.48)
    torch.manual_seed(0)

    # The table is larger than the reach rectangle, so the rectangle is the whole region.
    centres = sample_positions_on_table(
        region_x, region_y, torch.zeros(NUM_ENVS, 2), torch.zeros(NUM_ENVS), (2.0, 2.0), 0.05,
        5, 0.25, 64,
    )  # fmt: skip

    # Every object reaches every part of the region, and all five share one distribution over
    # it: in each cell of a 4 x 6 raster their counts agree. Keeping apart thins the middle and
    # fills the corners, so the cells themselves differ.
    column = ((centres[..., 0] - region_x[0]) / (region_x[1] - region_x[0]) * 4).long().clamp(max=3)
    row = ((centres[..., 1] - region_y[0]) / (region_y[1] - region_y[0]) * 6).long().clamp(max=5)
    cell = column * 6 + row
    counts = torch.stack([torch.bincount(cell[:, index], minlength=24) for index in range(5)])
    assert counts.min() > 100
    mean = counts.float().mean(dim=0)
    assert ((counts - mean).abs() < 5.0 * mean.sqrt()).all()


def test_the_target_leads_and_the_others_keep_their_slot_order() -> None:
    order = target_first_permutation(torch.tensor([0, 2, 3]), 4)

    assert order.tolist() == [[0, 1, 2, 3], [2, 0, 1, 3], [3, 0, 1, 2]]
    with pytest.raises(RuntimeError, match=r"must be in \[0, 4\)"):
        target_first_permutation(torch.tensor([4]), 4)
    with pytest.raises(ValueError, match="must be one-dimensional"):
        target_first_permutation(torch.tensor([[0]]), 4)


def test_an_object_origin_sits_its_bottom_on_the_table_top() -> None:
    origin_z = object_origin_z_on_table(
        torch.tensor([0.30, 0.35]),
        table_half_height=0.015,
        origin_to_bottom_m=torch.tensor([[0.02, 0.05], [0.0, 0.10]]),
    )

    torch.testing.assert_close(origin_z, torch.tensor([[0.335, 0.365], [0.365, 0.465]]))
    with pytest.raises(ValueError, match="origin_to_bottom_m must have shape"):
        object_origin_z_on_table(
            torch.tensor([0.30, 0.35]),
            table_half_height=0.015,
            origin_to_bottom_m=torch.zeros(3, 2),
        )


def test_each_slot_takes_its_prototypes_from_the_first_env_holding_each_object() -> None:
    names = (("cup", "horse"), ("horse", "cup"), ("cup", "horse"), ("bowl", "cup"))

    source_envs, selections = clutter_object_clone_sources(names)

    # The cup is in both slots, so each slot has its own prototype of it: one cloned from
    # another slot would leave its env without the object it was authored for.
    assert source_envs == ((0, 1, 3), (0, 1))
    assert selections == ((0, 1, 0, 2), (0, 1, 0, 1))


def test_every_object_is_turned_to_its_own_uniform_yaw() -> None:
    torch.manual_seed(0)

    upright = sample_object_orientations(0.0, 4096, "cpu")

    # With no tilt each orientation is a rotation about z alone, and the yaws fill the circle.
    torch.testing.assert_close(upright[:, :2], torch.zeros(4096, 2), atol=1e-6, rtol=0.0)
    yaw = 2.0 * torch.atan2(upright[:, 2], upright[:, 3]) % (2.0 * torch.pi)
    counts = torch.histc(yaw, bins=8, min=0.0, max=2.0 * torch.pi)
    assert counts.min() > 400 and counts.max() < 630

    tilted = sample_object_orientations(0.1, 4096, "cpu")
    assert tilted[:, :2].abs().max() > 0.05
    torch.testing.assert_close(tilted.norm(dim=-1), torch.ones(4096), atol=1e-5, rtol=0.0)


def test_slot_prims_sit_under_each_env_objects_root() -> None:
    assert slot_prim_path(3, 1) == "/World/envs/env_3/objects/object_1"


def test_collection_view_rows_are_body_major_and_listed_env_by_env() -> None:
    view_ids = collection_view_ids(torch.tensor([1, 3]), num_envs=4, num_bodies=3)

    # Env 1's three bodies, then env 3's: body b of env e is row b * 4 + e.
    assert view_ids.tolist() == [1, 5, 9, 3, 7, 11]


class _NoAuthoring:
    def make_collection(self, cfg: object) -> object:
        raise AssertionError("a refused swap authors no collection")


def test_a_swap_onto_a_live_stage_is_refused() -> None:
    num_envs = 4
    env = SimpleNamespace(
        scene=SimpleNamespace(rigid_object_collections={}, env_origins=torch.zeros(num_envs, 3))
    )
    cfg = ClutterObjectSourceNodeCfg(
        entity_name="objects",
        num_objects=NUM_OBJECTS,
        seed=42,
        color=(0.05, 0.15, 0.80),
        reach_x=REACH_X,
        reach_y=REACH_Y,
        table_edge_margin=EDGE_MARGIN,
        table_half_extents=(*TABLE_HALF, 0.02),
        min_separation=MIN_SEPARATION,
        density=500.0,
    )
    with build("clutter", info=Info(num_envs, "cpu")):
        node = cfg.make(
            env,
            spawn_rotation=external("spawn_rotation", shape=()),
            table_transforms=external("table_transforms", shape=(num_envs, 7)),
            sim_io=_NoAuthoring(),
        )

    # Neither which objects a live stage holds nor which one a running episode targets can
    # be read back, so the node takes neither over.
    with pytest.raises(RuntimeError, match="stage rebuild required"):
        node.bind_scene()
    with pytest.raises(RuntimeError, match="target object is not recoverable"):
        node.adopt()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"num_objects": 0}, "num_objects must be positive"),
        ({"color": (0.05, 0.15, 1.5)}, r"color must be \(r, g, b\) in \[0, 1\]"),
        ({"min_separation": 0.0}, "min_separation must be positive"),
        ({"reach_x": (0.8, 0.42)}, "reach_x must be an increasing"),
        ({"reach_y": (0.48, 0.48)}, "reach_y must be an increasing"),
        ({"table_half_extents": (0.37, 0.61, 0.0)}, "table_half_extents must be positive"),
        ({"table_edge_margin": 0.37}, "table_edge_margin must be non-negative and smaller"),
        ({"table_edge_margin": -0.01}, "table_edge_margin must be non-negative and smaller"),
        ({"density": 0.0}, "density must be positive"),
    ],
)
def test_source_cfg_refuses_invalid_values(overrides: dict[str, object], message: str) -> None:
    fields = dict(
        entity_name="objects",
        num_objects=5,
        seed=42,
        color=(0.05, 0.15, 0.80),
        reach_x=(0.22, 0.81),
        reach_y=(-0.30, 0.48),
        table_edge_margin=0.05,
        table_half_extents=(0.37, 0.61, 0.02),
        min_separation=0.25,
        density=500.0,
    )

    with pytest.raises(ValueError, match=message):
        ClutterObjectSourceNodeCfg(**{**fields, **overrides})


def test_goal_follows_the_live_table_and_sits_above_its_top() -> None:
    with build("goal", info=Info(2, "cpu")) as graph:
        table = external("table_transforms", shape=(2, 7))
        half_extents = external("table_half_extents", shape=(2, 3))
        origins = external("env_origins", shape=(2, 3))
        goal = TableRelativeGoalNodeCfg(
            x_center=0.65,
            y_center=0.09,
            table_x_center=0.585,
            table_y_center=0.02,
            height_above_table=0.25,
            robot_height=0.1,
        ).make(ENV, table_transforms=table, table_half_extents=half_extents, env_origins=origins)
    origins.set(torch.tensor([[0.0, 0.0, 0.0], [2.5, -2.5, 0.0]]))
    # Env 0's table is at its nominal centre; env 1's is shifted by (+0.03, -0.02, +0.01).
    table.set(
        torch.tensor(
            [
                [0.585, 0.02, 0.315, 0.0, 0.0, 0.0, 1.0],
                [2.5 + 0.615, -2.5 + 0.02 - 0.02, 0.325, 0.0, 0.0, 0.0, 1.0],
            ]
        )
    )
    half_extents.set(torch.tensor([[0.3675, 0.61, 0.015]]).expand(2, -1))
    graph.reset()

    # z: the table top in the robot base frame (0.315 - 0.1 + 0.015) plus the goal height.
    torch.testing.assert_close(
        goal.object_goal,
        torch.tensor([[0.65, 0.09, 0.48], [0.68, 0.07, 0.49]]),
        rtol=0.0,
        atol=1e-6,
    )


class _RecordingTargetMeshQuery:
    """Stands in for the stage's meshes and the Warp query: slot k of env e holds mesh
    10 * e + k, and a point's distance is its distance to the origin of the pose queried."""

    def __init__(self, num_envs: int, num_objects: int) -> None:
        self.table = 10 * torch.arange(num_envs)[:, None] + torch.arange(num_objects)
        self.mesh_id_reads = 0
        self.queries: list[tuple[torch.Tensor, torch.Tensor]] = []

    def mesh_ids(self, node: TargetMeshDistanceNode) -> torch.Tensor:
        self.mesh_id_reads += 1
        return self.table

    def query(
        self,
        node: TargetMeshDistanceNode,
        query_points: torch.Tensor,
        mesh_ids: torch.Tensor,
        transforms: torch.Tensor,
    ) -> torch.Tensor:
        # The node reuses the buffers it hands over.
        self.queries.append((mesh_ids.clone(), transforms.clone()))
        return (query_points - transforms[:, :, :3]).norm(dim=-1)


def _target_distance_node(
    num_envs: int, num_objects: int, num_points: int, sim_io: TargetMeshQuery
) -> tuple[Graph, dict[str, TensorRef], TargetMeshDistanceNode]:
    """A graph holding one target mesh-distance node (robot base 0.5 m up, distances
    saturating at 0.5 m), its external inputs by name, and the node."""
    with build("target_distance", info=Info(num_envs, "cpu")) as graph:
        inputs = {
            "fk_all_pos": external("fk", shape=(num_envs, num_points * 3)),
            "all_object_root_pos": external("pos", shape=(num_envs, num_objects, 3)),
            "all_object_root_quat": external("quat", shape=(num_envs, num_objects, 4)),
            "target_object_index": external("target", shape=(num_envs,), dtype=torch.long),
            "env_origins": external("origins", shape=(num_envs, 3)),
        }
        node = TargetMeshDistanceNodeCfg(max_depth=0.5, robot_height=0.5).make(
            ENV, **inputs, object_source=None, sim_io=sim_io
        )
    return graph, inputs, node


def _clutter_poses(num_envs: int, num_objects: int) -> tuple[torch.Tensor, ...]:
    """Env origins (num_envs, 3), and for every object its position in the world
    (num_envs, num_objects, 3), its orientation (num_envs, num_objects, 4, xyzw) and its
    pose in the robot base frame (num_envs, num_objects, 7): object k of an env sits at
    x = 0.3 * (k + 1) in its env's frame, 0.6 m up, at an orientation of its own."""
    generator = torch.Generator().manual_seed(0)
    origins = 10.0 * torch.arange(num_envs)[:, None] * torch.tensor([1.0, -1.0, 0.0])
    local = torch.zeros(num_envs, num_objects, 3)
    local[..., 0] = 0.3 * (torch.arange(num_objects) + 1.0)
    local[..., 2] = 0.6
    quats = torch.nn.functional.normalize(
        torch.randn(num_envs, num_objects, 4, generator=generator), dim=-1
    )
    in_base_frame = torch.cat((local - torch.tensor([0.0, 0.0, 0.5]), quats), dim=-1)
    return origins, local + origins[:, None], quats, in_base_frame


def test_target_mesh_distance_hands_the_query_each_envs_target_alone() -> None:
    num_envs, num_objects, num_points = 3, 4, 2
    sim_io = _RecordingTargetMeshQuery(num_envs, num_objects)
    graph, inputs, node = _target_distance_node(num_envs, num_objects, num_points, sim_io)
    origins, positions, quats, in_base_frame = _clutter_poses(num_envs, num_objects)
    points = torch.rand(num_envs, num_points, 3, generator=torch.Generator().manual_seed(1))
    inputs["fk_all_pos"].set(points.flatten(start_dim=1))
    inputs["all_object_root_pos"].set(positions)
    inputs["all_object_root_quat"].set(quats)
    inputs["env_origins"].set(origins)
    rows = torch.arange(num_envs)

    for target in (torch.tensor([2, 0, 3]), torch.tensor([1, 3, 0])):
        inputs["target_object_index"].set(target)
        graph.reset()
        dists = node.dists.clone()

        mesh_ids, transforms = sim_io.queries[-1]
        assert mesh_ids.tolist() == [[10 * env + int(slot)] for env, slot in enumerate(target)]
        torch.testing.assert_close(transforms, in_base_frame[rows, target][:, None])
        torch.testing.assert_close(
            dists, (points - in_base_frame[rows, target, None, :3]).norm(dim=-1)
        )
    # The meshes are read once; each compute queries once.
    assert sim_io.mesh_id_reads == 1
    assert len(sim_io.queries) == 2


def _box_mesh(half_extents: tuple[float, float, float]) -> wp.Mesh:
    """A closed box centred on its origin, on the CPU."""
    corners = np.array(
        [[x, y, z] for z in (-1.0, 1.0) for y in (-1.0, 1.0) for x in (-1.0, 1.0)],
        dtype=np.float32,
    ) * np.array(half_extents, dtype=np.float32)
    triangles = np.array(
        [
            [0, 3, 1], [0, 2, 3], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4],
            [3, 2, 6], [3, 6, 7], [1, 3, 7], [1, 7, 5], [0, 4, 6], [0, 6, 2],
        ],
        dtype=np.int32,
    )  # fmt: skip
    return wp.Mesh(
        points=wp.array(corners, dtype=wp.vec3, device="cpu"),
        indices=wp.array(triangles.reshape(-1), dtype=wp.int32, device="cpu"),
    )


class _WarpQueryOnGivenMeshes(WarpTargetMeshQuery):
    """The Warp query, on meshes built here in place of the stage's."""

    def __init__(self, table: torch.Tensor) -> None:
        super().__init__()
        self.table = table

    def mesh_ids(self, node: TargetMeshDistanceNode) -> torch.Tensor:
        return self.table


def test_warp_target_query_gives_the_all_object_querys_target_distances() -> None:
    """Querying the target's mesh alone gives what the query over every object of every env
    gives for the target: outside a mesh, inside it and past the depth the query looks to."""
    num_envs, num_objects, num_points = 3, 4, 64
    meshes = [_box_mesh((0.05, 0.05, 0.05)), _box_mesh((0.02, 0.03, 0.12))]
    # Each env's slots alternate between the two meshes, starting on a different one.
    table = torch.tensor(
        [[meshes[(env + slot) % 2].id for slot in range(num_objects)] for env in range(num_envs)],
        dtype=torch.int64,
    )
    graph, inputs, node = _target_distance_node(
        num_envs, num_objects, num_points, _WarpQueryOnGivenMeshes(table)
    )
    origins, positions, quats, in_base_frame = _clutter_poses(num_envs, num_objects)
    # Points spread over the row of objects, and beyond it by more than the query's depth.
    generator = torch.Generator().manual_seed(1)
    points = torch.rand(num_envs, num_points, 3, generator=generator)
    points = points * torch.tensor([2.5, 0.4, 0.4]) - torch.tensor([0.5, 0.2, 0.1])
    # A point at each object's origin is inside its mesh.
    points[:, :num_objects] = in_base_frame[..., :3]
    inputs["fk_all_pos"].set(points.flatten(start_dim=1))
    inputs["all_object_root_pos"].set(positions)
    inputs["all_object_root_quat"].set(quats)
    inputs["env_origins"].set(origins)
    # Every object's pose in the robot base frame, from the world positions as the node
    # takes them: to the last bit what the node hands the query for the target.
    every_pose = torch.cat(
        (positions - origins[:, None] - torch.tensor([0.0, 0.0, 0.5]), quats), dim=-1
    )

    for target in (torch.tensor([2, 0, 3]), torch.tensor([1, 3, 0])):
        inputs["target_object_index"].set(target)
        graph.reset()
        dists = node.dists.clone()

        _, expected, _ = query_closest_points(points, table, every_pose, target, 0.5)
        assert torch.equal(dists, expected)
        assert (dists < 0.0).any() and (dists == 0.5).any()
        assert ((dists > 0.0) & (dists < 0.5)).any()


def _clutter_state_node(
    num_envs: int, num_objects: int
) -> tuple[Graph, dict[str, TensorRef], ClutterStateNode]:
    """A graph holding one clutter state node, its external inputs by name, and the node."""
    with build("states", info=Info(num_envs, "cpu")) as graph:
        inputs = {
            "all_object_root_pos": external("pos", shape=(num_envs, num_objects, 3)),
            "all_object_root_quat": external("quat", shape=(num_envs, num_objects, 4)),
            "all_object_root_vel": external("vel", shape=(num_envs, num_objects, 6)),
            "target_object_index": external("target", shape=(num_envs,), dtype=torch.long),
            "env_origins": external("origins", shape=(num_envs, 3)),
            "pos_noise_bias": external("pos_bias", shape=(num_envs, 1)),
            "pos_noise_width": external("pos_width", shape=(num_envs, 1)),
            "rot_noise_bias": external("rot_bias", shape=(num_envs, 1)),
            "rot_noise_width": external("rot_width", shape=(num_envs, 1)),
        }
        node = ClutterStateNodeCfg(robot_height=0.5).make(ENV, **inputs)
    return graph, inputs, node


def test_noisy_clutter_states_jitter_each_object_and_keep_unit_quaternions() -> None:
    """Env 0 has no noise; env 1 has position noise of width 0.05 and rotation noise of
    bias 0.2 and width 0.3, drawn once per object and coordinate."""
    num_envs, num_objects = 2, 64
    graph, inputs, node = _clutter_state_node(num_envs, num_objects)
    quat = torch.nn.functional.normalize(torch.tensor([0.2, -0.4, 0.1, 0.8]), dim=0)
    inputs["all_object_root_pos"].set(torch.zeros(num_envs, num_objects, 3))
    inputs["all_object_root_quat"].set(quat.expand(num_envs, num_objects, 4))
    inputs["all_object_root_vel"].set(torch.ones(num_envs, num_objects, 6))
    inputs["target_object_index"].set(torch.tensor([0, 0]))
    inputs["env_origins"].set(torch.zeros(num_envs, 3))
    inputs["pos_noise_bias"].set(torch.zeros(num_envs, 1))
    inputs["pos_noise_width"].set(torch.tensor([[0.0], [0.05]]))
    inputs["rot_noise_bias"].set(torch.tensor([[0.0], [0.2]]))
    inputs["rot_noise_width"].set(torch.tensor([[0.0], [0.3]]))
    torch.manual_seed(0)
    graph.reset()

    clean = node.clutter_object_states.view(num_envs, num_objects, CLUTTER_OBJECT_STATE_DIM)
    noisy = node.clutter_object_states_noisy.view(num_envs, num_objects, CLUTTER_OBJECT_STATE_DIM)
    torch.testing.assert_close(noisy[0], clean[0])
    # Positions (z is the robot-frame height, -0.5 here): within the width, filling it, and
    # different for every object and coordinate.
    shift = noisy[1, :, :3] - clean[1, :, :3]
    assert shift.abs().max() <= 0.05 + 1e-6
    assert shift.min() < -0.04 and shift.max() > 0.04
    assert torch.unique(shift).numel() == shift.numel()
    # Rotations: perturbed, and still unit quaternions.
    rotation = noisy[1, :, 3:7]
    torch.testing.assert_close(rotation.norm(dim=-1), torch.ones(num_objects), atol=1e-5, rtol=0)
    assert (rotation - clean[1, :, 3:7]).abs().max() > 0.1
    assert torch.unique(rotation, dim=0).shape[0] == num_objects
    # Velocities carry no noise.
    torch.testing.assert_close(noisy[1, :, 7:], clean[1, :, 7:])


def test_clutter_states_lead_with_the_target_in_the_robot_base_frame() -> None:
    num_envs, num_objects = 2, 3
    graph, inputs, node = _clutter_state_node(num_envs, num_objects)
    origins = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    # Object k of every env sits at x = k + 1 in its env's frame, at height 0.5.
    local = torch.tensor([[1.0, 0.0, 0.5], [2.0, 0.0, 0.5], [3.0, 0.0, 0.5]])
    quat = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(num_envs, num_objects, 4)
    inputs["all_object_root_pos"].set(local[None] + origins[:, None])
    inputs["all_object_root_quat"].set(quat)
    # Object k of every env moves along x at k + 1 m/s.
    velocities = torch.zeros(num_envs, num_objects, 6)
    velocities[..., 0] = torch.tensor([1.0, 2.0, 3.0])
    inputs["all_object_root_vel"].set(velocities)
    inputs["target_object_index"].set(torch.tensor([2, 1]))
    inputs["env_origins"].set(origins)
    inputs["pos_noise_bias"].set(torch.tensor([[0.0], [0.25]]))
    for name in ("pos_noise_width", "rot_noise_bias", "rot_noise_width"):
        inputs[name].set(torch.zeros(num_envs, 1))
    graph.reset()

    states = node.clutter_object_states.view(num_envs, num_objects, CLUTTER_OBJECT_STATE_DIM)
    assert node.clutter_object_states.shape == (num_envs, clutter_state_width(num_objects))
    # The target first, the others in slot order; z is measured from the robot base.
    torch.testing.assert_close(states[..., 0], torch.tensor([[3.0, 1.0, 2.0], [2.0, 1.0, 3.0]]))
    torch.testing.assert_close(states[..., 2], torch.zeros(num_envs, num_objects))
    # An object's velocity follows it.
    torch.testing.assert_close(states[..., 7], torch.tensor([[3.0, 1.0, 2.0], [2.0, 1.0, 3.0]]))
    noisy = node.clutter_object_states_noisy.view(num_envs, num_objects, CLUTTER_OBJECT_STATE_DIM)
    torch.testing.assert_close(noisy[0], states[0])
    torch.testing.assert_close(noisy[1, :, :3], states[1, :, :3] + 0.25)
    torch.testing.assert_close(noisy[1, :, 3:], states[1, :, 3:])
