"""One fixture-frame insertion relation, composed for either robot cell.

Simulator I/O is replaced on CPU; fixture and peg reset geometry still run through the real nodes.
"""

from __future__ import annotations

import ast
import math
import os
import subprocess
import sys
import traceback
from dataclasses import asdict, fields, is_dataclass, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, get_type_hints

import pytest
import torch
from dex_tensors.engine import Graph, GraphError, Tick, build, external

from dextrah.envs.kuka_allegro.insertion.fmb.spec import (
    KA_TABLE_TOP_Z,
    KUKA_ALLEGRO_FMB_INSERTION,
)
from dextrah.envs.rizon_sharpa.insertion.fmb.spec import RIZON_SHARPA_FMB_INSERTION
from dextrah.envs.rizon_sharpa.insertion.spec import RS_TABLE_TOP_Z
from dextrah.fabric.world import load_fabric_table_geometry
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.bases import Info
from dextrah.program.specs.insertion import (
    PEG93_BOARD571,
    InsertionSpec,
    scene_spawn_adr_table,
    seat_in_env_frame,
    spawn_envelope,
)
from dextrah.tasks.curriculum import Curriculum
from dextrah.tasks.table_workspace import TableWorkspace, declared_table_pose
from tests.checkout_env import REPO_ROOT, checkout_env
from tests.program.cpu_boundary import apply_cpu_boundary
from tests.program.fakes import (
    InsertionRigidObject,
    N,
    RecordingArticulationSim,
    RecordingFixtureSim,
    RecordingMeshObjectSim,
    RecordingTableSim,
    fake_insertion_env,
    fake_mesh_library,
    scene_setup,
)

if TYPE_CHECKING:
    from dextrah.tasks.insertion_scene import InsertionScene

SPECS = (KUKA_ALLEGRO_FMB_INSERTION, RIZON_SHARPA_FMB_INSERTION)
RS_FMB_TASK = "Dextrah-RizonSharpa-Cspace-FMB-Program"
CELLS = ("ka", "rs")
DEXTRAH_ROOT = Path(__file__).resolve().parents[2] / "src" / "dextrah"
# The float seat (``seat_in_env_frame``, Python floats) against the node's torch seat
# (``FixtureSourceNode._publish_seat``, float32): the same inputs, so the only gap is
# float32 rounding of the unit-quaternion products — a few ulps at |value| <= 1 m — and
# the assertion carries it as an absolute bound, no relative slack.
SEAT_PARITY_ATOL = 1e-6
WORLDS = {"ka": "kuka_allegro_boxes", "rs": "rizon4s_sharpa_boxes"}
TABLES = {"ka": "table.usd", "rs": "rizon_sharpa_table.usda"}


@pytest.mark.parametrize("spec", SPECS, ids=CELLS)
def test_spec_fields_are_typed_and_relation_is_required(spec: InsertionSpec) -> None:
    for record in (
        spec,
        spec.relation,
        spec.fixture,
        spec.object,
        spec.object.physics,
        spec.spawn,
        spec.reward,
        spec.penalty,
        spec.goal,
    ):
        assert is_dataclass(record)
        hints = get_type_hints(type(record))
        assert set(hints) == {field.name for field in fields(record)}
        assert all(hint not in (object, dict, list, tuple) for hint in hints.values())
    assert spec.relation == PEG93_BOARD571
    values = {field.name: getattr(spec, field.name) for field in fields(spec)}
    del values["relation"]
    with pytest.raises(TypeError, match="relation"):
        InsertionSpec(**values)
    for relation in (None, "peg93_board571", ()):
        with pytest.raises((TypeError, ValueError), match="relation"):
            replace(spec, relation=relation)


@pytest.mark.parametrize(
    "field,value",
    [
        ("object_position_in_fixture_m", (0.0, 0.0)),
        ("object_position_in_fixture_m", (0.0, math.nan, 0.0)),
        ("object_quat_in_fixture_xyzw", (0.0, 0.0, 0.0)),
        ("object_quat_in_fixture_xyzw", (0.0, 0.0, 0.0, 2.0)),
        ("object_quat_in_fixture_xyzw", (0.0, 0.0, math.nan, 1.0)),
        ("insertion_axis_local", (0.0, 0.0, 0.0)),
        ("insertion_axis_local", (0.0, -1.0)),
        ("insertion_axis_local", (0.0, 0.0, math.inf)),
    ],
)
def test_spec_rejects_invalid_relation(field: str, value: tuple[float, ...]) -> None:
    with pytest.raises((TypeError, ValueError), match=field):
        replace(PEG93_BOARD571, **{field: value})


@pytest.mark.parametrize("part", ["fixture", "object"])
def test_spec_rejects_missing_usd(part: str, tmp_path: Path) -> None:
    with pytest.raises((ValueError, FileNotFoundError), match="usd_path"):
        replace(getattr(SPECS[0], part), usd_path=str(tmp_path / "missing.usd"))


@pytest.mark.parametrize(
    "field",
    [
        "contact_offset",
        "linear_damping",
        "angular_damping",
        "solver_position_iterations",
        "solver_velocity_iterations",
        "stabilization_threshold",
        "max_depenetration_velocity",
        "max_linear_velocity",
        "max_angular_velocity",
    ],
)
def test_spec_rejects_invalid_physics(field: str) -> None:
    with pytest.raises((TypeError, ValueError), match=field):
        replace(SPECS[0].object.physics, **{field: -1})


@pytest.mark.parametrize(
    "part,field,value",
    [
        ("fixture", "scale_min", 0.0),
        ("fixture", "scale_max", 0.5),
        ("fixture", "quat_xyzw", (0.0, 0.0, 0.0, 0.0)),
        ("fixture", "footprint_xy_m", (0.0, 0.18)),
        ("object", "scale_min", -1.0),
        ("object", "scale_max", 0.5),
        ("object", "spawn_quat_xyzw", (0.0, 0.0, 0.0, 2.0)),
        ("object", "physical_half_extents_m", (0.05, 0.0, 0.2)),
        ("spawn", "peg_initial_range", ((0.1, -0.1), (-0.1, 0.1))),
        ("spawn", "board_max_range", ((-0.1, 0.1), (0.1, -0.1))),
        ("penalty", "contact_penalty_scale", -1.0),
        ("penalty", "receptacle_contact_penalty_scale", -1.0),
        ("penalty", "fingertip_force_penalty_scale", -1.0),
        ("goal", "midpoint_increment", 49),
        ("goal", "tolerance_final", 0.04),
    ],
)
def test_spec_rejects_invalid_values(
    part: str,
    field: str,
    value: float | tuple[float, ...] | tuple[tuple[float, float], ...],
) -> None:
    with pytest.raises((TypeError, ValueError), match=field):
        replace(getattr(SPECS[0], part), **{field: value})


@pytest.mark.parametrize("channel", range(3))
@pytest.mark.parametrize("value", [-0.1, 1.1])
def test_spec_rejects_out_of_range_diffuse_tint(channel: int, value: float) -> None:
    tint = [0.4, 0.5, 0.6]
    tint[channel] = value
    with pytest.raises(ValueError, match="diffuse_tint"):
        replace(SPECS[0].fixture, diffuse_tint=tuple(tint))


def test_spec_rejects_negative_no_tint_sentinel() -> None:
    with pytest.raises(ValueError, match="diffuse_tint.*None"):
        replace(SPECS[0].fixture, diffuse_tint=(-1.0, -1.0, -1.0))


@pytest.mark.parametrize("tint", [None, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (0.2, 0.5, 0.8)])
def test_spec_accepts_no_tint_and_normalized_rgb(tint: tuple[float, float, float] | None) -> None:
    assert replace(SPECS[0].fixture, diffuse_tint=tint).diffuse_tint == tint


@pytest.mark.parametrize("rotate_seat", [False, True], ids=["unrotated-seat", "quarter-turn-seat"])
def test_seat_rotates_translation_orientation_and_axis_and_scales_only_translation(
    rotate_seat: bool,
) -> None:
    half_sqrt = math.sqrt(0.5)
    relation = replace(
        PEG93_BOARD571,
        object_position_in_fixture_m=(0.1, 0.2, 0.3),
        insertion_axis_local=(2.0, 0.0, 0.0),
    )
    if rotate_seat:
        relation = replace(relation, object_quat_in_fixture_xyzw=(0.0, 0.0, half_sqrt, half_sqrt))
    position, quat, axis = seat_in_env_frame(
        relation,
        (1.0, 2.0, 3.0),
        (0.0, 0.0, half_sqrt, half_sqrt),
        scale=2.0,
    )
    assert position == pytest.approx((0.6, 2.2, 3.6))
    expected_quat = (0.0, 0.0, 1.0, 0.0) if rotate_seat else (half_sqrt, half_sqrt, 0.0, 0.0)
    assert quat == pytest.approx(expected_quat)
    assert axis == pytest.approx((0.0, 1.0, 0.0))


@pytest.mark.parametrize("spec", SPECS, ids=CELLS)
def test_spec_spawn_adr_table_names_each_body_axis_and_side(spec: InsertionSpec) -> None:
    assert set(scene_spawn_adr_table(spec)) == {
        f"{body}_{axis}_{side}"
        for body in ("peg", "board")
        for axis in ("x", "y")
        for side in ("lo", "hi")
    }


@pytest.mark.parametrize(
    "module",
    sorted(
        str(path.relative_to(DEXTRAH_ROOT))
        for path in [
            *(DEXTRAH_ROOT / "program/specs").glob("*.py"),
            *DEXTRAH_ROOT.glob("envs/*/insertion/**/spec.py"),
        ]
    )
    + ["tasks/insertion_scene.py"],
)
def test_insertion_has_no_env_cfg_reads(module: str) -> None:
    source = DEXTRAH_ROOT / module
    violations = [
        node.lineno
        for node in ast.walk(ast.parse(source.read_text()))
        if isinstance(node, ast.Attribute)
        and node.attr == "cfg"
        and (
            isinstance(node.value, ast.Name)
            and node.value.id == "env"
            or isinstance(node.value, ast.Attribute)
            and node.value.attr == "env"
        )
    ]
    assert not violations, f"{module}: cfg reads on lines {violations}"


def build_scene(
    cell: str,
    spec: InsertionSpec,
    *,
    seat_object: bool = False,
    spawn_adr: dict[str, tuple[float, float]] | None = None,
    table_jitter: tuple[float, float] | None = None,
    table_pose_override: list[list[float]] | None = None,
    robot_base_z: float | None = None,
    objects_dir: str | None = None,
    **scene_kwargs: object,
) -> tuple[SimpleNamespace, Graph, InsertionScene, Tick]:
    from dextrah.tasks.insertion_scene import InsertionScene

    env = fake_insertion_env(cell)
    if robot_base_z is not None:
        x, y, _ = env.profile.cfg.robot_base_pos
        env.profile.cfg.robot_base_pos = (x, y, robot_base_z)
    env.cfg.table_pose_override = table_pose_override
    if table_jitter is not None:
        env.cfg.table.max_trans, env.cfg.table.max_z_rotation = table_jitter
    adr_table = env.cfg.adr_custom_cfg_dict
    adr_table["scene_spawn_offsets"] = (
        scene_spawn_adr_table(spec) if spawn_adr is None else spawn_adr
    )
    with build("insertion", profile=env.profile, info=Info(N, "cpu")) as graph:
        tick = Tick()
        curriculum = Curriculum(
            env,
            tick=tick,
            adr_custom_cfg_dict=adr_table,
            num_adr_increments=50,
            static_params_dict={**env.cfg.static_params_dict, "test": {"mean_success": 0.0}},
            log_linear_paths=(),
        )
        curriculum.mean_success.connect(curriculum.static.mean_success)
        scene = InsertionScene(
            env,
            spec=spec,
            tick=tick,
            adr=curriculum.adr,
            reset_robots_on_first_only=False,
            joint_rand_lower=None,
            joint_rand_upper=None,
            ground_visible=True,
            world_yaml_name=WORLDS[cell],
            table_usd=TABLES[cell],
            table_max_trans=env.cfg.table.max_trans,
            table_max_z_rotation=env.cfg.table.max_z_rotation,
            declared_table_pose=declared_table_pose(env.cfg),
            **scene_setup(env.cfg, objects_dir=objects_dir),
            seat_object=seat_object,
            **scene_kwargs,
        )
    return env, graph, scene, tick


@pytest.mark.parametrize("cell,index", [("ka", 0), ("rs", 1)], ids=CELLS)
def test_insertion_rig_matches_lift_scene_configs_and_wiring(cell: str, index: int) -> None:
    from dextrah.tasks.insertion_scene import InsertionScene
    from dextrah.tasks.lift import LiftScene, PrimitiveSpawnFrame

    env = fake_insertion_env(cell)
    spec = SPECS[index]
    env.cfg.adr_custom_cfg_dict["scene_spawn_offsets"] = scene_spawn_adr_table(spec)
    graphs = []
    for scene_type in (InsertionScene, LiftScene):
        with build("rig", profile=env.profile, info=Info(N, "cpu")) as graph:
            tick = Tick()
            curriculum = Curriculum(
                env,
                tick=tick,
                adr_custom_cfg_dict=env.cfg.adr_custom_cfg_dict,
                num_adr_increments=50,
                static_params_dict={**env.cfg.static_params_dict, "test": {"mean_success": 0.0}},
                log_linear_paths=(),
            )
            curriculum.mean_success.connect(curriculum.static.mean_success)
            if scene_type is InsertionScene:
                object_args = dict(spec=spec)
            else:
                object_args = dict(
                    use_mesh_objects=False,
                    object_scale_min=0.8,
                    object_scale_max=1.2,
                    primitive_spawn=PrimitiveSpawnFrame(
                        x_center=0.5,
                        y_center=0.1,
                        left_right_offset=0.0,
                        spawn_z=0.4,
                        height_above_table=0.1,
                    ),
                    mesh_spawn=None,
                )
            scene_type(
                env,
                tick=tick,
                adr=curriculum.adr,
                reset_robots_on_first_only=env.cfg.reset_robots_on_first_only,
                joint_rand_lower=[-0.1] * len(env.profile.cfg.home_position),
                joint_rand_upper=[0.2] * len(env.profile.cfg.home_position),
                ground_visible=True,
                world_yaml_name=WORLDS[cell],
                table_usd=TABLES[cell],
                table_max_trans=env.cfg.table.max_trans,
                table_max_z_rotation=env.cfg.table.max_z_rotation,
                declared_table_pose=declared_table_pose(env.cfg),
                **scene_setup(env.cfg, objects_dir=None),
                **object_args,
            )
        graphs.append(graph)

    rig_names = ("ground", "lighting", "articulation", "table")
    for name in rig_names:
        insertion, lift = (graph.nodes[name] for graph in graphs)
        assert type(insertion) is type(lift), name
        assert type(insertion.cfg) is type(lift.cfg), name
        assert vars(insertion.cfg) == vars(lift.cfg), name

    def rig_wiring(graph: Graph) -> list[str]:
        # Keep input names as well as sources: swapped noise inputs must fail too.
        lines = []
        in_rig = False
        for line in graph.wiring().splitlines():
            if not line.startswith(" "):
                in_rig = line.split()[0] in rig_names
            if in_rig:
                lines.append(line)
        return lines

    assert rig_wiring(graphs[0]) == rig_wiring(graphs[1])


def attach_insertion_simulator_fakes(
    graph: Graph,
    scene: InsertionScene,
    monkeypatch: pytest.MonkeyPatch,
    *,
    board_scale: float | None = None,
) -> None:
    # Keep the real fixture/mesh lifecycle; only the simulator's storage is fake.
    methods = [(node, node.reset, node.refresh) for node in (scene.board, scene.obj)]
    apply_cpu_boundary(SimpleNamespace(graph=graph), monkeypatch)
    for node, reset, refresh in methods:
        monkeypatch.setattr(node, "reset", reset)
        monkeypatch.setattr(node, "refresh", refresh)
    scene.board._board = InsertionRigidObject()
    if board_scale is None:
        board_scale = scene.board.cfg.board_scale_min
    scene.board._board_scale = torch.full((N, 1), board_scale)
    scene.obj._object = InsertionRigidObject()
    # Scene setup's buffers for the spec's one USD at its homogeneous scale.
    fake_mesh_library(
        scene.obj, torch.ones(N, 1), torch.full((N, 1), scene.obj.cfg.object_scale_min)
    )
    graph.pin(graph.ref("adr_stepper.adr_level"), torch.tensor(0.0))
    graph.pin(graph.ref("table.table_translation"), torch.zeros(N, 3))


def test_insertion_table_translation_refuses_an_unsampled_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dextrah.nodes.scene.table import TableSourceNode, TableSourceNodeCfg

    # The replay seam provides a world pose, without origins or a nominal pose.
    pose = torch.tensor([[1.01, 2.02, 3.03, 0.0, 0.0, 0.0, 1.0]]).repeat(N, 1)
    monkeypatch.setattr(TableSourceNode, "_seed_pose", lambda self: pose)
    with build("table_replay", info=Info(N, "cpu")) as graph:
        table = TableSourceNodeCfg(
            world_yaml_name="kuka_allegro_boxes",
            table_usd="table.usd",
            max_trans=0.0,
            max_z_rotation=0.0,
        ).make(SimpleNamespace(num_envs=N, device="cpu", physics_backend=PhysicsBackend.PHYSX))
    graph.reset()
    torch.testing.assert_close(table.table_transforms, pose)
    with pytest.raises(GraphError, match="table_translation has no value"):
        _ = table.table_translation
    graph.reset(torch.tensor([1, 3]))
    torch.testing.assert_close(table.table_transforms, pose)
    with pytest.raises(GraphError, match="table_translation has no value"):
        _ = table.table_translation


@pytest.mark.parametrize("cell,index", [("ka", 0), ("rs", 1)], ids=CELLS)
@pytest.mark.parametrize("robot_base_z", [0.0, 0.4])
@pytest.mark.parametrize("seat_object", [False, True], ids=["free", "mated"])
@pytest.mark.parametrize(
    "shift_xyz,follow_table",
    [((0.0, 0.0, 0.0), True), ((0.11, -0.07, 0.09), True), ((0.0, 0.0, 0.0), False)],
    ids=["nominal-following", "shifted-following", "nominal-fixed"],
)
def test_declared_table_pose_matches_insertion_reset(
    cell: str,
    index: int,
    robot_base_z: float,
    seat_object: bool,
    shift_xyz: tuple[float, float, float],
    follow_table: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dextrah.assets.tree_paths import SCENE_OBJECTS_TREE
    from dextrah.nodes.scene import cloning
    from dextrah.nodes.scene.table import nominal_table_transform
    from tests.conftest import bind_library_trees, stand_in_pin

    bind_library_trees({SCENE_OBJECTS_TREE: stand_in_pin(SCENE_OBJECTS_TREE)}, "mocked table spawn")
    spec = SPECS[index]
    # The table rises with the robot base; fixture and free-spawn poses are env-frame facts.
    spec = replace(
        spec,
        fixture=replace(
            spec.fixture,
            position_m=(*spec.fixture.position_m[:2], spec.fixture.position_m[2] + robot_base_z),
            follow_table_translation=follow_table,
        ),
        object=replace(
            spec.object,
            spawn_position_m=(
                *spec.object.spawn_position_m[:2],
                spec.object.spawn_position_m[2] + robot_base_z,
            ),
            follow_table_translation=follow_table and not seat_object,
        ),
    )
    nominal = (-0.5725, 0.088, 0.235) if cell == "ka" else (0.585, 0.0, 0.215)
    shift = torch.tensor(shift_xyz)
    declared = torch.tensor(nominal) + torch.tensor([0.0, 0.0, robot_base_z]) + shift
    # Use the same declaration as the deploy plan; keep literal pose oracles below.
    row = nominal_table_transform(WORLDS[cell], robot_base_z)[0]
    row[:3] = [value + delta for value, delta in zip(row[:3], shift_xyz, strict=True)]
    env, graph, scene, tick = build_scene(
        cell,
        spec,
        seat_object=seat_object,
        table_jitter=(0.0, 0.0),
        table_pose_override=[row],
        robot_base_z=robot_base_z,
    )
    env.scene.cloner_cfg = SimpleNamespace(clone_template="/World/envs/env_{}")
    table_reset = scene.table.reset
    attach_insertion_simulator_fakes(graph, scene, monkeypatch)
    graph.unpin(graph.ref("table.table_translation"))
    monkeypatch.setattr(scene.table, "reset", table_reset)

    # Keep YAML loading, declared-pose selection, pose writes and follower resets real.
    class TableAssetCfg(SimpleNamespace):
        InitialStateCfg = SimpleNamespace

    table_storage = InsertionRigidObject()

    def create_table(cfg: TableAssetCfg) -> InsertionRigidObject:
        assert cfg.init_state.pos == pytest.approx(declared.tolist())
        return table_storage

    fake_sim = ModuleType("isaaclab.sim")
    fake_sim.UsdFileCfg = SimpleNamespace
    fake_assets = ModuleType("isaaclab.assets")
    fake_assets.RigidObjectCfg = TableAssetCfg
    fake_assets.RigidObject = create_table
    fake_isaaclab = ModuleType("isaaclab")
    fake_isaaclab.sim, fake_isaaclab.assets = fake_sim, fake_assets
    with monkeypatch.context() as assets:
        assets.setitem(sys.modules, "isaaclab", fake_isaaclab)
        assets.setitem(sys.modules, "isaaclab.sim", fake_sim)
        assets.setitem(sys.modules, "isaaclab.assets", fake_assets)
        assets.setattr(
            cloning,
            "resolve_clone_paths",
            lambda *_: ("/World/envs/env_0/table", "/World/envs/env_{}/table"),
        )
        scene.table.setup_scene()
    for ids in (None, torch.tensor([1, 3])):
        graph.reset(ids)
        tick.step()
        torch.testing.assert_close(scene.table.table_translation, shift.repeat(N, 1))
        torch.testing.assert_close(
            scene.table.table_transforms[:, :3], declared + env.scene.env_origins
        )
        torch.testing.assert_close(
            scene.table.table_transforms[:, 3:], torch.tensor(row[3:]).repeat(N, 1)
        )
        expected_board = torch.tensor(spec.fixture.position_m).repeat(N, 1) + shift
        expected_board[:, :2] += scene.spawn_offsets.board_xy_offset
        torch.testing.assert_close(scene.board.board_pos, expected_board)
        if seat_object:
            expected_object = scene.board.seated_object_pos
        else:
            expected_object = torch.tensor(spec.object.spawn_position_m).repeat(N, 1) + shift
            expected_object[:, :2] += scene.spawn_offsets.peg_xy_offset
        torch.testing.assert_close(
            scene.obj.object_root_pos - env.scene.env_origins, expected_object
        )


@pytest.mark.parametrize(
    "world_name,table_top_z",
    [("kuka_allegro_boxes", KA_TABLE_TOP_Z), ("rizon4s_sharpa_boxes", RS_TABLE_TOP_Z)],
    ids=CELLS,
)
def test_table_top_z_is_the_fabric_world(world_name: str, table_top_z: float) -> None:
    """The insertion specs' board and spawn heights sit on the fabric world's table top."""
    table_pos, table_size = load_fabric_table_geometry(world_name)
    assert table_top_z == pytest.approx(table_pos[2] + table_size[2] / 2)


@pytest.mark.parametrize("cell,index", [("ka", 0), ("rs", 1)], ids=CELLS)
def test_insertion_scene_consumes_scene_fields_and_spawns_both_cells(
    cell: str,
    index: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = SPECS[index]
    env, graph, scene, tick = build_scene(cell, spec)
    attach_insertion_simulator_fakes(graph, scene, monkeypatch)
    shift = torch.tensor([[0.01, -0.02, 0.03]]).repeat(N, 1)
    graph.pin(graph.ref("table.table_translation"), shift)
    graph.reset()
    names = list(graph.nodes)
    assert names[-7:] == [
        "ground",
        "lighting",
        "articulation",
        "table",
        "spawn_offsets",
        "board",
        "obj",
    ]
    board, obj, offsets = scene.board.cfg, scene.obj.cfg, scene.spawn_offsets.cfg
    assert board.usd_path == spec.fixture.usd_path
    assert board.board_pos == spec.fixture.position_m
    assert board.board_rot == spec.fixture.quat_xyzw
    assert board.board_scale_min == spec.fixture.scale_min
    assert board.board_scale_max == spec.fixture.scale_max
    assert board.collision_enabled == spec.fixture.collision_enabled
    assert board.contact_offset == spec.fixture.contact_offset
    assert board.diffuse_tint == spec.fixture.diffuse_tint
    assert board.follow_table_translation == spec.fixture.follow_table_translation
    assert board.seat_pos_local == spec.relation.object_position_in_fixture_m
    assert board.seat_quat_local == spec.relation.object_quat_in_fixture_xyzw
    assert board.insertion_axis_local == spec.relation.insertion_axis_local
    assert obj.spawn_frame.spawn_pos == spec.object.spawn_position_m
    assert obj.spawn_frame.base_quat == spec.object.spawn_quat_xyzw
    assert obj.spawn_frame.follow_table_translation == spec.object.follow_table_translation
    assert obj.object_scale_min == spec.object.scale_min
    assert obj.object_scale_max == spec.object.scale_max
    for name, value in asdict(spec.object.physics).items():
        assert getattr(obj, "object_contact_offset" if name == "contact_offset" else name) == value
    assert offsets.peg_nominal_xy == spec.object.spawn_position_m[:2]
    assert offsets.board_nominal_xy == spec.fixture.position_m[:2]
    assert offsets.peg_footprint_xy_size == spec.object.footprint_xy_m
    assert offsets.board_footprint_xy_size == spec.fixture.footprint_xy_m
    assert offsets.rejection_sampling_max_tries == spec.spawn.rejection_sampling_max_tries
    assert offsets.rejection_sampling_padding == spec.spawn.rejection_sampling_padding
    assert scene.table.cfg.world_yaml_name == WORLDS[cell]
    assert scene.table.cfg.table_usd == TABLES[cell]
    peg_expected = torch.tensor(spec.object.spawn_position_m).repeat(N, 1)
    peg_expected[:, :2] += scene.spawn_offsets.peg_xy_offset
    board_expected = torch.tensor(spec.fixture.position_m).repeat(N, 1)
    board_expected[:, :2] += scene.spawn_offsets.board_xy_offset
    if spec.object.follow_table_translation:
        peg_expected += shift
    if spec.fixture.follow_table_translation:
        board_expected += shift
    tick.step()
    torch.testing.assert_close(scene.obj.object_root_pos - env.scene.env_origins, peg_expected)
    torch.testing.assert_close(scene.board.board_pos, board_expected)
    torch.testing.assert_close(
        scene.obj.object_root_quat, torch.tensor(spec.object.spawn_quat_xyzw).repeat(N, 1)
    )
    torch.testing.assert_close(scene.obj.object_root_vel, torch.zeros(N, 6))
    torch.testing.assert_close(scene.obj.object_mass, torch.full((N, 1), 0.2))
    for name, follows in (
        ("board", spec.fixture.follow_table_translation),
        ("obj", spec.object.follow_table_translation),
    ):
        assert ("table.table_translation" in graph.reads(name)) == follows


@pytest.mark.parametrize("cell,index", [("ka", 0), ("rs", 1)], ids=CELLS)
@pytest.mark.parametrize("seat_object", [False, True], ids=["free", "mated"])
def test_insertion_rejects_overlap_only_for_free_spawn(
    cell: str,
    index: int,
    seat_object: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = SPECS[index]
    # Coincident, oversized footprints overlap on every draw, so rejection must
    # change a free spawn and must never condition a mated board's placement.
    spec = replace(
        spec,
        fixture=replace(spec.fixture, footprint_xy_m=(2.0, 2.0)),
        object=replace(
            spec.object,
            spawn_position_m=spec.fixture.position_m,
            footprint_xy_m=(2.0, 2.0),
            follow_table_translation=spec.object.follow_table_translation and not seat_object,
        ),
    )
    env, graph, scene, tick = build_scene(cell, spec, seat_object=seat_object)
    attach_insertion_simulator_fakes(graph, scene, monkeypatch)
    initial_boards: list[torch.Tensor] = []
    reset_offsets = scene.spawn_offsets.reset

    def capture_initial_board(env_ids: torch.Tensor | None = None) -> None:
        # Derive the uniform oracle at the sampler boundary: the curriculum's
        # earlier noise draws must not become part of this test's contract.
        n = N if env_ids is None else len(env_ids)
        with torch.random.fork_rng(devices=[]):
            for lo, hi in spec.spawn.peg_initial_range:
                torch.empty(n).uniform_(lo, hi)
            initial_boards.append(
                torch.stack(
                    [torch.empty(n).uniform_(lo, hi) for lo, hi in spec.spawn.board_initial_range],
                    dim=-1,
                )
            )
        reset_offsets(env_ids)

    monkeypatch.setattr(scene.spawn_offsets, "reset", capture_initial_board)
    before_offsets = torch.zeros(N, 2)
    before_positions = torch.zeros(N, 3)
    with torch.random.fork_rng(devices=[]):
        for ids, seed in ((torch.arange(N), 7), (torch.tensor([1, 3]), 19)):
            torch.manual_seed(seed)
            graph.reset(None if len(ids) == N else ids)
            tick.step()
            initial_board = initial_boards[-1]
            offsets = scene.spawn_offsets.board_xy_offset
            if seat_object:
                torch.testing.assert_close(offsets[ids], initial_board, rtol=0, atol=0)
                torch.testing.assert_close(
                    scene.obj.object_root_pos - env.scene.env_origins, scene.board.seated_object_pos
                )
            else:
                assert not torch.equal(offsets[ids], initial_board)
                assert scene.spawn_offsets.rejections_exhausted == len(ids)
            expected_board = torch.tensor(spec.fixture.position_m).repeat(len(ids), 1)
            expected_board[:, :2] += offsets[ids]
            torch.testing.assert_close(scene.board.board_pos[ids], expected_board)
            if len(ids) < N:
                torch.testing.assert_close(offsets[[0, 2]], before_offsets[[0, 2]])
                torch.testing.assert_close(scene.board.board_pos[[0, 2]], before_positions[[0, 2]])
            before_offsets = offsets.clone()
            before_positions = scene.board.board_pos.clone()
    expected_tries = 0 if seat_object else spec.spawn.rejection_sampling_max_tries
    assert scene.spawn_offsets.cfg.rejection_sampling_max_tries == expected_tries


@pytest.mark.parametrize("cell,index", [("ka", 0), ("rs", 1)], ids=CELLS)
@pytest.mark.parametrize("rotate_seat", [False, True], ids=["unrotated-seat", "quarter-turn-seat"])
def test_seat_rotated_synthetic_relation_runs_through_fixture_and_mated_peg(
    cell: str,
    index: int,
    rotate_seat: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = SPECS[index]
    half_sqrt = math.sqrt(0.5)
    spec = replace(
        spec,
        relation=replace(
            PEG93_BOARD571,
            object_position_in_fixture_m=(0.1, 0.2, 0.3),
            insertion_axis_local=(2.0, 0.0, 0.0),
        ),
        fixture=replace(
            spec.fixture, quat_xyzw=(0.0, 0.0, half_sqrt, half_sqrt), scale_min=1.5, scale_max=1.5
        ),
        object=replace(spec.object, follow_table_translation=False),
        # Isolate the rotation math with the whole synthetic seat inside the table.
        spawn=replace(spec.spawn, board_max_range=spec.spawn.board_initial_range),
    )
    if rotate_seat:
        spec = replace(
            spec,
            relation=replace(
                spec.relation, object_quat_in_fixture_xyzw=(0.0, 0.0, half_sqrt, half_sqrt)
            ),
        )
    env, graph, scene, tick = build_scene(cell, spec, seat_object=True)
    attach_insertion_simulator_fakes(graph, scene, monkeypatch)
    graph.reset()
    board_pos = scene.board.board_pos.clone()
    torch.testing.assert_close(
        scene.board.seated_object_pos, board_pos + torch.tensor([-0.3, 0.15, 0.45])
    )
    expected_quat = (0.0, 0.0, 1.0, 0.0) if rotate_seat else (half_sqrt, half_sqrt, 0.0, 0.0)
    torch.testing.assert_close(
        scene.board.seated_object_quat, torch.tensor(expected_quat).repeat(N, 1)
    )
    torch.testing.assert_close(
        scene.board.seated_insertion_axis, torch.tensor([0.0, 1.0, 0.0]).repeat(N, 1)
    )
    # The float composition and the node's torch one, held equal per env on the inputs the
    # node read back (its board pose row and authoring scale row); the literal pins above
    # stay independent of this assertion. Every row differs: the board offsets were drawn.
    assert len({tuple(row) for row in board_pos[:, :2].tolist()}) == N
    composed = [
        seat_in_env_frame(
            spec.relation,
            tuple(board_pos[i].tolist()),
            tuple(scene.board.board_quat[i].tolist()),
            scale=float(scene.board.board_scale[i, 0]),
        )
        for i in range(N)
    ]
    for actual, part in zip(
        (
            scene.board.seated_object_pos,
            scene.board.seated_object_quat,
            scene.board.seated_insertion_axis,
        ),
        range(3),
        strict=True,
    ):
        expected = torch.tensor([row[part] for row in composed], dtype=torch.float32)
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=SEAT_PARITY_ATOL)
    torch.testing.assert_close(
        scene.obj.object_root_pos - env.scene.env_origins, scene.board.seated_object_pos
    )
    torch.testing.assert_close(scene.obj.object_root_quat, scene.board.seated_object_quat)
    reads = graph.reads("obj")
    assert "board.seated_object_pos" in reads
    assert "board.seated_object_quat" in reads
    assert "spawn_offsets.peg_xy_offset" not in reads
    assert "adr.object_spawn_rotation" not in reads
    before = scene.obj.object_root_pos.clone()
    ids = torch.tensor([1, 3])
    graph.reset(ids)
    tick.step()
    torch.testing.assert_close(
        scene.obj.object_root_pos[ids] - env.scene.env_origins[ids],
        scene.board.seated_object_pos[ids],
    )
    assert torch.equal(scene.obj.object_root_pos[[0, 2]], before[[0, 2]])


@pytest.mark.parametrize("cell,index", [("ka", 0), ("rs", 1)], ids=CELLS)
@pytest.mark.parametrize(
    "table_jitter", [(0.0, 0.0), (0.05, math.radians(5.0))], ids=["fixed", "randomized"]
)
def test_insertion_workspace_uses_cell_table_and_spawn_envelope(
    cell: str,
    index: int,
    table_jitter: tuple[float, float],
) -> None:
    spec = SPECS[index]
    if table_jitter[0] > 0.0:
        spec = replace(
            spec,
            fixture=replace(spec.fixture, follow_table_translation=True),
            object=replace(spec.object, follow_table_translation=True),
        )
    env, _, scene, _ = build_scene(cell, spec, table_jitter=table_jitter)
    assert scene.workspace.table_max_trans == env.cfg.table.max_trans
    assert scene.workspace.table_max_z_rotation == env.cfg.table.max_z_rotation
    center, widths = (
        ((-0.575, 0.10), (0.19, 0.70)) if cell == "ka" else ((0.585, 0.0), (0.20, 0.76))
    )
    if table_jitter[0] > 0.0:
        # A following object's free-spawn envelope includes the independent table draw.
        widths = (0.29, 0.80) if cell == "ka" else (0.30, 0.86)
    assert len(scene.workspace.spawn_centers_xy) == 1
    assert scene.workspace.spawn_centers_xy[0] == pytest.approx(center)
    assert scene.workspace.spawn_widths_xy == pytest.approx(widths)
    expected = TableWorkspace.from_world(
        WORLDS[cell],
        table_max_trans=table_jitter[0],
        table_max_z_rotation=table_jitter[1],
        spawn_center_xy=center,
        left_right_offset=0.0,
        active_arms=(0,),
        spawn_widths_xy=widths,
    ).out_of_bounds()
    assert scene.workspace.out_of_bounds() == pytest.approx(expected)
    nominal_floor = 0.22 if cell == "ka" else 0.20
    assert expected["z_min"] == pytest.approx(nominal_floor - table_jitter[0])
    if cell == "ka":
        if table_jitter == (0.0, 0.0):
            bounds = dict(x_min=-0.965, x_max=-0.18, y_min=-0.522, y_max=0.698, z_min=0.22)
        else:
            bounds = dict(
                x_min=-1.0641709089,
                x_max=-0.0808290911,
                y_min=-0.6013868816,
                y_max=0.7773868816,
                z_min=0.17,
            )
        assert expected == pytest.approx(bounds)


@pytest.mark.parametrize("cell,index", [("ka", 0), ("rs", 1)], ids=CELLS)
def test_seat_parity_binds_the_scale_row_and_every_quaternion_term(
    cell: str,
    index: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``seat_in_env_frame`` and ``FixtureSourceNode._publish_seat`` agree per env where
    every input they read varies: one scale row per env across the spec's range, a fixture
    quaternion and a seat quaternion with no zero component (all four product terms
    live) and a relation off every axis. The rotated-seat test's literal pins hold one
    quaternion with two zero components at one scale, which a shared scale row or a
    dropped quaternion term would pass."""
    spec = SPECS[index]
    fixture_q = (0.3, -0.5, 0.4, 0.7)
    seat_q = (-0.2, 0.6, 0.3, 0.5)
    fixture_quat = tuple(c / math.hypot(*fixture_q) for c in fixture_q)
    seat_quat = tuple(c / math.hypot(*seat_q) for c in seat_q)
    # The fixture sits 0.3 m higher than registered so the seat, rotated anywhere at up
    # to twice its 0.088 m relation, stays above the box's floor; the board range is the
    # initial one so the seat envelope stays on the table (the guards are not under test).
    spec = replace(
        spec,
        relation=replace(
            PEG93_BOARD571,
            object_position_in_fixture_m=(0.05, -0.04, 0.06),
            object_quat_in_fixture_xyzw=seat_quat,
            insertion_axis_local=(0.5, -1.0, 2.0),
        ),
        fixture=replace(
            spec.fixture,
            position_m=(*spec.fixture.position_m[:2], spec.fixture.position_m[2] + 0.3),
            quat_xyzw=fixture_quat,
            scale_min=0.5,
            scale_max=2.0,
        ),
        object=replace(spec.object, follow_table_translation=False),
        spawn=replace(spec.spawn, board_max_range=spec.spawn.board_initial_range),
    )
    env, graph, scene, _ = build_scene(cell, spec, seat_object=True)
    attach_insertion_simulator_fakes(graph, scene, monkeypatch)
    # The authoring seam supplies one scale per rigid fixture (the node's own draw is
    # `_sample_scale` over the spec's range at setup_scene, which the fakes replace): one
    # distinct scale per env across that range, as the fixture-node test seeds it.
    scene.board._board_scale = torch.linspace(0.5, 2.0, N).unsqueeze(1)
    graph.reset()
    board_pos = scene.board.board_pos.clone()
    scale = scene.board.board_scale[:, 0]
    assert len(set(scale.tolist())) == N, scale
    assert scale[0] == 0.5 and scale[-1] == 2.0, scale
    assert len({tuple(row) for row in board_pos[:, :2].tolist()}) == N
    torch.testing.assert_close(scene.board.board_quat, torch.tensor(fixture_quat).repeat(N, 1))
    composed = [
        seat_in_env_frame(
            spec.relation,
            tuple(board_pos[i].tolist()),
            tuple(scene.board.board_quat[i].tolist()),
            scale=float(scale[i]),
        )
        for i in range(N)
    ]
    for actual, part in zip(
        (
            scene.board.seated_object_pos,
            scene.board.seated_object_quat,
            scene.board.seated_insertion_axis,
        ),
        range(3),
        strict=True,
    ):
        expected = torch.tensor([row[part] for row in composed], dtype=torch.float32)
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=SEAT_PARITY_ATOL)
    # The mated object takes that seat, so the parity reaches the object's start too.
    torch.testing.assert_close(
        scene.obj.object_root_pos - env.scene.env_origins, scene.board.seated_object_pos
    )


@pytest.mark.parametrize("cell,index", [("ka", 0), ("rs", 1)], ids=CELLS)
@pytest.mark.parametrize("axis", [0, 1], ids=["x", "y"])
@pytest.mark.parametrize("side", [-1.0, 1.0], ids=["lower", "upper"])
@pytest.mark.parametrize("declared", [False, True], ids=["jittered-table", "declared-table"])
def test_insertion_workspace_contains_following_free_spawn_at_outer_range(
    cell: str,
    index: int,
    axis: int,
    side: float,
    declared: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dextrah.nodes.scene.table import nominal_table_transform

    spec = SPECS[index]
    spec = replace(
        spec,
        fixture=replace(spec.fixture, follow_table_translation=True),
        object=replace(spec.object, follow_table_translation=True),
        spawn=replace(spec.spawn, peg_max_range=((-1.0, 1.0), (-1.0, 1.0))),
    )
    # The table's draw reaches the object either way: sampled jitter inside ±0.05, or a
    # declared pose 0.049 off the nominal, which the table node publishes as its translation.
    table_offset = torch.zeros(N, 3)
    table_offset[:, axis] = side * 0.049
    if declared:
        row = nominal_table_transform(WORLDS[cell], 0.0)[0]
        row[axis] += side * 0.049
        env, graph, scene, _ = build_scene(
            cell, spec, table_jitter=(0.0, 0.0), table_pose_override=[row]
        )
    else:
        env, graph, scene, _ = build_scene(cell, spec, table_jitter=(0.05, 0.0))
    attach_insertion_simulator_fakes(graph, scene, monkeypatch)
    # Both draws lie strictly inside their ranges; the object extends past the table.
    peg_offset = torch.zeros(N, 2)
    peg_offset[:, axis] = side * 0.999
    graph.pin(graph.ref("spawn_offsets.peg_xy_offset"), peg_offset)
    graph.pin(graph.ref("table.table_translation"), table_offset)
    graph.reset()
    position = scene.obj.object_root_pos - env.scene.env_origins
    expected = torch.tensor(spec.object.spawn_position_m).repeat(N, 1) + table_offset
    expected[:, :2] += peg_offset
    torch.testing.assert_close(position, expected)
    box = scene.workspace.out_of_bounds()
    for coordinate, name in enumerate(("x", "y")):
        assert torch.all(position[:, coordinate] > box[f"{name}_min"]), (position, box)
        assert torch.all(position[:, coordinate] < box[f"{name}_max"]), (position, box)


@pytest.mark.parametrize("cell,index", [("ka", 0), ("rs", 1)], ids=CELLS)
def test_insertion_workspace_widens_following_free_spawn_by_declared_table_delta(
    cell: str,
    index: int,
) -> None:
    from dextrah.nodes.scene.table import nominal_table_transform

    spec = SPECS[index]
    following = replace(
        spec,
        fixture=replace(spec.fixture, follow_table_translation=True),
        object=replace(spec.object, follow_table_translation=True),
    )
    nominal = nominal_table_transform(WORLDS[cell], 0.0)[0]
    base = build_scene(cell, following, table_jitter=(0.0, 0.0))[2].workspace
    # The plan's own nominal declaration moves nothing: the training box exactly.
    declared_nominal = build_scene(
        cell, following, table_jitter=(0.0, 0.0), table_pose_override=[list(nominal)]
    )[2].workspace
    assert declared_nominal.spawn_widths_xy == base.spawn_widths_xy
    assert declared_nominal.spawn_centers_xy == base.spawn_centers_xy
    assert declared_nominal.table_center == pytest.approx(base.table_center)
    # A calibrated shift carries a following object with it: |delta| per axis on both sides
    # of the spawn box, the spawn centre and the yaw slack untouched — and the published
    # workspace is at the declared table (its table term moved), the box the task reads.
    shifted = list(nominal)
    shifted[0] += 0.04
    shifted[1] -= 0.02
    declared_shift = build_scene(
        cell, following, table_jitter=(0.0, 0.0), table_pose_override=[shifted]
    )[2].workspace
    assert declared_shift.spawn_widths_xy == pytest.approx(
        (base.spawn_widths_xy[0] + 0.08, base.spawn_widths_xy[1] + 0.04)
    )
    assert declared_shift.spawn_centers_xy == base.spawn_centers_xy
    assert declared_shift.table_max_trans == 0.0
    assert declared_shift.table_center == pytest.approx(
        (base.table_center[0] + 0.04, base.table_center[1] - 0.02, base.table_center[2])
    )
    assert declared_shift.table_rotation_xyzw == pytest.approx(tuple(shifted[3:]))
    # A mated object does not spawn free: its unused free-spawn box is the training hull.
    mated = replace(following, object=replace(following.object, follow_table_translation=False))
    declared_mated = build_scene(
        cell, mated, seat_object=True, table_jitter=(0.0, 0.0), table_pose_override=[shifted]
    )[2].workspace
    assert declared_mated.spawn_widths_xy == base.spawn_widths_xy


@pytest.mark.parametrize("cell,index", [("ka", 0), ("rs", 1)], ids=CELLS)
@pytest.mark.parametrize("seat_object", [False, True], ids=["free", "mated"])
@pytest.mark.parametrize("dz", [-0.04, 0.04], ids=["table-declared-lower", "table-declared-higher"])
@pytest.mark.parametrize(
    "clearance", [0.03, -0.01], ids=["start-above-the-floor", "start-under-it"]
)
def test_insertion_declared_table_z_delta_moves_the_floor_with_the_body(
    cell: str,
    index: int,
    seat_object: bool,
    dz: float,
    clearance: float,
) -> None:
    from dextrah.nodes.scene.table import nominal_table_transform

    spec = SPECS[index]
    # The box the task reads puts its floor under the declared table
    # (TableWorkspace.at_declared_pose moves the centre's z) and a following body rides the
    # same shift, so a declared z delta changes no verdict: the start under test — the seat
    # (a relation at the fixture's origin) in the mated build, the free spawn in the free
    # one, the other start at its registered height — builds 0.03 above the nominal floor
    # at the nominal and at ±0.04, and is refused 0.01 under it at all three.
    floor = TableWorkspace.from_world(
        WORLDS[cell],
        table_max_trans=0.0,
        table_max_z_rotation=0.0,
        spawn_center_xy=spec.object.spawn_position_m[:2],
        left_right_offset=0.0,
        active_arms=(0,),
        spawn_widths_xy=(0.0, 0.0),
    ).out_of_bounds()["z_min"]
    spec = replace(
        spec,
        fixture=replace(spec.fixture, follow_table_translation=True),
        object=replace(spec.object, follow_table_translation=not seat_object),
    )
    if seat_object:
        spec = replace(
            spec,
            fixture=replace(
                spec.fixture, position_m=(*spec.fixture.position_m[:2], floor + clearance)
            ),
            relation=replace(spec.relation, object_position_in_fixture_m=(0.0, 0.0, 0.0)),
        )
    else:
        spec = replace(
            spec,
            object=replace(
                spec.object, spawn_position_m=(*spec.object.spawn_position_m[:2], floor + clearance)
            ),
        )
    nominal = nominal_table_transform(WORLDS[cell], 0.0)[0]
    shifted = list(nominal)
    shifted[2] += dz
    start = "seat" if seat_object else "spawn"
    for row in (list(nominal), shifted):
        if clearance > 0.0:
            scene = build_scene(
                cell,
                spec,
                seat_object=seat_object,
                table_jitter=(0.0, 0.0),
                table_pose_override=[row],
            )[2]
            # The block publishes the workspace at the declared table: the task's floor.
            assert scene.workspace.out_of_bounds()["z_min"] == pytest.approx(
                floor + (row[2] - nominal[2])
            )
        else:
            with pytest.raises(ValueError, match=f"z_min: {start} reaches"):
                build_scene(
                    cell,
                    spec,
                    seat_object=seat_object,
                    table_jitter=(0.0, 0.0),
                    table_pose_override=[row],
                )


@pytest.mark.parametrize("cell,index", [("ka", 0), ("rs", 1)], ids=CELLS)
@pytest.mark.parametrize("face", ["x_min", "x_max", "y_min", "y_max"])
@pytest.mark.parametrize("toward", [True, False], ids=["toward-the-face", "away-from-it"])
@pytest.mark.parametrize("seat_object", [True, False], ids=["mated", "free-following"])
def test_insertion_declared_table_delta_binds_the_seat_on_a_spawn_held_face(
    cell: str,
    index: int,
    face: str,
    toward: bool,
    seat_object: bool,
) -> None:
    from dextrah.nodes.scene.table import nominal_table_transform

    spec = SPECS[index]
    sign = -1.0 if face.endswith("min") else 1.0
    axis = 0 if face.startswith("x") else 1
    # The peg's free-spawn box reaches 1 m past the table on this axis, so the box's face
    # under test is the spawn term — which a declared pose leaves at the spec nominal
    # (TableWorkspace.at_declared_pose moves the table term only). The mated build enters
    # it unwidened (its object does not follow the table): a following board carried 0.05
    # toward that fixed face takes a seat 0.01 inside it out of the box; carried away from
    # it, the same seat is accepted. In the free build the object follows too, so the
    # widening (_spawn_reach_xy) carries the face by |delta| as well: the face moves 0.05
    # outward on both sides, the seat stays 0.01 inside it, and both declarations build.
    peg_range = [(0.0, 0.0), (0.0, 0.0)]
    peg_range[axis] = (-1.0, 1.0)
    spec = replace(
        spec,
        fixture=replace(spec.fixture, follow_table_translation=True),
        object=replace(spec.object, follow_table_translation=not seat_object),
        relation=replace(PEG93_BOARD571, object_position_in_fixture_m=(0.0, 0.0, 0.05)),
        spawn=replace(
            spec.spawn,
            peg_initial_range=tuple(peg_range),
            peg_max_range=tuple(peg_range),
            board_initial_range=((0.0, 0.0), (0.0, 0.0)),
            board_max_range=((0.0, 0.0), (0.0, 0.0)),
        ),
    )
    bounds = build_scene(cell, spec, seat_object=seat_object, table_jitter=(0.0, 0.0))[
        2
    ].workspace.out_of_bounds()
    position = list(spec.fixture.position_m)
    position[axis] = bounds[face] - sign * 0.01
    spec = replace(spec, fixture=replace(spec.fixture, position_m=tuple(position)))
    row = nominal_table_transform(WORLDS[cell], 0.0)[0]
    row[axis] += sign * 0.05 if toward else -sign * 0.05
    if seat_object and toward:
        with pytest.raises(ValueError, match=f"{face}: seat reaches"):
            build_scene(
                cell, spec, seat_object=True, table_jitter=(0.0, 0.0), table_pose_override=[row]
            )
        return
    declared = build_scene(
        cell, spec, seat_object=seat_object, table_jitter=(0.0, 0.0), table_pose_override=[row]
    )[2].workspace.out_of_bounds()
    # The spawn-held face stays where the nominal build put it in the mated build (the spawn
    # term is fixed) and moves 0.05 outward in the free build (the widening's |delta|).
    assert declared[face] == pytest.approx(bounds[face] + (0.0 if seat_object else sign * 0.05))


def test_spawn_envelope_unions_initial_and_max_ranges_on_both_axes() -> None:
    # Initial contributes the lower X face and upper Y face; max supplies the others.
    center, widths = spawn_envelope(
        (2.0, -3.0), ((-0.7, 0.1), (-0.1, 0.9)), ((-0.2, 0.4), (-0.6, 0.2))
    )
    assert center == pytest.approx((1.85, -2.85))
    assert widths == pytest.approx((1.1, 1.5))


@pytest.mark.parametrize("cell,index", [("ka", 0), ("rs", 1)], ids=CELLS)
@pytest.mark.parametrize("seat_object", [False, True], ids=["free", "mated"])
@pytest.mark.parametrize("side", [-1.0, 1.0], ids=["upper-left", "lower-right"])
@pytest.mark.parametrize("translation", [0.0, 0.05], ids=["fixed-table", "following-table"])
def test_insertion_refuses_rotated_seat_outside_workspace_over_ranges_and_scales(
    cell: str,
    index: int,
    seat_object: bool,
    side: float,
    translation: float,
) -> None:
    spec = SPECS[index]
    spec = replace(
        spec,
        fixture=replace(
            spec.fixture,
            position_m=(3.0 * side, -3.0 * side, spec.fixture.position_m[2]),
            quat_xyzw=(0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)),
            scale_min=0.5,
            scale_max=2.0,
            follow_table_translation=True,
        ),
        object=replace(spec.object, follow_table_translation=not seat_object),
        relation=replace(PEG93_BOARD571, object_position_in_fixture_m=(0.4, 0.2, 0.05)),
        spawn=replace(
            spec.spawn,
            board_initial_range=((-0.7, 0.1), (-0.1, 0.9)),
            board_max_range=((-0.2, 0.4), (-0.6, 0.2)),
        ),
    )
    with pytest.raises(ValueError, match="seat.*x"):
        build_scene(cell, spec, seat_object=seat_object, table_jitter=(translation, 0.0))


@pytest.mark.parametrize(
    "position,quat_xyzw,expected",
    [
        ((0.0, 0.0, -0.1), (0.0, 0.0, 0.0, 1.0), (0.4, 0.55)),
        ((0.2, 0.0, 0.0), (0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5)), (0.2, 0.5)),
        ((0.2, 0.0, 0.0), (0.0, -math.sqrt(0.5), 0.0, math.sqrt(0.5)), (0.7, 1.0)),
    ],
    ids=["negative-local-z", "local-x-rotated-down", "local-x-rotated-up"],
)
def test_spec_seat_z_range_rotates_relation_before_scaling(
    position: tuple[float, float, float],
    quat_xyzw: tuple[float, float, float, float],
    expected: tuple[float, float],
) -> None:
    from dextrah.program.specs.insertion import seat_z_range

    spec = replace(
        SPECS[0],
        fixture=replace(
            SPECS[0].fixture,
            position_m=(-0.6, 0.2, 0.6),
            quat_xyzw=quat_xyzw,
            scale_min=0.5,
            scale_max=2.0,
        ),
        relation=replace(PEG93_BOARD571, object_position_in_fixture_m=position),
    )
    assert seat_z_range(spec) == pytest.approx(expected)


def test_spec_seat_envelope_rotates_and_scales_the_relation_over_both_board_ranges() -> None:
    from dextrah.program.specs.insertion import seat_envelope

    spec = SPECS[0]
    spec = replace(
        spec,
        fixture=replace(
            spec.fixture,
            position_m=(2.0, -3.0, 1.0),
            quat_xyzw=(0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)),
            scale_min=0.5,
            scale_max=2.0,
        ),
        relation=replace(PEG93_BOARD571, object_position_in_fixture_m=(0.4, 0.2, 0.05)),
        spawn=replace(
            spec.spawn,
            board_initial_range=((-0.7, 0.1), (-0.1, 0.9)),
            board_max_range=((-0.2, 0.4), (-0.6, 0.2)),
        ),
    )
    center, widths = seat_envelope(spec)
    # The rotated scale sweep adds x [-.4, -.1] and y [.2, .8] to the board box.
    assert center == pytest.approx((1.6, -2.35))
    assert widths == pytest.approx((1.4, 2.1))


@pytest.mark.parametrize("cell,index", [("ka", 0), ("rs", 1)], ids=CELLS)
@pytest.mark.parametrize("face", ["x_min", "x_max", "y_min", "y_max"])
@pytest.mark.parametrize(
    "translation,declared_same,declared_other,clearance,accepted",
    [
        (0.0, 0.0, 0.0, 0.0, False),
        (0.05, 0.0, 0.0, 0.01, False),
        (0.05, 0.0, 0.0, 0.06, True),
        (0.0, 0.05, 0.0, 0.01, True),
        (0.0, 0.0, 0.05, 0.01, True),
        (0.03, 0.03, 0.0, 0.05, True),
        (0.03, 0.05, 0.0, 0.02, False),
    ],
    ids=[
        "on-bound",
        "jitter-crosses-bound",
        "inside",
        "declared-delta-toward-the-face-moves-the-box-too",
        "declared-delta-on-the-other-axis",
        "jitter-under-clearance-with-a-declared-delta",
        "jitter-over-clearance-with-a-declared-delta",
    ],
)
def test_insertion_seat_containment_checks_each_face_and_table_translation(
    cell: str,
    index: int,
    face: str,
    translation: float,
    declared_same: float,
    declared_other: float,
    clearance: float,
    accepted: bool,
) -> None:
    from dextrah.nodes.scene.table import nominal_table_transform

    spec = SPECS[index]
    # Exact boundary equality uses the workspace's arithmetic, not rounded literals.
    bounds = TableWorkspace.from_world(
        WORLDS[cell],
        table_max_trans=translation,
        table_max_z_rotation=0.0,
        spawn_center_xy=spec.object.spawn_position_m[:2],
        left_right_offset=0.0,
        active_arms=(0,),
        spawn_widths_xy=(0.0, 0.0),
    ).out_of_bounds()
    sign = -1.0 if face.endswith("min") else 1.0
    axis = 0 if face.startswith("x") else 1
    position = list(spec.fixture.position_m)
    position[axis] = bounds[face] - sign * clearance
    spec = replace(
        spec,
        fixture=replace(spec.fixture, position_m=tuple(position), follow_table_translation=True),
        object=replace(spec.object, follow_table_translation=False),
        relation=replace(PEG93_BOARD571, object_position_in_fixture_m=(0.0, 0.0, 0.05)),
        spawn=replace(
            spec.spawn,
            board_initial_range=((0.0, 0.0), (0.0, 0.0)),
            board_max_range=((0.0, 0.0), (0.0, 0.0)),
        ),
    )
    # A declared table pose off the nominal carries a following board by its delta, per
    # axis, toward the face under test (the same axis) or along the other one. These faces
    # are the table's, and the box the task reads moves its table term with the declared
    # pose (TableWorkspace.at_declared_pose), so the delta changes no verdict here: only
    # the sampled jitter, which the following board rides inside a box fixed at the
    # table's worst case, decides against the clearance.
    row = nominal_table_transform(WORLDS[cell], 0.0)[0]
    row[axis] += sign * declared_same
    row[1 - axis] += declared_other
    declared = [row] if declared_same or declared_other else None
    if accepted:
        build_scene(
            cell,
            spec,
            seat_object=True,
            table_jitter=(translation, 0.0),
            table_pose_override=declared,
        )
    else:
        with pytest.raises(ValueError, match=f"{face}: seat reaches"):
            build_scene(
                cell,
                spec,
                seat_object=True,
                table_jitter=(translation, 0.0),
                table_pose_override=declared,
            )


@pytest.mark.parametrize("cell,index", [("ka", 0), ("rs", 1)], ids=CELLS)
@pytest.mark.parametrize("robot_base_z", [0.0, 0.4])
@pytest.mark.parametrize("seat_object", [False, True], ids=["free", "mated"])
def test_insertion_refuses_recessed_seat_below_floor(
    cell: str,
    index: int,
    robot_base_z: float,
    seat_object: bool,
) -> None:
    spec = SPECS[index]
    spec = replace(
        spec,
        fixture=replace(
            spec.fixture,
            position_m=(*spec.fixture.position_m[:2], spec.fixture.position_m[2] + robot_base_z),
        ),
        object=replace(spec.object, follow_table_translation=False),
        relation=replace(spec.relation, object_position_in_fixture_m=(0.0, 0.0, -0.1)),
    )
    with pytest.raises(ValueError, match="z_min: seat reaches"):
        build_scene(
            cell,
            spec,
            seat_object=seat_object,
            table_jitter=(0.0, 0.0),
            robot_base_z=robot_base_z,
        )


@pytest.mark.parametrize("cell,index,nominal_floor", [("ka", 0, 0.22), ("rs", 1, 0.20)], ids=CELLS)
@pytest.mark.parametrize("robot_base_z", [0.0, 0.4])
@pytest.mark.parametrize("translation", [0.0, 0.05], ids=["fixed-table", "following-table"])
@pytest.mark.parametrize(
    "quat_y_sign,lowest_z_offset,scale_at_floor",
    [(1.0, -0.2, 2.0), (-1.0, 0.05, 0.5)],
    ids=["down-max-scale", "up-min-scale"],
)
@pytest.mark.parametrize("clearance", [-0.01, 0.01], ids=["below-floor", "above-floor"])
def test_insertion_seat_floor_uses_rotated_scale_extrema_and_robot_base_frame(
    cell: str,
    index: int,
    nominal_floor: float,
    robot_base_z: float,
    translation: float,
    quat_y_sign: float,
    lowest_z_offset: float,
    scale_at_floor: float,
    clearance: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = SPECS[index]
    # A quarter turn maps local +X onto +/-Z; the lower scale endpoint swaps with its sign.
    spec = replace(
        spec,
        fixture=replace(
            spec.fixture,
            position_m=(
                *spec.fixture.position_m[:2],
                robot_base_z + nominal_floor - lowest_z_offset + clearance,
            ),
            quat_xyzw=(0.0, quat_y_sign * math.sqrt(0.5), 0.0, math.sqrt(0.5)),
            scale_min=0.5,
            scale_max=2.0,
            follow_table_translation=True,
        ),
        object=replace(spec.object, follow_table_translation=False),
        relation=replace(spec.relation, object_position_in_fixture_m=(0.1, 0.0, 0.0)),
        spawn=replace(
            spec.spawn,
            board_initial_range=((0.0, 0.0), (0.0, 0.0)),
            board_max_range=((0.0, 0.0), (0.0, 0.0)),
        ),
    )
    if clearance < 0:
        with pytest.raises(ValueError, match="z_min: seat reaches"):
            build_scene(
                cell,
                spec,
                seat_object=True,
                table_jitter=(translation, 0.0),
                robot_base_z=robot_base_z,
            )
        return

    env, graph, scene, tick = build_scene(
        cell,
        spec,
        seat_object=True,
        table_jitter=(translation, 0.0),
        robot_base_z=robot_base_z,
    )
    attach_insertion_simulator_fakes(graph, scene, monkeypatch, board_scale=scale_at_floor)
    graph.pin(
        graph.ref("table.table_translation"), torch.tensor([[0.0, 0.0, -translation]]).repeat(N, 1)
    )
    floor = nominal_floor - translation
    assert scene.workspace.out_of_bounds()["z_min"] == pytest.approx(floor)
    for ids in (None, torch.tensor([1, 3])):
        graph.reset(ids)
        tick.step()
        actual = scene.obj.object_root_pos - env.scene.env_origins
        actual[:, 2] -= robot_base_z
        torch.testing.assert_close(actual[:, 2], torch.full((N,), floor + clearance))
        assert torch.all(actual[:, 2] > floor)


@pytest.mark.parametrize("cell,index,nominal_floor", [("ka", 0, 0.22), ("rs", 1, 0.20)], ids=CELLS)
@pytest.mark.parametrize("clearance", [-0.005, 0.0, 0.005], ids=["below", "on-bound", "inside"])
def test_insertion_seat_floor_requires_strict_clearance(
    cell: str,
    index: int,
    nominal_floor: float,
    clearance: float,
) -> None:
    spec = SPECS[index]
    # Preserve exact equality at the face instead of rounding the workspace's arithmetic.
    floor = TableWorkspace.from_world(
        WORLDS[cell],
        table_max_trans=0.0,
        table_max_z_rotation=0.0,
        spawn_center_xy=spec.object.spawn_position_m[:2],
        left_right_offset=0.0,
        active_arms=(0,),
        spawn_widths_xy=(0.0, 0.0),
    ).out_of_bounds()["z_min"]
    assert floor == pytest.approx(nominal_floor)
    spec = replace(
        spec,
        fixture=replace(spec.fixture, position_m=(*spec.fixture.position_m[:2], floor + clearance)),
        object=replace(spec.object, follow_table_translation=False),
        relation=replace(spec.relation, object_position_in_fixture_m=(0.0, 0.0, 0.0)),
    )
    if clearance <= 0:
        with pytest.raises(ValueError, match="z_min: seat reaches"):
            build_scene(cell, spec, seat_object=True, table_jitter=(0.0, 0.0))
    else:
        build_scene(cell, spec, seat_object=True, table_jitter=(0.0, 0.0))


@pytest.mark.parametrize("cell,index,nominal_floor", [("ka", 0, 0.22), ("rs", 1, 0.20)], ids=CELLS)
@pytest.mark.parametrize("robot_base_z", [0.0, 0.4])
@pytest.mark.parametrize(
    "follow_table,translation",
    [(False, 0.0), (True, 0.0), (True, 0.05)],
    ids=["fixed-object", "following-fixed-table", "following-jittered-table"],
)
@pytest.mark.parametrize("clearance", [-0.01, 0.01], ids=["below-floor", "above-floor"])
def test_insertion_free_spawn_floor_uses_table_translation_and_robot_base_frame(
    cell: str,
    index: int,
    nominal_floor: float,
    robot_base_z: float,
    follow_table: bool,
    translation: float,
    clearance: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = SPECS[index]
    spec = replace(
        spec,
        fixture=replace(
            spec.fixture,
            position_m=(*spec.fixture.position_m[:2], spec.fixture.position_m[2] + robot_base_z),
            follow_table_translation=True,
        ),
        object=replace(
            spec.object,
            spawn_position_m=(
                *spec.object.spawn_position_m[:2],
                robot_base_z + nominal_floor + clearance,
            ),
            follow_table_translation=follow_table,
        ),
    )
    if clearance < 0:
        with pytest.raises(ValueError, match="z_min: spawn reaches"):
            build_scene(
                cell,
                spec,
                seat_object=False,
                table_jitter=(translation, 0.0),
                robot_base_z=robot_base_z,
            )
        return

    env, graph, scene, tick = build_scene(
        cell,
        spec,
        seat_object=False,
        table_jitter=(translation, 0.0),
        robot_base_z=robot_base_z,
    )
    attach_insertion_simulator_fakes(graph, scene, monkeypatch)
    graph.pin(
        graph.ref("table.table_translation"), torch.tensor([[0.0, 0.0, -translation]]).repeat(N, 1)
    )
    floor = nominal_floor - translation
    assert scene.workspace.out_of_bounds()["z_min"] == pytest.approx(floor)
    for ids in (None, torch.tensor([1, 3])):
        graph.reset(ids)
        tick.step()
        actual = scene.obj.object_root_pos - env.scene.env_origins
        actual[:, 2] -= robot_base_z
        torch.testing.assert_close(actual[:, 2], torch.full((N,), floor + clearance))
        assert torch.all(actual[:, 2] > floor)


@pytest.mark.parametrize("cell,index,nominal_floor", [("ka", 0, 0.22), ("rs", 1, 0.20)], ids=CELLS)
def test_insertion_free_spawn_floor_requires_strict_clearance(
    cell: str,
    index: int,
    nominal_floor: float,
) -> None:
    spec = SPECS[index]
    floor = TableWorkspace.from_world(
        WORLDS[cell],
        table_max_trans=0.0,
        table_max_z_rotation=0.0,
        spawn_center_xy=spec.object.spawn_position_m[:2],
        left_right_offset=0.0,
        active_arms=(0,),
        spawn_widths_xy=(0.0, 0.0),
    ).out_of_bounds()["z_min"]
    assert floor == pytest.approx(nominal_floor)
    spec = replace(
        spec,
        object=replace(
            spec.object,
            spawn_position_m=(*spec.object.spawn_position_m[:2], floor),
            follow_table_translation=False,
        ),
    )
    with pytest.raises(ValueError, match="z_min: spawn reaches"):
        build_scene(cell, spec, seat_object=False, table_jitter=(0.0, 0.0))


@pytest.mark.parametrize("cell,index", [("ka", 0), ("rs", 1)], ids=CELLS)
@pytest.mark.parametrize("translation", [0.0, 0.05], ids=["fixed-table", "following-table"])
@pytest.mark.parametrize("robot_base_z", [0.0, 0.4])
def test_insertion_mated_start_ignores_unused_free_spawn_height(
    cell: str,
    index: int,
    translation: float,
    robot_base_z: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = SPECS[index]
    spec = replace(
        spec,
        fixture=replace(
            spec.fixture,
            position_m=(*spec.fixture.position_m[:2], spec.fixture.position_m[2] + robot_base_z),
            follow_table_translation=True,
        ),
        object=replace(
            spec.object,
            spawn_position_m=(*spec.object.spawn_position_m[:2], -1.0),
            follow_table_translation=False,
        ),
    )
    env, graph, scene, tick = build_scene(
        cell,
        spec,
        seat_object=True,
        table_jitter=(translation, 0.0),
        robot_base_z=robot_base_z,
    )
    attach_insertion_simulator_fakes(graph, scene, monkeypatch)
    graph.pin(
        graph.ref("table.table_translation"), torch.tensor([[0.0, 0.0, -translation]]).repeat(N, 1)
    )
    for ids in (None, torch.tensor([1, 3])):
        graph.reset(ids)
        tick.step()
        actual = scene.obj.object_root_pos - env.scene.env_origins
        torch.testing.assert_close(actual, scene.board.seated_object_pos)
        assert torch.all(actual[:, 2] - robot_base_z > scene.workspace.out_of_bounds()["z_min"])


@pytest.mark.parametrize("cell,index", [("ka", 0), ("rs", 1)], ids=CELLS)
@pytest.mark.parametrize(
    "body,seat_object", [("fixture", False), ("object", False), ("fixture", True)]
)
@pytest.mark.parametrize("axis", [0, 1, 2], ids=["x", "y", "z"])
@pytest.mark.parametrize("robot_base_z", [0.0, 0.4])
def test_insertion_refuses_declared_table_pose_with_a_fixed_body(
    cell: str,
    index: int,
    body: str,
    seat_object: bool,
    axis: int,
    robot_base_z: float,
) -> None:
    from dextrah.nodes.scene.table import nominal_table_transform

    spec = SPECS[index]
    spec = replace(
        spec,
        fixture=replace(spec.fixture, follow_table_translation=body != "fixture"),
        object=replace(spec.object, follow_table_translation=body != "object" and not seat_object),
    )
    row = nominal_table_transform(WORLDS[cell], robot_base_z)[0]
    row[axis] += 0.05
    with pytest.raises(ValueError, match="follow_table_translation") as error:
        build_scene(
            cell,
            spec,
            seat_object=seat_object,
            table_jitter=(0.0, 0.0),
            table_pose_override=[row],
            robot_base_z=robot_base_z,
        )
    assert body in str(error.value).lower()
    assert "declared" in str(error.value)


@pytest.mark.parametrize(
    "value,error_type",
    [
        (False, TypeError),
        (0.5, TypeError),
        ([], ValueError),
        ([[1.0, 2.0, 3.0]], ValueError),
        ([[0.0] * 7, [0.0] * 7], ValueError),
        ([0.0] * 7, ValueError),
    ],
)
def test_insertion_rejects_malformed_declared_table_pose(
    value: object,
    error_type: type[Exception],
) -> None:
    from dextrah.tasks.insertion_scene import InsertionScene

    with pytest.raises(error_type) as error:
        InsertionScene(
            None,
            spec=SPECS[0],
            tick=None,
            adr=None,
            reset_robots_on_first_only=False,
            joint_rand_lower=None,
            joint_rand_upper=None,
            ground_visible=True,
            world_yaml_name=WORLDS["ka"],
            table_usd=TABLES["ka"],
            table_max_trans=0.0,
            table_max_z_rotation=0.0,
            declared_table_pose=value,
            **scene_setup(fake_insertion_env("ka").cfg, objects_dir=None),
        )
    if error_type is ValueError:
        assert repr(value) in str(error.value)


@pytest.mark.parametrize("cell,index", [("ka", 0), ("rs", 1)], ids=CELLS)
@pytest.mark.parametrize("defect", ["wider", "missing", "extra"])
def test_insertion_refuses_spawn_adr_bounds_that_disagree_with_spec(
    cell: str, index: int, defect: str
) -> None:
    spec = SPECS[index]
    spawn_adr = scene_spawn_adr_table(spec)
    if defect == "wider":
        spawn_adr["peg_y_hi"] = (0.025, 2.0)
        parameter = "peg_y_hi"
    elif defect == "missing":
        del spawn_adr["peg_y_hi"]
        parameter = "peg_y_hi"
    elif defect == "extra":
        spawn_adr["peg_y_high"] = (0.025, 2.0)
        parameter = "peg_y_high"
    else:
        raise AssertionError(f"Unknown test defect: {defect}")
    with pytest.raises(ValueError, match=f"scene_spawn_offsets.*{parameter}"):
        build_scene(cell, spec, spawn_adr=spawn_adr)


@pytest.mark.parametrize("cell,spec", list(zip(CELLS, SPECS, strict=True)), ids=CELLS)
def test_insertion_forwards_the_spec_usd_path(cell: str, spec: InsertionSpec) -> None:
    """The spec's flat USD is the mesh source's one object. A mesh library beside it is refused by the source (no insertion cfg declares
    one), and the error names both, so the spec stays the object's one source."""
    assert os.path.basename(spec.object.usd_path) == "peg93.usd"
    _, _, scene, _ = build_scene(cell, spec)
    assert scene.obj.cfg.usd_path == spec.object.usd_path
    with pytest.raises(ValueError, match=r"usd_path=.*peg93\.usd.*objects\.dir='fmb_objects'"):
        build_scene(cell, spec, objects_dir="fmb_objects")


@pytest.mark.parametrize("cell,index", [("ka", 0), ("rs", 1)], ids=CELLS)
def test_insertion_forwards_each_sim_io_to_its_source(cell: str, index: int) -> None:
    from dextrah.nodes.fixture import IsaacFixture
    from dextrah.nodes.scene.articulation import IsaacArticulation
    from dextrah.nodes.scene.mesh_object import IsaacMeshObject
    from dextrah.nodes.scene.table import IsaacTable

    sims = {
        "articulation_io": RecordingArticulationSim(),
        "table_io": RecordingTableSim(),
        "fixture_io": RecordingFixtureSim(),
        "object_io": RecordingMeshObjectSim(),
    }
    _, _, scene, _ = build_scene(cell, SPECS[index], **sims)
    sources = (scene.articulation, scene.table, scene.board, scene.obj)
    assert [source._sim_io for source in sources] == list(sims.values())
    _, _, real, _ = build_scene(cell, SPECS[index])
    defaults = (IsaacArticulation, IsaacTable, IsaacFixture, IsaacMeshObject)
    real_sources = (real.articulation, real.table, real.board, real.obj)
    assert [type(source._sim_io) for source in real_sources] == list(defaults)


@pytest.mark.parametrize("cell,index", [("ka", 0), ("rs", 1)], ids=CELLS)
def test_insertion_forwards_the_point_cloud_keywords(cell: str, index: int) -> None:
    _, graph, scene, _ = build_scene(
        cell, SPECS[index], pointcloud_num_points=64, pointcloud_seed=42
    )
    assert (scene.obj.cfg.pointcloud_num_points, scene.obj.cfg.pointcloud_seed) == (64, 42)
    graph.ref("obj.object_pc_local")
    _, graph, scene, _ = build_scene(cell, SPECS[index])
    assert (scene.obj.cfg.pointcloud_num_points, scene.obj.cfg.pointcloud_seed) == (None, None)
    with pytest.raises(GraphError, match="has no output 'object_pc_local'"):
        graph.ref("obj.object_pc_local")
    with pytest.raises(ValueError, match="pointcloud_seed"):
        build_scene(cell, SPECS[index], pointcloud_num_points=64)


def test_insertion_refuses_table_follow_for_mated_object() -> None:
    with pytest.raises(ValueError, match="follow_table_translation"):
        build_scene("rs", SPECS[1], seat_object=True)


@pytest.mark.parametrize("cell,index", [("ka", 0), ("rs", 1)], ids=CELLS)
@pytest.mark.parametrize(
    "body,seat_object", [("fixture", False), ("object", False), ("fixture", True)]
)
def test_insertion_refuses_translated_table_with_a_fixed_body(
    cell: str,
    index: int,
    body: str,
    seat_object: bool,
) -> None:
    spec = SPECS[index]
    spec = replace(
        spec,
        fixture=replace(spec.fixture, follow_table_translation=body != "fixture"),
        object=replace(spec.object, follow_table_translation=body != "object" and not seat_object),
    )
    with pytest.raises(ValueError, match="follow_table_translation") as error:
        build_scene(cell, spec, seat_object=seat_object, table_jitter=(0.05, 0.0))
    assert body in str(error.value).lower()
    assert "table_max_trans" in str(error.value)


@pytest.mark.parametrize("cell,index", [("ka", 0), ("rs", 1)], ids=CELLS)
@pytest.mark.parametrize(
    "translation,fixture_follows,object_follows,seat_object",
    [(0.0, False, False, False), (0.05, True, True, False), (0.05, True, False, True)],
    ids=["yaw-only", "following-free-object", "following-mated-object"],
)
def test_insertion_accepts_table_translation_when_bodies_follow_directly_or_through_seat(
    cell: str,
    index: int,
    translation: float,
    fixture_follows: bool,
    object_follows: bool,
    seat_object: bool,
) -> None:
    spec = SPECS[index]
    spec = replace(
        spec,
        fixture=replace(spec.fixture, follow_table_translation=fixture_follows),
        object=replace(spec.object, follow_table_translation=object_follows),
    )
    _, graph, scene, _ = build_scene(
        cell, spec, seat_object=seat_object, table_jitter=(translation, math.radians(5.0))
    )
    assert scene.workspace.table_max_trans == translation
    assert ("table.table_translation" in graph.reads("board")) == fixture_follows
    if seat_object:
        assert "board.seated_object_pos" in graph.reads("obj")
    else:
        assert ("table.table_translation" in graph.reads("obj")) == object_follows


@pytest.mark.parametrize("spec", SPECS, ids=CELLS)
@pytest.mark.parametrize("cap", [None, 0.01], ids=["uncapped", "capped"])
def test_spec_optional_penalties_are_off_and_can_be_configured(
    spec: InsertionSpec,
    cap: float | None,
) -> None:
    assert spec.penalty.contact_penalty_scale == 0.0
    assert spec.penalty.receptacle_contact_penalty_scale == 0.0
    assert spec.penalty.fingertip_force_penalty_scale == 0.0
    assert spec.penalty.fingertip_force_penalty_adr_start == 20.0
    assert spec.penalty.fingertip_force_penalty_adr_end == 50.0
    assert spec.penalty.fingertip_force_penalty_max is None
    configured = replace(
        spec,
        penalty=replace(
            spec.penalty,
            contact_penalty_scale=2.0,
            receptacle_contact_penalty_scale=3.0,
            fingertip_force_penalty_scale=4.0,
            fingertip_force_penalty_threshold=5.0,
            fingertip_force_penalty_adr_start=0.0,
            fingertip_force_penalty_adr_end=1.0,
            fingertip_force_penalty_max=cap,
        ),
    )
    assert configured.penalty.contact_penalty_scale == 2.0
    assert configured.penalty.receptacle_contact_penalty_scale == 3.0
    assert configured.penalty.fingertip_force_penalty_scale == 4.0
    assert configured.penalty.fingertip_force_penalty_threshold == 5.0
    assert configured.penalty.fingertip_force_penalty_adr_start == 0.0
    assert configured.penalty.fingertip_force_penalty_adr_end == 1.0
    assert configured.penalty.fingertip_force_penalty_max == cap


@pytest.mark.parametrize("scale", [0.0, 1e-4], ids=["off", "on"])
@pytest.mark.parametrize(
    "field,value",
    [
        ("fingertip_force_penalty_adr_start", -1.0),
        ("fingertip_force_penalty_adr_start", math.nan),
        ("fingertip_force_penalty_adr_start", math.inf),
        ("fingertip_force_penalty_adr_start", True),
        ("fingertip_force_penalty_adr_end", -1.0),
        ("fingertip_force_penalty_adr_end", 20.0),
        ("fingertip_force_penalty_adr_end", 10.0),
        ("fingertip_force_penalty_adr_end", math.nan),
        ("fingertip_force_penalty_adr_end", math.inf),
        ("fingertip_force_penalty_adr_end", True),
        ("fingertip_force_penalty_max", 0.0),
        ("fingertip_force_penalty_max", -0.01),
        ("fingertip_force_penalty_max", math.nan),
        ("fingertip_force_penalty_max", math.inf),
        ("fingertip_force_penalty_max", True),
    ],
)
def test_spec_rejects_invalid_fingertip_penalty_schedule_and_cap(
    scale: float,
    field: str,
    value: float | bool,
) -> None:
    penalty = replace(
        SPECS[0].penalty,
        fingertip_force_penalty_scale=scale,
        fingertip_force_penalty_adr_start=20.0,
        fingertip_force_penalty_adr_end=50.0,
        fingertip_force_penalty_max=None,
    )
    with pytest.raises((TypeError, ValueError), match=field):
        replace(penalty, **{field: value})


@pytest.mark.gpu
def test_insertion_physics_roundtrip() -> None:
    """Kit stays in a child so the CPU suite and the lift replay keep their runtime."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    result = subprocess.run(
        [sys.executable, "-m", "tests.program.test_insertion_scene", "--physics-probe"],
        cwd=REPO_ROOT,
        env={**checkout_env(), "PYTHONUNBUFFERED": "1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=240,
        check=False,
    )
    assert result.returncode == 0, result.stdout
    assert "INSERTION_PHYSICS_OK" in result.stdout, result.stdout


def run_insertion_physics_probe() -> None:
    """Qualify clean-stage rebuilds in one process and reject a dirty-stage build."""
    from isaaclab.app import AppLauncher

    sys.argv = [sys.argv[0]]
    app = AppLauncher(headless=True, device="cuda:0").app
    try:
        import isaaclab.sim as sim_utils
        from isaaclab.scene import InteractiveScene
        from isaaclab.sensors import ContactSensor, ContactSensorCfg
        from isaaclab.sim.utils.stage import get_current_stage
        from pxr import Usd, UsdPhysics

        from dextrah.envs import register_task
        from dextrah.envs.rizon_sharpa.lift.program_env_cfg import (
            DextrahRizonSharpaLiftProgramEnvCfg,
        )
        from dextrah.nodes.scene.cloning import (
            clone_environments,
            filter_scene_collisions,
            prepare_scene_clone_roots,
        )
        from dextrah.nodes.scene.table import nominal_table_transform
        from dextrah.physics.reads import isaaclab_array_to_torch
        from dextrah.robots.base import RobotProfile
        from dextrah.tasks.insertion_scene import InsertionScene
        from dextrah.tasks.nodes.adr import ADRValueProviderNodeCfg
        from tests.program.asset_bindings import bind_probe_assets

        # the RS FMB scene's table, board and peg: the trees that task declares
        register_task(RS_FMB_TASK)
        bind_probe_assets(RS_FMB_TASK)
        cfg = DextrahRizonSharpaLiftProgramEnvCfg()
        cfg.scene.num_envs = N
        cfg.sim.device = "cuda:0"
        cfg.renderer_cfg = cfg.renderer_cfg.default
        cfg.sim.physics = cfg.sim.physics.default
        cfg.objects.spawn_per_env = True
        cfg.table.max_trans = 0.02
        cfg.table.max_z_rotation = math.radians(2.0)
        sim = sim_utils.SimulationContext(cfg.sim)
        scene = InteractiveScene(cfg.scene)
        profile = RobotProfile(cfg.profile_cfg)
        profile.load_urdf()
        env = SimpleNamespace(
            cfg=cfg,
            scene=scene,
            profile=profile,
            num_envs=N,
            device="cuda:0",
            physics_backend=PhysicsBackend.PHYSX,
            sim=sim,
        )
        spec = replace(SPECS[1], object=replace(SPECS[1].object, follow_table_translation=False))
        adr_table = dict(cfg.adr_custom_cfg_dict)
        adr_table["scene_spawn_offsets"] = scene_spawn_adr_table(spec)
        stage = get_current_stage()
        for generation in range(3):
            with build(f"insertion_{generation}", profile=profile, info=Info(N, "cuda:0")) as graph:
                tick = Tick()
                level = external("level", shape=())
                adr = ADRValueProviderNodeCfg(
                    adr_custom_cfg_dict=adr_table, num_adr_increments=50
                ).make(adr_level=level)
                block = InsertionScene(
                    env,
                    spec=spec,
                    tick=tick,
                    adr=adr,
                    reset_robots_on_first_only=False,
                    joint_rand_lower=None,
                    joint_rand_upper=None,
                    ground_visible=True,
                    world_yaml_name=WORLDS["rs"],
                    table_usd=TABLES["rs"],
                    table_max_trans=cfg.table.max_trans,
                    table_max_z_rotation=cfg.table.max_z_rotation,
                    declared_table_pose=declared_table_pose(cfg),
                    **scene_setup(cfg, objects_dir=None),
                    seat_object=True,
                )
            level.set(torch.tensor(0.0, device="cuda:0"))
            if generation == 1:
                with pytest.raises(ValueError, match="/World/ground"):
                    block.ground.setup_scene()
                sim.stop()
                sim_utils.SimulationContext.clear_instance()
                sim_utils.create_new_stage()
                assert get_current_stage() != stage
                stage = get_current_stage()
                sim = sim_utils.SimulationContext(cfg.sim)
                scene = InteractiveScene(cfg.scene)
                env.sim, env.scene = sim, scene
                print(
                    "dirty stage refused /World/ground; Isaac Lab created a fresh stage",
                    flush=True,
                )
                continue
            prepare_scene_clone_roots(scene, N)
            before = [block.ground, block.lighting, block.articulation, block.table]
            after = [block.board, block.obj]
            for node in before:
                node.setup_scene()
            clone_environments(scene, before, N)
            for node in after:
                node.setup_scene()
            filter_scene_collisions(scene, before + after)
            bodies = [
                prim
                for prim in Usd.PrimRange(
                    stage.GetPrimAtPath("/World/envs/env_0/object/grasp_object")
                )
                if prim.HasAPI(UsdPhysics.RigidBodyAPI)
            ]
            assert len(bodies) == 1
            body_path = str(bodies[0].GetPath()).replace("env_0", "env_.*")
            contact = ContactSensor(ContactSensorCfg(prim_path=body_path, update_period=0.0))
            sim.reset()
            graph.reset()
            # One USD on every env: a one-column one-hot and the spec's homogeneous scale.
            assert torch.equal(block.obj.multi_object_idx_onehot, torch.ones(N, 1, device="cuda:0"))
            assert torch.equal(
                block.obj.object_scale,
                torch.full((N, 1), spec.object.scale_min, device="cuda:0"),
            )
            nominal_table = torch.tensor(
                nominal_table_transform(WORLDS["rs"], robot_base_z=profile.cfg.robot_base_pos[2]),
                device="cuda:0",
            )
            torch.testing.assert_close(
                block.table.table_translation,
                block.table.table_transforms[:, :3] - scene.env_origins - nominal_table[:, :3],
                rtol=0,
                atol=2e-6,
            )
            torch.testing.assert_close(
                block.obj.object_root_pos - scene.env_origins,
                block.board.seated_object_pos,
                rtol=0,
                atol=2e-6,
            )
            torch.testing.assert_close(
                block.obj.object_root_quat, block.board.seated_object_quat, rtol=0, atol=2e-6
            )
            # The insertion goal's anchor: the env-frame pose the spawn wrote, the seat.
            assert torch.equal(block.obj.object_reset_pos, block.board.seated_object_pos)
            forces = []
            for _ in range(24):
                sim.step(render=False)
                scene.update(cfg.sim.dt)
                contact.update(cfg.sim.dt, force_recompute=True)
                forces.append(isaaclab_array_to_torch(contact.data.net_normal_forces_w).clone())
            force = torch.stack(forces)
            assert torch.isfinite(force).all()
            assert force.norm(dim=-1).max() > 0.0, "seated peg produced no contact"
            tick.step()
            before_reset = block.obj.object_root_pos.clone()
            reset_pos_before = block.obj.object_reset_pos.clone()
            ids = torch.tensor([1, 3], device="cuda:0")
            graph.reset(ids)
            torch.testing.assert_close(
                block.obj.object_root_pos[ids] - scene.env_origins[ids],
                block.board.seated_object_pos[ids],
                rtol=0,
                atol=2e-6,
            )
            assert torch.equal(block.obj.object_root_pos[[0, 2]], before_reset[[0, 2]])
            # The reset rows' anchor is the seat their spawn wrote; the untouched rows keep
            # theirs (the board re-reads every row's live seat, which may drift by an ulp).
            assert torch.equal(block.obj.object_reset_pos[ids], block.board.seated_object_pos[ids])
            assert torch.equal(block.obj.object_reset_pos[[0, 2]], reset_pos_before[[0, 2]])
            assert get_current_stage() == stage
            print(
                f"insertion build {generation}: seated, contact={force.norm(dim=-1).max().item():.6g}, partial reset passed",
                flush=True,
            )
        print("INSERTION_PHYSICS_OK", flush=True)
    except BaseException:
        # Kit's close can exit successfully, masking a probe exception.
        traceback.print_exc()
        os._exit(1)
    else:
        app.close()


if __name__ == "__main__":
    if sys.argv[1:] != ["--physics-probe"]:
        raise SystemExit("expected --physics-probe")
    run_insertion_physics_probe()
