"""Constructor simulator dependencies preserve source lifecycle order and values."""

import pickle
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from dex_tensors.engine import Graph, GraphError, Node, Tick, build, external

from dextrah.compat.isaaclab_cfg import ArticulationCfg
from dextrah.nodes.contact import ContactSensorSourceNodeCfg
from dextrah.nodes.fixture import FixtureSourceNodeCfg
from dextrah.nodes.scene.adr_stepper import ADRStepperNodeCfg
from dextrah.nodes.scene.articulation import ArticulationSourceNodeCfg
from dextrah.nodes.scene.mesh_object import MeshObjectSourceNodeCfg
from dextrah.nodes.scene.table import TableSourceNodeCfg
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.bases import Info
from dextrah.program.mesh_colliders import AuthoredMeshHull
from dextrah.tasks.observations.geometry import MeshPointDistanceNodeCfg
from tests.program.fakes import (
    N,
    RecordingADRSim,
    RecordingArticulationSim,
    RecordingContactSim,
    RecordingFixtureSim,
    RecordingMeshObjectSim,
    RecordingMeshQuery,
    RecordingTableSim,
    _fake_lift_env,
)

# The real implementations stay on each node; default dependencies must reach
# these exact simulator boundaries, in the same order as the injected recorders.
CASES = {
    "articulation": (
        RecordingArticulationSim,
        {
            "setup": "_ensure_setup",
            "read_sim": "_read_sim",
            "spawn": "_spawn",
            "set_joint_targets": "_write_joint_targets",
        },
    ),
    "object": (
        RecordingMeshObjectSim,
        {
            "setup": "_ensure_setup",
            "spawn": "_spawn",
            "read_sim": "_read_sim",
            "apply_wrench": "_write_wrench",
        },
    ),
    "table": (RecordingTableSim, {"seed_pose": "_seed_pose"}),
    "adr": (RecordingADRSim, {"setup": "_ensure_setup"}),
    "fixture": (
        RecordingFixtureSim,
        {
            "write_pose": "_write_pose",
            "read_sim": "_read_sim",
        },
    ),
    "contact": (RecordingContactSim, {"read_sim": "_read_channels"}),
    "query": (RecordingMeshQuery, {"query": "_query"}),
}


def _source(kind: str, **dependencies) -> tuple[Graph, Node]:
    env = SimpleNamespace(cfg=SimpleNamespace(), device="cpu", physics_backend=PhysicsBackend.PHYSX)
    profile = SimpleNamespace(cfg=SimpleNamespace(robot_base_pos=(0.0, 0.0, 0.5)))
    with build("source", info=Info(N, "cpu"), profile=profile) as graph:
        tick = Tick()
        noise = external("noise", shape=())
        if kind == "articulation":
            node = ArticulationSourceNodeCfg(
                reset_robots_on_first_only=False,
                robot_cfg=ArticulationCfg(prim_path="/World/envs/env_.*/Robot"),
            ).make(
                env,
                spawn_pos_noise=noise,
                spawn_vel_noise=noise,
                refresh_on=tick.tick,
                **dependencies,
            )
        elif kind == "object":
            node = MeshObjectSourceNodeCfg(
                x_center=-0.6,
                y_center=0.1,
                height_above_table=0.4,
                left_right_offset=0.0,
                usd_subprim_path="",
                spawn_objects_per_env=False,
                newton_collider=AuthoredMeshHull(),
            ).make(
                env,
                spawn_x_width=noise,
                spawn_y_width=noise,
                spawn_rotation=noise,
                refresh_on=tick.tick,
                **dependencies,
            )
        elif kind == "table":
            node = TableSourceNodeCfg(
                world_yaml_name="kuka_allegro_table",
                table_usd="table.usd",
                max_trans=0.0,
                max_z_rotation=0.0,
            ).make(env, **dependencies)
        elif kind == "adr":
            # the gate off: the recorder replaces the ADR, not the success-rate stepper
            node = ADRStepperNodeCfg(
                adr_cfg_dict={"num_increments": 50},
                adr_custom_cfg_dict={},
                starting_adr_increments=0,
                enable_adr=False,
                enable_adr_advancement=False,
                num_adr_increments=50,
                success_for_adr=0.5,
                min_steps_for_dr_change=0,
            ).make(env, **dependencies)
        elif kind == "fixture":
            node = FixtureSourceNodeCfg(
                entity_name="board",
                board_prim_name="board",
                usd_path="board.usd",
                usd_subprim_path="",
                board_pos=(1.0, 2.0, 3.0),
                board_rot=(0.0, 0.0, 0.0, 1.0),
                board_scale_min=1.0,
                board_scale_max=1.0,
                collision_enabled=True,
                contact_offset=0.005,
                follow_table_translation=True,
                seat_pos_local=(0.0, 0.0, 0.1),
                seat_quat_local=(0.0, 0.0, 0.0, 1.0),
                insertion_axis_local=(0.0, 0.0, 1.0),
            ).make(
                env,
                xy_offset=external("xy", shape=(N, 2)),
                table_translation=external("translation", shape=(N, 3)),
                refresh_on=tick.tick,
                **dependencies,
            )
        elif kind == "contact":
            node = ContactSensorSourceNodeCfg(
                finger_bodies={"index": "index_link"},
                robot_prim_name="Robot",
                manipulated_object_contact_path="/World/envs/env_.*/object/object",
                contact_force_threshold=0.1,
                expected_manipulated_object_filter_count=1,
            ).make(env, refresh_on=tick.tick, **dependencies)
        elif kind == "query":
            node = MeshPointDistanceNodeCfg(max_depth=2.0).make(
                env,
                fk_all_pos=external("fk", shape=(N, 6)),
                object_pos=external("pos", shape=(N, 3)),
                object_quat=external("quat", shape=(N, 4)),
                env_origins=external("origins", shape=(N, 3)),
                object_source=None,
                **dependencies,
            )
        else:
            raise ValueError(kind)
    return graph, node


def _never_simulate(*args, **kwargs) -> None:
    raise AssertionError("an injected dependency must replace the real simulator")


@pytest.mark.parametrize("kind", CASES)
def test_dependency_does_not_change_serialized_node_cfg(kind: str) -> None:
    recorder_type, _ = CASES[kind]
    _, default_node = _source(kind)
    _, playback_node = _source(kind, sim_io=recorder_type())
    assert pickle.dumps(default_node.cfg) == pickle.dumps(playback_node.cfg)
    assert "sim_io" not in vars(playback_node.cfg)


@pytest.mark.parametrize("injected", [False, True], ids=["default", "injected"])
def test_table_without_recorded_translation_leaves_it_unpublished(
    injected: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = RecordingTableSim()
    recorder.translation = None
    _, node = _source("table", **({"sim_io": recorder} if injected else {}))
    if not injected:
        monkeypatch.setattr(node, "_seed_pose", partial(recorder.seed_pose, node))
    monkeypatch.setattr(
        "dextrah.nodes.scene.table.nominal_table_half_extents",
        lambda world: [0.5, 0.6, 0.1],
    )
    node.reset()
    torch.testing.assert_close(node.table_transforms, recorder.pose)
    with pytest.raises(GraphError, match="has no value"):
        _ = node.table_translation


@pytest.mark.parametrize("kind", CASES)
@pytest.mark.parametrize("injected", [False, True], ids=["default", "injected"])
def test_source_lifecycle_and_values(
    kind: str,
    injected: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder_type, real_methods = CASES[kind]
    recorder = recorder_type()
    graph, node = _source(kind, **({"sim_io": recorder} if injected else {}))
    for operation, method in real_methods.items():
        replacement = _never_simulate if injected else partial(getattr(recorder, operation), node)
        monkeypatch.setattr(node, method, replacement)

    rows, kept = torch.tensor([0, 2]), torch.tensor([1, 3])
    if kind == "table":
        # IsaacTable reads the authoring-time translation; playback supplies it.
        node._table_translation_local = recorder.translation
        monkeypatch.setattr(
            "dextrah.nodes.scene.table.nominal_table_half_extents",
            lambda world: [0.5, 0.6, 0.1],
        )
        node.reset(rows)
        node.reset(kept)
        torch.testing.assert_close(node.table_transforms, recorder.pose)
        torch.testing.assert_close(node.table_translation, recorder.translation)
        torch.testing.assert_close(
            node.table_half_extents, torch.tensor([[0.5, 0.6, 0.1]]).repeat(N, 1)
        )
        expected = ["seed_pose", "seed_translation"] if injected else ["seed_pose"]
    elif kind == "query":
        graph.ref("fk").set(torch.arange(N * 6, dtype=torch.float32).reshape(N, 6))
        graph.ref("pos").set(torch.full((N, 3), 10.0))
        graph.ref("quat").set(torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(N, 1))
        graph.ref("origins").set(torch.full((N, 3), 2.0))
        actual = node.dists
        points, transforms = recorder.calls[0][2]
        torch.testing.assert_close(
            points, torch.arange(N * 6, dtype=torch.float32).reshape(N, 2, 3)
        )
        torch.testing.assert_close(
            transforms[:, 0, :3], torch.tensor([[8.0, 8.0, 7.5]]).repeat(N, 1)
        )
        torch.testing.assert_close(actual, points.norm(dim=-1))
        expected = ["query"]
    elif kind == "adr":
        node.reset(rows)
        assert node.adr_level == 7.0
        assert node.num_increments() == 7
        assert node.global_min_increment() == 7
        node.set_num_increments(9)
        assert node.adr_level == 9.0
        assert recorder.level == 9
        expected = ["setup"] * 4
    else:
        if kind == "fixture":
            node._board_scale = recorder.scale
            graph.ref("xy").set(torch.full((N, 2), 0.25))
            graph.ref("translation").set(torch.full((N, 3), 0.5))
        node.reset(rows)
        if kind == "articulation":
            torch.testing.assert_close(node.joint_pos[rows], torch.full((2, 2), 100.0))
            torch.testing.assert_close(node.joint_pos[kept], torch.full((2, 2), 10.0))
            assert torch.count_nonzero(node.measured_joint_torque[rows]) == 0
            torch.testing.assert_close(node.measured_joint_torque[kept], torch.full((2, 2), 30.0))
            assert recorder.calls[2][2][0] is rows
            expected = ["setup", "read_sim", "spawn", "read_sim"]
        elif kind == "object":
            torch.testing.assert_close(node.object_root_pos[rows], torch.full((2, 3), 4.0))
            torch.testing.assert_close(node.object_root_pos[kept], torch.ones(2, 3))
            assert recorder.calls[1][2][0] is rows
            expected = ["setup", "spawn", "read_sim"]
        elif kind == "fixture":
            torch.testing.assert_close(
                node.board_pos[rows], torch.tensor([[1.75, 2.75, 3.5]]).repeat(2, 1)
            )
            torch.testing.assert_close(
                node.board_pos[kept], torch.tensor([[9.0, 8.0, 7.0]]).repeat(2, 1)
            )
            torch.testing.assert_close(node.board_scale, recorder.scale)
            torch.testing.assert_close(
                node.seated_object_pos,
                node.board_pos + recorder.scale * torch.tensor([0.0, 0.0, 0.1]),
            )
            assert recorder.calls[1 if injected else 0][2][1] is rows
            expected = (["seed_scale"] if injected else []) + ["write_pose", "read_sim", "read_sim"]
        elif kind == "contact":
            for channel in node._channels:
                value = getattr(node, channel)
                assert torch.count_nonzero(value[rows]) == 0
                assert torch.all(value[kept] == 6.0)
            expected = ["read_sim", "read_sim"]
        node.refresh()
        if kind == "articulation":
            torch.testing.assert_close(node.joint_pos, torch.full((N, 2), 10.0))
            q, qd = torch.ones(N, 2), torch.full((N, 2), 2.0)
            node.set_joint_targets(q, qd)
            assert recorder.calls[-1][2][0] is q
            assert recorder.calls[-1][2][1] is qd
            node.set_joint_targets(q)
            assert recorder.calls[-1][2][1] is None
            expected += ["set_joint_targets"] * 2
        elif kind == "object":
            torch.testing.assert_close(node.object_root_pos, torch.full((N, 3), 5.0))
            force, torque = torch.ones(N, 3), torch.full((N, 3), 2.0)
            node.apply_wrench(force, torque)
            assert recorder.calls[-1][2][0] is force
            assert recorder.calls[-1][2][1] is torque
            expected += ["apply_wrench"]
        elif kind == "contact":
            assert torch.all(node.contact_force_index == 6.0)
        elif kind == "fixture":
            node.reset(kept)
            torch.testing.assert_close(
                node.board_pos, torch.tensor([[1.75, 2.75, 3.5]]).repeat(N, 1)
            )
            expected += ["write_pose", "read_sim"]

    assert [call[0] for call in recorder.calls] == expected
    assert all(call[1] is node for call in recorder.calls)


@pytest.mark.parametrize("kind", CASES)
@pytest.mark.parametrize("invalid", ["missing", "noncallable", "tuple", "list"])
def test_invalid_dependency_fails_at_construction(kind: str, invalid: str) -> None:
    recorder_type, methods = CASES[kind]
    # Table's translation is independently required even when it returns None.
    required = [*methods, *(["seed_translation"] if kind == "table" else [])]
    if kind == "fixture":
        required.append("seed_scale")
    for missing in required:
        fake = recorder_type()
        if invalid in ("tuple", "list"):
            dependency = (fake, recorder_type()) if invalid == "tuple" else [fake, recorder_type()]
        else:
            members = {name: getattr(fake, name) for name in required if name != missing}
            if invalid == "noncallable":
                members[missing] = 42
            dependency = SimpleNamespace(**members)
        with pytest.raises(TypeError) as failure:
            _source(kind, sim_io=dependency)
        message = str(failure.value)
        assert "sim_io" in message or "dependency" in message
        assert missing in message or (invalid in ("tuple", "list") and "one" in message)


@pytest.mark.parametrize("unused", ["mesh_object", "mesh_query", "camera"])
def test_lift_rejects_a_dependency_without_its_source(unused: str) -> None:
    from dextrah.envs.kuka_allegro.lift.obs_layouts import KA_LIFT_TEACHER
    from dextrah.tasks.lift import LiftSimIO, LiftTask

    env = _fake_lift_env()
    dependency, match = {
        "mesh_object": (RecordingMeshObjectSim(), "(?i)(mesh|object|query|primitive)"),
        "mesh_query": (RecordingMeshQuery(), "(?i)(mesh|object|query|primitive)"),
        "camera": (object(), "declares no cameras but sim_io.camera"),
    }[unused]
    with pytest.raises(ValueError, match=match):
        with build("unused", info=Info(N, "cpu"), profile=env.profile):
            LiftTask(
                env,
                obs=KA_LIFT_TEACHER,
                sim_io=LiftSimIO(**{unused: dependency}),
            )
