"""Mesh spawn geometry and physics, with simulator writes replaced by CPU storage."""

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from dex_tensors.engine import ExternalInput, Graph, build, external

import dextrah.geometry
from dextrah.nodes.scene import mesh_object
from dextrah.nodes.scene.mesh_object import (
    MeshObjectSourceNode,
    MeshObjectSourceNodeCfg,
    MeshSpawnFrame,
)
from dextrah.nodes.scene.object_geometry import object_point_cloud
from dextrah.nodes.scene.primitive_object import (
    PrimitiveObjectSourceNode,
    PrimitiveObjectSourceNodeCfg,
)
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.mesh_colliders import AuthoredMeshHull
from tests.program.fakes import fake_mesh_library
from tests.program.test_fixture_nodes import INFO, FakeRigidObject, N, no_host_sync

if TYPE_CHECKING:
    from pxr import Usd

PEG_PHYSICS = dict(
    object_contact_offset=0.001,
    linear_damping=0.1,
    angular_damping=0.1,
    solver_position_iterations=32,
    solver_velocity_iterations=1,
    stabilization_threshold=0.001,
    max_depenetration_velocity=5.0,
    max_linear_velocity=100.0,
    max_angular_velocity=100.0,
)
# The lift spawn centre (frame None): the four required knobs of either source.
LIFT_CENTRE = dict(x_center=-0.51, y_center=0.12, left_right_offset=0.17, height_above_table=0.14)
# The mesh source's scene setup: per-env spawn under the RTX renderer.
MESH_SETUP = dict(
    spawn_objects_per_env=True, renderer_type="isaac_rtx", newton_collider=AuthoredMeshHull()
)


def lift_cfg(
    cfg_type: type[PrimitiveObjectSourceNodeCfg] | type[MeshObjectSourceNodeCfg], **kwargs
) -> PrimitiveObjectSourceNodeCfg | MeshObjectSourceNodeCfg:
    """A frame-None source cfg spelling the lift centre."""
    if cfg_type is MeshObjectSourceNodeCfg:
        return cfg_type(usd_subprim_path="", **MESH_SETUP, **LIFT_CENTRE, **kwargs)
    return cfg_type(**LIFT_CENTRE, **kwargs)


def frame(*, follow: bool = False, mated: bool = False) -> MeshSpawnFrame:
    return MeshSpawnFrame(
        spawn_pos=(-0.55, -0.1, 0.35),
        base_quat=(1.0, 0.0, 0.0, 0.0),
        follow_table_translation=follow,
        mated_anchor=mated,
    )


def mesh_graph(
    cfg: MeshObjectSourceNodeCfg | PrimitiveObjectSourceNodeCfg,
    *,
    inputs: tuple[str, ...],
    table_from_env: bool = False,
    arms: tuple[int, ...] = (0,),
) -> tuple[
    Graph,
    MeshObjectSourceNode | PrimitiveObjectSourceNode,
    dict[str, ExternalInput],
    FakeRigidObject,
    SimpleNamespace,
]:
    import warp as wp

    origins = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 1.0], [2.0, 3.0, 1.0]])
    env = SimpleNamespace(
        num_envs=N,
        device="cpu",
        physics_backend=PhysicsBackend.PHYSX,
        cfg=SimpleNamespace(),
        scene=SimpleNamespace(env_origins=origins, rigid_objects={}),
    )
    if table_from_env:
        env.table = SimpleNamespace(
            data=SimpleNamespace(root_pos_w=origins + torch.tensor([0.0, 0.0, 0.23]))
        )
    with build("mesh", info=INFO, profile=SimpleNamespace(active_arms=list(arms))) as graph:
        refs = {}
        for name in inputs:
            shape = {
                "xy_offset": (N, 2),
                "table_translation": (N, 3),
                "mated_anchor_pos": (N, 3),
                "mated_anchor_quat": (N, 4),
            }.get(name, ())
            refs[name] = external(name, shape=shape)
        node = cfg.make(env, **refs)
    obj = FakeRigidObject()
    obj.root_view = SimpleNamespace(get_masses=lambda: wp.from_torch(torch.full((N, 1), 0.2)))
    obj.write_root_link_pose_to_sim_index = obj.write_root_pose_to_sim_index
    obj.write_root_com_velocity_to_sim_index = obj.write_root_velocity_to_sim_index
    node._object = obj
    fake_mesh_library(node, torch.ones(N, 1), torch.tensor([[0.8], [1.0], [1.1], [1.2]]))
    prim_name = "reposing_obj" if isinstance(cfg, PrimitiveObjectSourceNodeCfg) else "grasp_object"
    node._object_regex_path = f"/World/envs/env_.*/object/{prim_name}"
    node._object_prim_paths = [[f"/World/envs/env_{i}/object/{prim_name}" for i in range(N)]]
    return graph, node, refs, obj, env


@pytest.mark.parametrize(
    "arms,expected_y",
    [((0,), [0.29] * N), ((1,), [-0.05] * N), ((0, 1), [-0.05, -0.05, 0.29, 0.29])],
)
def test_frame_none_spawns_in_the_lift_envelope_beside_each_arm(
    arms: tuple[int, ...], expected_y: list[float]
) -> None:
    graph, node, refs, obj, env = mesh_graph(
        MeshObjectSourceNodeCfg(usd_subprim_path="", **MESH_SETUP, **LIFT_CENTRE),
        table_from_env=True,
        arms=arms,
        inputs=("spawn_x_width", "spawn_y_width", "spawn_rotation"),
    )
    for name, value in zip(refs, (0.12, 0.2, 0.3), strict=True):
        refs[name].set(torch.tensor(value))
    ids = torch.tensor([1, 3])
    with no_host_sync():
        graph.reset(ids)
    local = node.object_root_pos[ids] - env.scene.env_origins[ids]
    assert (local[:, 0] - -0.51).abs().max() <= 0.12 / 2
    assert (local[:, 1] - torch.tensor(expected_y)[ids]).abs().max() <= 0.2 / 2
    table_z = (env.table.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2])[ids]
    torch.testing.assert_close(local[:, 2], table_z + 0.14)
    torch.testing.assert_close(node._y_center, torch.tensor(expected_y))
    torch.testing.assert_close(obj.data.root_vel_w[ids], torch.zeros(2, 6))


def test_explicit_frame_position_is_the_spawn_position_plus_its_offsets() -> None:
    graph, node, refs, obj, env = mesh_graph(
        MeshObjectSourceNodeCfg(
            usd_subprim_path="", **MESH_SETUP, spawn_frame=frame(follow=True), **PEG_PHYSICS
        ),
        inputs=("xy_offset", "table_translation", "spawn_rotation"),
    )
    xy = torch.tensor([[0.01, 0.02], [0.03, 0.04], [0.05, 0.06], [0.07, 0.08]])
    translation = torch.tensor([[0.02, -0.03, 0.04]]).repeat(N, 1)
    refs["xy_offset"].set(xy)
    refs["table_translation"].set(translation)
    refs["spawn_rotation"].set(torch.tensor(0.2))
    with no_host_sync():
        graph.reset()
    expected_pos = torch.tensor([-0.55, -0.1, 0.35]).repeat(N, 1)
    expected_pos[:, :2] += xy
    expected_pos += translation
    expected_pos += env.scene.env_origins
    assert torch.equal(node.object_root_pos, expected_pos)
    assert torch.equal(obj.data.root_vel_w, torch.zeros(N, 6))


def test_mated_frame_uses_exact_anchor_without_sampling_or_offsets() -> None:
    graph, node, refs, _, env = mesh_graph(
        MeshObjectSourceNodeCfg(
            usd_subprim_path="", **MESH_SETUP, spawn_frame=frame(mated=True), **PEG_PHYSICS
        ),
        inputs=("mated_anchor_pos", "mated_anchor_quat"),
    )
    anchor = torch.arange(N * 3).reshape(N, 3).float() / 10
    quat = torch.tensor([0.0, 1.0, 0.0, 0.0]).repeat(N, 1)
    refs["mated_anchor_pos"].set(anchor)
    refs["mated_anchor_quat"].set(quat)
    before_rng = torch.get_rng_state()
    with no_host_sync():
        graph.reset()
    assert torch.equal(node.object_root_pos, anchor + env.scene.env_origins)
    assert torch.equal(node.object_root_quat, quat)
    assert torch.equal(torch.get_rng_state(), before_rng)


@pytest.mark.parametrize("unused", ["xy_offset", "table_translation", "spawn_rotation"])
def test_mated_frame_refuses_inputs_that_would_be_ignored(unused: str) -> None:
    with pytest.raises(ValueError, match=unused):
        mesh_graph(
            MeshObjectSourceNodeCfg(
                usd_subprim_path="", **MESH_SETUP, spawn_frame=frame(mated=True), **PEG_PHYSICS
            ),
            inputs=("mated_anchor_pos", "mated_anchor_quat", unused),
        )


def test_mated_frame_refuses_table_follow_flag() -> None:
    with pytest.raises(ValueError, match="follow_table_translation"):
        mesh_graph(
            MeshObjectSourceNodeCfg(
                usd_subprim_path="",
                **MESH_SETUP,
                spawn_frame=frame(follow=True, mated=True),
                **PEG_PHYSICS,
            ),
            inputs=("mated_anchor_pos", "mated_anchor_quat"),
        )


def test_explicit_frame_without_orientation_noise_preserves_base_quaternion() -> None:
    graph, node, _, _, env = mesh_graph(
        MeshObjectSourceNodeCfg(
            usd_subprim_path="", **MESH_SETUP, spawn_frame=frame(), **PEG_PHYSICS
        ),
        inputs=(),
    )
    before_rng = torch.get_rng_state()
    with no_host_sync():
        graph.reset()
    assert torch.equal(node.object_root_quat, torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(N, 1))
    assert torch.equal(
        node.object_root_pos, torch.tensor([-0.55, -0.1, 0.35]) + env.scene.env_origins
    )
    assert torch.equal(torch.get_rng_state(), before_rng)


@pytest.mark.parametrize("knob", list(PEG_PHYSICS))
def test_frame_requires_every_physics_knob_at_construction(knob: str) -> None:
    knobs = PEG_PHYSICS | {knob: None}
    with pytest.raises(ValueError, match=knob):
        mesh_graph(
            MeshObjectSourceNodeCfg(
                usd_subprim_path="", **MESH_SETUP, spawn_frame=frame(), **knobs
            ),
            inputs=(),
        )


def test_mesh_source_without_a_subprim_choice_fails_at_construction() -> None:
    with pytest.raises(
        TypeError, match="missing 1 required keyword-only argument: 'usd_subprim_path'"
    ):
        MeshObjectSourceNodeCfg(spawn_frame=frame(), **PEG_PHYSICS, **MESH_SETUP)


@pytest.mark.parametrize(
    "field,value",
    [
        ("spawn_pos", (0.0, 0.0)),
        ("spawn_pos", (0.0, 0.0, 0.0, 0.0)),
        ("base_quat", (0.0, 0.0, 1.0)),
        ("base_quat", (0.0, 0.0, 0.0, 0.0, 1.0)),
        ("base_quat", (1.0, 1.0, 0.0, 0.0)),
        ("base_quat", (0.0, 0.0, 0.0, 0.0)),
    ],
)
def test_frame_refuses_invalid_pose_at_construction(field: str, value: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match=f"MeshSpawnFrame.{field}"):
        invalid_frame = replace(frame(), **{field: value})
        mesh_graph(
            MeshObjectSourceNodeCfg(
                usd_subprim_path="", **MESH_SETUP, spawn_frame=invalid_frame, **PEG_PHYSICS
            ),
            inputs=(),
        )


@pytest.mark.parametrize("cfg_type", [PrimitiveObjectSourceNodeCfg, MeshObjectSourceNodeCfg])
def test_pointcloud_requires_an_explicit_seed(
    cfg_type: type[PrimitiveObjectSourceNodeCfg] | type[MeshObjectSourceNodeCfg],
) -> None:
    with pytest.raises(ValueError, match="pointcloud_seed"):
        mesh_graph(
            lift_cfg(cfg_type, pointcloud_num_points=5),
            table_from_env=True,
            inputs=("spawn_x_width", "spawn_y_width", "spawn_rotation"),
        )


@pytest.mark.parametrize("cfg_type", [PrimitiveObjectSourceNodeCfg, MeshObjectSourceNodeCfg])
def test_unconfigured_local_geometry_adds_no_outputs(
    cfg_type: type[PrimitiveObjectSourceNodeCfg] | type[MeshObjectSourceNodeCfg],
) -> None:
    _, node, _, _, _ = mesh_graph(
        lift_cfg(cfg_type),
        table_from_env=True,
        inputs=("spawn_x_width", "spawn_y_width", "spawn_rotation"),
    )
    assert not hasattr(node, "object_pc_local")
    assert not hasattr(node, "object_keypoint_offsets_local")


@pytest.mark.parametrize(
    "cfg,inputs,missing",
    [
        (
            MeshObjectSourceNodeCfg(usd_subprim_path="", **MESH_SETUP, **LIFT_CENTRE),
            ("spawn_y_width", "spawn_rotation"),
            "spawn_x_width",
        ),
        (
            MeshObjectSourceNodeCfg(
                usd_subprim_path="", **MESH_SETUP, spawn_frame=frame(), **PEG_PHYSICS
            ),
            ("spawn_x_width",),
            "spawn_x_width",
        ),
        (
            MeshObjectSourceNodeCfg(
                usd_subprim_path="", **MESH_SETUP, spawn_frame=frame(follow=True), **PEG_PHYSICS
            ),
            (),
            "table_translation",
        ),
        (
            MeshObjectSourceNodeCfg(
                usd_subprim_path="", **MESH_SETUP, spawn_frame=frame(), **PEG_PHYSICS
            ),
            ("table_translation",),
            "table_translation",
        ),
        (
            MeshObjectSourceNodeCfg(
                usd_subprim_path="", **MESH_SETUP, spawn_frame=frame(mated=True), **PEG_PHYSICS
            ),
            (),
            "mated_anchor",
        ),
    ],
)
def test_spawn_frame_refuses_missing_or_unused_wiring(
    cfg: MeshObjectSourceNodeCfg, inputs: tuple[str, ...], missing: str
) -> None:
    with pytest.raises(ValueError, match=missing):
        mesh_graph(cfg, inputs=inputs)


@pytest.mark.parametrize("per_env", [False, True], ids=["clone_plan", "per_env"])
@pytest.mark.parametrize(
    "physics",
    [
        None,
        PEG_PHYSICS,
        dict(
            object_contact_offset=0.0007,
            linear_damping=0.02,
            angular_damping=0.05,
            solver_position_iterations=24,
            solver_velocity_iterations=4,
            stabilization_threshold=0.0008,
            max_depenetration_velocity=6.0,
            max_linear_velocity=80.0,
            max_angular_velocity=90.0,
        ),
    ],
    ids=["frame_none", "peg_frame", "physics_overrides"],
)
def test_physics_knobs_reach_usd_spawn_in_both_authoring_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    per_env: bool,
    physics: dict[str, float | int] | None,
) -> None:
    import isaaclab.assets as assets
    import isaaclab.sim as sim_utils

    asset_dir = tmp_path / "objects" / "USD" / "peg93"
    asset_dir.mkdir(parents=True)
    (asset_dir / "peg93.usd").touch()
    explicit = physics is not None
    setup = dict(
        objects_dir="objects",
        spawn_objects_per_env=per_env,
        renderer_type="rtx",
        newton_collider=AuthoredMeshHull(),
    )
    cfg = (
        MeshObjectSourceNodeCfg(usd_subprim_path="", **setup, spawn_frame=frame(), **physics)
        if explicit
        else MeshObjectSourceNodeCfg(usd_subprim_path="", **setup, **LIFT_CENTRE)
    )
    inputs = () if explicit else ("spawn_x_width", "spawn_y_width", "spawn_rotation")
    _, node, _, _, env = mesh_graph(cfg, inputs=inputs, table_from_env=not explicit)
    captured = []

    def usd_cfg(**kwargs) -> SimpleNamespace:
        captured.append(kwargs)
        return SimpleNamespace(**kwargs, func=lambda *args: None)

    monkeypatch.setattr(mesh_object, "tree_file", lambda tree, relative: tmp_path / tree / relative)
    monkeypatch.setattr(node, "_ensure_env_wrapper_xform", lambda: None)
    monkeypatch.setattr(sim_utils, "UsdFileCfg", usd_cfg)
    monkeypatch.setattr(assets, "RigidObject", lambda cfg: FakeRigidObject())
    node.setup_scene()
    assert len(captured) == (N if per_env else 1)
    for spawn in captured:
        props = spawn["rigid_props"]
        expected = dict(
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=0,
            stabilization_threshold=0.0025,
            max_depenetration_velocity=1000.0,
        )
        if explicit:
            expected = {
                key: physics[key]
                for key in (
                    "stabilization_threshold",
                    "max_depenetration_velocity",
                    "linear_damping",
                    "angular_damping",
                    "max_linear_velocity",
                    "max_angular_velocity",
                )
            }
            expected["solver_position_iteration_count"] = physics["solver_position_iterations"]
            expected["solver_velocity_iteration_count"] = physics["solver_velocity_iterations"]
            assert spawn["collision_props"].contact_offset == physics["object_contact_offset"]
            assert spawn["collision_props"].rest_offset == 0.0
        else:
            assert spawn.get("collision_props") is None
        for key, value in expected.items():
            assert getattr(props, key) == value
        assert props.kinematic_enabled is False
        assert props.disable_gravity is False
        assert props.sleep_threshold == 0.005
        assert spawn["mass_props"].density == 500.0


@pytest.mark.parametrize("cfg_type", [PrimitiveObjectSourceNodeCfg, MeshObjectSourceNodeCfg])
def test_both_object_sources_publish_local_geometry_once(
    monkeypatch: pytest.MonkeyPatch,
    cfg_type: type[PrimitiveObjectSourceNodeCfg] | type[MeshObjectSourceNodeCfg],
) -> None:
    samples = torch.arange(N * 5 * 3).reshape(N, 5, 3).float() / 100
    calls = []

    def sample(
        num_envs: int, num_points: int, prim_path: str, device: str, seed: int
    ) -> torch.Tensor:
        calls.append((num_envs, num_points, prim_path, device, seed))
        return samples.clone()

    sampler_module = ModuleType("dextrah.geometry.point_cloud")
    sampler_module.sample_object_point_cloud = sample
    monkeypatch.setitem(sys.modules, sampler_module.__name__, sampler_module)
    cfg = lift_cfg(cfg_type, pointcloud_num_points=5, pointcloud_seed=17, keypoint_half_extent=0.15)
    graph, node, refs, _, _ = mesh_graph(
        cfg, table_from_env=True, inputs=("spawn_x_width", "spawn_y_width", "spawn_rotation")
    )
    for ref in refs.values():
        ref.set(torch.tensor(0.0))
    graph.reset()
    points = node.object_pc_local
    corners = node.object_keypoint_offsets_local
    expected_corners = (
        torch.tensor(
            [
                [-1.0, -1.0, -1.0],
                [1.0, -1.0, -1.0],
                [1.0, 1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0],
                [1.0, -1.0, 1.0],
                [1.0, 1.0, 1.0],
                [-1.0, 1.0, 1.0],
            ]
        )
        * 0.15
    )
    assert points.shape == (N, 5, 3)
    # Primitive dimensions already contain the per-env scale; mesh samples omit
    # the root xform scale and need it restored by their source.
    if cfg_type is PrimitiveObjectSourceNodeCfg:
        torch.testing.assert_close(points, samples)
    else:
        torch.testing.assert_close(points, samples * node._object_scale.unsqueeze(-1))
    torch.testing.assert_close(corners, expected_corners.expand(N, -1, -1))
    graph.reset(torch.tensor([1]))
    assert node.object_pc_local is points
    assert node.object_keypoint_offsets_local is corners
    assert calls == [(N, 5, node._object_regex_path, "cpu", 17)]


def test_object_point_cloud_samples_on_the_run_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """The sampler's farthest-point start index comes from a torch generator on the device it
    is handed, and a CPU and a CUDA generator draw different numbers for one seed. The FMB
    teachers the BC stages imitate trained with the cloud sampled on the run device; sampled
    elsewhere, they read other points, in another order, in each pc_obs slot."""
    devices = []

    def sample(
        num_envs: int, num_points: int, prim_path: str, device: str, seed: int
    ) -> torch.Tensor:
        devices.append(device)
        return torch.zeros(num_envs, num_points, 3)

    sampler_module = ModuleType("dextrah.geometry.point_cloud")
    sampler_module.sample_object_point_cloud = sample
    monkeypatch.setitem(sys.modules, sampler_module.__name__, sampler_module)
    cfg = SimpleNamespace(pointcloud_num_points=4, pointcloud_seed=42)

    object_point_cloud(cfg, N, "/World/envs/env_.*/object", "meta")

    assert devices == ["meta"]


@pytest.fixture
def cpu_pointcloud_sampler(monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, "Usd.Stage"]:
    """Real USD geometry and sampler, with only the Kit stage access replaced."""
    import isaaclab.sim as sim_utils
    import omni
    from pxr import Usd

    stage = Usd.Stage.CreateInMemory()
    usd_api = ModuleType("omni.usd")
    usd_api.get_context = lambda: SimpleNamespace(get_stage=lambda: stage)
    monkeypatch.setitem(sys.modules, "omni.usd", usd_api)
    monkeypatch.setattr(omni, "usd", usd_api, raising=False)
    # Load an isolated sampler so the fake Kit context cannot leak to other tests.
    path = Path(dextrah.geometry.__file__).with_name("point_cloud.py")
    spec = importlib.util.spec_from_file_location("dextrah.geometry.point_cloud", path)
    sampler = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, sampler)
    spec.loader.exec_module(sampler)
    monkeypatch.setattr(
        sim_utils,
        "get_all_matching_child_prims",
        lambda path, predicate: [
            prim for prim in Usd.PrimRange(stage.GetPrimAtPath(path)) if predicate(prim)
        ],
    )
    return sampler, stage


@pytest.mark.parametrize("cache_hit", [False, True], ids=["cold", "cached"])
def test_pointcloud_sampling_preserves_rngs(
    monkeypatch: pytest.MonkeyPatch,
    cpu_pointcloud_sampler: tuple[ModuleType, "Usd.Stage"],
    cache_hit: bool,
) -> None:
    from pxr import UsdGeom

    _, stage = cpu_pointcloud_sampler
    for i in range(N):
        root = f"/World/envs/env_{i}/object"
        UsdGeom.Xform.Define(stage, root)
        cube = UsdGeom.Cube.Define(stage, root + "/geometry")
        cube.CreateSizeAttr(0.2)
        cube.AddScaleOp().Set((1.0, 2.0, 3.0))

    # Model two default CUDA generators through their public RNG-state API.
    # Sampling stays real and CPU-only, so CI catches process-wide reseeding.
    cuda_rngs = [torch.Generator().manual_seed(seed) for seed in (123, 456)]

    def seed_all(seed: int) -> None:
        for generator in cuda_rngs:
            generator.manual_seed(seed)

    def get_states() -> list[torch.Tensor]:
        return [generator.get_state() for generator in cuda_rngs]

    def set_states(states: list[torch.Tensor]) -> None:
        for generator, state in zip(cuda_rngs, states, strict=True):
            generator.set_state(state)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", seed_all)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", get_states)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", set_states)
    cfg = PrimitiveObjectSourceNodeCfg(**LIFT_CENTRE, pointcloud_num_points=8, pointcloud_seed=17)
    if cache_hit:
        object_point_cloud(cfg, N, "/World/envs/env_.*/object", "cpu")
    for generator in cuda_rngs:
        torch.rand(3, generator=generator)
    cuda_before = get_states()
    cpu_before = torch.get_rng_state()
    numpy_before = np.random.get_state()

    points = object_point_cloud(cfg, N, "/World/envs/env_.*/object", "cpu")

    assert points.shape == (N, 8, 3)
    assert torch.equal(torch.get_rng_state(), cpu_before)
    np.testing.assert_equal(np.random.get_state(), numpy_before)
    for actual, expected in zip(get_states(), cuda_before, strict=True):
        assert torch.equal(actual, expected), "pointcloud sampling changed a default CUDA generator"


@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_primitive_pointcloud_matches_authored_cuboid_surface(
    monkeypatch: pytest.MonkeyPatch,
    cpu_pointcloud_sampler: tuple[ModuleType, "Usd.Stage"],
    scale: float,
) -> None:
    import isaaclab.assets as assets
    from pxr import UsdGeom

    _, stage = cpu_pointcloud_sampler

    cfg = PrimitiveObjectSourceNodeCfg(
        **LIFT_CENTRE,
        primitive_shapes=(("cuboid", {"size": (0.1, 0.2, 0.3)}),),
        object_scale_min=scale,
        object_scale_max=scale,
        pointcloud_num_points=16,
        pointcloud_seed=17,
    )
    graph, node, refs, obj, _ = mesh_graph(
        cfg, table_from_env=True, inputs=("spawn_x_width", "spawn_y_width", "spawn_rotation")
    )

    def author_cuboid(object_cfg: assets.RigidObjectCfg) -> FakeRigidObject:
        if object_cfg.spawn is not None:
            # Isaac Lab represents CuboidCfg.size by a scalar cube size and
            # aspect-ratio xform; preserve the dimensions the source authored.
            dimensions = object_cfg.spawn.size
            cube = UsdGeom.Cube.Define(stage, object_cfg.prim_path + "/geometry")
            cube.CreateSizeAttr(min(dimensions))
            cube.AddScaleOp().Set(tuple(size / min(dimensions) for size in dimensions))
        return obj

    monkeypatch.setattr(assets, "RigidObject", author_cuboid)
    node.setup_scene()
    for ref in refs.values():
        ref.set(torch.tensor(0.0))
    graph.reset()

    half_extent = torch.tensor([0.05, 0.1, 0.15]) * scale
    normalized = node.object_pc_local.abs() / half_extent
    assert node.object_pc_local.shape == (N, 16, 3)
    assert torch.all(normalized <= 1.0 + 1e-6)
    torch.testing.assert_close(normalized.amax(dim=-1), torch.ones(N, 16))
