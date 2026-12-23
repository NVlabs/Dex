from types import ModuleType, SimpleNamespace
from typing import cast

import numpy as np
import pytest
import torch
from dex_tensors.engine import Program
from isaaclab.cloner import ClonePlan, ReplicateContext

from dextrah.envs.dex_program_env import DexProgramEnv, prototypes_cloned_elsewhere
from dextrah.nodes.scene.cloning import clone_environments, prepare_scene_clone_roots
from dextrah.physics.backend import PhysicsBackend, normalize_physics_backend


def _plan_routing(plan: ClonePlan) -> tuple[tuple[str, ...], np.ndarray]:
    """The plan's per-world sources and the ``(len(sources), num_worlds)`` bool mask of the
    worlds each one is cloned into; a source no world holds keeps an all-``False`` row."""
    topology = plan.topology
    layout = topology.world_prototype_layout
    starts = topology.world_prototype_starts
    mask = np.zeros((topology.num_asset_prototypes, len(layout)), dtype=bool)
    for prototype in np.unique(layout):
        # World prototype i occupies members[starts[i + 1] : starts[i + 2]] (0 is shared).
        members = topology.world_prototypes[starts[prototype + 1] : starts[prototype + 2]]
        mask[np.ix_(members, np.flatnonzero(layout == prototype))] = True
    shared = topology.world_prototypes[: starts[1]]
    per_world = np.setdiff1d(np.arange(topology.num_asset_prototypes), shared)
    sources = tuple(plan.asset_cfgs[index].spawn.spawn_path for index in per_world)
    return sources, mask[per_world]


class _Scene(SimpleNamespace):
    def keys(self) -> list[str]:
        return ["terrain", *self.assets]

    def __getitem__(self, name: str) -> SimpleNamespace | None:
        return None if name == "terrain" else self.assets[name]


def _make_sim(
    scene: _Scene,
    physics_context: type | None = None,
    *,
    is_reusing_stage: bool = False,
) -> SimpleNamespace:
    sim = SimpleNamespace(
        is_reusing_stage=is_reusing_stage,
        backend_manager=SimpleNamespace(clone_context_type=physics_context),
        cfg=SimpleNamespace(physics=SimpleNamespace(mesh_variant_source_root=None)),
        stage=scene.stage,
        clone_contexts={},
        render_context=SimpleNamespace(clone_contexts=set()),
        plan=None,
    )
    sim.get_clone_plan = lambda: sim.plan
    sim.set_clone_plan = lambda plan: setattr(sim, "plan", plan)
    return sim


def _make_env(
    replicate_physics: bool,
    *,
    physics_backend: str | PhysicsBackend = "physx",
    nodes: list[SimpleNamespace] | None = None,
) -> SimpleNamespace:
    from pxr import Usd

    if nodes is None:
        nodes = [
            SimpleNamespace(
                post_clone_setup=False,
                setup_scene=lambda: None,
                clone_groups=lambda: [(["/World/envs/env_0/Robot"], "/World/envs/env_{}/Robot")],
            )
        ]
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/World/envs/env_0", "Xform")
    scene = _Scene(
        assets={},
        cfg=SimpleNamespace(env_spacing=1.0, replicate_physics=replicate_physics),
        cloner_cfg=SimpleNamespace(clone_template="/World/envs/env_{}"),
        env_prim_paths=["/World/envs/env_0", "/World/envs/env_1"],
        stage=stage,
        filter_collisions=lambda **kwargs: None,
    )
    return SimpleNamespace(
        cfg=SimpleNamespace(get_physics_backend=lambda: physics_backend),
        _scene_nodes=nodes,
        device=torch.device("cpu"),
        num_envs=2,
        scene=scene,
    )


def _setup_scene(env: SimpleNamespace, *, program: Program | None = None) -> None:
    def setup_program_scene(scene, *, clone):
        assert scene is env.scene
        pre_clone = [node for node in env._scene_nodes if not node.post_clone_setup]
        for node in pre_clone:
            node.setup_scene()
        clone(pre_clone)
        for node in env._scene_nodes:
            if node.post_clone_setup:
                node.setup_scene()
        return env._scene_nodes

    if program is None:
        env.program = SimpleNamespace(setup_scene=setup_program_scene)
    else:
        env.program = program
    env.physics_backend = normalize_physics_backend(env.cfg.get_physics_backend())
    env._require_pre_clone_scene = lambda nodes, pre: DexProgramEnv._require_pre_clone_scene(
        env, nodes, pre
    )
    env._require_prototypes_cloned_home = lambda: DexProgramEnv._require_prototypes_cloned_home(env)
    DexProgramEnv._setup_scene(env)


@pytest.fixture
def cloner_module() -> ModuleType:
    from isaaclab import cloner

    return cloner


def _retained_plan(num_envs: int, positions: np.ndarray | None) -> SimpleNamespace:
    """The fields a reused build reads from a retained plan."""
    return SimpleNamespace(
        topology=SimpleNamespace(world_prototype_layout=np.zeros(num_envs, dtype=np.int32)),
        positions=positions,
    )


def test_installed_isaaclab_clone_contract() -> None:
    """Pin the upstream surfaces used by scene cloning on a CPU simulation."""
    from isaaclab import cloner
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab_newton.physics import NewtonCfg

    sim = SimulationContext(
        SimulationCfg(device="cpu", physics=NewtonCfg(), create_stage_in_memory=True)
    )
    try:
        assert isinstance(sim.clone_contexts, dict)
        plan = cloner.make_clone_plan((), ((),), 0)
        sim.set_clone_plan(plan)
        assert sim.get_clone_plan() is plan
        assert isinstance(sim.render_context.clone_contexts, set)
    finally:
        SimulationContext.clear_instance()

    scene = object.__new__(InteractiveScene)
    scene._terrain = None
    for family in (
        "_articulations",
        "_cable_objects",
        "_deformable_objects",
        "_rigid_objects",
        "_rigid_object_collections",
        "_sensors",
        "_surface_grippers",
        "_visual_materials",
        "_extras",
    ):
        setattr(scene, family, {})
    camera = object()
    scene._sensors["camera"] = camera
    assert scene.keys() == ["terrain", "camera"]
    assert scene["terrain"] is None
    assert scene["camera"] is camera
    rigid = object()
    scene._rigid_objects["camera"] = rigid
    assert scene.keys() == ["terrain", "camera", "camera"]
    assert scene["camera"] is rigid


@pytest.mark.parametrize("has_groups", [False, True])
def test_clone_plan_rejects_existing_plan(
    monkeypatch: pytest.MonkeyPatch, has_groups: bool
) -> None:
    from isaaclab.sim import SimulationContext

    scene = _make_env(True).scene
    sim = _make_sim(scene)
    existing_plan = object()
    sim.set_clone_plan(existing_plan)
    monkeypatch.setattr(SimulationContext, "instance", lambda: sim)
    nodes = (
        [
            SimpleNamespace(
                clone_groups=lambda: [(["/World/envs/env_0/Robot"], "/World/envs/env_{}/Robot")]
            )
        ]
        if has_groups
        else []
    )

    with pytest.raises(RuntimeError, match="active clone plan"):
        clone_environments(scene, nodes, 2)
    assert sim.get_clone_plan() is existing_plan


def test_clone_plan_rejects_shadowed_scene_entity_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from isaaclab.sim import SimulationContext

    scene = _make_env(True).scene
    scene.keys = lambda: ["terrain", "shared", "shared"]
    scene.assets["shared"] = SimpleNamespace(
        cfg=SimpleNamespace(prim_path="/World/envs/env_.*/Robot", cloning_contexts=None)
    )
    sim = _make_sim(scene)
    monkeypatch.setattr(SimulationContext, "instance", lambda: sim)
    nodes = [
        SimpleNamespace(
            clone_groups=lambda: [(["/World/envs/env_0/Robot"], "/World/envs/env_{}/Robot")]
        )
    ]

    with pytest.raises(RuntimeError, match="duplicate entity name 'shared'"):
        clone_environments(scene, nodes, 2)
    assert sim.get_clone_plan() is None


@pytest.mark.parametrize("replicate_physics", [True, False])
def test_custom_clone_declares_scene_replication_policy(
    monkeypatch: pytest.MonkeyPatch,
    cloner_module: ModuleType,
    replicate_physics: bool,
) -> None:
    env = _make_env(replicate_physics)
    asset_cfg = SimpleNamespace(
        prim_path="/World/envs/env_.*/Robot",
        cloning_contexts=None,
    )
    env.scene.assets["robot"] = SimpleNamespace(cfg=asset_cfg)
    captured: list[ClonePlan] = []

    def fake_replicate(plan: ClonePlan) -> None:
        assert sim.get_clone_plan() is plan
        captured.append(plan)

    monkeypatch.setattr(cloner_module, "replicate", fake_replicate)
    from isaaclab.sim import SimulationContext

    class PhysicsContext:
        pass

    sim = _make_sim(env.scene, PhysicsContext)
    monkeypatch.setattr(SimulationContext, "instance", lambda: sim)

    _setup_scene(env)

    (plan,) = captured
    assert isinstance(plan, ClonePlan)
    (robot,) = plan.asset_cfgs
    assert robot.prim_path == "/World/envs/env_[^/]+/Robot"
    assert robot.spawn.spawn_path == "/World/envs/env_0/Robot"
    assert robot.cloning_contexts == (
        (cloner_module.UsdReplicateContext, PhysicsContext)
        if replicate_physics
        else (cloner_module.UsdReplicateContext,)
    )
    assert plan.env_template == "/World/envs/env_{}"
    np.testing.assert_array_equal(plan.topology.world_prototype_layout, [0, 0])
    np.testing.assert_array_equal(plan.topology.world_prototype_starts, [0, 0, 1])
    assert isinstance(plan.positions, np.ndarray)

    # Asset rows do not place their parent environment. Check real USD world
    # transforms so a numerically valid plan cannot hide overlapping robots.
    from pxr import Usd, UsdGeom

    for prim_path, position in zip(env.scene.env_prim_paths, plan.positions, strict=True):
        root = env.scene.stage.GetPrimAtPath(prim_path)
        assert root.IsA(UsdGeom.Xform)
        world = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        np.testing.assert_allclose(world.ExtractTranslation(), position)


def test_environment_roots_are_spaced_before_authoring_prototypes(
    monkeypatch: pytest.MonkeyPatch, cloner_module: ModuleType
) -> None:
    from isaaclab.sim import SimulationContext
    from pxr import Usd, UsdGeom

    env = _make_env(True)
    env.scene.stage = Usd.Stage.CreateInMemory()
    env.scene.stage.DefinePrim(env.scene.env_prim_paths[0], "Xform")
    positions, _ = cloner_module.grid_transforms(env.num_envs, env.scene.cfg.env_spacing)
    sim = _make_sim(env.scene)
    monkeypatch.setattr(SimulationContext, "instance", lambda: sim)
    events = []

    def setup_scene():
        for path, position in zip(env.scene.env_prim_paths, positions):
            prim = env.scene.stage.GetPrimAtPath(path)
            assert prim.IsValid()
            translation = (
                UsdGeom.Xformable(prim)
                .ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                .ExtractTranslation()
            )
            np.testing.assert_allclose(translation, position)
        assert not np.array_equal(positions[0], positions[1])
        events.append("prototype")

    def replicate(plan, **kwargs):
        assert events == ["prototype"]
        np.testing.assert_array_equal(plan.positions, positions)
        events.append("clone")

    env._scene_nodes[0].setup_scene = setup_scene
    monkeypatch.setattr(cloner_module, "replicate", replicate)
    _setup_scene(env)
    assert events == ["prototype", "clone"]


def test_reused_environment_roots_keep_retained_transforms(
    monkeypatch: pytest.MonkeyPatch, cloner_module: ModuleType
) -> None:
    from isaaclab.sim import SimulationContext
    from pxr import UsdGeom

    if not hasattr(SimulationContext, "reuse_stage"):
        pytest.skip("Native stage reuse requires the Isaac Lab lifecycle patch")

    env = _make_env(True)
    for index, prim_path in enumerate(env.scene.env_prim_paths):
        prim = env.scene.stage.DefinePrim(prim_path, "Xform")
        UsdGeom.Xformable(prim).AddTranslateOp().Set((10.0 + index, 2.0, 3.0))
    retained_layer = env.scene.stage.GetRootLayer().ExportToString()
    sim = _make_sim(env.scene, is_reusing_stage=True)
    sim.plan = _retained_plan(2, cloner_module.grid_transforms(2, env.scene.cfg.env_spacing)[0])
    monkeypatch.setattr(SimulationContext, "instance", lambda: sim)
    monkeypatch.setattr(cloner_module, "replicate", lambda *args, **kwargs: None)

    _setup_scene(env)

    assert env.scene.stage.GetRootLayer().ExportToString() == retained_layer


def test_physx_skips_newton_world_count_validation() -> None:
    env = SimpleNamespace(physics_backend=PhysicsBackend.PHYSX)
    DexProgramEnv._require_one_world_per_env(cast(DexProgramEnv, env))


def test_clone_plan_routes_each_env_to_its_pinned_source(monkeypatch) -> None:
    """A group that states ``source_indices`` gives env K that source, whatever the other
    groups hold; the groups without it still walk the product of their sources."""
    from isaaclab import cloner
    from isaaclab.sim import SimulationContext

    num_envs = 4
    scene = _make_env(True).scene
    sim = _make_sim(scene)
    monkeypatch.setattr(SimulationContext, "instance", lambda: sim)
    monkeypatch.setattr(cloner, "replicate", lambda plan: None)
    node = SimpleNamespace(
        clone_groups=lambda: [
            (["/World/envs/env_0/Robot"], "/World/envs/env_{}/Robot"),
            (
                ["/World/envs/env_0/light_a", "/World/envs/env_1/light_b"],
                "/World/envs/env_{}/light",
            ),
            (
                ["/World/envs/env_0/objects/object_0", "/World/envs/env_1/objects/object_0"],
                "/World/envs/env_{}/objects/object_0",
                (0, 1, 1, 0),
            ),
            (
                ["/World/envs/env_0/objects/object_1", "/World/envs/env_2/objects/object_1"],
                "/World/envs/env_{}/objects/object_1",
                (0, 0, 1, 1),
            ),
        ]
    )

    clone_environments(scene, [node], num_envs)

    sources, mask = _plan_routing(sim.plan)
    assert sources == (
        "/World/envs/env_0/Robot",
        "/World/envs/env_0/light_a",
        "/World/envs/env_1/light_b",
        "/World/envs/env_0/objects/object_0",
        "/World/envs/env_1/objects/object_0",
        "/World/envs/env_0/objects/object_1",
        "/World/envs/env_2/objects/object_1",
    )
    np.testing.assert_array_equal(mask[0], [True, True, True, True])
    np.testing.assert_array_equal(
        mask[1:3], [[True, False, True, False], [False, True, False, True]]
    )
    np.testing.assert_array_equal(
        mask[3:5], [[True, False, False, True], [False, True, True, False]]
    )
    np.testing.assert_array_equal(
        mask[5:7], [[True, True, False, False], [False, False, True, True]]
    )
    assert prototypes_cloned_elsewhere(sim.plan, "/World/envs/env_{}") == []


def test_clone_plan_routes_each_member_of_a_rigid_object_collection(monkeypatch) -> None:
    """A collection has no root prim: each member's cfg routes the prototypes of its own slot."""
    from isaaclab import cloner
    from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg
    from isaaclab.sim import SimulationContext

    class PhysicsContext:
        pass

    class RenderContext:
        pass

    scene = _make_env(True).scene
    sim = _make_sim(scene, PhysicsContext)
    monkeypatch.setattr(SimulationContext, "instance", lambda: sim)
    monkeypatch.setattr(cloner, "replicate", lambda plan: None)
    # Slot 0 inherits the physics backend's context; slot 1 states its own.
    slot_contexts = (None, (RenderContext,))
    collection_cfg = RigidObjectCollectionCfg(
        rigid_objects={
            f"object_{slot}": RigidObjectCfg(
                prim_path=f"/World/envs/env_.*/objects/object_{slot}",
                spawn=None,
                cloning_contexts=slot_contexts[slot],
            )
            for slot in range(2)
        }
    )
    scene.assets["objects"] = SimpleNamespace(cfg=collection_cfg)
    node = SimpleNamespace(
        clone_groups=lambda: [
            (
                [f"/World/envs/env_0/objects/object_{slot}"],
                f"/World/envs/env_{{}}/objects/object_{slot}",
                (0, 0),
            )
            for slot in range(2)
        ]
    )

    clone_environments(scene, [node], 2)

    usd = cloner.UsdReplicateContext
    assert [declaration.cloning_contexts for declaration in sim.plan.asset_cfgs] == [
        (usd, PhysicsContext),
        (usd, RenderContext),
    ]


@pytest.mark.parametrize(
    ("indices", "message"),
    [
        ((0, 1), "one index per env"),
        ((0, 1, 2, 0), "must index its 2 sources"),
        ((0, -1, 1, 0), "must index its 2 sources"),
    ],
)
def test_clone_plan_refuses_invalid_pinned_sources(monkeypatch, indices, message) -> None:
    from isaaclab.sim import SimulationContext

    scene = _make_env(True).scene
    sim = _make_sim(scene)
    monkeypatch.setattr(SimulationContext, "instance", lambda: sim)
    node = SimpleNamespace(
        clone_groups=lambda: [
            (["/World/envs/env_0/a", "/World/envs/env_1/a"], "/World/envs/env_{}/a", indices),
        ]
    )

    with pytest.raises(ValueError, match=message):
        clone_environments(scene, [node], 4)


def _per_world_group(name: str, num_envs: int) -> tuple[list[str], str]:
    """One prototype authored in each env, the shape of every Newton per-world source."""
    return (
        [f"/World/envs/env_{i}/{name}" for i in range(num_envs)],
        f"/World/envs/env_{{}}/{name}",
    )


@pytest.mark.parametrize("backend", ["NEWTON", "physx"])
@pytest.mark.parametrize("per_world", [("object",), ("object", "fixture")])
def test_program_newton_refuses_prototypes_cloned_into_another_env(
    monkeypatch, cloner_module, backend, per_world
) -> None:
    """One per-world group keeps env_K <- prototype K; with a second one the sequential
    assignment over the product of the groups gives env_K <- (object 0, fixture K), which
    leaves objects 1.. in no world, and Newton refuses it after cloning."""
    from isaaclab.sim import SimulationContext

    num_envs = 3
    node = SimpleNamespace(
        post_clone_setup=False,
        setup_scene=lambda: None,
        clone_groups=lambda: [
            (["/World/envs/env_0/Robot"], "/World/envs/env_{}/Robot"),
            *(_per_world_group(name, num_envs) for name in per_world),
        ],
    )
    env = _make_env(True, physics_backend=backend, nodes=[node])
    env.num_envs = num_envs
    sim = _make_sim(env.scene)
    monkeypatch.setattr(SimulationContext, "instance", lambda: sim)
    monkeypatch.setattr(cloner_module, "replicate", lambda plan, **kwargs: None)

    if backend == "physx" or len(per_world) == 1:
        _setup_scene(env)
        return
    with pytest.raises(RuntimeError) as refused:
        _setup_scene(env)
    assert str(refused.value) == (
        "The clone plan does not clone 2 prototype(s) into the env they were authored in "
        "(first: /World/envs/env_1/object): more than one clone group has several sources, "
        "and Newton needs one physics world per environment built from that env's own "
        "prototype."
    )


class _PostCloneNode(SimpleNamespace):
    """A scene node authored after cloning, named in the refusal by its type."""


def test_program_newton_requires_a_published_clone_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    from isaaclab.sim import SimulationContext

    env = _make_env(True, physics_backend="NEWTON", nodes=[])
    sim = _make_sim(env.scene)
    monkeypatch.setattr(SimulationContext, "instance", lambda: sim)

    with pytest.raises(RuntimeError, match="Newton scene setup did not publish a clone plan"):
        _setup_scene(env)


@pytest.mark.parametrize("backend", ["NEWTON", "physx"])
def test_program_newton_refuses_a_scene_node_authored_after_cloning(
    monkeypatch, cloner_module, backend
) -> None:
    """The scene setup refuses a post-clone node on Newton, whose model is built from the
    clone plan and never sees its prims; PhysX authors it after cloning."""
    from isaaclab.sim import SimulationContext

    authored = []
    late = _PostCloneNode(
        post_clone_setup=True,
        setup_scene=lambda: authored.append("late"),
        clone_groups=lambda: [],
    )
    robot = SimpleNamespace(
        post_clone_setup=False,
        setup_scene=lambda: None,
        clone_groups=lambda: [(["/World/envs/env_0/Robot"], "/World/envs/env_{}/Robot")],
    )
    env = _make_env(True, physics_backend=backend, nodes=[robot, late])
    sim = _make_sim(env.scene)
    monkeypatch.setattr(SimulationContext, "instance", lambda: sim)
    monkeypatch.setattr(cloner_module, "replicate", lambda plan, **kwargs: None)

    if backend == "physx":
        _setup_scene(env)
        assert authored == ["late"]
        return
    with pytest.raises(ValueError) as refused:
        _setup_scene(env)
    assert str(refused.value) == (
        "Newton physics does not support scene nodes authored after cloning "
        "(_PostCloneNode). Newton requires the pre-clone prototype path so its replication "
        "context can build one independent physics world per environment."
    )


def test_prototypes_cloned_elsewhere_reads_env_roots_and_world_membership(cloner_module) -> None:
    """A source belongs to the env whose root it sits under (env_1 is not env_10's root);
    a world's id is its env id; sources outside every env root are library prototypes the
    plan may route anywhere. Declarations that author no source (no spawner, as for a
    sensor, or no spawn path) are placed by the plan and skipped."""
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.sensors import ContactSensorCfg
    from isaaclab.sim import SpawnerCfg

    sources = (
        "/World/envs/env_1/object",
        "/World/envs/env_10/object",
        "/World/envs/env_10/fixture",
        "/Objects/a",
    )
    layout = np.zeros(11, dtype=np.int64)
    layout[[1, 10]] = [1, 2]
    cfgs = [AssetBaseCfg(prim_path=path, spawn=SpawnerCfg(spawn_path=path)) for path in sources]
    cfgs.append(AssetBaseCfg(prim_path="/World/envs/env_.*/unspawned", spawn=None))
    cfgs.append(AssetBaseCfg(prim_path="/World/envs/env_.*/placed", spawn=SpawnerCfg()))
    cfgs.append(ContactSensorCfg(prim_path="/World/envs/env_.*/object"))
    plan = cloner_module.make_clone_plan(
        cfgs,
        ((3,), (0, 2, 3, 4, 5, 6), (1, 3, 4, 5, 6)),
        11,
        clone_strategy=lambda weights, num_worlds: layout,
    )

    assert prototypes_cloned_elsewhere(plan, "/World/envs/env_{}") == ["/World/envs/env_10/fixture"]


def test_prototypes_cloned_elsewhere_stays_linear_with_per_env_sources(cloner_module) -> None:
    """A per-env object task authors one source per env (the Newton reposing recipes run 4096).
    The check reads only each source's own world, so its host memory stays far below the
    (sources x world members) arrays a batched world query builds: about 830 MiB here."""
    import tracemalloc

    from isaaclab.assets import AssetBaseCfg
    from isaaclab.sim import SpawnerCfg

    num_envs = 4096
    shared = [
        AssetBaseCfg(prim_path=f"/Library/{name}", spawn=SpawnerCfg(spawn_path=f"/Library/{name}"))
        for name in ("robot", "table")
    ]
    objects = [
        AssetBaseCfg(
            prim_path="/World/envs/env_.*/object",
            spawn=SpawnerCfg(spawn_path=f"/World/envs/env_{env}/object"),
        )
        for env in range(num_envs)
    ]
    plan = cloner_module.make_clone_plan(
        [*shared, *objects],
        [(0, 1, 2 + env) for env in range(num_envs)],
        num_envs,
        clone_strategy=lambda weights, num_worlds: np.arange(num_worlds) % len(weights),
    )

    tracemalloc.start()
    try:
        misrouted = prototypes_cloned_elsewhere(plan, "/World/envs/env_{}")
        peak_bytes = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert misrouted == []
    assert peak_bytes < 8 * 2**20, f"home check peaked at {peak_bytes / 2**20:.1f} MiB"


class _RecordingContext(ReplicateContext):
    """A clone context recording the asset prototypes ``cloner.replicate`` routes to it."""

    replicate_priority = 0
    routed: dict[type, tuple[int, ...]]

    def __init__(self, sim: SimpleNamespace) -> None:
        self.sim = sim

    def replicate(self, plan: ClonePlan, asset_prototype_ids: tuple[int, ...]) -> None:
        assert self.sim.get_clone_plan() is plan
        self.routed[type(self)] = asset_prototype_ids


def _recording_contexts(monkeypatch: pytest.MonkeyPatch, cloner_module: ModuleType):
    """A physics context and a USD stand-in that record their routed prototypes."""
    routed: dict[type, tuple[int, ...]] = {}

    class PhysicsContext(_RecordingContext):
        pass

    class UsdContext(_RecordingContext):
        replicate_priority = -100

    PhysicsContext.routed = UsdContext.routed = routed
    monkeypatch.setattr(cloner_module, "UsdReplicateContext", UsdContext)
    return PhysicsContext, UsdContext, routed


def test_heterogeneous_plan_routes_only_populated_worlds(monkeypatch, cloner_module) -> None:
    """USD takes every populated source, physics the ones a physical scene entity declares,
    the shared ground goes to physics, and a source no environment draws goes nowhere."""
    from isaaclab.sim import SimulationContext

    from dextrah.nodes.scene.world import GroundPlaneNode as ProgramGroundPlaneNode

    PhysicsContext, UsdContext, routed = _recording_contexts(monkeypatch, cloner_module)
    scene = _make_env(True).scene
    sim = _make_sim(scene)
    sim.backend_manager.clone_context_type = PhysicsContext
    # Newton rendering reuses the physics representation without adding camera
    # rows to that representation's physical asset selection.
    sim.render_context.clone_contexts.add(PhysicsContext)
    monkeypatch.setattr(SimulationContext, "instance", lambda: sim)
    robot_cfg = SimpleNamespace(prim_path="/World/envs/env_[^/]+/Robot", cloning_contexts=None)
    object_cfg = SimpleNamespace(prim_path="/World/envs/env_.*/object", cloning_contexts=None)
    visual_cfg = SimpleNamespace(prim_path="/World/envs/env_.*/Camera", cloning_contexts=())
    for name, cfg in (("robot", robot_cfg), ("object", object_cfg), ("camera", visual_cfg)):
        scene.assets[name] = SimpleNamespace(cfg=cfg)
    nodes = [
        SimpleNamespace(
            clone_groups=lambda: [
                (["/World/envs/env_0/Robot"], "/World/envs/env_{}/Robot"),
                (["/Objects/a", "/Objects/b", "/Objects/unused"], "/World/envs/env_{}/object"),
                (["/World/envs/env_0/Camera"], "/World/envs/env_{}/Camera"),
            ]
        ),
        object.__new__(ProgramGroundPlaneNode),
    ]
    clone_environments(scene, nodes, 2)

    plan = sim.get_clone_plan()
    assert [cfg.spawn.spawn_path for cfg in plan.asset_cfgs[:5]] == [
        "/World/envs/env_0/Robot",
        "/Objects/a",
        "/Objects/b",
        "/Objects/unused",
        "/World/envs/env_0/Camera",
    ]
    assert plan.asset_cfgs[5].prim_path == "/World/ground"
    # The plan holds a world prototype for each composition an environment takes, so the
    # unused object is in none.
    np.testing.assert_array_equal(plan.topology.world_prototypes, [5, 0, 1, 4, 0, 2, 4])
    np.testing.assert_array_equal(plan.topology.world_prototype_layout, [0, 1])
    assert routed == {UsdContext: (0, 1, 2, 4), PhysicsContext: (0, 1, 2, 5)}

    from dextrah.nodes.scene.cloning import filter_scene_collisions

    filtered = []
    scene.filter_collisions = lambda **kwargs: filtered.extend(kwargs["global_prim_paths"])
    filter_scene_collisions(scene, nodes)
    assert filtered == ["/World/ground"]


@pytest.mark.parametrize("num_envs", [3, 4, 7])
def test_worlds_follow_the_round_robin_source_order(monkeypatch, cloner_module, num_envs) -> None:
    """Scene nodes index a group's sources as ``arange(num_envs) % K``: env i must be built
    from source ``i % K``, also when K does not divide the environment count (Isaac Lab's
    default strategy assigns contiguous blocks instead)."""
    from isaaclab.sim import SimulationContext

    scene = _make_env(True).scene
    sim = _make_sim(scene)
    monkeypatch.setattr(SimulationContext, "instance", lambda: sim)
    monkeypatch.setattr(cloner_module, "replicate", lambda plan, **kwargs: None)
    objects = [f"/Objects/{name}" for name in "abc"]
    nodes = [
        SimpleNamespace(
            clone_groups=lambda: [
                (["/World/envs/env_0/Robot"], "/World/envs/env_{}/Robot"),
                (objects, "/World/envs/env_{}/object"),
            ]
        )
    ]
    clone_environments(scene, nodes, num_envs)

    plan = sim.get_clone_plan()
    object_ids = np.arange(1, 4, dtype=np.int32)
    worlds, starts = cloner_module.query.get_asset_prototype_world_index(plan.topology, object_ids)
    env_source = {}
    for prototype, (start, end) in zip(object_ids, starts[:, [0, -1]], strict=True):
        for world in worlds[start:end]:
            env_source[int(world)] = plan.asset_cfgs[prototype].spawn.spawn_path
    assert env_source == {env: objects[env % 3] for env in range(num_envs)}


@pytest.mark.parametrize("replicate_physics", [True, False])
@pytest.mark.parametrize("explicit_physics", [True, False])
def test_foreign_renderer_context_clones_visual_geometry_when_physics_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
    cloner_module: ModuleType,
    replicate_physics: bool,
    explicit_physics: bool,
) -> None:
    from isaaclab.sim import SimulationContext

    dispatched = []

    class PhysicsContext(ReplicateContext):
        replicate_priority = 0

        def replicate(self, plan: ClonePlan, asset_prototype_ids: tuple[int, ...]) -> None:
            assert sim.get_clone_plan() is plan
            dispatched.append(("physics", asset_prototype_ids))

    class RenderContext(ReplicateContext):
        replicate_priority = 1

        def __init__(self, simulation: SimpleNamespace) -> None:
            self.simulation = simulation

        def replicate(self, plan: ClonePlan, asset_prototype_ids: tuple[int, ...]) -> None:
            assert self.simulation.get_clone_plan() is plan
            dispatched.append(("render", asset_prototype_ids))

    env = _make_env(replicate_physics)
    scene = env.scene
    scene.stage.DefinePrim("/World/envs/env_0/Robot", "Xform")
    scene.stage.DefinePrim("/World/envs/env_0/Camera", "Camera")
    robot_contexts = (PhysicsContext,) if explicit_physics else None
    for name, contexts in (("Robot", robot_contexts), ("Camera", ())):
        scene.assets[name] = SimpleNamespace(
            cfg=SimpleNamespace(prim_path=f"/World/envs/env_.*/{name}", cloning_contexts=contexts)
        )
    nodes = [
        SimpleNamespace(
            global_prim_paths=("/World/ground",),
            clone_groups=lambda: [
                (["/World/envs/env_0/Robot"], "/World/envs/env_{}/Robot"),
                (["/World/envs/env_0/Camera"], "/World/envs/env_{}/Camera"),
            ],
        )
    ]
    sim = _make_sim(scene, PhysicsContext)
    monkeypatch.setattr(SimulationContext, "instance", lambda: sim)
    monkeypatch.setattr(cloner_module, "TestRenderContext", RenderContext, raising=False)
    sim.render_context.clone_contexts.add("isaaclab.cloner:TestRenderContext")

    prepare_scene_clone_roots(scene, 2)
    clone_environments(scene, nodes, 2)

    assert sim.clone_contexts[RenderContext].simulation is sim
    assert dispatched == (
        [("physics", (0, 2)), ("render", (0, 1, 2))]
        if replicate_physics
        else [("render", (0, 1, 2))]
    )
    # USD replication runs without Kit too: the program scene reads the cloned prims.
    assert scene.stage.GetPrimAtPath("/World/envs/env_1/Robot").IsValid()
    assert scene.stage.GetPrimAtPath("/World/envs/env_1/Camera").IsValid()


def test_empty_clone_groups_still_position_environment_roots(monkeypatch, cloner_module) -> None:
    from isaaclab.sim import SimulationContext
    from pxr import Usd, UsdGeom

    scene = _make_env(True).scene
    sim = _make_sim(scene)
    monkeypatch.setattr(
        SimulationContext,
        "instance",
        lambda: sim,
    )
    prepare_scene_clone_roots(scene, 2)
    clone_environments(scene, [], 2)
    positions, _ = cloner_module.grid_transforms(2, scene.cfg.env_spacing)
    for prim_path, position in zip(scene.env_prim_paths, positions, strict=True):
        root = scene.stage.GetPrimAtPath(prim_path)
        assert root.IsValid()
        world = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        np.testing.assert_allclose(world.ExtractTranslation(), position)


def test_nested_assets_keep_context_declarations_and_segment_boundaries(
    monkeypatch: pytest.MonkeyPatch, cloner_module: ModuleType
) -> None:
    from isaaclab.sim import SimulationContext

    class PhysicsContext:
        pass

    scene = _make_env(True).scene
    sim = _make_sim(scene, PhysicsContext)
    monkeypatch.setattr(SimulationContext, "instance", lambda: sim)
    captured = []
    monkeypatch.setattr(cloner_module, "replicate", lambda plan, **kwargs: captured.append(plan))
    object_cfg = SimpleNamespace(
        prim_path="/World/envs/env_[^/]+/AssemblyPair/object", cloning_contexts=None
    )
    board_cfg = SimpleNamespace(
        prim_path="/World/envs/env_.*/AssemblyPair/board", cloning_contexts=()
    )
    camera_cfg = SimpleNamespace(
        prim_path="/World/envs/env_.*/Camera",
        cloning_contexts=("isaaclab.cloner:UsdReplicateContext",),
    )
    unrelated_cfg = SimpleNamespace(
        prim_path="/World/envs/env_.*/AssemblyPairExtra/object", cloning_contexts=None
    )
    for name, cfg in (
        ("object", object_cfg),
        ("board", board_cfg),
        ("camera", camera_cfg),
        ("unrelated", unrelated_cfg),
    ):
        scene.assets[name] = SimpleNamespace(cfg=cfg)
    nodes = [
        SimpleNamespace(
            clone_groups=lambda: [
                (["/Pairs/a", "/Pairs/b"], "/World/envs/env_{}/AssemblyPair"),
                (["/Camera"], "/World/envs/env_{}/Camera"),
            ]
        )
    ]

    clone_environments(scene, nodes, 5)

    plan = captured[0]
    np.testing.assert_array_equal(plan.topology.world_prototypes, [0, 2, 1, 2])
    np.testing.assert_array_equal(plan.topology.world_prototype_layout, [0, 1, 0, 1, 0])
    usd = cloner_module.UsdReplicateContext
    assert [cfg.cloning_contexts for cfg in plan.asset_cfgs] == [
        (usd, PhysicsContext),
        (usd, PhysicsContext),
        (usd,),
    ]


@pytest.mark.parametrize(("world_count", "raises"), [(4, False), (1, True)])
def test_newton_requires_one_final_world_per_environment(
    monkeypatch,
    world_count,
    raises,
) -> None:
    env = SimpleNamespace(
        physics_backend=PhysicsBackend.NEWTON,
        num_envs=4,
        sim=SimpleNamespace(
            backend_manager=SimpleNamespace(
                backend=SimpleNamespace(model=SimpleNamespace(world_count=world_count))
            )
        ),
    )

    if raises:
        with pytest.raises(RuntimeError, match="constructed 1 physics worlds for 4 environments"):
            DexProgramEnv._require_one_world_per_env(cast(DexProgramEnv, env))
    else:
        DexProgramEnv._require_one_world_per_env(cast(DexProgramEnv, env))


def test_reuse_preserves_native_clone_plan_and_contexts(monkeypatch, cloner_module):
    import isaaclab.sim

    env = _make_env(True)
    sim = _make_sim(env.scene, physics_context=object, is_reusing_stage=True)
    sim.clone_contexts[object] = object()
    plan = sim.plan = _retained_plan(
        2, cloner_module.grid_transforms(2, env.scene.cfg.env_spacing)[0]
    )
    contexts = dict(sim.clone_contexts)
    dispatched = []
    monkeypatch.setattr(
        isaaclab.sim,
        "SimulationContext",
        SimpleNamespace(instance=lambda: sim, reuse_stage=lambda: None),
    )
    monkeypatch.setattr(cloner_module, "replicate", lambda p, **kw: dispatched.append(p))
    clone_environments(env.scene, env._scene_nodes, 2)
    assert sim.plan is plan
    assert sim.clone_contexts == contexts
    assert dispatched == [plan]


def test_reuse_without_native_clone_plan_refuses(monkeypatch):
    import isaaclab.sim

    env = _make_env(True)
    sim = _make_sim(env.scene, is_reusing_stage=True)
    monkeypatch.setattr(
        isaaclab.sim,
        "SimulationContext",
        SimpleNamespace(instance=lambda: sim, reuse_stage=lambda: None),
    )
    with pytest.raises(RuntimeError, match="retained clone plan"):
        clone_environments(env.scene, env._scene_nodes, 2)


@pytest.mark.parametrize("retained", [False, True])
def test_reuse_of_group_less_nodes_preserves_retained_plan(monkeypatch, cloner_module, retained):
    import isaaclab.sim

    env = _make_env(True, nodes=[SimpleNamespace(clone_groups=lambda: [])])
    sim = _make_sim(env.scene, is_reusing_stage=True)
    plan = sim.plan = (
        _retained_plan(2, cloner_module.grid_transforms(2, env.scene.cfg.env_spacing)[0])
        if retained
        else None
    )
    dispatched = []
    monkeypatch.setattr(
        isaaclab.sim,
        "SimulationContext",
        SimpleNamespace(instance=lambda: sim, reuse_stage=lambda: None),
    )
    monkeypatch.setattr(cloner_module, "replicate", lambda p, **kw: dispatched.append(p))
    clone_environments(env.scene, env._scene_nodes, 2)
    assert sim.plan is plan
    assert dispatched == ([plan] if retained else [])


def test_reuse_refuses_mismatched_environment_count(monkeypatch, cloner_module):
    import isaaclab.sim

    env = _make_env(True)
    sim = _make_sim(env.scene, is_reusing_stage=True)
    sim.plan = _retained_plan(3, None)
    dispatched = []
    monkeypatch.setattr(
        isaaclab.sim,
        "SimulationContext",
        SimpleNamespace(instance=lambda: sim, reuse_stage=lambda: None),
    )
    monkeypatch.setattr(cloner_module, "replicate", lambda p, **kw: dispatched.append(p))
    with pytest.raises(RuntimeError, match="environment count"):
        clone_environments(env.scene, env._scene_nodes, 2)
    assert dispatched == []


@pytest.mark.parametrize("positions", [None, np.zeros((3, 3)), np.zeros((2, 3))])
def test_reuse_refuses_changed_grid(monkeypatch, cloner_module, positions):
    import isaaclab.sim

    env = _make_env(True)
    sim = _make_sim(env.scene, is_reusing_stage=True)
    sim.plan = _retained_plan(2, positions)
    dispatched = []
    monkeypatch.setattr(
        isaaclab.sim,
        "SimulationContext",
        SimpleNamespace(instance=lambda: sim, reuse_stage=lambda: None),
    )
    monkeypatch.setattr(cloner_module, "replicate", lambda p, **kw: dispatched.append(p))
    with pytest.raises(RuntimeError, match="environment positions"):
        clone_environments(env.scene, env._scene_nodes, 2)
    assert dispatched == []


@pytest.mark.parametrize("patched", [False, True])
def test_optional_reuse_api_requires_its_flag_when_present(monkeypatch, patched):
    import isaaclab.sim

    env = _make_env(True, nodes=[SimpleNamespace(clone_groups=lambda: [])])
    sim = _make_sim(env.scene)
    del sim.is_reusing_stage
    api = SimpleNamespace(instance=lambda: sim)
    if patched:
        api.reuse_stage = lambda: None
    monkeypatch.setattr(isaaclab.sim, "SimulationContext", api)
    if patched:
        with pytest.raises(AttributeError, match="is_reusing_stage"):
            clone_environments(env.scene, env._scene_nodes, 2)
    else:
        clone_environments(env.scene, env._scene_nodes, 2)
        assert sim.plan is None
