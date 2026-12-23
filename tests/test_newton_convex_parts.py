"""The FMB peg's committed convex parts on Newton, on CPU: authored on a spawned peg they are its
only colliders with the hull build's mass properties and collision settings, the build gate
refuses every way the built model can differ from them, the object's geometry readers do not
see them, and PhysX and hull spawns author exactly what they did before."""

from __future__ import annotations

import sys
import types
from collections.abc import Callable

import numpy as np
import pytest
import torch

newton = pytest.importorskip("newton")
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics  # noqa: E402

from dextrah.assets.tree_paths import FMB_OBJECTS_TREE, local_path  # noqa: E402
from dextrah.envs.kuka_allegro.insertion.fmb.spec import KUKA_ALLEGRO_FMB_INSERTION  # noqa: E402
from dextrah.geometry.stage_meshes import collect_stage_meshes  # noqa: E402
from dextrah.newton.convex_parts import (  # noqa: E402
    BodyMass,
    author_convex_parts,
    check_convex_parts,
    importer_body_mass,
)
from dextrah.nodes.scene.mesh_object import (  # noqa: E402
    MESH_OBJECT_PRIM_TEMPLATE,
    MeshObjectSourceNode,
    MeshObjectSourceNodeCfg,
)
from dextrah.physics.backend import PhysicsBackend  # noqa: E402
from dextrah.program.mesh_colliders import (  # noqa: E402
    AuthoredMeshHull,
    CommittedConvexParts,
    ConvexParts,  # noqa: E402
    load_convex_parts,
)
from tests.program.test_fixture_nodes import INFO, N  # noqa: E402
from tests.program.test_mesh_spawn_frame import PEG_PHYSICS, frame, mesh_graph  # noqa: E402

pytestmark = pytest.mark.asset_trees(FMB_OBJECTS_TREE)

PEG_USD = KUKA_ALLEGRO_FMB_INSERTION.object.usd_path
PEG_PARTS = KUKA_ALLEGRO_FMB_INSERTION.object.newton_collider
BODY = MESH_OBJECT_PRIM_TEMPLATE.format(0)
MESH = f"{BODY}/baseLink/collisions"
PARTS = f"{BODY}/baseLink/newton_convex_parts"
# Per-shape collision settings a part must carry exactly as the hull build's collider does.
SETTINGS = (
    "shape_flags",
    "shape_gap",
    "shape_margin",
    "shape_collision_group",
    "shape_is_solid",
    "shape_material_mu",
    "shape_material_restitution",
    "shape_material_ke",
    "shape_material_kd",
    "shape_material_kf",
    "shape_material_ka",
    "shape_material_kh",
    "shape_material_mu_rolling",
    "shape_material_mu_torsional",
)


# Function scope: the tree is bound per test.
@pytest.fixture
def parts() -> ConvexParts:
    return load_convex_parts(PEG_PARTS, PEG_USD)


def spawn_peg(scale: float, *, hull: bool) -> Usd.Stage:
    """peg93 referenced at ``BODY`` the way the insertion spawn leaves it: scaled, off the
    env origin, its collision mesh with the frame physics' contact and rest offsets, and on
    the hull build the mesh as a convex hull."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.Scene.Define(stage, "/physicsScene")
    UsdGeom.Xform.Define(stage, "/World/envs/env_0").AddTranslateOp().Set(Gf.Vec3d(1.0, 2.0, 0.0))
    UsdGeom.Xform.Define(stage, "/World/envs/env_0/object")
    root = stage.DefinePrim(BODY, "Xform")
    root.GetReferences().AddReference(local_path(PEG_USD))
    body = UsdGeom.Xformable(root)
    body.AddTranslateOp().Set(Gf.Vec3d(0.1, 0.0, 0.3))
    body.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))
    mesh = stage.GetPrimAtPath(MESH)
    mesh.AddAppliedSchema("PhysxCollisionAPI")
    mesh.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.001)
    mesh.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)
    if hull:
        UsdPhysics.MeshCollisionAPI(mesh).GetApproximationAttr().Set("convexHull")
    return stage


def build(stage: Usd.Stage) -> newton.Model:
    """The CPU model Newton's importer builds of ``stage`` under the Newton and PhysX schema
    resolvers, as Isaac Lab imports a prototype."""
    builder = newton.ModelBuilder()
    builder.add_usd(
        stage,
        schema_resolvers=[newton.usd.SchemaResolverNewton(), newton.usd.SchemaResolverPhysx()],
    )
    return builder.finalize(device="cpu")


def parts_peg(parts: ConvexParts, scale: float = 1.0) -> tuple[Usd.Stage, BodyMass]:
    stage = spawn_peg(scale, hull=False)
    hull_mass = importer_body_mass(stage, BODY)
    author_convex_parts(stage, BODY, parts, hull_mass)
    return stage, hull_mass


@pytest.mark.parametrize("scale", [1.0, 1.3])
def test_parts_build_keeps_the_hull_builds_mass_and_collision_settings(
    parts: ConvexParts, scale: float
) -> None:
    hull = build(spawn_peg(scale, hull=True))
    hull_body = hull.body_label.index(BODY)
    hull_mesh = hull.shape_label.index(MESH)
    stage, hull_mass = parts_peg(parts, scale)
    assert hull_mass.mass == hull.body_mass.numpy()[hull_body]
    assert np.array_equal(hull_mass.com, hull.body_com.numpy()[hull_body])
    assert np.array_equal(hull_mass.inertia, hull.body_inertia.numpy()[hull_body])

    model = build(stage)
    check_convex_parts(model, [BODY], parts, [hull_mass])
    body = model.body_label.index(BODY)
    assert model.body_mass.numpy()[body] == hull_mass.mass
    assert np.array_equal(model.body_inertia.numpy()[body], hull_mass.inertia)
    np.testing.assert_allclose(model.body_com.numpy()[body], hull_mass.com, rtol=0, atol=1e-9)
    for name in parts.part_names:
        part = model.shape_label.index(f"{PARTS}/{name}")
        for setting in SETTINGS:
            assert np.array_equal(
                getattr(model, setting).numpy()[part], getattr(hull, setting).numpy()[hull_mesh]
            ), (name, setting)


def _move_point(stage: Usd.Stage) -> None:
    points = UsdGeom.Mesh(stage.GetPrimAtPath(f"{PARTS}/part_05")).GetPointsAttr()
    moved = list(points.Get())
    moved[0] = moved[0] + Gf.Vec3f(0.0, 0.0, 1e-4)
    points.Set(moved)


def _reweigh(stage: Usd.Stage) -> None:
    UsdPhysics.MassAPI(stage.GetPrimAtPath(BODY)).GetMassAttr().Set(0.11)


@pytest.mark.parametrize(
    ("tamper", "refusal"),
    [
        pytest.param(
            lambda stage: stage.GetPrimAtPath(f"{PARTS}/part_05").SetActive(False),
            r"collides as .*not the 14 committed parts",
            id="missing_part",
        ),
        pytest.param(
            _move_point, r"part_05's convex mesh is not its committed points", id="corrupt_part"
        ),
        pytest.param(
            lambda stage: (
                UsdGeom.Xformable(stage.GetPrimAtPath(f"{PARTS}/part_05"))
                .AddTranslateOp()
                .Set(Gf.Vec3d(0.0, 0.0, 0.002))
            ),
            r"part_05 sits at .*not the body frame",
            id="same_count_wrong_transform",
        ),
        pytest.param(
            lambda stage: (
                UsdGeom.Xformable(stage.GetPrimAtPath(f"{PARTS}/part_05"))
                .AddScaleOp()
                .Set(Gf.Vec3f(1.1, 1.1, 1.1))
            ),
            r"part_05 scale .*differs from the authored mesh's",
            id="wrong_scale",
        ),
        pytest.param(
            lambda stage: (
                UsdPhysics.CollisionAPI(stage.GetPrimAtPath(MESH))
                .GetCollisionEnabledAttr()
                .Set(True)
            ),
            r"the authored mesh baseLink/collisions still collides",
            id="mesh_collides",
        ),
        pytest.param(
            _reweigh, r"mass 0.10999.*differ from the hull build's 0.1000", id="wrong_mass"
        ),
    ],
)
def test_gate_refuses_a_model_that_differs_from_the_parts(
    parts: ConvexParts, tamper: Callable[[Usd.Stage], None], refusal: str
) -> None:
    stage, hull_mass = parts_peg(parts)
    tamper(stage)
    with pytest.raises(ValueError, match=refusal):
        check_convex_parts(build(stage), [BODY], parts, [hull_mass])


def test_gate_refuses_a_hull_model(parts: ConvexParts) -> None:
    stage = spawn_peg(1.0, hull=True)
    with pytest.raises(ValueError, match="the authored mesh baseLink/collisions still collides"):
        check_convex_parts(build(stage), [BODY], parts, [importer_body_mass(stage, BODY)])


def test_gate_refuses_a_part_that_collides_only_with_particles(parts: ConvexParts) -> None:
    stage, hull_mass = parts_peg(parts)
    model = build(stage)
    part = model.shape_label.index(f"{PARTS}/part_05")
    flags = model.shape_flags.numpy()  # the CPU array's own memory
    flags[part] &= ~int(newton.ShapeFlags.COLLIDE_SHAPES)
    assert flags[part] & int(newton.ShapeFlags.COLLIDE_PARTICLES)
    with pytest.raises(ValueError, match="part_05 does not collide with shapes"):
        check_convex_parts(model, [BODY], parts, [hull_mass])


def test_gate_refuses_a_nonfinite_center_of_mass(parts: ConvexParts) -> None:
    stage, hull_mass = parts_peg(parts)
    model = build(stage)
    model.body_com.numpy()[model.body_label.index(BODY), 0] = np.nan  # the CPU array's memory
    with pytest.raises(ValueError, match=r"COM \[nan, .*differ from the hull build's"):
        check_convex_parts(model, [BODY], parts, [hull_mass])


def test_gate_refuses_a_missing_body(parts: ConvexParts) -> None:
    stage, hull_mass = parts_peg(parts)
    other = MESH_OBJECT_PRIM_TEMPLATE.format(1)
    with pytest.raises(ValueError, match=f"{other} .*the model has no body with that label"):
        check_convex_parts(build(stage), [BODY, other], parts, [hull_mass, hull_mass])


def test_authoring_needs_the_collision_mesh(parts: ConvexParts) -> None:
    stage = spawn_peg(1.0, hull=False)
    stage.GetPrimAtPath(MESH).RemoveAPI(UsdPhysics.CollisionAPI)
    with pytest.raises(ValueError, match="baseLink/collisions is not a collision mesh"):
        author_convex_parts(stage, BODY, parts, importer_body_mass(stage, BODY))


def test_importer_mass_needs_a_body() -> None:
    with pytest.raises(ValueError, match="builds no body at /World/envs/env_0/object"):
        importer_body_mass(spawn_peg(1.0, hull=False), "/World/envs/env_0/object")


def test_stage_meshes_do_not_see_the_parts(parts: ConvexParts) -> None:
    regex = MESH_OBJECT_PRIM_TEMPLATE.format(".*")
    index, scale, meshes = collect_stage_meshes(regex, 1, "cpu", spawn_peg(1.0, hull=False))
    stage, _ = parts_peg(parts)
    index_p, scale_p, meshes_p = collect_stage_meshes(regex, 1, "cpu", stage)
    assert torch.equal(index, index_p) and torch.equal(scale, scale_p)
    assert np.array_equal(meshes[0].points.numpy(), meshes_p[0].points.numpy())
    assert np.array_equal(meshes[0].indices.numpy(), meshes_p[0].indices.numpy())


def test_object_point_cloud_does_not_see_the_parts(
    monkeypatch: pytest.MonkeyPatch, parts: ConvexParts
) -> None:
    import isaaclab.sim as sim_utils

    if "omni.usd" not in sys.modules:
        try:
            import omni.usd  # noqa: F401
        except ImportError:
            omni = sys.modules.setdefault("omni", types.ModuleType("omni"))
            monkeypatch.setitem(sys.modules, "omni.usd", types.ModuleType("omni.usd"))
            omni.usd = sys.modules["omni.usd"]
    from dextrah.geometry import point_cloud

    clouds = []
    for stage in (spawn_peg(1.0, hull=False), parts_peg(parts)[0]):
        context = types.SimpleNamespace(get_stage=lambda stage=stage: stage)
        monkeypatch.setattr(
            sys.modules["omni.usd"], "get_context", lambda c=context: c, raising=False
        )
        with sim_utils.use_stage(stage):
            clouds.append(
                point_cloud.sample_object_point_cloud(
                    1, 64, MESH_OBJECT_PRIM_TEMPLATE.format(".*"), seed=3
                )
            )
    assert torch.equal(clouds[0], clouds[1])


def spawn_source(
    monkeypatch: pytest.MonkeyPatch,
    backend: PhysicsBackend,
    collider: AuthoredMeshHull | CommittedConvexParts,
) -> tuple[MeshObjectSourceNode, Usd.Stage]:
    """The FMB peg's clone-plan source on ``backend`` with ``collider``, its scene set up on a
    fresh stage (the Isaac Lab views faked)."""
    import isaaclab.assets
    import isaaclab.sim as sim_utils

    cfg = MeshObjectSourceNodeCfg(
        usd_path=PEG_USD,
        usd_subprim_path="",
        spawn_objects_per_env=False,
        renderer_type="isaac_rtx",
        newton_collider=collider,
        spawn_frame=frame(),
        **PEG_PHYSICS,
    )
    _, node, _, _, env = mesh_graph(cfg, inputs=())
    env.physics_backend = backend
    monkeypatch.setattr(isaaclab.assets, "RigidObject", lambda cfg: types.SimpleNamespace(cfg=cfg))
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    with sim_utils.use_stage(stage):
        node.setup_scene()
    return node, stage


def test_physx_spawn_ignores_the_newton_collider(monkeypatch: pytest.MonkeyPatch) -> None:
    hull, hull_stage = spawn_source(monkeypatch, PhysicsBackend.PHYSX, AuthoredMeshHull())
    parts, parts_stage = spawn_source(monkeypatch, PhysicsBackend.PHYSX, PEG_PARTS)
    assert parts_stage.ExportToString() == hull_stage.ExportToString()
    approximation = UsdPhysics.MeshCollisionAPI(parts_stage.GetPrimAtPath(MESH))
    assert approximation.GetApproximationAttr().Get() == "sdf"
    for node, record in ((hull, AuthoredMeshHull()), (parts, PEG_PARTS)):
        assert node._newton_hull_masses == {
            MESH_OBJECT_PRIM_TEMPLATE.format(k): None for k in range(N)
        }
        assert node.env._mesh_object_newton_collider == record


def test_newton_hull_spawn_authors_no_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    node, stage = spawn_source(monkeypatch, PhysicsBackend.NEWTON, AuthoredMeshHull())
    assert not stage.GetPrimAtPath(PARTS).IsValid()
    assert UsdPhysics.CollisionAPI(stage.GetPrimAtPath(MESH)).GetCollisionEnabledAttr().Get()
    assert (
        UsdPhysics.MeshCollisionAPI(stage.GetPrimAtPath(MESH)).GetApproximationAttr().Get()
        == "convexHull"
    )
    assert set(node._newton_hull_masses.values()) == {None}


def test_newton_parts_spawn_passes_the_gate_in_every_world(
    monkeypatch: pytest.MonkeyPatch, parts: ConvexParts
) -> None:
    """Every env's body is its prototype's replica (the clone plan routes env_K <- env_0 here),
    and the authoring graph's gate holds each to the prototype's hull mass."""
    node, stage = spawn_source(monkeypatch, PhysicsBackend.NEWTON, PEG_PARTS)
    assert (
        UsdPhysics.CollisionAPI(stage.GetPrimAtPath(MESH)).GetCollisionEnabledAttr().Get() is False
    )
    record = node._newton_hull_masses
    assert list(record) == [MESH_OBJECT_PRIM_TEMPLATE.format(k) for k in range(N)]
    assert len({id(mass) for mass in record.values()}) == 1
    model = _replicate_and_build(monkeypatch, stage)
    node._check_built_model()
    _randomize_mass(model)
    with pytest.raises(ValueError, match="differ from the hull build's"):
        node._check_built_model()


def _replicate_and_build(monkeypatch: pytest.MonkeyPatch, stage: Usd.Stage) -> newton.Model:
    """Replicate env_0's body to every env (as the cloner does) and serve the built model."""
    from isaaclab.sim import SimulationContext

    layer = stage.GetRootLayer()
    for k in range(1, N):
        Sdf.CopySpec(layer, BODY, layer, MESH_OBJECT_PRIM_TEMPLATE.format(k))
    UsdPhysics.Scene.Define(stage, "/physicsScene")
    model = build(stage)
    sim = types.SimpleNamespace(
        backend_manager=types.SimpleNamespace(backend=types.SimpleNamespace(model=model))
    )
    monkeypatch.setattr(SimulationContext, "instance", classmethod(lambda cls: sim))
    return model


def _randomize_mass(model: newton.Model) -> None:
    """Scale every body's mass and inertia as Isaac Lab's mass randomization does."""
    model.body_mass.numpy()[:] *= 1.7
    model.body_inertia.numpy()[:] *= 1.7


def _bind(
    source: MeshObjectSourceNode, collider: AuthoredMeshHull | CommittedConvexParts
) -> MeshObjectSourceNode:
    """A swapped graph's object source stating ``collider``, bound to ``source``'s live stage."""
    from dex_tensors.engine import build as build_graph

    cfg = MeshObjectSourceNodeCfg(
        usd_path=PEG_USD,
        usd_subprim_path="",
        spawn_objects_per_env=False,
        renderer_type="isaac_rtx",
        newton_collider=collider,
        spawn_frame=frame(),
        **PEG_PHYSICS,
    )
    with build_graph("swap", info=INFO, profile=types.SimpleNamespace(active_arms=[0])):
        node = cfg.make(source.env)
    node.bind_scene()
    return node


def test_a_swapped_graph_does_not_recheck_a_randomized_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mass randomization moves the live masses after the first check; a swapped graph binds
    the stage the authoring graph checked and does not refuse it."""
    source, stage = spawn_source(monkeypatch, PhysicsBackend.NEWTON, PEG_PARTS)
    _randomize_mass(_replicate_and_build(monkeypatch, stage))
    _bind(source, PEG_PARTS)._check_built_model()


@pytest.mark.parametrize(
    ("authored", "stated"), [(PEG_PARTS, AuthoredMeshHull()), (AuthoredMeshHull(), PEG_PARTS)]
)
def test_a_swapped_graph_must_state_the_authored_collider(
    monkeypatch: pytest.MonkeyPatch,
    authored: AuthoredMeshHull | CommittedConvexParts,
    stated: AuthoredMeshHull | CommittedConvexParts,
) -> None:
    source, _ = spawn_source(monkeypatch, PhysicsBackend.NEWTON, authored)
    with pytest.raises(RuntimeError, match="live stage's objects were authored with .*rebuild"):
        _bind(source, stated)


def test_physx_binds_either_collider(monkeypatch: pytest.MonkeyPatch) -> None:
    source, _ = spawn_source(monkeypatch, PhysicsBackend.PHYSX, AuthoredMeshHull())
    _bind(source, PEG_PARTS)
