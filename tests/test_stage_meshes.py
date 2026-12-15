"""collect_stage_meshes on a composed Usd.Stage (no Isaac): the surface-query
mesh table is keyed by geometry alone, the spawned root scale rides along
per env and is applied in the warp query, and a primitive Cube's local scale
lands exactly once."""

import numpy as np
import pytest
import torch

pxr = pytest.importorskip("pxr")
wp = pytest.importorskip("warp")
from pxr import Gf, Usd, UsdGeom  # noqa: E402

from dextrah.geometry.closest_points import query_min_distances  # noqa: E402
from dextrah.geometry.stage_meshes import collect_stage_meshes  # noqa: E402

REGEX = "/World/envs/env_.*/object/grasp_object"
# a closed cube of half extent 1 as a UsdGeom.Mesh (quads)
_CUBE_POINTS = [
    (-1, -1, -1),
    (1, -1, -1),
    (1, 1, -1),
    (-1, 1, -1),
    (-1, -1, 1),
    (1, -1, 1),
    (1, 1, 1),
    (-1, 1, 1),
]
_CUBE_FACES = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 4, 7, 3)]


@pytest.fixture(scope="module", autouse=True)
def _warp():
    wp.init()


def _author_geometry(stage, root_path: str, geometry: dict) -> None:
    """The asset's geometry under a plain baseLink below ``root_path``."""
    link = root_path + "/baseLink"
    UsdGeom.Xform.Define(stage, link)
    if geometry["kind"] == "mesh":
        mesh = UsdGeom.Mesh.Define(stage, link + "/collisions")
        h = geometry["half"]
        mesh.GetPointsAttr().Set([Gf.Vec3f(h * x, h * y, h * z) for x, y, z in _CUBE_POINTS])
        mesh.GetFaceVertexCountsAttr().Set([4] * len(_CUBE_FACES))
        mesh.GetFaceVertexIndicesAttr().Set([k for face in _CUBE_FACES for k in face])
    elif geometry["kind"] == "cube":
        cube = UsdGeom.Cube.Define(stage, link + "/collisions")
        cube.GetSizeAttr().Set(geometry["size"])
        cube.AddScaleOp().Set(Gf.Vec3d(*geometry["scale"]))
    else:
        raise ValueError(geometry["kind"])


def _author_env(stage, i: int, root_scale, geometry: dict, instanceable: bool = False) -> None:
    """One env's object tree the way the object source spawns it: the env
    namespace carries the cloner offset, the spawned root its pose AND the
    per-env scale. A plain root holds the asset's geometry directly; an
    instanceable root references a shared prototype, so its geometry prims
    are instance proxies."""
    env = UsdGeom.Xform.Define(stage, f"/World/envs/env_{i}")
    env.AddTranslateOp().Set(Gf.Vec3d(2.0 * i, 0.0, 0.0))
    root_path = f"/World/envs/env_{i}/object/grasp_object"
    root = UsdGeom.Xform.Define(stage, root_path)
    root.AddTranslateOp().Set(Gf.Vec3d(-0.5, 0.0, 0.5))
    root.AddOrientOp().Set(Gf.Quatf(0.7071068, 0.0, 0.0, 0.7071068))  # 90 deg about z
    root.AddScaleOp().Set(Gf.Vec3d(*root_scale))
    if instanceable:
        proto_path = f"/World/prototypes/asset_{i}"
        UsdGeom.Xform.Define(stage, proto_path)
        _author_geometry(stage, proto_path, geometry)
        root.GetPrim().GetReferences().AddInternalReference(proto_path)
        root.GetPrim().SetInstanceable(True)
    else:
        _author_geometry(stage, root_path, geometry)


def _stage(envs):
    stage = Usd.Stage.CreateInMemory()
    for i, (root_scale, geometry) in enumerate(envs):
        _author_env(stage, i, root_scale, geometry)
    return stage


def _uniform(s: float):
    return (s, s, s)


def _points(mesh) -> np.ndarray:
    return mesh.points.numpy()


def _query(mesh, scale: float, points: list, max_depth: float = 2.0) -> torch.Tensor:
    """Distances from ``points`` to ``mesh`` spawned at ``scale`` with the body at the origin."""
    pts = torch.tensor(points, dtype=torch.float32).reshape(1, -1, 3)
    ids = torch.tensor([[int(mesh.id)]], dtype=torch.int64)
    transforms = torch.tensor([[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]], dtype=torch.float32)
    scales = torch.tensor([[scale]], dtype=torch.float32)
    min_d, _ = query_min_distances(pts, ids, transforms, scales, max_depth)
    return min_d[0]


def test_one_mesh_at_four_scales_is_one_table_entry_with_the_scales_recorded():
    scales = [0.5, 0.7, 0.9, 1.1]
    stage = _stage([(_uniform(s), {"kind": "mesh", "half": 0.05}) for s in scales])
    index, scale, meshes = collect_stage_meshes(REGEX, 4, "cpu", stage=stage)
    assert len(meshes) == 1
    assert torch.equal(index, torch.zeros(4, dtype=torch.long))
    assert torch.allclose(scale, torch.tensor(scales))
    # the one mesh is the asset's geometry in the root's unscaled frame
    assert np.allclose(np.abs(_points(meshes[0])), 0.05)


def test_root_scale_rides_along_instead_of_scaling_the_vertices():
    stage = _stage([(_uniform(2.0), {"kind": "mesh", "half": 1.0})])
    index, scale, meshes = collect_stage_meshes(REGEX, 1, "cpu", stage=stage)
    assert torch.equal(index, torch.zeros(1, dtype=torch.long))
    assert torch.allclose(scale, torch.tensor([2.0]))
    pts = _points(meshes[0])
    assert pts.min() == pytest.approx(-1.0) and pts.max() == pytest.approx(1.0)
    # the query sees the spawned size: a cube of half extent 2 in the body frame
    d = _query(meshes[0], 2.0, [[0.0, 0.0, 2.0 + 0.1], [0.0, 0.0, 1.0]])
    assert torch.allclose(d, torch.tensor([0.1, -1.0]), atol=1e-5)


def test_cube_local_scale_lands_exactly_once():
    """Isaac Lab's spawn_cuboid encodes a (0.2, 0.1, 0.1) cuboid as a Cube of size 0.1 with
    xformOp:scale (2, 1, 1); under a root spawned at 0.5 the query geometry is 0.1 x 0.05 x 0.05."""
    stage = _stage([(_uniform(0.5), {"kind": "cube", "size": 0.1, "scale": (2.0, 1.0, 1.0)})])
    _, scale, meshes = collect_stage_meshes(REGEX, 1, "cpu", stage=stage)
    assert torch.allclose(scale, torch.tensor([0.5]))
    pts = _points(meshes[0])
    assert np.allclose(pts.max(axis=0) - pts.min(axis=0), [0.2, 0.1, 0.1])
    d = _query(
        meshes[0],
        0.5,
        [[0.05 + 0.03, 0.0, 0.0], [0.0, 0.025 + 0.02, 0.0], [0.0, 0.0, 0.025 + 0.04]],
    )
    assert torch.allclose(d, torch.tensor([0.03, 0.02, 0.04]), atol=1e-5)


def test_each_env_maps_to_its_own_geometry_across_scales():
    big, small = {"kind": "mesh", "half": 0.08}, {"kind": "mesh", "half": 0.03}
    stage = _stage(
        [(_uniform(1.0), big), (_uniform(0.8), small), (_uniform(0.6), big), (_uniform(1.1), small)]
    )
    index, scale, meshes = collect_stage_meshes(REGEX, 4, "cpu", stage=stage)
    assert len(meshes) == 2
    assert index.tolist() == [0, 1, 0, 1]
    assert torch.allclose(scale, torch.tensor([1.0, 0.8, 0.6, 1.1]))
    assert np.allclose(np.abs(_points(meshes[0])), 0.08) and np.allclose(
        np.abs(_points(meshes[1])), 0.03
    )


def test_instanceable_roots_expose_their_geometry_and_hash_with_plain_ones():
    """Library assets are spawned as instanceable references (the geometry
    prims are instance proxies); they must be walked, read and placed like
    plain prims, and an instanceable env and a plain env of the same asset
    are the same mesh."""
    stage = Usd.Stage.CreateInMemory()
    _author_env(stage, 0, _uniform(0.7), {"kind": "mesh", "half": 0.05}, instanceable=True)
    _author_env(stage, 1, _uniform(1.0), {"kind": "mesh", "half": 0.05})
    _author_env(
        stage,
        2,
        _uniform(0.5),
        {"kind": "cube", "size": 0.1, "scale": (2.0, 1.0, 1.0)},
        instanceable=True,
    )
    assert stage.GetPrimAtPath("/World/envs/env_0/object/grasp_object").IsInstance()
    assert stage.GetPrimAtPath(
        "/World/envs/env_0/object/grasp_object/baseLink/collisions"
    ).IsInstanceProxy()
    index, scale, meshes = collect_stage_meshes(REGEX, 3, "cpu", stage=stage)
    assert len(meshes) == 2
    assert index.tolist() == [0, 0, 1]
    assert torch.allclose(scale, torch.tensor([0.7, 1.0, 0.5]))
    assert np.allclose(np.abs(_points(meshes[0])), 0.05)
    pts = _points(meshes[1])
    assert np.allclose(pts.max(axis=0) - pts.min(axis=0), [0.2, 0.1, 0.1])


def test_inactive_geometry_is_not_walked():
    """Both the Isaac Lab stage walk this replaces and Usd.PrimRange skip
    deactivated prims (default prim predicate)."""
    stage = _stage([(_uniform(1.0), {"kind": "mesh", "half": 0.05})])
    stage.GetPrimAtPath("/World/envs/env_0/object/grasp_object/baseLink").SetActive(False)
    with pytest.raises(KeyError, match="no geometry prims"):
        collect_stage_meshes(REGEX, 1, "cpu", stage=stage)


def test_non_uniform_root_scale_fails_loud():
    stage = _stage(
        [
            (_uniform(1.0), {"kind": "mesh", "half": 0.05}),
            ((1.0, 2.0, 1.0), {"kind": "mesh", "half": 0.05}),
        ]
    )
    with pytest.raises(ValueError, match="non-uniform"):
        collect_stage_meshes(REGEX, 2, "cpu", stage=stage)


def test_missing_root_or_geometry_fails_loud():
    stage = _stage([(_uniform(1.0), {"kind": "mesh", "half": 0.05})])
    with pytest.raises(KeyError, match="no prim at"):
        collect_stage_meshes(REGEX, 2, "cpu", stage=stage)
    UsdGeom.Xform.Define(stage, "/World/envs/env_1/object/grasp_object")
    with pytest.raises(KeyError, match="no geometry prims"):
        collect_stage_meshes(REGEX, 2, "cpu", stage=stage)
