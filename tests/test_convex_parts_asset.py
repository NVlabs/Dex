"""Frozen collider identity and independent geometric checks; never run CoACD here.

Coverage samples bound the error at those samples, not the unsampled surface. The
seat sweep intersects entire horizontal sections, sampled at 1 mm through the board
and 5 mm along insertion. It does not certify arbitrary rotations or continuous motion.
GPU seat/drop qualification remains separate from these asset checks.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import shapely
import trimesh
from numpy.typing import NDArray
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from dextrah.assets.tree_paths import FMB_OBJECTS_TREE, TREE_REFERENCE_PREFIX, tree_file, tree_path
from dextrah.program.mesh_colliders import load_convex_parts
from dextrah.program.specs.insertion import (
    BOARD571_USD,
    PEG93_BOARD571,
    PEG93_CONVEX_PARTS,
    PEG93_USD,
)

pytestmark = pytest.mark.asset_trees(FMB_OBJECTS_TREE)

ROOT = Path(__file__).resolve().parents[1]
PARTS_SHA256 = "4bf82ccb523c4dc0013f8a6efc5603b471f38fdde2822b8a8e51aefe42cc84c4"
# One sixth of the nominal 1.5 mm radial clearance; applies to sampled source coverage.
COVERAGE_TOL_M = 0.00025


def _mesh(prim: Usd.Prim) -> trimesh.Trimesh:
    mesh = UsdGeom.Mesh(prim)
    assert mesh
    assert not mesh.GetOrderedXformOps()
    assert np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3)
    assert np.isfinite(np.asarray(mesh.GetPointsAttr().Get())).all()
    return trimesh.Trimesh(
        np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64),
        np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3),
        process=True,
    )


def _parts_dir() -> Path:
    """The published decomposition's directory in the bound tree."""
    return tree_file(FMB_OBJECTS_TREE, "colliders/peg93_convex_parts")


# Function scope: the tree is bound per test.
@pytest.fixture
def parts() -> tuple[trimesh.Trimesh, ...]:
    stage = Usd.Stage.Open(str(_parts_dir() / "parts.usda"))
    return tuple(_mesh(prim) for prim in stage.GetDefaultPrim().GetChildren())


@pytest.fixture
def source() -> trimesh.Trimesh:
    stage = Usd.Stage.Open(str(tree_file(FMB_OBJECTS_TREE, "USD/peg93.usd")))
    return _mesh(stage.GetPrimAtPath("/peg93/baseLink/collisions"))


def test_frozen_asset_identity_and_frame() -> None:
    parts_dir = _parts_dir()
    manifest = json.loads((parts_dir / "manifest.json").read_text())
    assert manifest["schema"] == 1
    assert manifest["part_count"] == 14
    assert manifest["parts_sha256"] == PARTS_SHA256
    assert (
        hashlib.sha256((parts_dir / manifest["parts_file"]).read_bytes()).hexdigest()
        == PARTS_SHA256
    )
    generator = manifest["generator"]
    # script_sha256 is the generator revision that baked these parts; the script has since
    # changed only how it locates its source, so the record is not compared to the file.
    assert (ROOT / generator["script"]).is_file()
    assert all(generator[key] for key in ("coacd", "trimesh", "numpy", "scipy", "usd", "python"))
    assert manifest["frame"] == "source mesh prim local = body frame"
    assert manifest["units"] == "m"

    source_stage = Usd.Stage.Open(str(tree_path(TREE_REFERENCE_PREFIX + manifest["source_usd"])))
    source_prim = source_stage.GetPrimAtPath(manifest["source_prim"])
    source_mesh = UsdGeom.Mesh(source_prim)
    points = np.asarray(source_mesh.GetPointsAttr().Get(), dtype="<f8")
    counts = np.asarray(source_mesh.GetFaceVertexCountsAttr().Get(), dtype="<i8")
    indices = np.asarray(source_mesh.GetFaceVertexIndicesAttr().Get(), dtype="<i8")
    assert (
        hashlib.sha256(points.tobytes() + counts.tobytes() + indices.tobytes()).hexdigest()
        == manifest["source_mesh_sha256"]
    )
    while not source_prim.IsPseudoRoot():
        assert not UsdGeom.Xformable(source_prim).GetOrderedXformOps()
        source_prim = source_prim.GetParent()

    stage = Usd.Stage.Open(str(parts_dir / manifest["parts_file"]))
    for authored_stage in (source_stage, stage):
        assert UsdGeom.GetStageMetersPerUnit(authored_stage) == 1.0
        assert UsdGeom.GetStageUpAxis(authored_stage) == "Z"
    root = stage.GetDefaultPrim()
    assert str(root.GetPath()) == "/convex_parts"
    assert not UsdGeom.Xformable(root).GetOrderedXformOps()
    assert [prim.GetName() for prim in root.GetChildren()] == [f"part_{i:02d}" for i in range(14)]
    for prim in root.GetChildren():
        assert prim.IsA(UsdGeom.Mesh)
        vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
        assert 4 <= len(vertices) <= 64
        assert len(np.unique(vertices, axis=0)) == len(vertices)
        assert UsdGeom.Imageable(prim).GetPurposeAttr().Get() == "guide"
        assert UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
        assert UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == "convexHull"


def test_runtime_loader_reads_the_frozen_geometry() -> None:
    loaded = load_convex_parts(PEG93_CONVEX_PARTS, PEG93_USD)
    stage = Usd.Stage.Open(str(_parts_dir() / "parts.usda"))
    children = stage.GetDefaultPrim().GetChildren()
    assert loaded.part_names == tuple(prim.GetName() for prim in children)
    for points, prim in zip(loaded.points, children, strict=True):
        np.testing.assert_array_equal(points, np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get()))


def test_each_part_is_a_finite_convex_volume_below_importer_cap(
    parts: tuple[trimesh.Trimesh, ...],
) -> None:
    for index, part in enumerate(parts):
        assert np.isfinite(part.vertices).all(), index
        assert 4 <= len(part.vertices) <= 64, index
        assert part.is_volume, index
        assert part.volume > 1e-12, index
        hull = ConvexHull(part.vertices)
        assert set(hull.vertices) == set(range(len(part.vertices))), index
        assert part.volume == pytest.approx(hull.volume, rel=1e-6, abs=1e-14), index


def _union_distances(
    points: NDArray[np.float64], parts: tuple[trimesh.Trimesh, ...]
) -> NDArray[np.float64]:
    """Distance (N,) of body-frame points (N, 3) to the closed convex union, in m."""
    distances = np.full(len(points), np.inf)
    for part in parts:
        equations = ConvexHull(part.vertices).equations
        inside = np.all(points @ equations[:, :3].T + equations[:, 3] <= 1e-10, axis=1)
        distances[inside] = 0.0
    outside = distances > 0
    if outside.any():
        for part in parts:
            _, distance, _ = trimesh.proximity.closest_point(part, points[outside])
            distances[outside] = np.minimum(distances[outside], distance)
    return distances


def test_parts_cover_source_surface_and_interior(
    parts: tuple[trimesh.Trimesh, ...], source: trimesh.Trimesh
) -> None:
    assert source.is_volume
    samples, _ = trimesh.sample.sample_surface(source, 8192, seed=42)
    rng = np.random.default_rng(42)
    # Closed sections avoid ray-parity ambiguity at the peg's coplanar faces.
    interior_sections = []
    low, high = source.bounds
    for z_m in np.linspace(low[2], high[2], 33)[:-1] + (high[2] - low[2]) / 64:
        xy = rng.uniform(low[:2], high[:2], size=(256, 2))
        inside = shapely.contains_xy(_section(source, z_m), xy[:, 0], xy[:, 1])
        interior_sections.append(np.column_stack((xy[inside], np.full(inside.sum(), z_m))))
    interior = np.concatenate(interior_sections)
    assert len(interior) > 1000
    samples = np.concatenate((source.vertices, source.triangles_center, samples, interior))
    distances = _union_distances(samples, parts)
    assert distances.max() <= COVERAGE_TOL_M, float(distances.max())
    # Sum includes overlap; coupled with coverage it limits gross excess material,
    # but is deliberately not called union volume.
    ratio = sum(part.volume for part in parts) / source.volume
    assert 0.99 <= ratio <= 1.01, ratio


def test_union_distance_oracle_on_separated_boxes() -> None:
    boxes = tuple(
        trimesh.creation.box(extents=(2, 2, 2)).apply_translation((x, 0, 0)) for x in (-2, 2)
    )
    points = np.array(((0, 0, 0), (-2, 0, 0), (3.5, 0, 0), (0, 2, 0)), dtype=np.float64)
    np.testing.assert_allclose(_union_distances(points, boxes), (1, 0, 0.5, np.sqrt(2)))


def _section(mesh: trimesh.Trimesh, z_m: float) -> shapely.Geometry:
    path = mesh.section(plane_origin=(0, 0, z_m), plane_normal=(0, 0, 1))
    if path is None:
        return shapely.GeometryCollection()
    planar, _ = path.to_2D(to_2D=np.eye(4))
    assert planar.is_closed
    return shapely.union_all(planar.polygons_full)


def test_seated_and_translated_parts_clear_board_slot(parts: tuple[trimesh.Trimesh, ...]) -> None:
    stage = Usd.Stage.Open(str(tree_path(BOARD571_USD)))
    board = _mesh(stage.GetPrimAtPath("/board571/baseLink/collisions"))
    relation = PEG93_BOARD571
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat(relation.object_quat_in_fixture_xyzw).as_matrix()
    transform[:3, 3] = relation.object_position_in_fixture_m
    axis = np.asarray(relation.insertion_axis_local)
    heights = np.arange(board.bounds[0, 2] + 0.0005, board.bounds[1, 2], 0.001)
    sections = tuple(_section(board, z) for z in heights)
    assert len(sections) >= 10
    for lift_m in np.arange(0, 0.0601, 0.005):
        placed = transform.copy()
        placed[:3, 3] -= lift_m * axis
        for part in parts:
            moved = part.copy().apply_transform(placed)
            for z, material in zip(heights, sections, strict=True):
                section = _section(moved, z)
                # A tiny numerical area tolerance (0.001 mm²), not exact zero overlap.
                assert section.intersection(material).area <= 1e-9, (lift_m, z)
    # A 5 mm lateral shift exceeds the nominal 1.5 mm clearance. This control
    # proves the board/seat reader detects a blocked insertion.
    transform[0, 3] += 0.005
    blocked_area = 0.0
    for part in parts:
        moved = part.copy().apply_transform(transform)
        for z, material in zip(heights, sections, strict=True):
            blocked_area += _section(moved, z).intersection(material).area
    assert blocked_area > 1e-5
