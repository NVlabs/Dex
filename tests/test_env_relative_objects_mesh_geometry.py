"""Exact mesh sharing stays local to one build and leaves row ownership intact."""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp

from dextrah.geometry import env_relative_objects, object_meshes
from dextrah.geometry.env_relative_objects import EnvRelativeObjects


class Mesh:
    def __init__(self, mesh_id: int, points: np.ndarray, indices: np.ndarray) -> None:
        self.id = mesh_id
        self.points = points.copy()
        self.indices = indices.copy()


def owner(num_envs: int) -> SimpleNamespace:
    return SimpleNamespace(
        objects=[object()],
        prim_paths=[[str(index) for index in range(num_envs)]],
        num_envs=num_envs,
        device="cpu",
        stage=SimpleNamespace(GetPrimAtPath=lambda path: path),
        object_meshes=[[]],
        object_mesh_ids=torch.full((num_envs, 1), -7, dtype=torch.int64),
    )


def triangle(offset: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    return np.array([[0, 0, offset], [1, 0, offset], [0, 1, offset]], dtype=np.float32), np.arange(
        3, dtype=np.int32
    )


def test_equal_geometry_shares_within_call_but_not_across_calls_or_owners(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refs = []
    reads = []

    def geometry(path):
        reads.append(path)
        return triangle()

    def convert(points, indices, device):
        mesh = Mesh(100 + len(refs), points, indices)
        refs.append(weakref.ref(mesh))
        return mesh

    monkeypatch.setattr(env_relative_objects, "get_warp_mesh_geometry", geometry)
    monkeypatch.setattr(env_relative_objects, "convert_to_warp_mesh", convert)
    first = owner(4)
    EnvRelativeObjects.process_meshes(first)
    assert len(refs) == 1
    assert len(reads) == 4  # Each authored environment is still inspected.
    assert len(first.object_meshes) == 5
    assert all(group[0] is refs[0]() for group in first.object_meshes[1:])
    torch.testing.assert_close(first.object_mesh_ids, torch.full((4, 1), 100))
    EnvRelativeObjects.process_meshes(first)
    second = owner(4)
    EnvRelativeObjects.process_meshes(second)
    assert len(refs) == 3
    assert len(first.object_meshes) == 9
    assert len(reads) == 12
    torch.testing.assert_close(first.object_mesh_ids, torch.full((4, 1), 101))
    torch.testing.assert_close(second.object_mesh_ids, torch.full((4, 1), 102))
    del first
    gc.collect()
    assert refs[0]() is refs[1]() is None
    assert refs[2]() is not None
    del second
    gc.collect()
    assert refs[2]() is None


def test_heterogeneous_vertex_and_topology_edits_remain_distinct(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    a, b = triangle(), triangle(0.5)
    changed_points = a[0].copy()
    changed_points[1, 0] = np.nextafter(np.float32(1), np.float32(2))
    meshes = [a, b, a, (changed_points, a[1]), (a[0], a[1][::-1].copy()), b]
    created = []

    def convert(points, indices, device):
        mesh = Mesh(10 + len(created), points, indices)
        created.append(mesh)
        return mesh

    monkeypatch.setattr(
        env_relative_objects, "get_warp_mesh_geometry", lambda path: meshes[int(path.split("/")[0])]
    )
    monkeypatch.setattr(env_relative_objects, "convert_to_warp_mesh", convert)
    target = owner(len(meshes))
    EnvRelativeObjects.process_meshes(target)
    assert len(created) == 4
    torch.testing.assert_close(target.object_mesh_ids[:, 0], torch.tensor([10, 11, 10, 12, 13, 11]))
    for row, (points, indices) in zip(target.object_meshes[1:], meshes, strict=True):
        np.testing.assert_array_equal(row[0].points, points)
        np.testing.assert_array_equal(row[0].indices, indices)


def test_partial_failure_preserves_completed_row_owners_and_unpublished_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refs = []
    failure = RuntimeError("invalid collision geometry")

    def geometry(path):
        index = int(path.split("/")[0])
        return triangle(float(max(0, index - 1)))

    def convert(points, indices, device):
        if points[0, 2] == 2:
            raise failure
        mesh = Mesh(100 + len(refs), points, indices)
        refs.append(weakref.ref(mesh))
        return mesh

    target = owner(4)
    monkeypatch.setattr(env_relative_objects, "get_warp_mesh_geometry", geometry)
    monkeypatch.setattr(env_relative_objects, "convert_to_warp_mesh", convert)
    with pytest.raises(RuntimeError, match="invalid collision geometry") as caught:
        EnvRelativeObjects.process_meshes(target)
    assert caught.value is failure
    assert len(refs) == 2
    assert len(target.object_meshes) == 4
    assert target.object_meshes[1][0] is target.object_meshes[2][0]
    torch.testing.assert_close(target.object_mesh_ids, torch.full((4, 1), -7))
    failure.__traceback__ = None
    del caught, target
    gc.collect()
    assert all(reference() is None for reference in refs)


def test_geometry_conversion_matches_warp_inputs_and_public_make_stays_fresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/mesh")
    mesh.GetPointsAttr().Set([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2])
    points, indices = object_meshes.get_warp_mesh_geometry(mesh.GetPrim())
    np.testing.assert_array_equal(points, np.array(mesh.GetPointsAttr().Get()).astype(np.float32))
    np.testing.assert_array_equal(
        indices, np.array(mesh.GetFaceVertexIndicesAttr().Get()).astype(np.int32).flatten()
    )
    assert points.dtype == np.float32 and indices.dtype == np.int32 and indices.ndim == 1
    created = []

    def convert(points, indices, device):
        value = Mesh(100 + len(created), points, indices)
        created.append(value)
        return value

    monkeypatch.setattr(object_meshes, "convert_to_warp_mesh", convert)
    first = object_meshes.make_warp_mesh(mesh.GetPrim(), "cpu")
    second = object_meshes.make_warp_mesh(mesh.GetPrim(), "cpu")
    assert first is not second
    np.testing.assert_array_equal(first.points, second.points)


def test_canonical_geometry_preserves_flatten_rounding_and_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    points = np.array([[1.0 + 1e-9, -0.0, 3], [4, 5, 6]], dtype=np.float64)
    indices = np.array([[0, 1, 0]], dtype=np.int64)
    mesh = SimpleNamespace(
        GetPointsAttr=lambda: SimpleNamespace(Get=lambda: points),
        GetFaceVertexIndicesAttr=lambda: SimpleNamespace(Get=lambda: indices),
    )
    monkeypatch.setattr(object_meshes, "UsdGeom", SimpleNamespace(Mesh=lambda prim: mesh))
    actual_points, actual_indices = object_meshes.get_warp_mesh_geometry(object())
    assert actual_points.tobytes() == points.astype(np.float32).tobytes()
    assert actual_points.shape == points.shape
    assert actual_indices.tobytes() == indices.astype(np.int32).flatten().tobytes()
    assert actual_indices.shape == (3,)


@wp.kernel
def mesh_query(
    mesh_ids: wp.array(dtype=wp.uint64),
    queries: wp.array(dtype=wp.vec3),
    closest: wp.array(dtype=wp.vec3),
    distances: wp.array(dtype=float),
):
    index = wp.tid()
    sign = float(0.0)
    face = int(0)
    u = float(0.0)
    v = float(0.0)
    if wp.mesh_query_point(mesh_ids[index], queries[index], 10.0, sign, face, u, v):
        point = wp.mesh_eval_position(mesh_ids[index], face, u, v)
        closest[index] = point
        distances[index] = wp.length(point - queries[index]) * sign


def test_real_cpu_warp_closest_point_and_signed_distance_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    geometries = [triangle(), triangle(0.5), triangle(), triangle(-0.25)]

    def convert(points, indices, device):
        return wp.Mesh(
            points=wp.array(points, dtype=wp.vec3, device=device),
            indices=wp.array(indices, dtype=wp.int32, device=device),
        )

    target = owner(len(geometries))
    monkeypatch.setattr(
        env_relative_objects,
        "get_warp_mesh_geometry",
        lambda path: geometries[int(path.split("/")[0])],
    )
    monkeypatch.setattr(env_relative_objects, "convert_to_warp_mesh", convert)
    EnvRelativeObjects.process_meshes(target)
    independent = [convert(*geometry, device="cpu") for geometry in geometries]
    queries = wp.array(
        [[0.2, 0.2, 0.15], [0.3, 0.1, -0.2], [-0.1, 0.3, 0.2], [0.7, 0.8, 0.5]],
        dtype=wp.vec3,
        device="cpu",
    )

    def query(ids):
        closest = wp.zeros(len(geometries), dtype=wp.vec3, device="cpu")
        distances = wp.zeros(len(geometries), dtype=float, device="cpu")
        wp.launch(
            mesh_query,
            dim=len(geometries),
            inputs=[wp.array(ids, dtype=wp.uint64, device="cpu"), queries],
            outputs=[closest, distances],
            device="cpu",
        )
        return closest.numpy(), distances.numpy()

    expected = query([mesh.id for mesh in independent])
    actual = query(target.object_mesh_ids[:, 0].numpy())
    assert np.count_nonzero(expected[0]) and np.count_nonzero(expected[1])
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])
