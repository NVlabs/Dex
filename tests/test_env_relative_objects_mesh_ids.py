"""Mesh construction keeps fresh owners and uploads the ID matrix once."""

from __future__ import annotations

import gc
import weakref
from collections.abc import Callable
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dextrah.geometry import env_relative_objects
from dextrah.geometry.env_relative_objects import EnvRelativeObjects


def process_meshes(
    monkeypatch: pytest.MonkeyPatch, make_warp_mesh: Callable[..., Mesh]
) -> Callable[[SimpleNamespace], None]:
    """Patch mesh construction while calling the imported production method."""
    paths = []

    def geometry(path):
        paths.append(path)
        return np.array([[len(paths) - 1, 0, 0]], dtype=np.float32), np.arange(3, dtype=np.int32)

    def convert(points, indices, device):
        return make_warp_mesh(paths[int(points[0, 0])], device=device)

    monkeypatch.setattr(env_relative_objects, "get_warp_mesh_geometry", geometry)
    monkeypatch.setattr(env_relative_objects, "convert_to_warp_mesh", convert)
    return EnvRelativeObjects.process_meshes


class Mesh:
    def __init__(self, mesh_id: int) -> None:
        self.id = mesh_id


def mesh_owner(num_envs: int, num_objects: int) -> SimpleNamespace:
    return SimpleNamespace(
        objects=[object() for _ in range(num_objects)],
        prim_paths=[
            [f"/env_{env}/object_{obj}" for env in range(num_envs)] for obj in range(num_objects)
        ],
        num_envs=num_envs,
        device="cpu",
        stage=SimpleNamespace(GetPrimAtPath=lambda path: path),
        object_meshes=[[]],
        object_mesh_ids=torch.full((num_envs, num_objects), -7, dtype=torch.int64),
    )


@pytest.mark.parametrize("num_envs,num_objects", [(3, 2), (4096, 1), (0, 2), (3, 0), (0, 0)])
def test_mesh_ids_upload_once_without_replacing_buffer(
    monkeypatch: pytest.MonkeyPatch, num_envs: int, num_objects: int
) -> None:
    owner = mesh_owner(num_envs, num_objects)
    original_buffer = owner.object_mesh_ids
    original_address = original_buffer.data_ptr()
    paths = []

    def make_mesh(path: str, *, device: str) -> Mesh:
        assert device == "cpu"
        paths.append(path)
        return Mesh(2**40 + len(paths))

    original_setitem = torch.Tensor.__setitem__
    original_copy = torch.Tensor.copy_
    uploads = []

    def reject_scalar_write(target, index, value):
        if target is original_buffer:
            raise AssertionError("mesh IDs must not use per-environment tensor writes")
        return original_setitem(target, index, value)

    def observe_upload(target, source, *args, **kwargs):
        if target is original_buffer:
            uploads.append((source.device.type, tuple(source.shape)))
        return original_copy(target, source, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "__setitem__", reject_scalar_write)
    monkeypatch.setattr(torch.Tensor, "copy_", observe_upload)
    process_meshes(monkeypatch, make_mesh)(owner)

    assert paths == [
        f"/env_{env}/object_{obj}/baseLink/collisions"
        for obj in range(num_objects)
        for env in range(num_envs)
    ]
    expected = torch.arange(2**40 + 1, 2**40 + 1 + num_envs * num_objects, dtype=torch.int64)
    expected = expected.reshape(num_objects, num_envs).T
    torch.testing.assert_close(owner.object_mesh_ids, expected)
    assert owner.object_mesh_ids is original_buffer
    assert owner.object_mesh_ids.data_ptr() == original_address
    assert uploads == [("cpu", (num_envs, num_objects))]
    assert owner.object_meshes[0] == []
    assert [group[0].id for group in owner.object_meshes[1:]] == list(
        range(2**40 + 1, 2**40 + 1 + len(paths))
    )


def test_repeated_processing_keeps_fresh_mesh_owners_and_replaces_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = mesh_owner(2, 2)
    refs = []

    def make_mesh(path: str, *, device: str) -> Mesh:
        mesh = Mesh(100 + len(refs))
        refs.append(weakref.ref(mesh))
        return mesh

    process = process_meshes(monkeypatch, make_mesh)
    process(owner)
    process(owner)
    assert len(owner.object_meshes) == 9
    assert all(ref() is not None for ref in refs)
    torch.testing.assert_close(owner.object_mesh_ids, torch.tensor([[104, 106], [105, 107]]))
    del owner
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_mesh_failure_propagates_and_created_meshes_belong_only_to_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = mesh_owner(3, 2)
    refs = []
    failure = RuntimeError("invalid collision mesh")

    def make_mesh(path: str, *, device: str) -> Mesh:
        if len(refs) == 4:
            raise failure
        mesh = Mesh(100 + len(refs))
        refs.append(weakref.ref(mesh))
        return mesh

    with pytest.raises(RuntimeError, match="invalid collision mesh") as caught:
        process_meshes(monkeypatch, make_mesh)(owner)
    assert caught.value is failure
    assert len(owner.object_meshes) == 5
    assert all(ref() is not None for ref in refs)
    # The exception's traceback owns the failed call frame until it is released.
    failure.__traceback__ = None
    del caught, owner
    gc.collect()
    assert all(ref() is None for ref in refs)
