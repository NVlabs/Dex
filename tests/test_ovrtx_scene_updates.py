"""CPU checks for sampled-value transport, ordering and SDK compatibility failures."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

from dextrah.ovrtx import scene_updates
from dextrah.ovrtx.scene_updates import OVRTXSceneUpdates


class FakePaths:
    def __init__(self):
        self.tokens = {}
        self.live = set()

    def intern_token(self, path):
        if not path:
            raise ValueError("Token string must be non-empty")
        return self.tokens.setdefault(path, len(self.tokens) + 1)

    def create_path_list_from_strings(self, paths):
        handle = tuple(paths)
        self.live.add(handle)
        return handle

    def destroy_path_list(self, handle):
        self.live.remove(handle)


class FakeStage:
    def __init__(self):
        self.writes = []

    def query_from_path_list(self, handle):
        return nullcontext(handle)

    def write_attribute(self, query, name, **kwargs):
        self.writes.append((query, name, kwargs))
        return SimpleNamespace(wait=lambda: None)


@pytest.fixture
def writer(monkeypatch):
    monkeypatch.setattr(
        scene_updates,
        "version",
        {"ovrtx": "0.5.0.377615", "ovstage": "0.2.0.377349"}.__getitem__,
    )
    monkeypatch.setitem(
        sys.modules,
        "ovstage",
        SimpleNamespace(
            AttributeSemantic=SimpleNamespace(NONE=0, ASSET_PATH_ID=1, TOKEN_ID=2, MATRIX=10),
        ),
    )
    renderer = SimpleNamespace(
        backend=SimpleNamespace(renderer=object(), stage=FakeStage(), paths=FakePaths()),
        _current_ordinal=7,
        _use_ovstage=True,
        _initialized_scene=True,
        _render_product_paths=["/Render/Camera"],
    )
    adapter = OVRTXSceneUpdates(renderer)
    assert not renderer.backend.stage.writes
    return adapter, renderer


def test_asset_tokens_and_partial_row_order(writer):
    adapter, renderer = writer
    stage = Usd.Stage.CreateInMemory()
    for env_id, value in ((2, "/textures/blue.png"), (0, Sdf.AssetPath(""))):
        prim = stage.DefinePrim(f"/World/envs/env_{env_id}/Shader", "Shader")
        attr = prim.CreateAttribute("inputs:diffuse_texture", Sdf.ValueTypeNames.Asset)
        adapter.record(attr, value)
    adapter.flush()
    paths, name, kwargs = renderer.backend.stage.writes[0]
    assert paths == ("/World/envs/env_2/Shader", "/World/envs/env_0/Shader")
    assert name == "inputs:diffuse_texture"
    assert kwargs["tensors"].dtype == np.uint64
    token = renderer.backend.paths.tokens["/textures/blue.png"]
    np.testing.assert_array_equal(kwargs["tensors"], [[token, token], [0, 0]])
    assert kwargs["ordinal"] == 7 and not kwargs["is_array"]
    assert kwargs["semantic"] == 1  # OVStage requires the asset column role.
    assert renderer._current_ordinal == 7  # IsaacLab, not the adapter, owns the commit.
    assert not renderer.backend.paths.live
    adapter.flush()
    assert len(renderer.backend.stage.writes) == 1


def test_last_sample_wins_and_light_transform_is_local(writer):
    adapter, renderer = writer
    stage = Usd.Stage.CreateInMemory()
    parent = UsdGeom.Xform.Define(stage, "/World/env_1")
    parent.AddTranslateOp().Set(Gf.Vec3d(10, 0, 0))
    light = UsdGeom.Xform.Define(stage, "/World/env_1/Light")
    translate = light.AddTranslateOp()
    translate.Set(Gf.Vec3d(1, 2, 3))
    adapter.record(translate.GetAttr(), Gf.Vec3d(1, 2, 3))
    intensity = light.GetPrim().CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float)
    adapter.record(intensity, 1.0)
    adapter.record(intensity, 9.0)
    adapter.flush()
    assert renderer.backend.stage.writes[0][2]["tensors"].tolist() == [9.0]
    matrix = renderer.backend.stage.writes[1][2]["tensors"][0]
    np.testing.assert_array_equal(matrix[3, :3], [1, 2, 3])


def test_releases_query_on_sdk_failure(writer):
    adapter, renderer = writer

    def fail(*args, **kwargs):
        raise RuntimeError("native type mismatch")

    renderer.backend.stage.write_attribute = fail
    with pytest.raises(RuntimeError, match="native type mismatch"):
        adapter._write(("/World/Shader",), "inputs:roughness", np.array([1.0]), 7, 0)
    assert not renderer.backend.paths.live


def test_light_transforms_use_one_write_in_partial_reset_order(writer):
    adapter, renderer = writer
    stage = Usd.Stage.CreateInMemory()
    for env_id in (2, 0):
        parent = UsdGeom.Xform.Define(stage, f"/World/env_{env_id}")
        parent.AddTranslateOp().Set(Gf.Vec3d(100, 0, 0))
        light = UsdGeom.Xform.Define(stage, f"/World/env_{env_id}/Light")
        translate = light.AddTranslateOp()
        translate.Set(Gf.Vec3d(env_id, 1, 3))
        adapter.record(translate.GetAttr(), translate.Get())
        translate.Set(Gf.Vec3d(env_id, 2, 4))
        adapter.record(translate.GetAttr(), translate.Get())
    adapter.flush()
    assert len(renderer.backend.stage.writes) == 1
    paths, name, kwargs = renderer.backend.stage.writes[0]
    assert paths == ("/World/env_2/Light", "/World/env_0/Light")
    assert name == "omni:xform" and kwargs["semantic"] == 10
    assert kwargs["ordinal"] == 7
    assert kwargs["tensors"].dtype == np.float64
    np.testing.assert_array_equal(kwargs["tensors"][:, 3, :3], [[2, 2, 4], [0, 2, 4]])
    assert not renderer.backend.paths.live
    adapter.flush()
    assert len(renderer.backend.stage.writes) == 1


def test_texture_resets_publish_without_changing_loading_policy(writer):
    adapter, renderer = writer
    stage = Usd.Stage.CreateInMemory()
    shader = stage.DefinePrim("/World/Shader", "Shader")
    attribute = shader.CreateAttribute("inputs:diffuse_texture", Sdf.ValueTypeNames.Asset)
    for ordinal in (7, 8, 10):
        renderer._current_ordinal = ordinal
        adapter.record(attribute, Sdf.AssetPath("/textures/new.png"))
        adapter.flush()
        paths, name, kwargs = renderer.backend.stage.writes[-1]
        assert paths == ("/World/Shader",) and name == "inputs:diffuse_texture"
        assert kwargs["ordinal"] == ordinal
        count = len(renderer.backend.stage.writes)
        adapter.record(attribute, Sdf.AssetPath("/textures/other.png"))
        adapter.flush()
        assert len(renderer.backend.stage.writes) == count + 1
        count = len(renderer.backend.stage.writes)
        adapter.flush()
        assert len(renderer.backend.stage.writes) == count
    assert all(name == "inputs:diffuse_texture" for _, name, _ in renderer.backend.stage.writes)
    assert not renderer.backend.paths.live


@pytest.mark.parametrize(
    "renderer",
    [
        SimpleNamespace(),
        SimpleNamespace(
            _use_ovstage=False,
            _stage=None,
            _stage_paths=None,
            _current_ordinal=0,
            _initialized_scene=False,
        ),
    ],
)
def test_rejects_incompatible_renderer(renderer):
    with pytest.raises(RuntimeError, match="pinned IsaacLab|initialized renderer"):
        OVRTXSceneUpdates(renderer)


def test_rejects_unqualified_sdk_version(writer, monkeypatch):
    _, renderer = writer
    monkeypatch.setattr(scene_updates, "version", lambda package: "0.2.0")
    with pytest.raises(RuntimeError, match="Install the pinned IsaacLab"):
        OVRTXSceneUpdates(renderer)


@pytest.fixture
def renderer_owned_writer(writer, monkeypatch):
    # Reuse only the pinned package mocks. The default renderer deliberately has
    # no external stage, path dictionary, or ordinal.
    paths = FakePaths()
    closed = []
    paths.destroy = lambda: closed.append(True)
    monkeypatch.setattr(sys.modules["ovstage"], "PathDictionary", lambda: paths, raising=False)
    monkeypatch.setitem(
        sys.modules,
        "ovrtx",
        SimpleNamespace(Semantic=SimpleNamespace(NONE=20, TOKEN_ID=22, XFORM_MAT4x4=30)),
    )
    writes = []
    native = SimpleNamespace(write_attribute=lambda **kw: writes.append(kw))
    renderer = SimpleNamespace(
        backend=SimpleNamespace(renderer=native),
        _use_ovstage=False,
        _initialized_scene=True,
        _render_product_paths=["/Render/Camera"],
    )
    return OVRTXSceneUpdates(renderer), paths, writes, closed


def test_renderer_owned_texture_reset_preserves_loading_policy(renderer_owned_writer):
    adapter, paths, writes, _ = renderer_owned_writer
    stage = Usd.Stage.CreateInMemory()
    for env_id, path in ((2, "/textures/new.png"), (0, "")):
        prim = stage.DefinePrim(f"/World/env_{env_id}/Shader", "Shader")
        attribute = prim.CreateAttribute("inputs:diffuse_texture", Sdf.ValueTypeNames.Asset)
        adapter.record(attribute, Sdf.AssetPath(path))
    adapter.flush()
    (asset,) = writes
    assert asset["prim_paths"] == ["/World/env_2/Shader", "/World/env_0/Shader"]
    assert asset["attribute_name"] == "inputs:diffuse_texture"
    assert asset["semantic"] == 20
    token = paths.tokens["/textures/new.png"]
    np.testing.assert_array_equal(asset["tensor"], [[token, token], [0, 0]])
    assert asset["tensor"].dtype == np.uint64
    adapter.flush()
    assert len(writes) == 1  # No native writes on unchanged frames.


def test_renderer_owned_light_transform_numeric_and_visibility(renderer_owned_writer):
    adapter, paths, writes, _ = renderer_owned_writer
    stage = Usd.Stage.CreateInMemory()
    parent = UsdGeom.Xform.Define(stage, "/World/env_0")
    parent.AddTranslateOp().Set(Gf.Vec3d(100, 0, 0))
    light = UsdLux.SphereLight.Define(stage, "/World/env_0/Light")
    translate = UsdGeom.Xformable(light).AddTranslateOp()
    translate.Set(Gf.Vec3d(1, 2, 3))
    adapter.record(translate.GetAttr(), translate.Get())
    adapter.record(light.GetIntensityAttr(), 250.0)
    visibility = light.GetPrim().CreateAttribute("visibility", Sdf.ValueTypeNames.Token)
    adapter.record(visibility, "invisible")
    adapter.flush()
    numeric, token, matrix = writes
    assert numeric["attribute_name"] == "inputs:intensity" and numeric["semantic"] == 20
    assert numeric["tensor"].dtype == np.float32
    assert numeric["tensor"].tolist() == [250.0]
    assert token["semantic"] == 22
    assert token["tensor"].tolist() == [paths.tokens["invisible"]]
    assert matrix["attribute_name"] == "omni:xform" and matrix["semantic"] == 30
    np.testing.assert_array_equal(matrix["tensor"][0, 3, :3], [1, 2, 3])


def test_renderer_owned_write_failure_retains_pending_updates(renderer_owned_writer):
    adapter, _, writes, _ = renderer_owned_writer
    stage = Usd.Stage.CreateInMemory()
    light = UsdLux.SphereLight.Define(stage, "/World/Light")
    adapter.record(light.GetIntensityAttr(), 250.0)
    native = adapter._renderer.backend.renderer
    original = native.write_attribute

    def fail(**kwargs):
        raise RuntimeError("native write failed")

    native.write_attribute = fail
    with pytest.raises(RuntimeError, match="native write failed"):
        adapter.flush()
    assert not writes and adapter._pending
    native.write_attribute = original
    adapter.flush()
    assert not adapter._pending and len(writes) == 1


def test_closes_only_its_own_dictionary(renderer_owned_writer, writer):
    adapter, _, _, closed = renderer_owned_writer
    adapter.close()
    assert closed == [True]
    # The external stage's dictionary belongs to IsaacLab, not our adapter.
    writer[0].close()
