"""CPU checks for sampled-value transport, ordering and SDK compatibility failures."""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

from dextrah.ovrtx import scene_updates
from dextrah.ovrtx.scene_updates import OVRTXSceneUpdates

NONE, TOKEN_STRING, XFORM_MAT4x4 = 20, 23, 30
PRIM_TYPE = 7


class FakeStage:
    """The unattached stage the adapter's path dictionary belongs to."""

    def __init__(self, name: str, released: list[str]):
        self.name = name
        self._released = released

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self._released.append("stage")


class FakePaths:
    """A path dictionary whose tokens are handles, with the empty string as token 0."""

    def __init__(self, stage: FakeStage):
        self.stage = stage
        self.tokens = {"": 0}

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.stage._released.append("paths")

    def intern_token(self, text: str) -> SimpleNamespace:
        return SimpleNamespace(raw_id=self.tokens.setdefault(text, len(self.tokens)))


@pytest.fixture
def sdk(monkeypatch):
    """The pinned SDK surface the adapter reaches, with the resources it releases in order."""
    released = []
    monkeypatch.setattr(
        scene_updates,
        "version",
        {"ovrtx": "0.7.0.1794596436", "ovstage": "0.4.0.1794520352"}.__getitem__,
    )
    monkeypatch.setitem(sys.modules, "ovstage", SimpleNamespace(PathDictionary=FakePaths))
    monkeypatch.setitem(
        sys.modules,
        "isaaclab_ov.stage",
        SimpleNamespace(create_ovstage=lambda name: FakeStage(name, released)),
    )
    monkeypatch.setitem(
        sys.modules,
        "ovrtx",
        SimpleNamespace(
            Semantic=SimpleNamespace(
                NONE=NONE, TOKEN_STRING=TOKEN_STRING, XFORM_MAT4x4=XFORM_MAT4x4
            ),
            FilterKind=SimpleNamespace(PRIM_TYPE=PRIM_TYPE),
        ),
    )
    return released


def _renderer(writes: list[dict]) -> SimpleNamespace:
    native = SimpleNamespace(write_attribute=lambda **kwargs: writes.append(kwargs))
    return SimpleNamespace(
        backend=SimpleNamespace(renderer=native, cfg=SimpleNamespace(use_ovstage=False)),
        _initialized_scene=True,
    )


@pytest.fixture
def writer(sdk):
    writes = []
    adapter = OVRTXSceneUpdates(_renderer(writes))
    assert not writes
    return adapter, writes


def test_asset_token_pairs_and_partial_row_order(writer):
    adapter, writes = writer
    stage = Usd.Stage.CreateInMemory()
    for env_id, value in (
        (2, Sdf.AssetPath("/textures/blue.png")),
        (0, Sdf.AssetPath("")),
        (1, "textures/relative.png"),
    ):
        prim = stage.DefinePrim(f"/World/envs/env_{env_id}/Shader", "Shader")
        attribute = prim.CreateAttribute("inputs:diffuse_texture", Sdf.ValueTypeNames.Asset)
        adapter.record(attribute, value)
    adapter.flush()
    (asset,) = writes
    assert asset["prim_paths"] == [f"/World/envs/env_{env_id}/Shader" for env_id in (2, 0, 1)]
    assert asset["attribute_name"] == "inputs:diffuse_texture"
    # The renderer recognises the asset column by its layout and has no semantic for it.
    assert asset["semantic"] == NONE
    assert asset["tensor"].dtype == np.uint64
    tokens = adapter._paths.tokens
    absolute = tokens["/textures/blue.png"]
    # A relative path is authored as sampled and resolved against the working directory.
    relative = (tokens["textures/relative.png"], tokens[os.path.abspath("textures/relative.png")])
    assert relative[0] != relative[1]
    np.testing.assert_array_equal(asset["tensor"], [[absolute, absolute], [0, 0], relative])
    adapter.flush()
    assert len(writes) == 1  # No native writes on unchanged frames.


def test_last_sample_wins_and_light_transform_is_local(writer):
    adapter, writes = writer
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
    numeric, matrix = writes
    assert numeric["tensor"].tolist() == [9.0]
    np.testing.assert_array_equal(matrix["tensor"][0, 3, :3], [1, 2, 3])


def test_light_transforms_use_one_write_in_partial_reset_order(writer):
    adapter, writes = writer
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
    (matrix,) = writes
    assert matrix["prim_paths"] == ["/World/env_2/Light", "/World/env_0/Light"]
    assert matrix["attribute_name"] == "omni:xform" and matrix["semantic"] == XFORM_MAT4x4
    assert matrix["tensor"].dtype == np.float64
    np.testing.assert_array_equal(matrix["tensor"][:, 3, :3], [[2, 2, 4], [0, 2, 4]])
    adapter.flush()
    assert len(writes) == 1


def test_numeric_and_visibility_writes(writer):
    adapter, writes = writer
    stage = Usd.Stage.CreateInMemory()
    light = UsdLux.SphereLight.Define(stage, "/World/env_0/Light")
    adapter.record(light.GetIntensityAttr(), 250.0)
    visibility = light.GetPrim().CreateAttribute("visibility", Sdf.ValueTypeNames.Token)
    adapter.record(visibility, UsdGeom.Tokens.invisible)
    adapter.flush()
    numeric, token = writes
    assert numeric["attribute_name"] == "inputs:intensity" and numeric["semantic"] == NONE
    assert numeric["tensor"].dtype == np.float32
    assert numeric["tensor"].tolist() == [250.0]
    # The renderer takes a token as its string, so no token ID is interned for it.
    assert token["semantic"] == TOKEN_STRING and token["tensor"] == ["invisible"]
    assert adapter._paths.tokens == {"": 0}


def test_render_product_setting_reaches_every_render_product(writer):
    adapter, writes = writer
    queries = []
    products = {"/Render/Camera_0": {}, "/Render/Camera_1": {}}

    def query_prims(require_all: list[tuple[int, str]]) -> dict[str, dict]:
        queries.append(require_all)
        return products

    adapter._renderer.backend.renderer.query_prims = query_prims
    adapter.set_render_product_setting("omni:rtx:post:tonemap:filmIso", 400.0)
    assert queries == [[(PRIM_TYPE, "RenderProduct")]]
    (write,) = writes
    assert write["prim_paths"] == ["/Render/Camera_0", "/Render/Camera_1"]
    assert write["attribute_name"] == "omni:rtx:post:tonemap:filmIso"
    assert write["semantic"] == NONE
    assert write["tensor"].dtype == np.float32 and write["tensor"].tolist() == [400.0, 400.0]

    products.clear()
    with pytest.raises(RuntimeError, match="no render product"):
        adapter.set_render_product_setting("omni:rtx:post:tonemap:filmIso", 400.0)
    assert len(writes) == 1


def test_unsupported_usd_type_is_refused(writer):
    adapter, writes = writer
    stage = Usd.Stage.CreateInMemory()
    prim = stage.DefinePrim("/World/Shader", "Shader")
    adapter.record(prim.CreateAttribute("inputs:count", Sdf.ValueTypeNames.Int), 3)
    with pytest.raises(TypeError, match="'inputs:count' with USD type 'int'"):
        adapter.flush()
    assert not writes


def test_write_failure_retains_pending_updates(writer):
    adapter, writes = writer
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


@pytest.mark.parametrize(
    ("renderer", "message"),
    [
        (SimpleNamespace(), "pinned IsaacLab renderer interface"),
        (
            SimpleNamespace(backend=object(), _initialized_scene=False),
            "initialized renderer scene",
        ),
        (
            SimpleNamespace(backend=SimpleNamespace(renderer=object()), _initialized_scene=True),
            "pinned IsaacLab backend interface",
        ),
        (
            SimpleNamespace(
                backend=SimpleNamespace(cfg=SimpleNamespace(use_ovstage=False)),
                _initialized_scene=True,
            ),
            "pinned IsaacLab backend interface",
        ),
        # An attached stage is refused even though its backend is complete.
        (
            SimpleNamespace(
                backend=SimpleNamespace(renderer=object(), cfg=SimpleNamespace(use_ovstage=True)),
                _initialized_scene=True,
            ),
            "not to an attached ovstage. Unset ISAAC_LAB_OVRTX_USE_OVSTAGE",
        ),
    ],
)
def test_rejects_incompatible_renderer(sdk, renderer, message):
    with pytest.raises(RuntimeError, match=message):
        OVRTXSceneUpdates(renderer)
    assert not sdk  # Refused before any native resource is acquired.


@pytest.mark.parametrize("package", ["ovrtx", "ovstage"])
def test_rejects_unqualified_sdk_version(sdk, monkeypatch, package):
    qualified = {"ovrtx": "0.7.0.1794596436", "ovstage": "0.4.0.1794520352"}
    monkeypatch.setattr(scene_updates, "version", {**qualified, package: "0.2.0"}.__getitem__)
    with pytest.raises(RuntimeError, match=f"requires {package}==.*found 0.2.0"):
        OVRTXSceneUpdates(_renderer([]))


def test_close_releases_the_dictionary_before_its_stage(writer, sdk):
    adapter, _ = writer
    assert adapter._paths.stage.name == "dextrah.ovrtx.tokens"
    assert not sdk
    adapter.close()
    assert sdk == ["paths", "stage"]


def test_installed_backend_cfg_declares_the_scene_mode_the_adapter_reads():
    pytest.importorskip("isaaclab_ov")
    from dataclasses import fields

    from isaaclab_ov.renderers.ovrtx_renderer_cfg import OVRTXBackendCfg

    assert "use_ovstage" in {field.name for field in fields(OVRTXBackendCfg)}
