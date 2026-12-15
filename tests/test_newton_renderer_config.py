import re
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from dextrah.compat.isaaclab_cfg import resolve_presets
from dextrah.envs.kuka_allegro.lift.program_env_cfg import DextrahKukaAllegroLiftProgramEnvCfg
from dextrah.newton.renderer_cfg import DextrahNewtonWarpRendererCfg
from dextrah.nodes.scene.cloning import scene_global_paths
from dextrah.nodes.scene.visual_randomization import (
    VisualRandomizationNode,
    VisualRandomizationNodeCfg,
)
from dextrah.nodes.scene.world import GroundPlaneNode

# The cfg takes the table shader from the robot cell.
TABLE_SHADER_SUBPATH = "table/Looks/OmniPBR/Shader"


class _Array:
    def __init__(self, values):
        self._values = np.asarray(values)

    def numpy(self):
        return self._values


@pytest.mark.parametrize("selected", [(), ("isaacsim_rtx",), ("rtx",)])
def test_dextrah_rtx_presets_preserve_task_quality_settings(selected: tuple[str, ...]) -> None:
    cfg = resolve_presets(DextrahKukaAllegroLiftProgramEnvCfg(), selected=selected)
    default_cfg = resolve_presets(DextrahKukaAllegroLiftProgramEnvCfg())

    assert cfg.renderer_cfg.renderer_type == "isaac_rtx"
    assert cfg.renderer_cfg.global_settings.antialiasing_mode == "DLAA"
    assert vars(cfg.renderer_cfg.global_settings) == vars(default_cfg.renderer_cfg.global_settings)


def test_newton_renderer_preset_selects_independent_camera_capture_adapter() -> None:
    cfg = resolve_presets(DextrahKukaAllegroLiftProgramEnvCfg(), selected=("newton_renderer",))

    assert isinstance(cfg.renderer_cfg, DextrahNewtonWarpRendererCfg)
    assert cfg.renderer_cfg.class_type == "dextrah.newton.renderer:DextrahNewtonWarpRenderer"
    assert cfg.renderer_cfg.renderer_type == "newton_warp"
    assert cfg.renderer_cfg.use_cuda_graph is False


def test_installed_isaaclab_resolves_newton_renderer_class_path() -> None:
    pytest.importorskip("isaaclab")
    from isaaclab.utils.string import string_to_callable

    from dextrah.newton.renderer import DextrahNewtonWarpRenderer

    cfg = resolve_presets(DextrahKukaAllegroLiftProgramEnvCfg(), selected=("newton_renderer",))

    assert string_to_callable(cfg.renderer_cfg.class_type) is DextrahNewtonWarpRenderer


@pytest.mark.parametrize(
    "cfg_cls,env_key",
    [
        (VisualRandomizationNodeCfg, "env.visual_dr.allow_partial_newton=True"),
    ],
)
def test_newton_partial_visual_randomization_can_be_rejected(cfg_cls, env_key):
    """The refusal names the env key that allows it, as the cfg family spells it."""
    cfg = cfg_cls(
        allow_partial_newton=False, table_shader_subpath=TABLE_SHADER_SUBPATH, num_adr_increments=50
    )

    with pytest.raises(ValueError, match=re.escape(env_key)):
        cfg.validate_renderer("newton_warp", node_name="visual_randomization")


@pytest.mark.parametrize("cfg_cls", [VisualRandomizationNodeCfg])
def test_newton_accepts_disabled_visual_randomization(cfg_cls):
    cfg = cfg_cls(
        num_adr_increments=50,
        randomize_dome_light=False,
        randomize_sphere_light=False,
        randomize_object_materials=False,
        randomize_table_materials=False,
        randomize_robot_materials=False,
        table_shader_subpath=TABLE_SHADER_SUBPATH,
    )

    cfg.validate_renderer("newton_warp", node_name="visual_randomization")


def test_rtx_accepts_full_visual_randomization():
    VisualRandomizationNodeCfg(
        num_adr_increments=50, table_shader_subpath=TABLE_SHADER_SUBPATH
    ).validate_renderer("isaac_rtx", node_name="visual_randomization")


def test_newton_visible_shapes_are_grouped_by_world(monkeypatch):
    newton_mod = types.ModuleType("newton")
    newton_mod.ShapeFlags = SimpleNamespace(VISIBLE=1)
    monkeypatch.setitem(sys.modules, "newton", newton_mod)

    model = SimpleNamespace(
        shape_label=[
            "/World/envs/env_0/object/grasp_object/visuals",
            "/World/envs/env_0/object/grasp_object/collisions",
            "/World/envs/env_1/object/grasp_object/visuals_a",
            "/World/envs/env_1/object/grasp_object/visuals_b",
            "/World/envs/env_0/table/visuals",
            "/World/static/object/visuals",
        ],
        shape_world=_Array([0, 0, 1, 1, 0, -1]),
        shape_flags=_Array([1, 2, 1, 1, 1, 1]),
    )

    grouped = VisualRandomizationNode._newton_visible_shapes_by_env(model, "/object/", num_envs=2)  # type: ignore[reportArgumentType]  # CPU model stand-in.

    assert grouped == [(0,), (2, 3)]


def test_newton_shape_lookup_fails_for_missing_environment():
    with pytest.raises(RuntimeError, match="no visible object shapes for env_id=1"):
        VisualRandomizationNode._newton_shapes_for_env([(4,), ()], env_id=1, entity_name="object")


def test_newton_texture_resources_are_cached_by_path(monkeypatch):
    texture_calls = []
    warp_mod = types.ModuleType("warp")
    warp_mod.TextureFilterMode = SimpleNamespace(LINEAR="linear")
    warp_mod.TextureAddressMode = SimpleNamespace(WRAP="wrap")
    warp_mod.uint8 = "uint8"

    def make_texture(pixels, **kwargs):
        texture = (len(texture_calls), pixels, kwargs)
        texture_calls.append(texture)
        return texture

    warp_mod.Texture2D = make_texture
    monkeypatch.setitem(sys.modules, "warp", warp_mod)

    node = object.__new__(VisualRandomizationNode)
    node._newton_tex_cache = {}
    node._newton_load_texture = lambda path: np.zeros((2, 2, 4), dtype=np.uint8)
    node._newton_normalize_texture = lambda pixels, require_channels: pixels
    node._newton_rc = SimpleNamespace(device="cuda:0")

    first = node._newton_lookup_tex("texture.png")
    second = node._newton_lookup_tex("texture.png")

    assert first is second
    assert len(texture_calls) == 1


def test_newton_texture_slots_keep_repeats_independent_and_bounded(monkeypatch):
    warp_mod = types.ModuleType("warp")
    warp_mod.vec2f = lambda x, y: (x, y)
    monkeypatch.setitem(sys.modules, "warp", warp_mod)

    class TextureData:
        pass

    types_mod = types.ModuleType("newton._src.sensors.warp_raytrace.types")
    types_mod.TextureData = TextureData
    monkeypatch.setitem(sys.modules, "newton._src.sensors.warp_raytrace.types", types_mod)

    resources = {}
    node = object.__new__(VisualRandomizationNode)
    node._newton_tex_list = []
    node._newton_shape_tex_slots = {}
    monkeypatch.setattr(
        node, "_newton_lookup_tex", lambda tex_path: resources.setdefault(tex_path, object())
    )

    first_slot = node._newton_assign_tex(7, "shared.png", repeat=(1.0, 2.0))
    second_slot = node._newton_assign_tex(8, "shared.png", repeat=(3.0, 4.0))

    assert first_slot != second_slot
    assert node._newton_tex_list[first_slot].texture is resources["shared.png"]
    assert node._newton_tex_list[second_slot].texture is resources["shared.png"]
    assert node._newton_tex_list[first_slot].repeat == (1.0, 2.0)
    assert node._newton_tex_list[second_slot].repeat == (3.0, 4.0)

    updated_slot = node._newton_assign_tex(7, "other.png", repeat=(5.0, 6.0))

    assert updated_slot == first_slot
    assert len(node._newton_tex_list) == 2
    assert node._newton_tex_list[first_slot].texture is resources["other.png"]
    assert node._newton_tex_list[first_slot].repeat == (5.0, 6.0)


def test_ground_plane_subclasses_are_detected():
    class CustomGroundPlaneNode(GroundPlaneNode):
        pass

    assert scene_global_paths([object.__new__(CustomGroundPlaneNode)]) == ("/World/ground",)
    assert scene_global_paths([SimpleNamespace()]) == ()


@pytest.fixture
def initialize_newton_texture_node(monkeypatch):
    newton_mod = types.ModuleType("newton")
    newton_mod.ShapeFlags = SimpleNamespace(VISIBLE=1)
    texture_mod = types.ModuleType("newton._src.utils.texture")
    texture_mod.load_texture = lambda path: path
    texture_mod.normalize_texture = lambda pixels, require_channels=True: pixels
    monkeypatch.setitem(sys.modules, "newton", newton_mod)
    monkeypatch.setitem(sys.modules, texture_mod.__name__, texture_mod)

    def initialize(renderer, context, *, device="cpu", physics_capture=False):
        model = SimpleNamespace(
            shape_label=["/World/envs/env_0/object/visual", "/World/envs/env_0/table/visual"],
            shape_world=_Array([0, 0]),
            shape_flags=_Array([1, 1]),
            tri_indices=None,
        )
        renderer.newton_sensor = SimpleNamespace(model=model, _Sensor__render_context=context)
        node = object.__new__(VisualRandomizationNode)
        sensor = SimpleNamespace(_renderer=renderer)
        monkeypatch.setattr(
            node,
            "_camera",
            SimpleNamespace(sensor=sensor, cfg=SimpleNamespace(name="left")),
            raising=False,
        )
        node._dx = SimpleNamespace(
            graph=SimpleNamespace(info=SimpleNamespace(num_envs=1)), slots={}, inputs={}
        )
        physics_cfg = (
            SimpleNamespace()
            if physics_capture is None
            else SimpleNamespace(use_cuda_graph=physics_capture)
        )
        env = SimpleNamespace(
            scene=SimpleNamespace(sensors={"tiled_camera": SimpleNamespace(_renderer=renderer)}),
            sim=SimpleNamespace(
                device=device,
                cfg=SimpleNamespace(physics=physics_cfg),
            ),
        )
        monkeypatch.setattr(node, "env", env, raising=False)
        node._ensure_newton_adr_initialized()
        return node

    return initialize


@pytest.mark.parametrize("textures_changed", [False, True])
def test_newton_texture_commit_uses_renderer_graph_owner(
    initialize_newton_texture_node, textures_changed
):
    calls = []
    context = SimpleNamespace(
        shape_texture_ids=_Array([-1, -1]), _Context__texture_data=[object(), object()]
    )
    renderer = SimpleNamespace(
        update_texture_data=lambda descriptors, ids: calls.append((descriptors, ids))
    )
    node = initialize_newton_texture_node(renderer, context)
    ids = np.array([1, 0, -1], dtype=np.int32)

    node._newton_commit_textures(ids, textures_changed)

    assert len(calls) == 1
    assert calls[0][0] is (node._newton_tex_list if textures_changed else None)
    assert calls[0][1] is ids


def test_newton_texture_commit_propagates_renderer_owner_error(initialize_newton_texture_node):
    def reject_update(descriptors, ids):
        raise RuntimeError("renderer rejected texture update")

    context = SimpleNamespace(shape_texture_ids=_Array([-1, -1]), _Context__texture_data=[object()])
    node = initialize_newton_texture_node(
        SimpleNamespace(update_texture_data=reject_update), context
    )

    with pytest.raises(RuntimeError, match="renderer rejected texture update"):
        node._newton_commit_textures(np.array([0], dtype=np.int32), True)


@pytest.mark.parametrize("textures_changed", [False, True])
@pytest.mark.parametrize("physics_capture", [False, True, None])
def test_stock_newton_texture_commit_keeps_original_allocation_behavior(
    monkeypatch, initialize_newton_texture_node, textures_changed, physics_capture
):
    import builtins

    calls = []
    arrays = []
    texture_type = object()
    id_type = object()
    old_textures, old_ids = object(), _Array([-1, -1])
    context = SimpleNamespace(
        texture_data=old_textures,
        shape_texture_ids=old_ids,
        device="cpu",
        _Context__texture_data=[object(), object()],
    )

    def make_array(values, *, dtype, device):
        calls.append((values, dtype, device))
        array = SimpleNamespace(values=list(values), dtype=dtype, device=device)
        arrays.append(array)
        return array

    warp_mod = types.ModuleType("warp")
    warp_mod.array = make_array
    warp_mod.int32 = id_type
    monkeypatch.setitem(sys.modules, "warp", warp_mod)
    types_mod = types.ModuleType("newton._src.sensors.warp_raytrace.types")
    types_mod.TextureData = texture_type
    monkeypatch.setitem(sys.modules, types_mod.__name__, types_mod)
    original_import = builtins.__import__

    def import_without_native_extension(name, *args, **kwargs):
        if name == "isaaclab_newton" or name.startswith("isaaclab_newton."):
            raise AssertionError("Stock texture updates must not require native extension APIs")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_native_extension)
    node = initialize_newton_texture_node(
        SimpleNamespace(camera_graph_capturable=False),
        context,
        device="cuda:0",
        physics_capture=physics_capture,
    )
    ids = np.array([1, 0, -1], dtype=np.int32)

    node._newton_commit_textures(ids, textures_changed)

    assert len(arrays) == (2 if textures_changed else 1)
    if textures_changed:
        assert calls[0][0] is node._newton_tex_list
        assert calls[0][1:] == (texture_type, "cpu")
        assert context.texture_data is arrays[0]
    else:
        assert context.texture_data is old_textures
    assert calls[-1][0] is ids
    assert calls[-1][1:] == (id_type, "cpu")
    assert context.shape_texture_ids is arrays[-1]
    assert context.shape_texture_ids is not old_ids
    np.testing.assert_array_equal(context.shape_texture_ids.values, ids)


@pytest.mark.parametrize("has_update", [False, True])
def test_newton_texture_update_capability_is_resolved_once(
    monkeypatch, initialize_newton_texture_node, has_update
):
    lookups = []
    updates = []

    class Renderer:
        camera_graph_capturable = False

        @property
        def update_texture_data(self):
            lookups.append("update_texture_data")
            if not has_update:
                raise AttributeError("Stock renderer has no texture update API")
            return lambda descriptors, ids: updates.append((descriptors, ids))

    warp_mod = types.ModuleType("warp")
    warp_mod.array = lambda values, **kwargs: list(values)
    warp_mod.int32 = np.int32
    monkeypatch.setitem(sys.modules, "warp", warp_mod)
    types_mod = types.ModuleType("newton._src.sensors.warp_raytrace.types")
    types_mod.TextureData = object()
    monkeypatch.setitem(sys.modules, types_mod.__name__, types_mod)
    context = SimpleNamespace(
        shape_texture_ids=_Array([-1, -1]),
        texture_data=object(),
        device="cpu",
        _Context__texture_data=[object()],
    )
    node = initialize_newton_texture_node(Renderer(), context)
    assert lookups == ["update_texture_data"]

    for textures_changed in (False, True, False):
        node._ensure_newton_adr_initialized()
        node._newton_commit_textures(np.array([0, -1], dtype=np.int32), textures_changed)

    assert lookups == ["update_texture_data"]
    assert len(updates) == (3 if has_update else 0)
