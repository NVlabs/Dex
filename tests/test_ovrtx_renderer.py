"""CPU checks for the renderer-owned scene-update adapter's lifetime."""

import importlib.util
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def renderer(monkeypatch):
    class UpstreamRenderer:
        def __init__(self, cfg, *, sim):
            self.events = []

        def close(self):
            self.events.append("close renderer")

    class FakeSceneUpdates:
        def __init__(self, renderer):
            self.renderer = renderer
            renderer.events.append("create adapter")

        def close(self):
            self.renderer.events.append("close dictionary")

    monkeypatch.setitem(
        sys.modules,
        "isaaclab_ov.renderers.ovrtx_renderer",
        SimpleNamespace(OVRTXRenderer=UpstreamRenderer, OVRTXRenderData=object),
    )
    path = Path(__file__).parents[1] / "src/dextrah/ovrtx/renderer.py"
    spec = importlib.util.spec_from_file_location("renderer_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "OVRTXSceneUpdates", FakeSceneUpdates)
    return module.DextrahOVRTXRenderer(None, sim=None)


def test_scene_updates_constructs_adapter_lazily_once(renderer):
    assert renderer._scene_updates is None
    assert renderer.events == []
    adapter = renderer.scene_updates
    assert adapter.renderer is renderer
    assert renderer.scene_updates is adapter
    assert renderer.events == ["create adapter"]


def test_dictionary_handle_is_closed_once_after_renderer_bindings(renderer):
    renderer.scene_updates
    renderer.close()
    assert renderer._scene_updates is None
    renderer.close()
    assert renderer._scene_updates is None
    assert renderer.events == [
        "create adapter",
        "close renderer",
        "close dictionary",
        "close renderer",
    ]


def test_no_sampler_closes_without_creating_adapter(renderer):
    renderer.close()
    assert renderer._scene_updates is None
    assert renderer.events == ["close renderer"]


@pytest.mark.parametrize("selector", ["renderer=ovrtx", "renderer=ovrtx_renderer"])
def test_ovrtx_preset_selects_scene_update_owner(selector: str) -> None:
    parse_env_cfg = pytest.importorskip("isaaclab_tasks.utils").parse_env_cfg
    from isaaclab.utils.string import string_to_callable

    from dextrah.envs import register_task
    from dextrah.ovrtx.renderer import DextrahOVRTXRenderer

    task = "Dextrah-KukaAllegro-Pose-Lift-Program"
    register_task(task)
    cfg = parse_env_cfg(task, device="cpu", num_envs=2, overrides=[selector])
    assert cfg.renderer_cfg.renderer_type == "ovrtx"
    # The sim resolves this string only when it builds the renderer, on a GPU host.
    assert string_to_callable(cfg.renderer_cfg.class_type) is DextrahOVRTXRenderer


def test_renderer_is_constructed_as_the_installed_renderer_is() -> None:
    """The sim constructs the class the cfg names with the installed renderer's arguments."""
    OVRTXRenderer = pytest.importorskip("isaaclab_ov.renderers.ovrtx_renderer").OVRTXRenderer

    from dextrah.ovrtx.renderer import DextrahOVRTXRenderer

    def parameters(renderer: type) -> list[tuple[str, int]]:
        return [
            (name, parameter.kind)
            for name, parameter in inspect.signature(renderer.__init__).parameters.items()
        ]

    assert parameters(DextrahOVRTXRenderer) == parameters(OVRTXRenderer)
