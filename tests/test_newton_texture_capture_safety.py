"""Texture ADR requires its owner API in both eager and captured cameras."""

import sys
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from dextrah.nodes.scene.visual_randomization import (
    VisualRandomizationNode as ProgramVisualRandomizationNode,
)


def _make_node(
    monkeypatch: pytest.MonkeyPatch,
    *,
    camera_graph_capturable: bool,
    patched: bool = False,
) -> ProgramVisualRandomizationNode:
    newton = ModuleType("newton")
    newton.ShapeFlags = SimpleNamespace(VISIBLE=1)
    textures = ModuleType("newton.utils")
    textures.load_texture = Mock()
    textures.normalize_texture = Mock()
    monkeypatch.setitem(sys.modules, "newton", newton)
    monkeypatch.setitem(sys.modules, textures.__name__, textures)
    sensors = ModuleType("newton.sensors")
    sensors.SensorCamera = SimpleNamespace(TextureData=object)
    monkeypatch.setitem(sys.modules, sensors.__name__, sensors)
    model = SimpleNamespace(
        shape_label=["/World/envs/env_0/object/visual", "/World/envs/env_0/table/visual"],
        shape_world=SimpleNamespace(numpy=lambda: np.array([0, 0])),
        shape_flags=SimpleNamespace(numpy=lambda: np.array([1, 1])),
        tri_indices=None,
    )
    # Newton's SensorCamera has a device and no model: the renderer's backend holds the model.
    renderer = SimpleNamespace(
        newton_sensor=SimpleNamespace(device="cpu"),
        backend=SimpleNamespace(model=model),
        camera_graph_capturable=camera_graph_capturable,
    )
    if patched:
        renderer.update_texture_data = Mock()
        renderer.get_texture_data = lambda: ([], np.array([-1, -1], dtype=np.int32))
    node = object.__new__(ProgramVisualRandomizationNode)
    camera: Any = SimpleNamespace(cfg=SimpleNamespace(name="left", renderer_cfg="newton"))
    node._camera = camera
    node._dx = SimpleNamespace(
        graph=SimpleNamespace(info=SimpleNamespace(num_envs=1)), slots={}, inputs={}
    )
    node.env = SimpleNamespace(
        scene=SimpleNamespace(sensors={}),
        sim=SimpleNamespace(device="cuda:0", get_or_create_backend=lambda cfg: renderer),
    )
    return node


def _renderer(node: ProgramVisualRandomizationNode) -> SimpleNamespace:
    return node.env.sim.get_or_create_backend(node._camera.cfg.renderer_cfg)


def test_stock_textures_reject_newton_sensor_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    node = _make_node(monkeypatch, camera_graph_capturable=True)

    with pytest.raises(RuntimeError, match="dependency texture patch") as error:
        node._ensure_newton_adr_initialized()

    assert "apply_isaac_patches.sh" in str(error.value)
    assert node._newton_init_done == "fail"


def test_stock_textures_also_require_patch_with_eager_camera_tasks(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    node = _make_node(
        monkeypatch,
        camera_graph_capturable=False,
    )

    with pytest.raises(RuntimeError, match="dependency texture patch"):
        node._ensure_newton_adr_initialized()
    assert node._newton_init_done == "fail"
    assert capsys.readouterr().out == ""


def test_patched_texture_updates_support_capture_and_log_once(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    node = _make_node(monkeypatch, camera_graph_capturable=True, patched=True)
    renderer = _renderer(node)

    node._ensure_newton_adr_initialized()
    node.env.sim = None
    node._ensure_newton_adr_initialized()
    ids = np.array([-1, -1])
    node._newton_commit_textures(ids, False)

    renderer.update_texture_data.assert_called_once_with(None, ids)
    assert capsys.readouterr().out.count("renderer.update_texture_data") == 1


def test_texture_owner_error_is_not_masked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    node = _make_node(monkeypatch, camera_graph_capturable=False)
    renderer = _renderer(node)

    class BrokenRenderer:
        newton_sensor = renderer.newton_sensor

        def get_texture_data(self) -> tuple[list[object], np.ndarray]:
            raise ValueError("Newton model not initialized")

    node.env.sim.get_or_create_backend = lambda cfg: BrokenRenderer()

    with pytest.raises(ValueError, match="Newton model not initialized"):
        node._ensure_newton_adr_initialized()
