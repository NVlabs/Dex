"""Stock texture-array replacement must not invalidate captured renderer pointers."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import warp as wp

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
    textures = ModuleType("newton._src.utils.texture")
    textures.load_texture = Mock()
    textures.normalize_texture = Mock()
    monkeypatch.setitem(sys.modules, "newton", newton)
    monkeypatch.setitem(sys.modules, textures.__name__, textures)
    model = SimpleNamespace(
        shape_label=["/World/envs/env_0/object/visual", "/World/envs/env_0/table/visual"],
        shape_world=SimpleNamespace(numpy=lambda: np.array([0, 0])),
        shape_flags=SimpleNamespace(numpy=lambda: np.array([1, 1])),
        tri_indices=None,
    )
    context = SimpleNamespace(
        shape_texture_ids=wp.array(np.array([-1, -1]), dtype=wp.int32, device="cpu")
    )
    renderer = SimpleNamespace(
        newton_sensor=SimpleNamespace(model=model, _Sensor__render_context=context),
        camera_graph_capturable=camera_graph_capturable,
    )
    if patched:
        renderer.update_texture_data = Mock()
    node = object.__new__(ProgramVisualRandomizationNode)
    sensor = SimpleNamespace(_renderer=renderer)
    node._camera = SimpleNamespace(sensor=sensor, cfg=SimpleNamespace(name="left"))
    node._dx = SimpleNamespace(
        graph=SimpleNamespace(info=SimpleNamespace(num_envs=1)), slots={}, inputs={}
    )
    node.env = SimpleNamespace(
        scene=SimpleNamespace(sensors={}),
        sim=SimpleNamespace(device="cuda:0"),
    )
    return node


def _sensor(node: ProgramVisualRandomizationNode) -> SimpleNamespace:
    """The camera sensor whose renderer the node randomizes textures through."""
    return node._camera.sensor


def test_stock_textures_reject_newton_sensor_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    node = _make_node(monkeypatch, camera_graph_capturable=True)

    with pytest.raises(RuntimeError, match="stock texture arrays") as error:
        node._ensure_newton_adr_initialized()

    assert "camera-graph capture" in str(error.value)
    assert "use_cuda_graph=False" in str(error.value)
    assert node._newton_init_done == "fail"


def test_stock_textures_remain_available_with_eager_camera_tasks(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    node = _make_node(
        monkeypatch,
        camera_graph_capturable=False,
    )

    node._ensure_newton_adr_initialized()
    node.env.sim = None  # Cached initialization must not inspect capture state again.
    node._ensure_newton_adr_initialized()

    assert node._newton_init_done == "ok"
    assert node._newton_update_texture_data == node._newton_update_texture_arrays
    assert (
        capsys.readouterr().out.count("stock Warp-array texture updates (camera tasks eager)") == 1
    )


def test_patched_texture_updates_support_capture_and_log_once(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    node = _make_node(monkeypatch, camera_graph_capturable=True, patched=True)
    renderer = _sensor(node)._renderer

    node._ensure_newton_adr_initialized()
    node.env.sim = None
    node._ensure_newton_adr_initialized()
    ids = np.array([-1, -1])
    node._newton_commit_textures(ids, False)

    renderer.update_texture_data.assert_called_once_with(None, ids)
    assert capsys.readouterr().out.count("renderer.update_texture_data") == 1


def test_camera_capture_property_error_is_not_masked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    node = _make_node(monkeypatch, camera_graph_capturable=False)
    renderer = _sensor(node)._renderer

    class BrokenRenderer:
        newton_sensor = renderer.newton_sensor

        @property
        def camera_graph_capturable(self) -> bool:
            raise AttributeError("Newton model not initialized")

    _sensor(node)._renderer = BrokenRenderer()

    with pytest.raises(AttributeError, match="Newton model not initialized"):
        node._ensure_newton_adr_initialized()
