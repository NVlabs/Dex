"""CPU coverage of native camera queries; rendered pixels are qualified on GPU."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
from isaaclab.physics import PhysicsManager
from isaaclab.sim import SimulationContext
from isaaclab_newton.physics import NewtonCfg
from isaaclab_newton.physics.newton_manager import NewtonQueries
from isaaclab_newton.renderers.newton_warp_renderer import NewtonWarpRenderer

from dextrah.newton.renderer import DextrahNewtonWarpRenderer


@dataclass
class _RenderData:
    camera_offset: int
    graph: tuple[tuple[int, ...], Callable[[], None]] | None = None
    newton_sensor: bool | None = True
    output: list[int] = field(default_factory=list)
    ppisp_pipeline: SimpleNamespace | None = None
    _ppisp_hdr_source: list[int] = field(default_factory=list)
    _ppisp_rgba_dest: list[int] = field(default_factory=list)


@pytest.fixture
def renderer_runtime(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Run installed render/query/cleanup code, replacing GPU allocation and kernels."""
    sim = SimpleNamespace(device="cuda:0", cfg=SimpleNamespace(physics=NewtonCfg()))
    model = SimpleNamespace(
        tri_count=0,
        body_count=1,
        shape_count=0,
        particle_count=0,
        device=SimpleNamespace(is_cuda=True),
    )
    backend = SimpleNamespace(
        model=model,
        state_0=SimpleNamespace(body_q=SimpleNamespace(ptr=1), particle_q=None),
        geometry_offsets={},
        bvh_refit=SimpleNamespace(timestamp=-1, data=None),
    )
    provider = SimpleNamespace(
        backend=SimpleNamespace(transforms_timestamp=0, geometry_timestamp=0),
        get_transforms=lambda *args, **kwargs: False,
    )
    texture = SimpleNamespace(buffer=[11])
    captures: list[Callable[[], None]] = []

    def capture_graph(
        device: str, query: Callable[[], None], *, relaxed: bool = False
    ) -> Callable[[], None]:
        captures.append(query)
        return query

    def initialize(renderer: NewtonWarpRenderer) -> None:
        renderer.backend = backend
        renderer._scene_data_provider = provider
        renderer._transform_mapping = None

    def launch_render(renderer: NewtonWarpRenderer, camera: _RenderData) -> None:
        camera.output[:] = [texture.buffer[0] + camera.camera_offset]
        camera._ppisp_hdr_source[:] = camera.output

    def make_renderer(cfg: SimpleNamespace) -> DextrahNewtonWarpRenderer:
        renderer = object.__new__(DextrahNewtonWarpRenderer)
        renderer.cfg = cfg
        return renderer

    monkeypatch.setattr(SimulationContext, "instance", classmethod(lambda cls: sim))
    monkeypatch.setattr(PhysicsManager, "get_device", classmethod(lambda cls: sim.device))
    monkeypatch.setattr(NewtonWarpRenderer, "initialize", initialize)
    monkeypatch.setattr(NewtonWarpRenderer, "_launch_render", launch_render)
    monkeypatch.setattr(NewtonQueries, "capture_graph", staticmethod(capture_graph))
    monkeypatch.setattr("warp.capture_launch", lambda graph: graph())
    return SimpleNamespace(
        Renderer=make_renderer,
        texture=texture,
        sim=sim,
        model=model,
        backend=backend,
        captures=captures,
    )


def test_eager_cameras_keep_each_eye_fresh_with_physics_capture(
    renderer_runtime: SimpleNamespace,
) -> None:
    runtime = renderer_runtime
    renderer = runtime.Renderer(SimpleNamespace(use_cuda_graph=False))
    renderer.initialize()
    left, right = _RenderData(camera_offset=1), _RenderData(camera_offset=7)
    renderer.render(left)
    renderer.render(right)
    assert (left.output, right.output) == ([12], [18])
    assert left.graph is right.graph is None
    assert not renderer.camera_graph_capturable
    assert runtime.sim.cfg.physics.use_cuda_graph

    # ADR replaces texture arrays; eager queries must read the new allocation.
    runtime.texture.buffer = [23]
    renderer.render(right)
    assert right.output == [30]
    assert left.output == [12]
    renderer.render(left)
    assert left.output == [24]
    assert runtime.captures == []
    renderer.cleanup(left)
    renderer.render(right)
    assert right.output == [30]


@pytest.mark.parametrize("camera_capture", [False, True])
def test_camera_capture_preserves_postprocessing_and_cleanup(
    renderer_runtime: SimpleNamespace, camera_capture: bool
) -> None:
    runtime = renderer_runtime
    renderer = runtime.Renderer(SimpleNamespace(use_cuda_graph=camera_capture))
    renderer.initialize()

    def apply_isp(source: list[int], destination: list[int]) -> None:
        destination[:] = [value * 2 for value in source]

    camera = _RenderData(camera_offset=3, ppisp_pipeline=SimpleNamespace(apply=apply_isp))
    renderer.render(camera)
    assert camera._ppisp_rgba_dest == [28]
    assert (camera.graph is not None) is camera_capture
    assert renderer.camera_graph_capturable is camera_capture
    capture_count = len(runtime.captures)
    renderer.render(camera)
    assert camera._ppisp_rgba_dest == [28]
    assert len(runtime.captures) == capture_count

    renderer.cleanup(camera)
    assert camera.graph is None
    assert camera.newton_sensor is None
    renderer.cleanup(camera)
    renderer.cleanup(None)
    replacement = _RenderData(camera_offset=5)
    runtime.texture.buffer = [31]
    renderer.render(replacement)
    assert replacement.output == [36]
    assert (replacement.graph is not None) is camera_capture


def test_captured_camera_queries_are_owned_by_each_camera(
    renderer_runtime: SimpleNamespace,
) -> None:
    runtime = renderer_runtime
    renderer = runtime.Renderer(SimpleNamespace(use_cuda_graph=True))
    renderer.initialize()
    left, right = _RenderData(camera_offset=1), _RenderData(camera_offset=7)
    renderer.render(left)
    renderer.render(right)
    assert (left.output, right.output) == ([12], [18])
    assert left.graph is not right.graph
    right_graph = right.graph
    renderer.cleanup(left)
    assert left.graph is None
    assert right.graph is right_graph
    renderer.render(right)
    assert right.output == [18]


@pytest.mark.parametrize("unsupported", ["physics_eager", "cpu", "deformable"])
def test_camera_capture_rejects_unsupported_initialization(
    renderer_runtime: SimpleNamespace, unsupported: str
) -> None:
    runtime = renderer_runtime
    if unsupported == "physics_eager":
        runtime.sim.cfg.physics.use_cuda_graph = False
    elif unsupported == "cpu":
        runtime.sim.device = "cpu"
        runtime.model.device.is_cuda = False
    elif unsupported == "deformable":
        runtime.model.tri_count = 1
    else:
        raise AssertionError(unsupported)
    renderer = runtime.Renderer(SimpleNamespace(use_cuda_graph=True))
    with pytest.raises(ValueError, match="CUDA|cuda|capture|deformable"):
        renderer.initialize()
    assert runtime.captures == []


def test_eager_cameras_support_physics_without_cuda_capture_setting(
    renderer_runtime: SimpleNamespace,
) -> None:
    runtime = renderer_runtime
    runtime.sim.cfg.physics = SimpleNamespace()
    renderer = runtime.Renderer(SimpleNamespace(use_cuda_graph=False))
    renderer.initialize()
    camera = _RenderData(camera_offset=2)
    renderer.render(camera)
    assert camera.output == [13]
    runtime.texture.buffer = [23]
    renderer.render(camera)
    assert camera.output == [25]
    assert camera.graph is None


def test_captured_cameras_reject_physics_without_cuda_capture_setting(
    renderer_runtime: SimpleNamespace,
) -> None:
    runtime = renderer_runtime
    runtime.sim.cfg.physics = SimpleNamespace()
    renderer = runtime.Renderer(SimpleNamespace(use_cuda_graph=True))
    with pytest.raises(ValueError, match="requires.*physics.*capture"):
        renderer.initialize()
    assert runtime.captures == []


@pytest.mark.parametrize("triangle_count", [0, 1])
def test_eager_camera_does_not_require_physics_capture_or_rigid_cuda_model(
    renderer_runtime: SimpleNamespace, triangle_count: int
) -> None:
    runtime = renderer_runtime
    runtime.sim.cfg.physics.use_cuda_graph = False
    runtime.sim.device = "cpu"
    runtime.model.device.is_cuda = False
    runtime.model.tri_count = triangle_count
    renderer = runtime.Renderer(SimpleNamespace(use_cuda_graph=False))
    renderer.initialize()
    camera = _RenderData(camera_offset=2)
    renderer.render(camera)
    assert camera.output == [13]
    assert not renderer.camera_graph_capturable
    assert camera.graph is None


def test_native_query_recaptures_when_scene_buffer_changes(
    renderer_runtime: SimpleNamespace,
) -> None:
    runtime = renderer_runtime
    renderer = runtime.Renderer(SimpleNamespace(use_cuda_graph=True))
    renderer.initialize()
    camera = _RenderData(camera_offset=2)
    renderer.render(camera)
    old_graph = camera.graph
    runtime.backend.state_0.body_q = SimpleNamespace(ptr=2)
    renderer.render(camera)
    assert camera.graph is not old_graph
    assert camera.graph[0] == (2, 0)
    assert camera.output == [13]
