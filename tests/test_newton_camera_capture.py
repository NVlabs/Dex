"""CPU coverage of native camera queries; rendered pixels are qualified on GPU."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
from isaaclab.sim import SimulationContext
from isaaclab_newton.physics import NewtonCfg, newton_backend
from isaaclab_newton.physics.newton_backend import NewtonBackend
from isaaclab_newton.renderers.newton_warp_renderer import NewtonWarpRenderer

from dextrah.newton.renderer import DextrahNewtonWarpRenderer


# Hashed by identity: the renderer keeps the render data it made in a weak set.
@dataclass(eq=False)
class _RenderData:
    camera_offset: int
    graph: tuple[tuple[int, ...], Callable[[], None]] | None = None
    output: list[int] = field(default_factory=list)


@pytest.fixture
def renderer_runtime(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Run installed render/query/cleanup code, replacing GPU allocation and kernels."""
    sim = SimpleNamespace(device="cuda:0", cfg=SimpleNamespace(physics=NewtonCfg()))
    model = SimpleNamespace(
        tri_count=0,
        body_count=1,
        shape_count=0,
        particle_count=0,
        device=SimpleNamespace(is_cuda=True, is_capturing=False),
    )
    backend = object.__new__(NewtonBackend)
    backend.model = model
    backend.device = model.device
    backend.state_0 = SimpleNamespace(body_q=SimpleNamespace(ptr=1), particle_q=None)
    backend.geometry_offsets = {}
    backend.bvh_refit = SimpleNamespace(timestamp=-1, data=None)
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
        renderer.newton_sensor = True
        renderer._scene_data_provider = provider
        renderer._transform_mapping = None

    def launch_render(renderer: NewtonWarpRenderer, camera: _RenderData) -> None:
        camera.output[:] = [texture.buffer[0] + camera.camera_offset]

    def make_renderer(cfg: SimpleNamespace) -> DextrahNewtonWarpRenderer:
        renderer = object.__new__(DextrahNewtonWarpRenderer)
        renderer.cfg = cfg
        renderer._render_datas = weakref.WeakSet()
        return renderer

    monkeypatch.setattr(SimulationContext, "instance", classmethod(lambda cls: sim))
    monkeypatch.setattr(NewtonWarpRenderer, "initialize", initialize)
    monkeypatch.setattr(NewtonWarpRenderer, "_launch_render", launch_render)
    monkeypatch.setattr(newton_backend, "capture_graph", capture_graph)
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
def test_camera_cleanup_preserves_shared_renderer_until_close(
    renderer_runtime: SimpleNamespace, camera_capture: bool
) -> None:
    runtime = renderer_runtime
    renderer = runtime.Renderer(SimpleNamespace(use_cuda_graph=camera_capture))
    renderer.initialize()

    camera = _RenderData(camera_offset=3)
    renderer.render(camera)
    assert camera.output == [14]
    assert (camera.graph is not None) is camera_capture
    assert renderer.camera_graph_capturable is camera_capture
    capture_count = len(runtime.captures)
    renderer.render(camera)
    assert camera.output == [14]
    assert len(runtime.captures) == capture_count

    renderer.cleanup(camera)
    assert camera.graph is None
    assert renderer.newton_sensor is True
    renderer.cleanup(camera)
    renderer.cleanup(None)
    replacement = _RenderData(camera_offset=5)
    runtime.texture.buffer = [31]
    renderer.render(replacement)
    assert replacement.output == [36]
    assert (replacement.graph is not None) is camera_capture
    renderer.close()
    assert renderer.newton_sensor is None
    assert renderer.backend is None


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


@dataclass(eq=False)
class _MappedRenderData(_RenderData):
    """What the environment-map fill reads of a camera's render data."""

    clear_color: int = 0xFFEEEEEE
    outputs: SimpleNamespace = field(default_factory=lambda: SimpleNamespace(color_image="color"))
    camera_transforms: str = "transforms"
    camera_rays: str = "rays"


def _held(renderer: DextrahNewtonWarpRenderer, camera: _MappedRenderData) -> _MappedRenderData:
    """``camera`` as render data the renderer made, which ``create_render_data`` keeps."""
    renderer._render_datas.add(camera)
    return camera


class _Maps:
    """Stands in for the environment maps: every fill it was asked for."""

    def __init__(self) -> None:
        self.fills: list[tuple[str, str, str]] = []

    def fill(self, color: str, camera_transforms: str, camera_rays: str) -> None:
        self.fills.append((color, camera_transforms, camera_rays))


@pytest.mark.parametrize("camera_capture", [False, True])
def test_shown_environment_maps_fill_every_render_from_the_next_on(
    renderer_runtime: SimpleNamespace, camera_capture: bool
) -> None:
    runtime = renderer_runtime
    renderer = runtime.Renderer(SimpleNamespace(use_cuda_graph=camera_capture))
    renderer.initialize()
    camera, maps = _held(renderer, _MappedRenderData(camera_offset=2)), _Maps()

    renderer.render(camera)
    # Without maps a miss keeps Newton's opaque clear color.
    assert camera.clear_color == 0xFFEEEEEE
    assert maps.fills == []
    captures = len(runtime.captures)

    renderer.show_environment_maps(maps, shown_for="LabLightingNode")
    renderer.render(camera)
    renderer.render(camera)

    # A miss is now cleared transparent, which is what the fill looks for, and the camera
    # task captured without the fill was dropped for one with it, once.
    assert camera.clear_color == 0x00EEEEEE
    assert maps.fills == [("color", "transforms", "rays")] * 2
    assert len(runtime.captures) == captures + camera_capture
    assert camera.output == [13]


def test_a_camera_without_a_color_image_is_not_filled(renderer_runtime: SimpleNamespace) -> None:
    renderer = renderer_runtime.Renderer(SimpleNamespace(use_cuda_graph=False))
    renderer.initialize()
    depth_only = _MappedRenderData(camera_offset=2, outputs=SimpleNamespace(color_image=None))
    maps = _Maps()

    renderer.show_environment_maps(maps, shown_for="LabLightingNode")
    renderer.render(depth_only)

    assert maps.fills == []


def test_a_renderer_shows_one_nodes_environment_maps(renderer_runtime: SimpleNamespace) -> None:
    renderer = renderer_runtime.Renderer(SimpleNamespace(use_cuda_graph=False))
    renderer.initialize()
    camera = _MappedRenderData(camera_offset=2)
    first, rebuilt = _Maps(), _Maps()

    renderer.show_environment_maps(first, shown_for="LabLightingNode")
    with pytest.raises(RuntimeError, match="'LabLightingNode'; 'VisualRandomizationNode' cannot"):
        renderer.show_environment_maps(_Maps(), shown_for="VisualRandomizationNode")
    # The same node, built anew by a swapped-in program, replaces its maps.
    renderer.show_environment_maps(rebuilt, shown_for="LabLightingNode")
    renderer.render(camera)

    assert first.fills == []
    assert rebuilt.fills == [("color", "transforms", "rays")]


def test_replaced_environment_maps_record_the_camera_render_again(
    renderer_runtime: SimpleNamespace,
) -> None:
    runtime = renderer_runtime
    renderer = runtime.Renderer(SimpleNamespace(use_cuda_graph=True))
    renderer.initialize()
    camera = _held(renderer, _MappedRenderData(camera_offset=2))
    first, rebuilt = _Maps(), _Maps()

    renderer.show_environment_maps(first, shown_for="LabLightingNode")
    renderer.render(camera)
    recorded, captures = camera.graph, len(runtime.captures)
    # The maps it already shows are in the recording.
    renderer.show_environment_maps(first, shown_for="LabLightingNode")
    renderer.render(camera)
    assert camera.graph is recorded
    assert len(runtime.captures) == captures

    # A recorded fill reads the arrays of the maps it was recorded with, so the same node's
    # new maps, as a swapped-in program builds them, need a new recording: one.
    renderer.show_environment_maps(rebuilt, shown_for="LabLightingNode")
    renderer.render(camera)
    renderer.render(camera)

    assert camera.graph is not recorded
    assert len(runtime.captures) == captures + 1
    assert camera.clear_color == 0x00EEEEEE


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
