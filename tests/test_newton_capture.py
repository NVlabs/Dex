"""Instance-owned Newton capture, replay requirements and temporary lifetimes."""

import gc
import weakref
from collections.abc import Callable
from types import SimpleNamespace

import newton
import pytest
import warp as wp
from isaaclab_newton.physics import NewtonCfg
from isaaclab_newton.physics.newton_backend import NewtonBackend
from isaaclab_newton.physics.newton_backend_cfg import NewtonBackendCfg
from isaaclab_newton.physics.newton_manager import NewtonManager

from dextrah.newton.capture import NewtonGraphSafeMJWarpManager as GraphSafe
from dextrah.newton.capture import require_runtime_cuda_graph


def backend_for_steps() -> NewtonBackend:
    cfg = NewtonCfg(use_cuda_graph=False, num_substeps=2)
    return NewtonBackend(
        NewtonBackendCfg(physics_cfg=cfg, device="cpu"), newton.ModelBuilder(), dt=0.01
    )


@pytest.mark.parametrize("steps", [1, 3])
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("contacts", [False, True])
def test_runtime_guard_requires_all_physics_components(
    steps: int, split: bool, contacts: bool
) -> None:
    backend = SimpleNamespace(
        cfg=SimpleNamespace(use_cuda_graph=True),
        device=SimpleNamespace(is_cuda=True),
        capture=lambda fn: None,
        decimation=steps,
        handles_decimation=lambda: True,
        actuators=SimpleNamespace(is_all_graphable=not split),
        contact_observables=object() if contacts else None,
        graphs={},
    )
    manager = SimpleNamespace(backend=backend)
    if split:
        keys = ["before_actuators", "finish_step"]
        if steps > 1 or not contacts:
            keys.append(("after_actuators", False))
        if contacts:
            keys.append(("after_actuators", True))
    else:
        keys = [("simulate", steps)]
    backend.graphs = dict.fromkeys(keys, object())
    assert require_runtime_cuda_graph(manager, "MJWarpSolverCfg")
    for key in keys:
        graph = backend.graphs.pop(key)
        with pytest.raises(RuntimeError, match="running eagerly"):
            require_runtime_cuda_graph(manager, "MJWarpSolverCfg")
        backend.graphs[key] = graph


@pytest.mark.parametrize("reason", ["disabled", "cpu", "unsupported"])
def test_runtime_guard_refuses_graphs_that_will_not_replay(reason: str) -> None:
    backend = SimpleNamespace(
        cfg=SimpleNamespace(use_cuda_graph=reason != "disabled"),
        device=SimpleNamespace(is_cuda=reason != "cpu"),
        capture=None if reason == "unsupported" else lambda fn: None,
        decimation=1,
        handles_decimation=lambda: False,
        actuators=None,
        graphs={("simulate", 1): object()},
    )
    with pytest.raises(RuntimeError, match="will not replay.*device=.*use_cuda_graph="):
        require_runtime_cuda_graph(SimpleNamespace(backend=backend), "MJWarpSolverCfg")


def test_runtime_guard_does_not_format_success_diagnostics() -> None:
    class Device:
        is_cuda = True

        def __repr__(self) -> str:
            raise AssertionError("diagnostics formatted on a successful step")

    backend = SimpleNamespace(
        cfg=SimpleNamespace(use_cuda_graph=True),
        device=Device(),
        capture=lambda fn: None,
        handles_decimation=lambda: False,
        actuators=None,
        graphs={("simulate", 1): object()},
    )
    assert require_runtime_cuda_graph(SimpleNamespace(backend=backend), "MJWarpSolverCfg")


def test_capture_cleanup_precedes_capture_end_and_is_instance_owned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    manager = GraphSafe(NewtonCfg())
    other = GraphSafe(NewtonCfg())
    manager.backend = backend_for_steps()
    other.backend = backend_for_steps()

    def native_capture(fn: Callable[[], None]) -> str:
        events.append("begin")
        fn()
        events.append("end")
        return "graph"

    def initialize(owner: NewtonManager) -> None:
        owner.backend.capture = native_capture

    monkeypatch.setattr(NewtonManager, "initialize_solver", initialize)
    monkeypatch.setattr("dextrah.newton.capture.gc.collect", lambda: events.append("collect"))
    manager.initialize_solver()
    manager.initialize_solver()
    assert other.backend.capture is None
    assert manager.capture(lambda: events.append("record")) == "graph"
    assert events == ["begin", "record", "collect", "end"]


def test_capture_failure_propagates_without_eager_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    manager = GraphSafe(NewtonCfg())
    manager.backend = backend_for_steps()

    def fail(fn: Callable[[], None]) -> None:
        raise RuntimeError("capture failed")

    def initialize(owner: NewtonManager) -> None:
        owner.backend.capture = fail

    monkeypatch.setattr(NewtonManager, "initialize_solver", initialize)
    manager.initialize_solver()
    with pytest.raises(RuntimeError, match="capture failed"):
        manager.capture(lambda: None)
    assert manager.backend.graphs == {}


def test_capture_releases_cyclic_array_owners_before_capture_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class CyclicContext:
        def __init__(self) -> None:
            self.cycle = self
            self.array = wp.zeros(1, dtype=wp.float32, device="cpu")

    references: list[weakref.ReferenceType[CyclicContext | wp.array]] = []
    manager = GraphSafe(NewtonCfg())
    manager.backend = backend_for_steps()

    def record() -> None:
        context = CyclicContext()
        references.extend((weakref.ref(context), weakref.ref(context.array)))

    def native_capture(fn: Callable[[], None]) -> str:
        fn()
        # A surviving owner would defer its device frees until after capture.
        assert all(reference() is None for reference in references)
        return "graph"

    def initialize(owner: NewtonManager) -> None:
        owner.backend.capture = native_capture

    monkeypatch.setattr(NewtonManager, "initialize_solver", initialize)
    manager.initialize_solver()
    automatic_collection = gc.isenabled()
    gc.disable()
    try:
        record()
        assert all(reference() is not None for reference in references)
        references.clear()
        for _ in range(2):
            assert manager.capture(record) == "graph"
        assert len(references) == 4
    finally:
        gc.collect()
        if automatic_collection:
            gc.enable()


def test_native_eager_step_runs_substeps_without_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = backend_for_steps()
    events: list[str] = []
    backend.solver_ops = SimpleNamespace(
        single_state=True,
        pre_step=lambda state: events.append("pre"),
        step=lambda *args, **kwargs: events.append("solve"),
        post_step=lambda state: events.append("post"),
    )
    monkeypatch.setattr("dextrah.newton.capture.gc.collect", lambda: events.append("collect"))
    backend.step()
    backend.step()
    assert events == ["pre", "solve", "solve", "post"] * 2
    assert backend.graphs == {}
    assert backend.timestamp == 6
