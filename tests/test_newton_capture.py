"""The native Newton lifecycle retains graph-safe allocation and fail-loud checks."""

from collections.abc import Callable
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from isaaclab.physics import PhysicsManager
from isaaclab_newton.physics import newton_manager
from isaaclab_newton.physics.mjwarp_manager import NewtonMJWarpManager
from isaaclab_newton.physics.newton_manager import NewtonManager, NewtonQueries

from dextrah.newton.capture import NewtonGraphSafeMJWarpManager as GraphSafe
from dextrah.newton.capture import require_runtime_cuda_graph


@pytest.mark.parametrize("captured,pending,steps", [(True, False, 2), (False, True, 1)])
def test_runtime_guard_formats_diagnostics_only_on_refusal(
    monkeypatch: pytest.MonkeyPatch, captured: bool, pending: bool, steps: int
) -> None:
    class Device:
        def __str__(self) -> str:
            return "cuda:0"

        def __repr__(self) -> str:
            raise AssertionError("diagnostics formatted on a successful step")

    monkeypatch.setattr(PhysicsManager, "_cfg", SimpleNamespace(use_cuda_graph=True))
    monkeypatch.setattr(PhysicsManager, "_device", Device())
    monkeypatch.setattr(NewtonManager, "_graph", "graph" if captured else None)
    monkeypatch.setattr(NewtonManager, "_graph_capture_pending", pending)
    assert require_runtime_cuda_graph("MJWarpSolverCfg", steps) is captured


def test_runtime_guard_retains_refusal_details(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(PhysicsManager, "_cfg", SimpleNamespace(use_cuda_graph=False))
    monkeypatch.setattr(PhysicsManager, "_device", "cuda:0")
    monkeypatch.setattr(NewtonManager, "_graph", "graph")
    monkeypatch.setattr(NewtonManager, "_graph_capture_pending", False)
    with pytest.raises(
        RuntimeError, match="will not replay.*device='cuda:0'.*use_cuda_graph=False"
    ):
        require_runtime_cuda_graph("MJWarpSolverCfg", 2)


@pytest.fixture
def capture_state(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    events: list[str] = []
    monkeypatch.setattr(PhysicsManager, "_cfg", SimpleNamespace(use_cuda_graph=True))
    monkeypatch.setattr(PhysicsManager, "_device", "cuda:0")
    monkeypatch.setattr(PhysicsManager, "_sim", SimpleNamespace(is_playing=lambda: True))
    monkeypatch.setattr(PhysicsManager, "_sim_time", 0.0)
    monkeypatch.setattr(NewtonManager, "_graph", None)
    monkeypatch.setattr(NewtonManager, "_graph_capture_pending", True)
    monkeypatch.setattr(NewtonManager, "_model_changes", {"mass"})
    monkeypatch.setattr(NewtonManager, "_ignored_model_changes", {})
    monkeypatch.setattr(NewtonManager, "_solver_dt", 0.01)
    monkeypatch.setattr(NewtonManager, "_num_substeps", 2)
    monkeypatch.setattr(NewtonManager, "_decimation", 3)
    monkeypatch.setattr(NewtonManager, "_adapter", None)
    monkeypatch.setattr(NewtonManager, "_post_actuator_callbacks", [])
    monkeypatch.setattr(GraphSafe, "_contact_capacity_guard", None)
    monkeypatch.setattr(
        NewtonManager,
        "_solver",
        SimpleNamespace(notify_model_changed=lambda change: events.append(f"notify:{change}")),
    )
    for name in (
        "forward",
        "_simulate_full",
        "_simulate_physics_only",
        "_mark_transforms_changed",
        "_check_solver_status",
        "_log_solver_debug",
    ):
        monkeypatch.setattr(
            NewtonMJWarpManager, name, classmethod(lambda cls, name=name: events.append(name))
        )

    device = SimpleNamespace(is_capturing=False)

    def capture(cls: type[GraphSafe], simulate: Callable[[], None]) -> str:
        events.append("capture")
        device.is_capturing = True
        try:
            simulate()
        finally:
            device.is_capturing = False
        return "graph"

    monkeypatch.setattr(GraphSafe, "_capture_graph", classmethod(capture))
    monkeypatch.setattr("dextrah.newton.capture.wp.get_device", lambda _: device)
    monkeypatch.setattr("dextrah.newton.capture.wp.ScopedDevice", lambda device: nullcontext())
    monkeypatch.setattr(
        "dextrah.newton.capture.wp.capture_launch", lambda graph: events.append(graph)
    )
    monkeypatch.setattr("dextrah.newton.capture.gc.collect", lambda: events.append("gc"))
    return events


@pytest.mark.parametrize("all_graphable", [True, False])
def test_native_step_warms_then_captures_once_without_extra_sim_time(
    monkeypatch: pytest.MonkeyPatch, capture_state: list[str], all_graphable: bool
) -> None:
    monkeypatch.setattr(GraphSafe, "_is_all_graphable", classmethod(lambda cls: all_graphable))
    simulate = "_simulate_full" if all_graphable else "_simulate_physics_only"
    GraphSafe.step()
    GraphSafe.step()
    assert capture_state == [
        "notify:mass",
        "forward",
        simulate,
        "capture",
        simulate,
        "gc",
        "_mark_transforms_changed",
        "_check_solver_status",
        "_log_solver_debug",
        "forward",
        "graph",
        "_mark_transforms_changed",
        "_check_solver_status",
        "_log_solver_debug",
    ]
    assert PhysicsManager._sim_time == pytest.approx(0.12 if all_graphable else 0.04)
    assert NewtonManager._graph == "graph"
    assert not NewtonManager._graph_capture_pending
    assert not NewtonManager._model_changes


@pytest.mark.parametrize("mode", ["cpu", "disabled"])
def test_native_eager_paths_do_not_capture(
    monkeypatch: pytest.MonkeyPatch, capture_state: list[str], mode: str
) -> None:
    # initialize() only arms pending capture for CUDA with capture enabled.
    monkeypatch.setattr(NewtonManager, "_graph_capture_pending", False)
    monkeypatch.setattr(GraphSafe, "_is_all_graphable", classmethod(lambda cls: True))
    if mode == "cpu":
        monkeypatch.setattr(PhysicsManager, "_device", "cpu")
    elif mode == "disabled":
        PhysicsManager._cfg.use_cuda_graph = False
    else:
        raise AssertionError(mode)
    GraphSafe.step()
    assert capture_state == [
        "notify:mass",
        "forward",
        "_simulate_full",
        "_mark_transforms_changed",
        "_check_solver_status",
        "_log_solver_debug",
    ]
    assert PhysicsManager._sim_time == pytest.approx(0.06)
    assert NewtonManager._graph is None


def test_native_capture_failure_propagates(
    monkeypatch: pytest.MonkeyPatch, capture_state: list[str]
) -> None:
    def fail(cls: type[GraphSafe], simulate: Callable[[], None]) -> str:
        raise RuntimeError("capture failed")

    monkeypatch.setattr(GraphSafe, "_is_all_graphable", classmethod(lambda cls: True))
    monkeypatch.setattr(GraphSafe, "_capture_graph", classmethod(fail))
    with pytest.raises(RuntimeError, match="capture failed"):
        GraphSafe.step()
    assert capture_state == ["notify:mass", "forward", "_simulate_full"]
    assert NewtonManager._graph is None


def test_stopped_sim_does_not_consume_pending_capture(
    monkeypatch: pytest.MonkeyPatch, capture_state: list[str]
) -> None:
    monkeypatch.setattr(PhysicsManager, "_sim", SimpleNamespace(is_playing=lambda: False))
    GraphSafe.step()
    assert capture_state == []
    assert PhysicsManager._sim_time == 0.0
    assert NewtonManager._graph_capture_pending


@pytest.mark.parametrize(
    "kit,gui,offscreen,relaxed",
    [
        (False, False, False, False),
        (True, False, False, False),
        (True, True, False, True),
        (True, False, True, True),
    ],
)
def test_native_capture_selects_the_runtime_mode(
    monkeypatch: pytest.MonkeyPatch, kit: bool, gui: bool, offscreen: bool, relaxed: bool
) -> None:
    calls: list[tuple[str, Callable[[], None], bool]] = []

    def record(device: str, target: Callable[[], None], *, relaxed: bool) -> str:
        calls.append((device, target, relaxed))
        return "graph"

    def target() -> None:
        raise AssertionError("recording must not warm or replay the target")

    monkeypatch.setattr(newton_manager, "has_kit", lambda: kit)
    monkeypatch.setattr(PhysicsManager, "_device", "cuda:0")
    monkeypatch.setattr(
        PhysicsManager, "_sim", SimpleNamespace(has_gui=gui, has_offscreen_render=offscreen)
    )
    monkeypatch.setattr(NewtonQueries, "capture_graph", staticmethod(record))
    assert GraphSafe._capture_graph(target) == "graph"
    assert calls == [("cuda:0", target, relaxed)]


@pytest.fixture
def graph_safe_state(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    events: list[str] = []
    solver = SimpleNamespace(newton_shape_to_mjc_geom=None)
    solver._create_inverse_shape_mapping = lambda: (
        events.append("map"),
        setattr(solver, "newton_shape_to_mjc_geom", "map"),
    )
    monkeypatch.setattr(
        NewtonMJWarpManager,
        "_build_solver",
        classmethod(lambda cls, model, solver_cfg: setattr(NewtonManager, "_solver", solver)),
    )
    monkeypatch.setattr(NewtonManager, "_solver", None)
    for name in ("_simulate_full", "_simulate_physics_only"):
        monkeypatch.setattr(
            NewtonMJWarpManager, name, classmethod(lambda cls, name=name: events.append(name))
        )
    monkeypatch.setattr(PhysicsManager, "_device", "cuda:0")
    monkeypatch.setattr("dextrah.newton.capture.gc.collect", lambda: events.append("gc"))
    return events


def test_graph_safe_builds_the_shape_map_with_the_solver(graph_safe_state: list[str]) -> None:
    # Newton builds it lazily on the first contact conversion, inside the capture.
    GraphSafe._build_solver("model", "solver_cfg")
    GraphSafe._build_solver("model", "solver_cfg")
    assert graph_safe_state == ["map"]
    assert NewtonManager._solver.newton_shape_to_mjc_geom == "map"


@pytest.mark.parametrize("capturing", [True, False])
def test_graph_safe_collects_inside_the_capture_only(
    monkeypatch: pytest.MonkeyPatch, graph_safe_state: list[str], capturing: bool
) -> None:
    monkeypatch.setattr(
        "dextrah.newton.capture.wp.get_device",
        lambda device: SimpleNamespace(is_capturing=capturing),
    )
    GraphSafe._simulate_full()
    GraphSafe._simulate_physics_only()
    gc_after = ["gc"] if capturing else []
    assert graph_safe_state == ["_simulate_full", *gc_after, "_simulate_physics_only", *gc_after]
