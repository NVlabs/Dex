"""Graph-safe capture and contact-capacity checks for Isaac Lab's Newton backend."""

import gc
from collections.abc import Callable
from functools import partial

import warp as wp
from isaaclab_newton.physics.newton_manager import NewtonManager
from newton import State

from dextrah.newton.contact_capacity import NarrowPhaseCapacityGuard


class NewtonGraphSafeMJWarpManager(NewtonManager):
    """Keep transient solver frees inside capture and refuse dropped mesh contacts.

    The backend's capture callback owns native stream/mode selection. Wrapping that
    callback collects cyclic MJWarp contexts before the capture ends, so temporary
    frees become graph nodes rather than invalidating AutoFreeOnLaunch graphs.
    Persistent solver allocations are owned by native solver initialization.
    """

    def initialize_solver(self) -> None:
        super().initialize_solver()
        backend = self.backend
        pipeline = backend.collision_pipeline
        self._contact_capacity_guard = (
            None if pipeline is None else NarrowPhaseCapacityGuard.arm(pipeline)
        )
        # A hard reset replaces the backend and its callbacks. The stable bound
        # method is deduplicated when a retained backend reinitializes its solver.
        if self._contact_capacity_guard is not None:
            self.register_state_force_callback(self._record_contact_capacity)
        else:
            self.unregister_state_force_callback(self._record_contact_capacity)
        if backend.capture is not None:
            backend.capture = partial(_capture_with_cleanup, backend.capture)

    def _record_contact_capacity(self, state: State) -> None:
        if self._contact_capacity_guard is not None:
            self._contact_capacity_guard.record(state)

    def check_step(self) -> None:
        super().check_step()
        if (
            self.backend is not None
            and not self.backend.device.is_capturing
            and self._contact_capacity_guard is not None
        ):
            self._contact_capacity_guard.check()

    def clear(self) -> None:
        super().clear()
        self._contact_capacity_guard: NarrowPhaseCapacityGuard | None = None


def _capture_with_cleanup(
    capture: Callable[[Callable[[], None]], wp.Graph], fn: Callable[[], None]
) -> wp.Graph:
    def collect_after_step() -> None:
        fn()
        gc.collect()

    return capture(collect_after_step)


def require_runtime_cuda_graph(manager: NewtonManager, solver_name: str) -> bool:
    """Require every native physics step component to have a replayable graph."""
    from dextrah.newton.cuda_graph_guard import require_cuda_graph_captured

    backend = manager.backend
    steps = backend.decimation if backend.handles_decimation() else 1
    actuators = backend.actuators
    if actuators is None or actuators.is_all_graphable:
        captured = ("simulate", steps) in backend.graphs
    else:
        captured = "before_actuators" in backend.graphs and "finish_step" in backend.graphs
        if steps > 1 or backend.contact_observables is None:
            captured = captured and ("after_actuators", False) in backend.graphs
        if backend.contact_observables is not None:
            captured = captured and ("after_actuators", True) in backend.graphs
    replay_enabled = (
        backend.cfg.use_cuda_graph and backend.device.is_cuda and backend.capture is not None
    )
    try:
        require_cuda_graph_captured(
            solver_name,
            graph_captured=captured,
            replay_enabled=replay_enabled,
        )
    except RuntimeError as error:
        details = f"device={backend.device!r} use_cuda_graph={backend.cfg.use_cuda_graph}"
        raise RuntimeError(f"{error} [{details}]") from error
    return captured and replay_enabled
