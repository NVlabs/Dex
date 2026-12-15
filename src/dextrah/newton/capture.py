"""Graph-safe capture and contact-capacity checks for Isaac Lab's MJWarp manager.

Isaac Lab owns the first eager step and subsequent capture, including the capture
mode required by Kit. The public solver_cfg.class_type extension selects the
program env's manager; its private solver hooks must be rechecked on a pin move.
"""

import gc

import warp as wp
from isaaclab.physics import PhysicsManager
from isaaclab_newton.physics.mjwarp_manager import NewtonMJWarpManager
from isaaclab_newton.physics.newton_manager import NewtonManager
from newton import State

from dextrah.newton.contact_capacity import NarrowPhaseCapacityGuard


class NewtonGraphSafeMJWarpManager(NewtonMJWarpManager):
    """The stock MJWarp manager whose captured physics graph owns no memory.

    Warp instantiates graphs with AutoFreeOnLaunch, so persistent solver allocations
    must precede capture and temporary solver resources must be freed inside it:

    - SolverMuJoCo builds its Newton shape to MuJoCo geom map lazily, on the first
      contact conversion: it is built here with the solver.
    - The capture's last MJWarp solver context is reachable only through a reference
      cycle, and the capture runs with the collector paused (``_paused_gc``), which
      frees it after the capture: it is collected here, at the end of the captured
      simulate, so its frees are graph nodes.

    The program env selects it under Newton. Contact initialization also arms a
    mesh-capacity guard before capture; the post-replay status hook refuses exhaustion.

    PIN-SENSITIVE WORKAROUND: ``_build_solver``, ``_simulate_full``,
    ``_simulate_physics_only``, ``_initialize_contacts``, ``_check_solver_status``,
    ``_solver_specific_clear``, ``_collision_pipeline``, ``register_state_force_callback``
    (which dedupes a callback by equality), and SolverMuJoCo's ``newton_shape_to_mjc_geom`` /
    ``_create_inverse_shape_mapping`` are private. Recheck them when upgrading
    Isaac Lab or Newton.
    """

    _contact_capacity_guard: NarrowPhaseCapacityGuard | None = None

    @classmethod
    def _initialize_contacts(cls) -> None:
        super()._initialize_contacts()
        pipeline = cls._collision_pipeline
        guard = cls._contact_capacity_guard
        if pipeline is None:
            cls._contact_capacity_guard = None
        elif guard is None or guard.pipeline is not pipeline:
            cls._contact_capacity_guard = NarrowPhaseCapacityGuard.arm(pipeline)
        # Register a stable callback so rebuilding the pipeline cannot retain the old
        # guard's buffers or add a second callback. Initialization precedes capture.
        if cls._contact_capacity_guard is not None:
            cls.register_state_force_callback(cls._record_contact_capacity)

    @classmethod
    def _record_contact_capacity(cls, state: State) -> None:
        if cls._contact_capacity_guard is not None:
            cls._contact_capacity_guard.record(state)

    @classmethod
    def _check_solver_status(cls) -> None:
        super()._check_solver_status()
        if cls._contact_capacity_guard is not None:
            cls._contact_capacity_guard.check()

    @classmethod
    def _solver_specific_clear(cls) -> None:
        cls._contact_capacity_guard = None
        super()._solver_specific_clear()

    @classmethod
    def _build_solver(cls, model, solver_cfg) -> None:
        super()._build_solver(model, solver_cfg)
        if cls._solver.newton_shape_to_mjc_geom is None:
            cls._solver._create_inverse_shape_mapping()

    @classmethod
    def _simulate_full(cls) -> None:
        super()._simulate_full()
        _collect_inside_capture()

    @classmethod
    def _simulate_physics_only(cls) -> None:
        super()._simulate_physics_only()
        _collect_inside_capture()


def _collect_inside_capture() -> None:
    # Eager steps (no capture) leave collection to the interpreter.
    if wp.get_device(PhysicsManager._device).is_capturing:
        gc.collect()


def require_runtime_cuda_graph(solver_name: str, computes_seen: int) -> bool:
    """Check the pinned manager's capture/replay state without device synchronization."""
    from dextrah.newton.cuda_graph_guard import require_cuda_graph_captured

    cfg, device = PhysicsManager._cfg, PhysicsManager._device
    captured = NewtonManager._graph is not None
    replay_enabled = cfg is not None and bool(cfg.use_cuda_graph) and "cuda" in str(device)
    try:
        require_cuda_graph_captured(
            solver_name,
            graph_captured=captured,
            capture_pending=bool(NewtonManager._graph_capture_pending),
            computes_seen=computes_seen,
            replay_enabled=replay_enabled,
        )
    except RuntimeError as error:
        details = f"device={device!r} use_cuda_graph={None if cfg is None else cfg.use_cuda_graph}"
        raise RuntimeError(f"{error} [{details}]") from error
    return captured and replay_enabled
