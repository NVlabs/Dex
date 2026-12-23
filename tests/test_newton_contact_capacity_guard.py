"""Newton's mesh-contact capacity refuses dropped pairs, including transient overflow."""

from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

newton = pytest.importorskip("newton")


def mesh_pipeline(
    capacity: int, *, reduce_contacts: bool = True, device: str = "cpu"
) -> newton.CollisionPipeline:
    builder = newton.ModelBuilder()
    mesh = newton.Mesh(
        vertices=np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=np.float32),
        indices=np.array([0, 1, 2, 0, 2, 3], dtype=np.int32),
    )
    builder.add_shape_mesh(body=-1, mesh=mesh)
    body = builder.add_body(xform=wp.transform((0, 0, 0.1), wp.quat_identity()))
    builder.add_shape_sphere(body=body, radius=0.2)
    model = builder.finalize(device=device)
    return newton.CollisionPipeline(
        model, max_triangle_pairs=capacity, reduce_contacts=reduce_contacts
    )


@pytest.mark.parametrize("counter", ["triangle_pairs", "reducer_contacts", "hashtable_inserts"])
def test_newton_capacity_overflow_remains_latched_after_counters_reset(counter: str) -> None:
    from dextrah.newton.contact_capacity import NarrowPhaseCapacityGuard

    pipeline = mesh_pipeline(8)
    guard = NarrowPhaseCapacityGuard.arm(pipeline)
    assert guard is not None
    narrow = pipeline.narrow_phase
    reducer = narrow.global_contact_reducer
    counts = {
        "triangle_pairs": (narrow.triangle_pairs_count, 9),
        "reducer_contacts": (reducer.contact_count, 9),
        "hashtable_inserts": (reducer.ht_insert_failures, 1),
    }
    target, count = counts[counter]
    target.fill_(count)
    guard.record(pipeline.model.state())
    target.zero_()
    guard.record(pipeline.model.state())
    with pytest.raises(RuntimeError, match=counter) as error:
        guard.check()
    assert f"peak {count}" in str(error.value)
    assert "env.sim.physics.collision_cfg.max_triangle_pairs" in str(error.value)
    assert "mesh contacts were dropped" in str(error.value)


@pytest.mark.parametrize("reduce_contacts", [True, False])
def test_newton_triangle_capacity_equal_to_limit_is_allowed(reduce_contacts: bool) -> None:
    from dextrah.newton.contact_capacity import NarrowPhaseCapacityGuard

    pipeline = mesh_pipeline(8, reduce_contacts=reduce_contacts)
    guard = NarrowPhaseCapacityGuard.arm(pipeline)
    assert guard is not None
    pipeline.narrow_phase.triangle_pairs_count.fill_(8)
    if reduce_contacts:
        pipeline.narrow_phase.global_contact_reducer.contact_count.fill_(7)
    guard.record(pipeline.model.state())
    guard.check()


def test_newton_reducer_capacity_saturation_is_refused() -> None:
    from dextrah.newton.contact_capacity import NarrowPhaseCapacityGuard

    pipeline = mesh_pipeline(8)
    guard = NarrowPhaseCapacityGuard.arm(pipeline)
    assert guard is not None
    # Newton undoes failed reservations, leaving this counter exactly at capacity.
    pipeline.narrow_phase.global_contact_reducer.contact_count.fill_(8)
    guard.record(pipeline.model.state())
    with pytest.raises(RuntimeError, match="reducer_contacts peak 8 >= capacity 8"):
        guard.check()


def test_newton_capacity_guard_observes_real_collision_overflow() -> None:
    from dextrah.newton.contact_capacity import NarrowPhaseCapacityGuard

    pipeline = mesh_pipeline(1)
    guard = NarrowPhaseCapacityGuard.arm(pipeline)
    assert guard is not None
    state = pipeline.model.state()
    pipeline.collide(state, pipeline.contacts())
    guard.record(state)
    with pytest.raises(RuntimeError, match="triangle_pairs peak 2 > capacity 1"):
        guard.check()


def test_newton_capacity_guard_needs_no_mesh_buffer_for_analytic_shapes() -> None:
    from dextrah.newton.contact_capacity import NarrowPhaseCapacityGuard

    builder = newton.ModelBuilder()
    builder.add_shape_sphere(body=builder.add_body(), radius=0.2)
    pipeline = newton.CollisionPipeline(builder.finalize(device="cpu"))
    assert NarrowPhaseCapacityGuard.arm(pipeline) is None


def test_newton_capacity_manager_rebinds_on_rebuild_without_duplicate_callbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from isaaclab_newton.physics import NewtonCfg
    from isaaclab_newton.physics.newton_manager import NewtonManager

    from dextrah.newton.capture import NewtonGraphSafeMJWarpManager as Manager

    pipeline = mesh_pipeline(8)
    replacement = mesh_pipeline(16)
    manager = Manager(NewtonCfg())
    manager.backend = SimpleNamespace(
        collision_pipeline=pipeline,
        state_force_callbacks=[],
        capture=None,
        invalidate_graph=lambda: None,
        device=wp.get_device("cpu"),
        solver_ops=SimpleNamespace(check_step=lambda debug: None),
    )
    monkeypatch.setattr(NewtonManager, "initialize_solver", lambda self: None)
    manager.initialize_solver()
    manager.initialize_solver()
    assert len(manager.backend.state_force_callbacks) == 1
    manager.backend.collision_pipeline = replacement
    manager.initialize_solver()
    assert len(manager.backend.state_force_callbacks) == 1
    pipeline.narrow_phase.triangle_pairs_count.fill_(9)
    replacement.narrow_phase.triangle_pairs_count.fill_(16)
    manager.backend.state_force_callbacks[0](replacement.model.state())
    manager.check_step()
    replacement.narrow_phase.triangle_pairs_count.fill_(17)
    manager.backend.state_force_callbacks[0](replacement.model.state())
    with pytest.raises(RuntimeError, match="peak 17 > capacity 16"):
        manager.check_step()
    manager.backend.collision_pipeline = None
    manager.initialize_solver()
    assert manager.backend.state_force_callbacks == []
    manager.check_step()


@pytest.mark.parametrize("collision_decimation", [0, 1])
def test_newton_capacity_sees_each_collision_between_solver_substeps(
    monkeypatch: pytest.MonkeyPatch, collision_decimation: int
) -> None:
    from isaaclab_newton.physics import NewtonCfg
    from isaaclab_newton.physics.newton_backend import NewtonBackend
    from isaaclab_newton.physics.newton_backend_cfg import NewtonBackendCfg
    from isaaclab_newton.physics.newton_manager import NewtonManager

    from dextrah.newton.capture import NewtonGraphSafeMJWarpManager as Manager

    pipeline = mesh_pipeline(8)
    cfg = NewtonCfg(use_cuda_graph=False, num_substeps=4, collision_decimation=collision_decimation)
    manager = Manager(cfg)
    backend = NewtonBackend(
        NewtonBackendCfg(physics_cfg=cfg, device="cpu"), newton.ModelBuilder(), dt=1 / 120
    )
    manager.backend = backend
    backend.collision_pipeline = pipeline
    backend.contacts = pipeline.contacts()
    backend.solver_ops = SimpleNamespace(
        single_state=True,
        pre_step=lambda state: None,
        step=lambda *args, **kwargs: None,
        post_step=lambda state: None,
        check_step=lambda debug: None,
    )
    monkeypatch.setattr(NewtonManager, "initialize_solver", lambda self: None)
    counts = iter([7, 9, 4, 3])
    monkeypatch.setattr(
        pipeline,
        "collide",
        lambda *args, **kwargs: pipeline.narrow_phase.triangle_pairs_count.fill_(next(counts)),
    )
    manager.initialize_solver()
    backend.step()
    if collision_decimation == 0:
        manager.check_step()
    else:
        with pytest.raises(RuntimeError, match="triangle_pairs peak 9 > capacity 8"):
            manager.check_step()
        assert pipeline.narrow_phase.triangle_pairs_count.numpy()[0] == 3


@pytest.mark.gpu
def test_newton_capacity_graph_replay_detects_transient_overflow() -> None:
    from dextrah.newton.contact_capacity import NarrowPhaseCapacityGuard

    pipeline = mesh_pipeline(8, device="cuda:0")
    guard = NarrowPhaseCapacityGuard.arm(pipeline)
    assert guard is not None
    state = pipeline.model.state()
    count = wp.zeros(1, dtype=wp.int32, device="cuda:0")
    with wp.ScopedCapture(device="cuda:0") as capture:
        wp.copy(pipeline.narrow_phase.triangle_pairs_count, count)
        guard.record(state)
        pipeline.narrow_phase.triangle_pairs_count.zero_()
        guard.record(state)
    wp.capture_launch(capture.graph)
    guard.check()
    count.fill_(9)
    wp.capture_launch(capture.graph)
    with pytest.raises(RuntimeError, match="triangle_pairs peak 9 > capacity 8"):
        guard.check()
    count.zero_()
    wp.capture_launch(capture.graph)
    with pytest.raises(RuntimeError, match="triangle_pairs peak 9 > capacity 8"):
        guard.check()
