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
    from isaaclab_newton.physics.mjwarp_manager import NewtonMJWarpManager
    from isaaclab_newton.physics.newton_manager import NewtonManager

    from dextrah.newton.capture import NewtonGraphSafeMJWarpManager as Manager

    pipeline = mesh_pipeline(8)
    replacement = mesh_pipeline(16)
    monkeypatch.setattr(NewtonManager, "_collision_pipeline", pipeline)
    monkeypatch.setattr(NewtonManager, "_state_force_callbacks", [])
    monkeypatch.setattr(Manager, "_contact_capacity_guard", None)
    monkeypatch.setattr(NewtonMJWarpManager, "_initialize_contacts", classmethod(lambda cls: None))
    Manager._initialize_contacts()
    Manager._initialize_contacts()
    assert len(NewtonManager._state_force_callbacks) == 1
    monkeypatch.setattr(NewtonManager, "_collision_pipeline", replacement)
    Manager._initialize_contacts()
    assert len(NewtonManager._state_force_callbacks) == 1
    pipeline.narrow_phase.triangle_pairs_count.fill_(9)
    replacement.narrow_phase.triangle_pairs_count.fill_(16)
    NewtonManager._state_force_callbacks[0](SimpleNamespace())
    Manager._check_solver_status()
    replacement.narrow_phase.triangle_pairs_count.fill_(17)
    NewtonManager._state_force_callbacks[0](SimpleNamespace())
    with pytest.raises(RuntimeError, match="peak 17 > capacity 16"):
        Manager._check_solver_status()
    Manager._solver_specific_clear()
    Manager._check_solver_status()


@pytest.mark.parametrize("collision_decimation", [0, 1])
def test_newton_capacity_sees_each_collision_between_solver_substeps(
    monkeypatch: pytest.MonkeyPatch, collision_decimation: int
) -> None:
    from isaaclab_newton.physics.mjwarp_manager import NewtonMJWarpManager
    from isaaclab_newton.physics.newton_manager import NewtonManager

    from dextrah.newton.capture import NewtonGraphSafeMJWarpManager as Manager

    pipeline = mesh_pipeline(8)
    state = pipeline.model.state()
    monkeypatch.setattr(NewtonManager, "backend", SimpleNamespace(state_0=state, control=None))
    monkeypatch.setattr(NewtonManager, "_collision_pipeline", pipeline)
    monkeypatch.setattr(NewtonManager, "_state_force_callbacks", [])
    monkeypatch.setattr(NewtonManager, "_num_substeps", 4)
    monkeypatch.setattr(NewtonManager, "_use_single_state", True)
    monkeypatch.setattr(NewtonManager, "_needs_collision_pipeline", True)
    monkeypatch.setattr(NewtonManager, "_collision_decimation", collision_decimation)
    monkeypatch.setattr(NewtonManager, "_solver_dt", 1 / 480)
    monkeypatch.setattr(Manager, "_contact_capacity_guard", None)
    monkeypatch.setattr(NewtonMJWarpManager, "_initialize_contacts", classmethod(lambda cls: None))
    monkeypatch.setattr(Manager, "_step_solver", classmethod(lambda cls, *args: None))
    counts = iter([9, 4, 3])
    monkeypatch.setattr(
        pipeline,
        "collide",
        lambda *args: pipeline.narrow_phase.triangle_pairs_count.fill_(next(counts)),
    )
    Manager._initialize_contacts()
    pipeline.narrow_phase.triangle_pairs_count.fill_(7)
    Manager._run_solver_substeps(pipeline.contacts())
    if collision_decimation == 0:
        Manager._check_solver_status()
    else:
        with pytest.raises(RuntimeError, match="triangle_pairs peak 9 > capacity 8"):
            Manager._check_solver_status()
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
