"""Native MJWarp replay, masked reset and CUDA temporary-owner lifetimes."""

import gc
import weakref

import newton
import numpy as np
import pytest
import warp as wp
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.physics.newton_backend import NewtonBackend
from isaaclab_newton.physics.newton_backend_cfg import NewtonBackendCfg
from newton.solvers import SolverMuJoCo

from dextrah.newton.capture import NewtonGraphSafeMJWarpManager, require_runtime_cuda_graph

pytestmark = pytest.mark.gpu


def make_manager(captured: bool) -> NewtonGraphSafeMJWarpManager:
    """Initialize two free boxes and real contact observables without a simulator app."""
    builder = newton.ModelBuilder()
    SolverMuJoCo.register_custom_attributes(builder)
    builder.add_ground_plane()
    for world in range(2):
        builder.begin_world()
        body = builder.add_body(
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.055), wp.quat_identity()),
            label=f"/World/envs/env_{world}/box",
        )
        builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
        builder.end_world()
    cfg = NewtonCfg(
        use_cuda_graph=captured,
        num_substeps=2,
        solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False, nconmax=32, njmax=64),
    )
    manager = NewtonGraphSafeMJWarpManager(cfg)
    manager.backend = NewtonBackend(
        NewtonBackendCfg(physics_cfg=cfg, device="cuda:0"), builder, dt=0.002
    )
    manager.backend.add_contact_sensor(body_names_expr="/World/envs/env_.*/box")
    manager.initialize_solver()
    assert isinstance(manager.backend.solver, SolverMuJoCo)
    assert manager.backend.contact_observables is not None
    return manager


def test_native_mjwarp_replay_matches_eager_after_masked_reset() -> None:
    eager = make_manager(False)
    captured = make_manager(True)
    try:
        with pytest.raises(RuntimeError, match="running eagerly"):
            require_runtime_cuda_graph(captured, "MJWarpSolverCfg")
        mask = wp.array([True, False], dtype=wp.bool, device="cuda:0")
        articulations = wp.array([[0], [1]], dtype=wp.int32, device="cuda:0")
        for step in range(160):
            if step == 100:
                for manager in (eager, captured):
                    backend = manager.backend
                    # MJWarp's reduced coordinates own free-body poses. Body
                    # transforms alone are overwritten by FK on the next step.
                    poses = backend.state_0.joint_q.numpy().reshape(2, 7)
                    velocities = backend.state_0.joint_qd.numpy().reshape(2, 6)
                    poses[0, 2] = 0.08
                    velocities[0] = 0.0
                    backend.state_0.joint_q.assign(poses.reshape(-1))
                    backend.state_0.joint_qd.assign(velocities.reshape(-1))
                    backend.invalidate_fk(mask, articulations)
            for manager in (eager, captured):
                manager.backend.step()
                manager.check_step()
            assert require_runtime_cuda_graph(captured, "MJWarpSolverCfg")
            assert eager.backend.graphs == {}
            if step in (99, 100, 159):
                np.testing.assert_allclose(
                    captured.backend.state_0.body_q.numpy(),
                    eager.backend.state_0.body_q.numpy(),
                    rtol=1e-5,
                    atol=1e-6,
                )
                eager_sensor = next(iter(eager.backend.contact_sensors.values()))
                captured_sensor = next(iter(captured.backend.contact_sensors.values()))
                forces = captured_sensor.total_force.numpy()
                np.testing.assert_allclose(
                    forces, eager_sensor.total_force.numpy(), rtol=1e-5, atol=1e-5
                )
                assert np.isfinite(forces).all()
                if step == 99:
                    assert np.all(np.linalg.norm(forces, axis=-1) > 1.0)
                if step == 100:
                    # The reset world leaves the plane; the other world's contacts remain live.
                    np.testing.assert_array_equal(forces[0], 0.0)
                    assert np.linalg.norm(forces[1]) > 1.0
    finally:
        eager.backend.close()
        captured.backend.close()


def test_native_capture_frees_cyclic_arrays_before_end_and_replays() -> None:
    manager = make_manager(True)
    output = wp.zeros(8, dtype=wp.float32, device="cuda:0")

    class CyclicContext:
        def __init__(self) -> None:
            self.cycle = self
            self.array = wp.empty_like(output)

    references: list[weakref.ReferenceType[CyclicContext | wp.array]] = []
    freed_during_capture: list[bool] = []

    def released(reference: weakref.ReferenceType[CyclicContext | wp.array]) -> None:
        freed_during_capture.append(bool(manager.backend.device.is_capturing))

    def record() -> None:
        context = CyclicContext()
        references.extend((weakref.ref(context, released), weakref.ref(context.array, released)))
        context.array.fill_(3.0)
        wp.copy(output, context.array)

    automatic_collection = gc.isenabled()
    gc.disable()
    try:
        record()
        assert all(reference() is not None for reference in references)
        gc.collect()
        references.clear()
        freed_during_capture.clear()
        for _ in range(2):
            graph = manager.capture(record)
            # Native capture pauses automatic GC. The manager must release these
            # owners inside capture so CUDA records their frees with allocations.
            assert all(reference() is None for reference in references)
            assert freed_during_capture and all(freed_during_capture)
            for _ in range(3):
                output.zero_()
                wp.capture_launch(graph)
                np.testing.assert_array_equal(output.numpy(), np.full(8, 3.0))
            del graph
            gc.collect()
    finally:
        gc.collect()
        if automatic_collection:
            gc.enable()
        manager.backend.close()
