"""Native sensor filtering and force transfer with prescribed solver observables.

The forces are synthetic, so these tests qualify the data path, not contact physics.
CPU checks the arithmetic; GPU repeats it eagerly and through captured updates.
"""

from types import SimpleNamespace

import newton
import numpy as np
import pytest
import torch
import warp as wp
from isaaclab.utils.warp import ProxyArray
from isaaclab_newton.physics import NewtonCfg
from isaaclab_newton.physics.newton_backend import NewtonBackend
from isaaclab_newton.physics.newton_backend_cfg import NewtonBackendCfg
from isaaclab_newton.sensors.contact_sensor.contact_sensor_kernels import (
    copy_from_newton_kernel,
    reset_contact_sensor_kernel,
)
from newton.solvers import SolverBase, SolverXPBD

from dextrah.nodes.contact import IsaacContactSensor, PhysxContactSensor


@pytest.mark.parametrize(
    ("device", "captured"),
    [
        ("cpu", False),
        pytest.param("cuda:0", False, marks=pytest.mark.gpu),
        pytest.param("cuda:0", True, marks=pytest.mark.gpu),
    ],
)
def test_filtered_forces_keep_world_order_and_refresh_after_masked_reset(
    device: str, captured: bool
) -> None:
    builder = newton.ModelBuilder()
    for world in range(2):
        builder.begin_world()
        # Deliberately reverse the requested filter order: columns follow model indices.
        for name in ("finger", "object_b", "object_a"):
            body = builder.add_body(label=f"/World/envs/env_{world}/{name}")
            builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        builder.end_world()
    backend = NewtonBackend(
        NewtonBackendCfg(physics_cfg=NewtonCfg(use_cuda_graph=False), device=device),
        builder,
        dt=0.01,
    )
    prefix = "/World/envs/env_.*/"
    view = backend.add_contact_sensor(
        body_names_expr=prefix + "finger",
        contact_partners_body_expr=[prefix + "object_a", prefix + "object_b"],
    )
    assert view.sensing_indices == [0, 3]
    assert view.counterpart_indices == [[1, 2], [4, 5]]
    assert view.force_matrix.shape == (2, 2)
    assert view is backend.add_contact_sensor(
        body_names_expr=prefix + "finger",
        contact_partners_body_expr=[prefix + "object_a", prefix + "object_b"],
    )

    contacts = newton.Contacts(4, 0, device=device)
    contacts.rigid_contact_shape0.assign(np.array([0, 0, 3, 3], dtype=np.int32))
    contacts.rigid_contact_shape1.assign(np.array([1, 2, 4, 5], dtype=np.int32))
    contacts.rigid_contact_normal.assign(np.array([[0, 0, 1]] * 4, dtype=np.float32))
    contacts.rigid_contact_count.assign(np.array([4], dtype=np.int32))
    solver = SolverXPBD(backend.model)
    observables = solver.observables(contacts=contacts, kinds={SolverBase.ObservableKind.CONTACT_F})
    net = wp.zeros((2, 1), dtype=wp.vec3, device=device)
    net_normal = wp.zeros_like(net)
    total = wp.zeros((2, 1, 2), dtype=wp.vec3, device=device)
    normal = wp.zeros_like(total)
    mask = wp.array([True, False], dtype=wp.bool, device=device)
    sensor = SimpleNamespace(
        data=SimpleNamespace(
            force_matrix_w=ProxyArray(total), normal_force_matrix_w=ProxyArray(normal)
        )
    )

    def refresh() -> None:
        view.update(backend.state_0, contacts, observables=observables)
        wp.launch(
            copy_from_newton_kernel,
            dim=(2, 1, 2),
            inputs=[
                None,
                1,
                view.total_force,
                view.total_force_friction,
                view.force_matrix,
                view.force_matrix_friction,
                None,
                net,
                net_normal,
                total,
                normal,
                None,
                None,
                None,
            ],
            device=device,
        )

    refresh()  # Compile native kernels before capture.
    graph = None
    if captured:
        with wp.ScopedCapture(device=device) as capture:
            refresh()
        graph = capture.graph

    for scale in (1.0, 3.0):
        forces = np.array(
            [[scale * (i + 1), 0, scale * (i + 5), 0, 0, 0] for i in range(4)],
            dtype=np.float32,
        )
        observables.contact_f.assign(forces)
        if graph is None:
            refresh()
        else:
            wp.capture_launch(graph)
        expected = torch.as_tensor(forces[:, :3].copy(), device=device).reshape(2, 1, 2, 3)
        expected_normal = expected.clone()
        expected_normal[..., 0] = 0
        torch.testing.assert_close(IsaacContactSensor().force_matrix(sensor).torch, expected)
        torch.testing.assert_close(PhysxContactSensor().force_matrix(sensor).torch, expected_normal)
        torch.testing.assert_close(wp.to_torch(net), expected.sum(dim=2))
        torch.testing.assert_close(wp.to_torch(net_normal), expected_normal.sum(dim=2))

        wp.launch(
            reset_contact_sensor_kernel,
            dim=(2, 1),
            inputs=[
                1,
                2,
                mask,
                net,
                None,
                total,
                None,
                net_normal,
                None,
                normal,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
            device=device,
        )
        torch.testing.assert_close(wp.to_torch(total)[0], torch.zeros_like(expected[0]))
        torch.testing.assert_close(wp.to_torch(total)[1], expected[1])
        torch.testing.assert_close(wp.to_torch(normal)[0], torch.zeros_like(expected_normal[0]))
        torch.testing.assert_close(wp.to_torch(normal)[1], expected_normal[1])

    # A subsequent empty contact report must overwrite the last non-zero report on replay.
    contacts.rigid_contact_count.assign(np.array([0], dtype=np.int32))
    if graph is None:
        refresh()
    else:
        wp.capture_launch(graph)
    assert torch.count_nonzero(wp.to_torch(total)) == 0
    assert torch.count_nonzero(wp.to_torch(normal)) == 0
