"""Tests for the geometry of feeling several objects with one TacMap sensor."""

import numpy as np
import pytest
import torch

from dextrah.sensors.tactile_geometry import nearest_valid_depth, rigid_local_vertices

INF = float("inf")


def test_a_ray_reads_the_nearest_object_it_presses_into() -> None:
    # One env, two objects, four rays [m].
    depth = torch.tensor([[[0.004, 0.006, 0.001, INF], [INF, 0.002, 0.005, INF]]])
    reverse = torch.tensor([[[0.010, 0.010, INF, INF], [INF, 0.010, 0.010, 0.010]]])

    nearest = nearest_valid_depth(depth, reverse)

    # Ray 0 presses into the first object alone and ray 1 into both, the second nearer. Ray
    # 2's nearer hit, on the first object, is not confirmed by that object's reverse ray, so
    # it reads the second; the second object's reverse ray cannot confirm it. Ray 3 hits
    # nothing: the reverse ray of an object it missed presses into none.
    assert nearest.tolist() == [pytest.approx([0.004, 0.002, 0.005, 0.0])]


def test_no_object_pressed_reads_zero_in_every_env() -> None:
    depth = torch.full((3, 2, 5), INF)

    assert torch.equal(nearest_valid_depth(depth, depth), torch.zeros(3, 5))


def _pose(scale: float, yaw_deg: float, translation: tuple[float, float, float]) -> np.ndarray:
    """A local-to-world matrix: a uniform scale, a turn about z, then a translation."""
    yaw = np.deg2rad(yaw_deg)
    matrix = np.eye(4)
    matrix[:3, :3] = scale * np.array(
        [[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]]
    )
    matrix[:3, 3] = translation
    return matrix


def test_body_local_vertices_keep_the_bodys_scale_and_drop_its_pose() -> None:
    points = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.5]])
    body = _pose(2.0, 30.0, (5.0, -3.0, 1.0))

    # The geometry is authored on the body itself: twice the vertices, wherever the body is.
    local = rigid_local_vertices(points, body, body)

    np.testing.assert_allclose(local, 2.0 * points, atol=1e-6)
    assert local.dtype == np.float32


def test_body_local_vertices_follow_a_child_prims_transform() -> None:
    points = np.array([[1.0, 0.0, 0.0]])
    body = _pose(1.0, 90.0, (1.0, 2.0, 3.0))
    # A child a quarter turn and 0.1 m along the body's x from it.
    child = body @ _pose(1.0, 90.0, (0.1, 0.0, 0.0))

    np.testing.assert_allclose(
        rigid_local_vertices(points, child, body), [[0.1, 1.0, 0.0]], atol=1e-6
    )


def test_a_body_without_a_rigid_frame_is_refused() -> None:
    points = np.zeros((1, 3))
    flat = _pose(1.0, 0.0, (0.0, 0.0, 0.0))
    flat[:3, 2] = 0.0
    sheared = _pose(1.0, 0.0, (0.0, 0.0, 0.0))
    sheared[0, 1] = 0.5

    with pytest.raises(ValueError, match="positive scale"):
        rigid_local_vertices(points, flat, flat)
    with pytest.raises(ValueError, match="sheared"):
        rigid_local_vertices(points, sheared, sheared)
