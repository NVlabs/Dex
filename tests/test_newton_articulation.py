"""Focused tests for the shared Newton joint-wrench bridge.

The projection arithmetic is name-driven and robot-agnostic. Robot-specific
tests check that their joint/URDF data resolves against this contract.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypedDict

import pytest
import torch

from dextrah.newton.wrench_projection import NewtonJointWrenchProjection


class _ProjectionOverrides(TypedDict, total=False):
    sensor_body_names: Sequence[str]
    target_joint_names: Sequence[str]
    joint_child_body_names: Sequence[str]
    joint_types: Sequence[str]
    joint_axes: Sequence[Sequence[float]]


def _projection(
    *,
    sensor_body_names: Sequence[str] = ("slide_body", "x_body", "y_body"),
    target_joint_names: Sequence[str] = ("joint_y", "joint_slide", "joint_x"),
    joint_child_body_names: Sequence[str] = ("y_body", "slide_body", "x_body"),
    joint_types: Sequence[str] = ("revolute", "prismatic", "continuous"),
    joint_axes: Sequence[Sequence[float]] = ((0.0, 1.0, 0.0), (0.0, 0.0, -1.0), (-1.0, 0.0, 0.0)),
) -> NewtonJointWrenchProjection:
    return NewtonJointWrenchProjection.resolve(
        sensor_body_names=sensor_body_names,
        target_joint_names=target_joint_names,
        joint_child_body_names=joint_child_body_names,
        joint_types=joint_types,
        joint_axes=joint_axes,
        device="cpu",
    )


def _wrenches(*, dtype: torch.dtype = torch.float64) -> tuple[torch.Tensor, torch.Tensor]:
    force = torch.tensor(
        [
            [[3.0, 4.0, -5.0], [101.0, 102.0, 103.0], [201.0, 202.0, 203.0]],
            [[6.0, 7.0, 11.0], [104.0, 105.0, 106.0], [204.0, 205.0, 206.0]],
        ],
        dtype=dtype,
    )
    torque = torch.tensor(
        [
            [[301.0, 302.0, 303.0], [-7.0, 8.0, 9.0], [20.0, 23.0, 22.0]],
            [[304.0, 305.0, 306.0], [13.0, 14.0, 15.0], [16.0, -17.0, 18.0]],
        ],
        dtype=dtype,
    )
    return force, torque


def test_projection_declares_and_preserves_target_order() -> None:
    projection = _projection()
    force, torque = _wrenches()

    assert projection.target_joint_names == (
        "joint_y",
        "joint_slide",
        "joint_x",
    )
    torch.testing.assert_close(
        projection.sensor_indices,
        torch.tensor([2, 0, 1], dtype=torch.long),
    )
    torch.testing.assert_close(
        projection.uses_torque,
        torch.tensor([True, False, True]),
    )
    torch.testing.assert_close(
        projection.project(force, torque, num_instances=2),
        torch.tensor(
            [[23.0, 5.0, 7.0], [-17.0, -11.0, -13.0]],
            dtype=torch.float64,
        ),
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"sensor_body_names": ("slide_body", "x_body", "x_body")},
        {"target_joint_names": ("joint_y", "joint_slide", "joint_y")},
        {"joint_child_body_names": ("x_body", "slide_body", "x_body")},
    ],
)
def test_projection_rejects_duplicate_schema_entries(overrides: _ProjectionOverrides) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        _projection(**overrides)


def test_projection_rejects_missing_sensor_body() -> None:
    with pytest.raises(ValueError, match="missing_body|not reported"):
        _projection(joint_child_body_names=("missing_body", "slide_body", "x_body"))


@pytest.mark.parametrize(
    "overrides",
    [
        {"joint_child_body_names": ("y_body", "slide_body")},
        {"joint_types": ("revolute", "prismatic")},
        {"joint_axes": ((0.0, 1.0, 0.0), (0.0, 0.0, -1.0))},
    ],
)
def test_projection_rejects_metadata_length_mismatch(overrides: _ProjectionOverrides) -> None:
    with pytest.raises(ValueError, match="length"):
        _projection(**overrides)


@pytest.mark.parametrize(
    "invalid_axis",
    [
        (0.0, 0.0, 0.0),
        (2.0, 0.0, 0.0),
        (1.0, 0.0),
        (float("nan"), 0.0, 0.0),
    ],
)
def test_projection_rejects_invalid_axis(invalid_axis: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="joint_x.*axis|axis.*joint_x"):
        _projection(
            joint_axes=(
                (0.0, 1.0, 0.0),
                (0.0, 0.0, -1.0),
                invalid_axis,
            )
        )


def test_projection_rejects_unsupported_joint_type() -> None:
    with pytest.raises(ValueError, match="joint_x.*fixed|fixed.*joint_x"):
        _projection(joint_types=("revolute", "prismatic", "fixed"))


@pytest.mark.parametrize(
    ("force_shape", "torque_shape"),
    [
        ((2, 3), (2, 3, 3)),
        ((2, 3, 3), (2, 3, 2)),
        ((2, 2, 3), (2, 2, 3)),
        ((1, 3, 3), (2, 3, 3)),
    ],
)
def test_projection_rejects_invalid_sensor_shapes(
    force_shape: tuple[int, ...],
    torque_shape: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError, match="force|torque|shape"):
        _projection().project(
            torch.zeros(force_shape),
            torch.zeros(torque_shape),
            num_instances=2,
        )


@pytest.mark.parametrize("missing", ["force", "torque"])
def test_projection_rejects_missing_sensor_data(missing: str) -> None:
    force, torque = _wrenches()
    if missing == "force":
        force = None
    else:
        torque = None

    with pytest.raises(ValueError, match=missing):
        _projection().project(force, torque, num_instances=2)


def test_projection_rejects_incompatible_dtypes() -> None:
    force, torque = _wrenches(dtype=torch.float32)

    with pytest.raises(ValueError, match="dtype"):
        _projection().project(
            force,
            torque.to(torch.float64),
            num_instances=2,
        )
    with pytest.raises(ValueError, match="floating"):
        _projection().project(
            force.to(torch.int64),
            torque.to(torch.int64),
            num_instances=2,
        )
