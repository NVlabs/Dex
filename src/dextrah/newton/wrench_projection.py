"""Name-derived projection from Newton joint-wrench sensor bodies to joint torques."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch

from dextrah.physics.reads import _validated_shape, isaaclab_array_to_torch


def _duplicate_names(values: Sequence[str]) -> list[str]:
    seen = set()
    duplicates = []
    for value in values:
        if value in seen and value not in duplicates:
            duplicates.append(value)
        seen.add(value)
    return duplicates


@dataclass(frozen=True)
class NewtonJointWrenchProjection:
    """Name-derived projection from Newton sensor bodies to a declared joint order.

    target_joint_names is the complete output schema. sensor_indices gathers
    sensor bodies into that order, joint_axes stores unit axes in each
    child-side joint frame, and uses_torque selects angular rather than linear
    wrench components.
    """

    target_joint_names: tuple[str, ...]
    num_sensor_bodies: int
    sensor_indices: torch.Tensor
    joint_axes: torch.Tensor
    uses_torque: torch.Tensor

    @classmethod
    def resolve(
        cls,
        *,
        sensor_body_names: Sequence[str],
        target_joint_names: Sequence[str],
        joint_child_body_names: Sequence[str],
        joint_types: Sequence[str],
        joint_axes: Sequence[Sequence[float]],
        device: torch.device | str | None = None,
    ) -> NewtonJointWrenchProjection:
        """Resolve and validate one-DoF joint metadata in the requested order."""
        sensor_body_names = tuple(sensor_body_names)
        target_joint_names = tuple(target_joint_names)
        joint_child_body_names = tuple(joint_child_body_names)
        joint_types = tuple(str(joint_type).lower() for joint_type in joint_types)
        joint_axes = tuple(joint_axes)

        if not target_joint_names:
            raise ValueError("target joint names must not be empty")

        metadata_lengths = {
            "joint_child_body_names": len(joint_child_body_names),
            "joint_types": len(joint_types),
            "joint_axes": len(joint_axes),
        }
        expected_joints = len(target_joint_names)
        mismatched = {
            name: length for name, length in metadata_lengths.items() if length != expected_joints
        }
        if mismatched:
            raise ValueError(
                f"joint metadata length mismatch for {expected_joints} joints: {mismatched}"
            )

        duplicate_sensor_bodies = _duplicate_names(sensor_body_names)
        if duplicate_sensor_bodies:
            raise ValueError(
                f"sensor body names contain duplicate entries: {duplicate_sensor_bodies}"
            )
        duplicate_joints = _duplicate_names(target_joint_names)
        if duplicate_joints:
            raise ValueError(f"target joint names contain duplicate entries: {duplicate_joints}")
        duplicate_children = _duplicate_names(joint_child_body_names)
        if duplicate_children:
            raise ValueError(
                f"joint child body names contain duplicate entries: {duplicate_children}"
            )

        body_to_sensor_index = {
            body_name: index for index, body_name in enumerate(sensor_body_names)
        }
        sensor_indices = []
        axes = []
        uses_torque = []
        supported_types = {"revolute", "continuous", "prismatic"}
        for joint_name, child_name, joint_type, raw_axis in zip(
            target_joint_names,
            joint_child_body_names,
            joint_types,
            joint_axes,
            strict=True,
        ):
            if child_name not in body_to_sensor_index:
                raise ValueError(
                    f"joint {joint_name!r} child sensor body {child_name!r} is "
                    "not reported by the joint-wrench sensor"
                )
            if joint_type not in supported_types:
                raise ValueError(f"joint {joint_name!r} has unsupported joint type {joint_type!r}")

            try:
                axis = torch.as_tensor(
                    raw_axis,
                    dtype=torch.float32,
                    device=device,
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"joint {joint_name!r} axis is invalid: {raw_axis!r}") from exc
            if tuple(axis.shape) != (3,):
                raise ValueError(
                    f"joint {joint_name!r} axis has shape {tuple(axis.shape)}, expected (3,)"
                )
            if not bool(torch.isfinite(axis).all()):
                raise ValueError(f"joint {joint_name!r} axis must contain only finite values")
            if not torch.isclose(
                torch.linalg.vector_norm(axis),
                torch.ones((), device=axis.device, dtype=axis.dtype),
                atol=1.0e-5,
                rtol=1.0e-5,
            ):
                raise ValueError(f"joint {joint_name!r} axis must be a unit 3-vector")

            sensor_indices.append(body_to_sensor_index[child_name])
            axes.append(axis)
            uses_torque.append(joint_type in {"revolute", "continuous"})

        return cls(
            target_joint_names=target_joint_names,
            num_sensor_bodies=len(sensor_body_names),
            sensor_indices=torch.tensor(
                sensor_indices,
                dtype=torch.long,
                device=device,
            ),
            joint_axes=torch.stack(axes),
            uses_torque=torch.tensor(
                uses_torque,
                dtype=torch.bool,
                device=device,
            ),
        )

    def project(
        self,
        force: Any,
        torque: Any,
        *,
        num_instances: int,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Project incoming-joint-frame wrenches into target_joint_names order.

        The sensor reports the parent-on-child reaction wrench in the child-side
        joint frame at the joint anchor. Revolute and continuous joints use
        axis dot torque; prismatic joints use axis dot force. The sensor
        convention and URDF axes define the sign, so no implicit frame transform,
        moment shift, sign change, or additional reordering is applied.
        """
        if force is None:
            raise ValueError("joint-wrench force data is missing")
        if torque is None:
            raise ValueError("joint-wrench torque data is missing")

        force = isaaclab_array_to_torch(
            force,
            device=device,
            name="joint-wrench force",
        )
        torque = isaaclab_array_to_torch(
            torque,
            device=device,
            name="joint-wrench torque",
        )
        expected = (num_instances, self.num_sensor_bodies, 3)
        _validated_shape(force, expected=expected, name="joint-wrench force")
        _validated_shape(torque, expected=expected, name="joint-wrench torque")

        if not torch.is_floating_point(force) or not torch.is_floating_point(torque):
            raise ValueError(
                "joint-wrench force and torque must have floating dtype, got "
                f"{force.dtype} and {torque.dtype}"
            )
        if force.dtype != torque.dtype:
            raise ValueError(
                f"joint-wrench force and torque dtype mismatch: {force.dtype} != {torque.dtype}"
            )
        if force.device != torque.device:
            raise ValueError(
                f"joint-wrench force and torque device mismatch: {force.device} != {torque.device}"
            )
        if (
            self.sensor_indices.device != force.device
            or self.joint_axes.device != force.device
            or self.uses_torque.device != force.device
        ):
            raise ValueError("joint-wrench projection tensors must share the sensor data device")

        selected_force = force.index_select(1, self.sensor_indices)
        selected_torque = torque.index_select(1, self.sensor_indices)
        components = torch.where(
            self.uses_torque.view(1, -1, 1),
            selected_torque,
            selected_force,
        )
        axes = self.joint_axes.to(dtype=force.dtype)
        projected = torch.sum(components * axes.unsqueeze(0), dim=-1)
        return _validated_shape(
            projected,
            expected=(num_instances, len(self.target_joint_names)),
            name="projected joint forces",
        )
