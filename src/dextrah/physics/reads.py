"""Strict Isaac Lab array and backend-read compatibility helpers.

This module's support boundary is deliberately narrow: normalize verified
Torch, Warp, and Isaac Lab ProxyArray reads; preserve the existing PhysX
observable sources; and use verified Newton data fallbacks only where they are
semantically equivalent. Newton projected joint forces and incoming joint
wrenches require a separately validated task adapter. Missing observables fail
closed rather than substituting commands, placeholders, or zeros.

Program scene nodes use this explicit boundary for simulator data
arrays, including primitive/reset-bank objects, tables, and object transforms.
Backend view getters returning Warp arrays can still use ``wp.to_torch``
directly; that does not require implicit ProxyArray conversion.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any, Protocol

import torch
import warp as wp

from dextrah.physics.backend import (
    PhysicsBackend,
    normalize_physics_backend,
)

if TYPE_CHECKING:
    from isaaclab.utils.warp import ProxyArray

    # Every array container this module is willing to accept from Isaac Lab.
    # Imported only for type checking: importing isaaclab.utils.warp at runtime
    # calls wp.init() and installs global hooks, which is exactly what
    # _loaded_proxy_array_type() exists to avoid.
    IsaacLabArray = torch.Tensor | wp.array | ProxyArray


class _ArticulationData(Protocol):
    """The one articulation-data field the Newton limits read needs."""

    @property
    def joint_pos_limits(self) -> IsaacLabArray | None: ...


class _RigidBodyData(Protocol):
    """The one rigid-body-data field the Newton mass read needs."""

    @property
    def body_mass(self) -> IsaacLabArray | None: ...


class _RootViewAsset(Protocol):
    """Any asset whose PhysX observables are read through ``root_view``.

    ``root_view`` stays ``Any`` deliberately. Its getter surface is
    backend-specific and resolved by name at runtime -- naming a type here
    would be fiction, and the readers already fail closed on a missing getter.
    """

    @property
    def root_view(self) -> Any: ...


class _ArticulationAsset(_RootViewAsset, Protocol):
    """Read surface this module needs from an Isaac Lab articulation."""

    @property
    def num_instances(self) -> int: ...

    @property
    def num_joints(self) -> int: ...

    @property
    def num_bodies(self) -> int: ...

    @property
    def data(self) -> _ArticulationData: ...


class _RigidBodyAsset(_RootViewAsset, Protocol):
    """Read surface this module needs from an Isaac Lab rigid body."""

    @property
    def num_instances(self) -> int: ...

    @property
    def num_bodies(self) -> int: ...

    @property
    def data(self) -> _RigidBodyData: ...


def _loaded_proxy_array_type() -> type[ProxyArray] | None:
    """Find ProxyArray without importing its side-effectful Isaac Lab module."""

    # A real ProxyArray instance necessarily has its defining module loaded.
    # Importing the package here would call wp.init() and install global hooks.
    for module_name in ("isaaclab.utils.warp", "isaaclab.utils.warp.proxy_array"):
        module = sys.modules.get(module_name)
        candidate = getattr(module, "ProxyArray", None) if module is not None else None
        if isinstance(candidate, type):
            return candidate
    return None


class UnsupportedBackendObservableError(RuntimeError):
    """Raised when a backend cannot provide a required observable faithfully."""


def isaaclab_array_to_torch(
    value: IsaacLabArray,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    name: str = "Isaac Lab array",
) -> torch.Tensor:
    """Convert an explicitly supported Isaac Lab array container to a tensor."""
    if isinstance(value, torch.Tensor):
        tensor = value
    elif isinstance(value, wp.array):
        tensor = wp.to_torch(value)
    elif (proxy_array_type := _loaded_proxy_array_type()) is not None and isinstance(
        value,
        proxy_array_type,
    ):
        tensor = value.torch
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"{name} ProxyArray returned {type(tensor).__module__}."
                f"{type(tensor).__qualname__}, expected torch.Tensor"
            )
    else:
        value_type = f"{type(value).__module__}.{type(value).__qualname__}"
        raise TypeError(
            f"Unsupported {name} container {value_type}; expected torch.Tensor, "
            "warp.array, or isaaclab.utils.warp.ProxyArray"
        )

    if device is not None or dtype is not None:
        tensor = tensor.to(device=device, dtype=dtype)
    return tensor


def _validated_shape(
    tensor: torch.Tensor,
    *,
    expected: tuple[int, ...],
    name: str,
) -> torch.Tensor:
    actual = tuple(tensor.shape)
    if actual != expected:
        raise ValueError(f"{name} has shape {actual}, expected {expected}")
    return tensor


def _read_root_view_observable(
    asset: _RootViewAsset,
    getter_name: str,
    *,
    label: str,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Read one PhysX root-view observable, failing closed at every step.

    Every root-view reader needs the same sequence: find the view, find the
    getter, tolerate neither a `NotImplementedError` nor a `None` return, then
    convert. Writing it once keeps the failure contract identical across
    readers -- a missing `None` guard in one hand-rolled copy is exactly how
    this drifted before.

    Note the conversion also moves the result: a getter may hand back a
    CPU-resident warp array even when the simulation is on a GPU, so the caller
    cannot assume the source device.
    """
    root_view = getattr(asset, "root_view", None)
    getter = getattr(root_view, getter_name, None) if root_view is not None else None
    if getter is None:
        raise UnsupportedBackendObservableError(
            f"PhysX root_view does not provide {label} via {getter_name}()"
        )
    try:
        raw = getter()
    except NotImplementedError as exc:
        raise UnsupportedBackendObservableError(f"PhysX {label} are not implemented") from exc
    if raw is None:
        raise UnsupportedBackendObservableError(f"PhysX {label} getter returned no data")
    return isaaclab_array_to_torch(raw, device=device, name=label)


def read_joint_position_limits(
    articulation: _ArticulationAsset,
    *,
    backend: str | PhysicsBackend,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Read hard joint limits from the source that belongs to this backend.

    PhysX retains its established ``root_view.get_dof_limits()`` read and Newton
    uses ``data.joint_pos_limits``. Each fails closed rather than falling back to
    the other backend's source: a silent switch would let PhysX report limits
    that never came from PhysX, which is invisible in the returned tensor.
    """
    selected = normalize_physics_backend(backend)
    if selected is PhysicsBackend.PHYSX:
        limits = _read_root_view_observable(
            articulation,
            "get_dof_limits",
            label="joint position limits",
            device=device,
        )
    else:
        try:
            raw_limits = articulation.data.joint_pos_limits
        except (AttributeError, NotImplementedError) as exc:
            raise UnsupportedBackendObservableError(
                "Newton articulation data does not provide joint_pos_limits"
            ) from exc
        if raw_limits is None:
            raise UnsupportedBackendObservableError(
                "Newton articulation data joint_pos_limits returned no data"
            )
        limits = isaaclab_array_to_torch(
            raw_limits,
            device=device,
            name="joint position limits",
        )

    return _validated_shape(
        limits,
        expected=(articulation.num_instances, articulation.num_joints, 2),
        name="joint position limits",
    )


def read_rigid_body_masses(
    asset: _RigidBodyAsset,
    *,
    backend: str | PhysicsBackend,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Read masses without changing the established PhysX data source.

    PhysX retains its live ``root_view.get_masses()`` read. Newton uses the
    verified ``data.body_mass`` fallback because its root-view getter is not a
    supported observable in this compatibility layer.
    """
    selected = normalize_physics_backend(backend)
    if selected is PhysicsBackend.PHYSX:
        masses = _read_root_view_observable(
            asset, "get_masses", label="rigid body masses", device=device
        )
    else:
        try:
            raw_masses = asset.data.body_mass
        except (AttributeError, NotImplementedError) as exc:
            raise UnsupportedBackendObservableError(
                "Newton rigid-body data does not provide body_mass"
            ) from exc
        if raw_masses is None:
            raise UnsupportedBackendObservableError(
                "Newton rigid-body data body_mass returned no data"
            )
        masses = isaaclab_array_to_torch(
            raw_masses,
            device=device,
            name="rigid body masses",
        )

    expected = (asset.num_instances, asset.num_bodies)
    if tuple(masses.shape) == (*expected, 1):
        masses = masses.squeeze(-1)
    return _validated_shape(masses, expected=expected, name="rigid body masses")
