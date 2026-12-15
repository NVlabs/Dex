"""Physics-backend identity without simulator import dependencies: the backend names, and the
backend a concrete physics configuration selects."""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.physics import PhysicsCfg


class PhysicsBackend(str, Enum):
    """Physics backends supported by the Dextrah program environment."""

    PHYSX = "physx"
    NEWTON = "newton"


def normalize_physics_backend(value: str | Enum) -> PhysicsBackend:
    """Normalize a backend selector and reject unsupported values."""
    if isinstance(value, PhysicsBackend):
        return value
    try:
        raw_value = value.value if isinstance(value, Enum) else value
        return PhysicsBackend(str(raw_value).lower())
    except ValueError as exc:
        valid = ", ".join(backend.value for backend in PhysicsBackend)
        raise ValueError(
            f"Unsupported physics_backend={value!r}. Expected one of: {valid}"
        ) from exc


def physics_backend(physics: "PhysicsCfg") -> PhysicsBackend:
    """Identify resolved physics without constructing or replacing its configuration."""
    from dextrah.compat.isaaclab_cfg import NewtonCfg, PhysxCfg

    if isinstance(physics, PhysxCfg):
        return PhysicsBackend.PHYSX
    if isinstance(physics, NewtonCfg):
        return PhysicsBackend.NEWTON
    raise ValueError(f"Expected resolved PhysxCfg or NewtonCfg; got {type(physics).__name__}")
