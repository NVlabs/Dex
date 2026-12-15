"""What a robot process's ports are, read off its deployment plan.

Buffer specs (``input_specs`` / ``output_specs``) come from the shapes and
dtypes the plan recorded at training export, keyed by the plan's port names —
never from a hard-coded width, a robot name or a port-name dtype rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class PortSpec:
    """One port's buffer as the host allocates it: batch 1, the plan's dtype."""

    shape: tuple[int, ...]
    dtype: torch.dtype


def input_specs(plan: dict[str, Any], process: str) -> dict[str, PortSpec]:
    """Every input port of ``process`` in a plan ``validate_plan`` accepted."""
    return _port_specs(plan["processes"][process], "inputs", "input_shapes", "input_dtypes")


def output_specs(plan: dict[str, Any], process: str) -> dict[str, PortSpec]:
    """Every output port of ``process`` in a plan ``validate_plan`` accepted."""
    return _port_specs(plan["processes"][process], "outputs", "output_shapes", "output_dtypes")


def _port_specs(
    proc_plan: dict[str, Any], ports: str, shapes: str, dtypes: str
) -> dict[str, PortSpec]:
    from dextrah.deployment.program.schema import port_dtype

    # The plan records per-env shapes; a 0-d port (an ADR scalar) has no batch
    # dim to restore, so it is allocated as recorded.
    unbatched = set(proc_plan["unbatched_ports"])
    return {
        port: PortSpec(
            shape=(
                tuple(proc_plan[shapes][port])
                if port in unbatched
                else (1, *proc_plan[shapes][port])
            ),
            dtype=port_dtype(proc_plan[dtypes][port]),
        )
        for port in proc_plan[ports]
    }


def is_sourced(v: Any) -> bool:
    return isinstance(v, dict)
