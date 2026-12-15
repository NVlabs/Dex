"""Setup-time discretization of the GlobalFabric curve clock."""

import math
from dataclasses import dataclass
from numbers import Integral, Real

# Numerical ceiling, not a physics timestep or policy period.
GLOBAL_FABRIC_DT_S = 1 / 60.0
GLOBAL_FABRIC_TIME_DILATION = 2.0


def require_positive_integer(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer (>= 1), got {value!r}")


def positive_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return value


@dataclass(frozen=True)
class FabricTiming:
    steps: int
    dt: float


def derive_fabric_timing(period: float, time_dilation: float, max_step_dt: float) -> FabricTiming:
    """Advance k*period curve seconds using ceil(k*period/h_max) integrations."""
    period = positive_finite(period, "integration_period")
    time_dilation = positive_finite(time_dilation, "time_dilation")
    max_step_dt = positive_finite(max_step_dt, "max_step_dt")
    if max_step_dt > GLOBAL_FABRIC_DT_S:
        raise ValueError("max_step_dt must not exceed 1/60 s")
    span = positive_finite(time_dilation * period, "curve-time span")
    ratio = positive_finite(span / max_step_dt, "integration count")
    steps = math.ceil(ratio)
    dt = positive_finite(span / steps, "integration timestep")
    if dt > max_step_dt or not math.isclose(steps * dt, span, rel_tol=1e-12):
        raise ValueError("Fabric discretization does not preserve the curve-time span")
    return FabricTiming(steps, dt)


def validate_fabric_timing(
    *, dt: float, steps: int, period: float, time_dilation: float, max_step_dt: float
) -> None:
    """Reject inconsistent saved/overridden timing instead of changing its semantics."""
    require_positive_integer(steps, "integration steps")
    dt = positive_finite(dt, "integration timestep")
    expected = derive_fabric_timing(period, time_dilation, max_step_dt)
    if (
        steps != expected.steps
        or dt > max_step_dt
        or not math.isclose(dt, expected.dt, rel_tol=1e-12, abs_tol=0.0)
    ):
        raise ValueError(
            "Inconsistent Fabric timing: require N=ceil(k*T/h_max), N*h=k*T and h<=h_max; "
            f"got N={steps}, h={dt}, expected N={expected.steps}, h={expected.dt}"
        )
