"""Validate timing counts without coupling the Fabric clock to physics."""

import pytest

from dextrah.fabric.timing import require_positive_integer


@pytest.mark.parametrize("value", [1, 2, 4])
def test_positive_integer_accepts_integration_counts(value):
    require_positive_integer(value, "count")


@pytest.mark.parametrize("value", [True, False, 0, -1, 1.5, 2.0, None, "2"])
def test_positive_integer_rejects_invalid_counts(value):
    with pytest.raises(ValueError, match=r"count must be a positive integer"):
        require_positive_integer(value, "count")


@pytest.mark.parametrize(
    "period,k,h_max,steps,dt",
    [
        (1 / 60, 2, 1 / 60, 2, 1 / 60),
        (1 / 30, 2, 1 / 60, 4, 1 / 60),
        (1 / 15, 2, 1 / 60, 8, 1 / 60),
        (1 / 60, 0.5, 1 / 60, 1, 1 / 120),
        (1 / 60, 1.5, 1 / 60, 2, 1 / 80),
        (1 / 120, 2, 1 / 240, 4, 1 / 240),
    ],
)
def test_discretization_preserves_curve_time(period, k, h_max, steps, dt):
    from dextrah.fabric.timing import derive_fabric_timing, validate_fabric_timing

    timing = derive_fabric_timing(period, k, h_max)
    assert timing.steps == steps
    assert timing.dt <= h_max
    assert timing.dt == pytest.approx(dt)
    validate_fabric_timing(
        dt=timing.dt, steps=timing.steps, period=period, time_dilation=k, max_step_dt=h_max
    )
    with pytest.raises(ValueError, match="Inconsistent"):
        validate_fabric_timing(
            dt=timing.dt, steps=timing.steps + 1, period=period, time_dilation=k, max_step_dt=h_max
        )
    with pytest.raises(ValueError, match="Inconsistent"):
        validate_fabric_timing(
            dt=timing.dt / 2, steps=timing.steps, period=period, time_dilation=k, max_step_dt=h_max
        )


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("value", [True, False, 0, -1, float("nan"), float("inf"), "2", None])
def test_reject_invalid_dilation_inputs(index, value):
    from dextrah.fabric.timing import derive_fabric_timing

    args = [1 / 60, 2, 1 / 60]
    args[index] = value
    with pytest.raises(ValueError, match="finite and positive"):
        derive_fabric_timing(*args)


def test_step_limit_cannot_exceed_ceiling():
    from dextrah.fabric.timing import derive_fabric_timing

    with pytest.raises(ValueError, match="must not exceed"):
        derive_fabric_timing(1 / 60, 2, 1 / 30)
