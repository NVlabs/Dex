"""ADR predicates accept only finite real values and pairs of them."""

from fractions import Fraction

import numpy as np
import pytest

from dextrah.adr.ranges import is_adr_range, is_finite_real

_REALS = [0, -3, 0.5, np.float32(1.5), np.float64(-2.0), np.int64(4), Fraction(1, 3)]
_NOT_FINITE_REALS = [True, False, "0.5", None, float("nan"), float("inf"), -np.inf, 1j, (0.5,)]


@pytest.mark.parametrize("value", _REALS)
def test_a_finite_real_is_one(value) -> None:
    assert is_finite_real(value)


@pytest.mark.parametrize("value", _NOT_FINITE_REALS)
def test_bools_strings_and_non_finite_values_are_no_finite_real(value) -> None:
    assert not is_finite_real(value)


_RANGES = [(0.5, 1.2), [0, 1], (np.float64(0.1), np.float32(0.2)), (1.2, 0.5), range(0, 2)]
_NOT_RANGES = [
    "ab",
    b"ab",
    (0.5,),
    (0.0, 0.5, 1.0),
    (True, 1.0),
    (0.0, float("nan")),
    (0.0, "1"),
    {0.0: 1.0, 1.0: 2.0},
    np.array([0.0, 1.0]),
    None,
    0.5,
]


@pytest.mark.parametrize("value", _RANGES)
def test_a_pair_of_finite_reals_is_an_adr_range(value) -> None:
    assert is_adr_range(value)


@pytest.mark.parametrize("value", _NOT_RANGES)
def test_other_values_are_not_adr_ranges(value) -> None:
    assert not is_adr_range(value)
