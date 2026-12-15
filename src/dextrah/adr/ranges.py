"""Predicates for ADR curriculum range values."""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Real


def is_finite_real(value: object) -> bool:
    """Whether ``value`` is a finite real number; a bool is none."""
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(float(value))


def _is_pair(value: object) -> bool:
    # Any two-item sequence but text: the class bodies write tuples, Hydra hands
    # overrides back as lists, and OmegaConf as ListConfig, a Sequence that is
    # neither.
    return not isinstance(value, (str, bytes)) and isinstance(value, Sequence) and len(value) == 2


def is_adr_range(value: object) -> bool:
    """Whether ``value`` is an ADR ``[lo, hi]`` pair: two finite real numbers, in any order."""
    return _is_pair(value) and all(map(is_finite_real, value))
