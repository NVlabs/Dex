"""Record the simulator gravity writes of program nodes in CPU tests."""

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace

import pytest


@contextmanager
def record_gravity_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[list[tuple[float, float, float]]]:
    """Replace simulator handle acquisition and record writes as (x, y, z)."""
    import isaaclab.sim as sim_utils

    pushes: list[tuple[float, float, float]] = []
    sim = SimpleNamespace(physics_sim_view=SimpleNamespace(set_gravity=pushes.append))

    def float3(x: float, y: float, z: float) -> tuple[float, float, float]:
        return x, y, z

    with monkeypatch.context() as patch:
        patch.setattr(sim_utils, "SimulationContext", SimpleNamespace(instance=lambda: sim))
        patch.setitem(sys.modules, "carb", SimpleNamespace(Float3=float3))
        yield pushes
