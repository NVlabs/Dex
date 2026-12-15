"""Shared material randomizer identification and ADR range validation."""

from fractions import Fraction
from functools import partial

import numpy as np
import pytest

pytest.importorskip("isaaclab")

import isaaclab.envs.mdp as mdp

from dextrah.adr.events import (
    CURRENT_RANGE_MATERIAL,
    is_isaac_material_randomizer,
)
from dextrah.adr.material_event import material_range_signature
from dextrah.compat._isaaclab_stubs import stub_callable

_ISAAC_MATERIAL_PATH = "isaaclab.envs.mdp.events:randomize_rigid_body_material"

_FIXED_MATERIAL = {
    "static_friction_range": (1.0, 1.0),
    "dynamic_friction_range": (1.0, 1.0),
    "restitution_range": (0.0, 1.0),
    "num_buckets": 250,
    "make_consistent": False,
}


@pytest.mark.parametrize(
    "func",
    [
        mdp.randomize_rigid_body_material,
        "isaaclab.envs.mdp:randomize_rigid_body_material",
        _ISAAC_MATERIAL_PATH,
        stub_callable("isaaclab.envs.mdp.randomize_rigid_body_material"),
    ],
)
def test_isaac_material_randomizer_is_told_by_module_and_name(func) -> None:
    assert is_isaac_material_randomizer(func)


def randomize_rigid_body_material(env, env_ids) -> None:
    pass


@pytest.mark.parametrize(
    "func",
    [
        "other.module:randomize_rigid_body_material",
        randomize_rigid_body_material,  # this module's, not Isaac Lab's
        partial(mdp.randomize_rigid_body_material),
        CURRENT_RANGE_MATERIAL,
    ],
)
def test_a_namesake_is_not_isaac_material_randomizer(func) -> None:
    assert not is_isaac_material_randomizer(func)


def test_an_import_path_without_a_colon_is_refused() -> None:
    # Isaac Lab's string_to_callable splits on ':' and cannot resolve it either.
    with pytest.raises(ValueError, match="'<module>:<name>'"):
        is_isaac_material_randomizer("isaaclab.envs.mdp.events.randomize_rigid_body_material")


def _material_signature(params: dict[str, object], **ranges: object) -> tuple:
    """What the live material term validates its params into, at every call
    (its ``make_consistent`` defaults to False)."""
    called = {name: value for name, value in params.items() if name != "asset_cfg"}
    return material_range_signature(**{"make_consistent": False} | called | ranges)


@pytest.mark.parametrize(
    "value",
    [
        [0.5, 1.2],
        (np.float32(0.5), np.float32(1.2)),
        (Fraction(1, 2), Fraction(6, 5)),
        (0.5, np.float64(1.2)),
    ],
)
def test_the_live_material_term_takes_every_adr_range(value) -> None:
    (static, *_rest) = _material_signature(_FIXED_MATERIAL, static_friction_range=value)
    assert static == pytest.approx((0.5, 1.2))
    assert [type(bound) for bound in static] == [float, float]


@pytest.mark.parametrize(
    "value", [(1.2, 0.5), (True, 1.0), (0.5, float("inf")), (0.5,), "ab", None]
)
def test_the_live_material_term_refuses_what_is_no_material_range(value) -> None:
    with pytest.raises(ValueError, match="static_friction_range"):
        _material_signature(_FIXED_MATERIAL, static_friction_range=value)
