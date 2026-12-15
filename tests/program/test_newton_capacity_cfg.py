"""The Newton narrow phase's triangle-pair capacity is a required, recipe-stated cfg value.

Kit-free: real Isaac Lab cfg classes. The pipeline test builds Newton's collision pipeline on
a CPU model, as the manager builds it.
"""

import re
import warnings
from dataclasses import MISSING

import numpy as np
import pytest

from dextrah.compat.isaaclab_presets import resolve_presets
from dextrah.envs.kuka_allegro.lift.program_env_cfg import DextrahKukaAllegroLiftProgramEnvCfg
from dextrah.envs.program_env_cfg import assemble_runtime_cfg, validate_program_cfg
from tests.program.newton_capacity import TEST_TRIANGLE_PAIRS, resolve_stated

KEY = "sim.physics.collision_cfg.max_triangle_pairs"


def _unstated() -> DextrahKukaAllegroLiftProgramEnvCfg:
    return resolve_presets(DextrahKukaAllegroLiftProgramEnvCfg(), selected=("newton_mjwarp",))


def _stated() -> DextrahKukaAllegroLiftProgramEnvCfg:
    return resolve_stated(DextrahKukaAllegroLiftProgramEnvCfg(), "newton_mjwarp")


def test_newton_capacity_is_unset_until_the_recipe_states_it() -> None:
    cfg = _unstated()
    assert isinstance(cfg.sim.physics.collision_cfg.max_triangle_pairs, type(MISSING))
    with pytest.raises(ValueError, match=re.escape(KEY)):
        validate_program_cfg(cfg)


def test_newton_capacity_unset_is_refused_by_a_host_that_builds_without_validating() -> None:
    # A deploy host assembles the runtime cfg without validate_program_cfg's MISSING check.
    with pytest.raises(ValueError, match=re.escape(f"{KEY} is unset: the recipe states")):
        assemble_runtime_cfg(_unstated())


@pytest.mark.parametrize("value", [0, -1, 2.5e6, True, "1000000"])
def test_newton_capacity_must_be_a_positive_integer(value: object) -> None:
    cfg = _stated()
    cfg.sim.physics.collision_cfg.max_triangle_pairs = value
    with pytest.raises(ValueError, match=re.escape(f"{KEY} is {value!r}: the recipe states")):
        validate_program_cfg(cfg)


def test_a_stated_newton_capacity_reaches_the_pipeline_args() -> None:
    cfg = _stated()
    cfg.sim.physics.collision_cfg.max_triangle_pairs = 2_500_000
    validate_program_cfg(cfg)
    assert cfg.sim.physics.collision_cfg.to_pipeline_args()["max_triangle_pairs"] == 2_500_000


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("broad_phase", "sap"),
        ("reduce_contacts", False),
        ("rigid_contact_max", 1000),
        ("soft_contact_margin", 0.02),
    ],
)
def test_newton_collision_settings_besides_the_capacity_are_pinned(
    field: str, value: object
) -> None:
    cfg = _stated()
    setattr(cfg.sim.physics.collision_cfg, field, value)
    with pytest.raises(
        ValueError,
        match=re.escape(
            f"sim.physics.collision_cfg.{field} conflicts with the qualified Newton collision"
        ),
    ):
        validate_program_cfg(cfg)


def test_newton_collision_cfg_cannot_be_dropped() -> None:
    cfg = _stated()
    cfg.sim.physics.collision_cfg = None
    with pytest.raises(ValueError, match="state a NewtonCollisionPipelineCfg"):
        validate_program_cfg(cfg)


def _pipeline_settings(pipeline: object) -> dict[str, object]:
    """The pipeline's public scalar settings, as Newton resolved its arguments."""
    return {
        name: value
        for name, value in vars(pipeline).items()
        if not name.startswith("_") and isinstance(value, (bool, int, float, str, type(None)))
    }


def test_the_stated_newton_pipeline_differs_from_the_unconfigured_one_only_in_capacity() -> None:
    """Stating a collision cfg hands Newton every field (``to_pipeline_args``), where the
    manager without one passes the explicit broad phase alone: Newton resolves both to the
    same settings, and only the triangle-pair buffers take the stated capacity."""
    newton = pytest.importorskip("newton")
    builder = newton.ModelBuilder()
    builder.add_shape_box(builder.add_body(), hx=0.1, hy=0.1, hz=0.1)
    triangle = newton.Mesh(
        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
        np.array([0, 1, 2], dtype=np.int32),
    )
    builder.add_shape_mesh(-1, mesh=triangle)
    model = builder.finalize(device="cpu")
    with warnings.catch_warnings():
        # Isaac Lab passes Newton's deprecated soft_contact_margin alias of soft_contact_gap.
        warnings.simplefilter("ignore", DeprecationWarning)
        stated = newton.CollisionPipeline(
            model, **_stated().sim.physics.collision_cfg.to_pipeline_args()
        )
    unconfigured = newton.CollisionPipeline(model, broad_phase="explicit")
    assert _pipeline_settings(stated) == _pipeline_settings(unconfigured)
    assert unconfigured.narrow_phase.triangle_pairs.shape[0] == 1_000_000
    assert stated.narrow_phase.triangle_pairs.shape[0] == TEST_TRIANGLE_PAIRS
