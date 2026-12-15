"""Rizon-Sharpa LW test tube geometry and mounted-asset factory.

Shared spawn, goal and physics records live in insertion/spec.py.
"""

from __future__ import annotations

import math
from dataclasses import replace

from dextrah.envs.rizon_sharpa.insertion.spec import (
    DOWN_AXIS,
    IDENTITY_QUAT_XYZW,
    POSTTRAIN_FIXTURE_XY,
    POSTTRAIN_GOAL,
    POSTTRAIN_OBJECT_MAX_RANGE,
    POSTTRAIN_PHYSICS,
    RACK_USD,
    RS_TABLE_TOP_Z,
    TUBE_USD,
    posttrain_fixture,
    posttrain_object,
    posttrain_spawn,
)
from dextrah.program.specs.insertion import (
    FMB_REWARD,
    NO_PENALTIES,
    InsertionRelation,
    InsertionSpec,
    Vec3,
)

LW_TEST_TUBE_RACK_WELL_R2_C2 = InsertionRelation(
    name="lw_test_tube_rack_well_r2_c2",
    # The middle well is 8 mm along rack X; the seated tube root is 32.25 mm above it.
    object_position_in_fixture_m=(0.008, 0.0, 0.03225),
    object_quat_in_fixture_xyzw=IDENTITY_QUAT_XYZW,
    insertion_axis_local=DOWN_AXIS,
)
"""The flat-cap centrifuge tube in the rack's middle well."""

_TUBE_HALF_EXTENTS: Vec3 = (0.0126, 0.0126, 0.05175)
_TUBE_CLEARANCE = math.sqrt(sum(half_extent**2 for half_extent in _TUBE_HALF_EXTENTS)) + 0.01

LW_TEST_TUBE_SPAWN = posttrain_spawn(POSTTRAIN_OBJECT_MAX_RANGE)
"""The test-tube task's scene spawn."""


def rizon_sharpa_lw_test_tube_insertion() -> InsertionSpec:
    """Insert a flat-cap centrifuge tube into the rack middle well under a contact penalty."""
    return InsertionSpec(
        name="rizon_sharpa_lw_test_tube",
        relation=LW_TEST_TUBE_RACK_WELL_R2_C2,
        fixture=posttrain_fixture(
            RACK_USD,
            position_m=(
                *POSTTRAIN_FIXTURE_XY,
                RS_TABLE_TOP_Z + 0.026,
            ),
            quat_xyzw=IDENTITY_QUAT_XYZW,
            contact_offset=0.0007,
            footprint_xy_m=(0.20, 0.17),
        ),
        object=posttrain_object(
            TUBE_USD,
            clearance_m=_TUBE_CLEARANCE,
            footprint_xy_m=(2.0 * (_TUBE_CLEARANCE - 0.01),) * 2,
            half_extents_m=_TUBE_HALF_EXTENTS,
            grasp_offset_m=0.02,
            physics=POSTTRAIN_PHYSICS,
        ),
        spawn=LW_TEST_TUBE_SPAWN,
        reward=FMB_REWARD,
        goal=POSTTRAIN_GOAL,
        # Penalize object contact outside the allowed insertion region.
        penalty=replace(NO_PENALTIES, contact_penalty_scale=0.05),
    )
