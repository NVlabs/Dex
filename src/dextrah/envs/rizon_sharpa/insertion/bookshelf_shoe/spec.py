"""Rizon-Sharpa bookshelf shoe geometry and mounted-asset factory.

Shared spawn, goal and physics records live in insertion/spec.py.
"""

from __future__ import annotations

import math

from dextrah.envs.rizon_sharpa.insertion.spec import (
    BOOKSHELF_USD,
    DOWN_AXIS,
    IDENTITY_QUAT_XYZW,
    POSTTRAIN_FIXTURE_XY,
    POSTTRAIN_GOAL,
    POSTTRAIN_OBJECT_MAX_RANGE,
    POSTTRAIN_PHYSICS,
    RS_TABLE_TOP_Z,
    SHOE_USD,
    posttrain_fixture,
    posttrain_object,
    posttrain_spawn,
)
from dextrah.program.specs.insertion import (
    FMB_REWARD,
    InsertionRelation,
    InsertionSpec,
    Vec3,
)

BOOKSHELF_SHOE_DESIGN12 = InsertionRelation(
    name="bookshelf_shoe_design12",
    # The authored shoe-root offset places its sole on the bookshelf top panel.
    object_position_in_fixture_m=(0.000032, -0.0000395, 0.198511),
    object_quat_in_fixture_xyzw=IDENTITY_QUAT_XYZW,
    insertion_axis_local=DOWN_AXIS,
)
"""The S09 shoe placed on bookshelf design 12."""

_SHOE_HALF_EXTENTS: Vec3 = (0.057268, 0.142054, 0.053039)
# The shoe root is its sole, so the bounding radius uses its full height.
_SHOE_ROOT_RADIUS = math.sqrt(
    _SHOE_HALF_EXTENTS[0] ** 2 + _SHOE_HALF_EXTENTS[1] ** 2 + (2.0 * _SHOE_HALF_EXTENTS[2]) ** 2
)

BOOKSHELF_SHOE_SPAWN = posttrain_spawn(POSTTRAIN_OBJECT_MAX_RANGE)
"""The bookshelf task's scene spawn."""


def rizon_sharpa_bookshelf_shoe_insertion() -> InsertionSpec:
    """Pick up the S09 shoe and place it on bookshelf design 12."""
    return InsertionSpec(
        name="rizon_sharpa_bookshelf_shoe",
        relation=BOOKSHELF_SHOE_DESIGN12,
        fixture=posttrain_fixture(
            BOOKSHELF_USD,
            position_m=(*POSTTRAIN_FIXTURE_XY, RS_TABLE_TOP_Z),
            quat_xyzw=IDENTITY_QUAT_XYZW,
            contact_offset=0.0007,
            footprint_xy_m=(0.24, 0.32),
        ),
        object=posttrain_object(
            SHOE_USD,
            clearance_m=_SHOE_ROOT_RADIUS + 0.01,
            footprint_xy_m=(2.0 * _SHOE_ROOT_RADIUS,) * 2,
            half_extents_m=_SHOE_HALF_EXTENTS,
            grasp_offset_m=0.0529,
            physics=POSTTRAIN_PHYSICS,
        ),
        spawn=BOOKSHELF_SHOE_SPAWN,
        reward=FMB_REWARD,
        goal=POSTTRAIN_GOAL,
    )
