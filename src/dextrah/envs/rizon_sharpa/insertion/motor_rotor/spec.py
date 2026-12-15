"""Rizon-Sharpa motor rotor geometry and mounted-asset factory.

Shared spawn, goal and physics records live in insertion/spec.py.
"""

from __future__ import annotations

import math

from dextrah.envs.rizon_sharpa.insertion.spec import (
    DOWN_AXIS,
    IDENTITY_QUAT_XYZW,
    POSTTRAIN_FIXTURE_XY,
    POSTTRAIN_GOAL,
    POSTTRAIN_OBJECT_MAX_RANGE,
    POSTTRAIN_PHYSICS,
    ROTOR_USD,
    RS_TABLE_TOP_Z,
    STATOR_USD,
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

_STATOR_ROT: tuple[float, float, float, float] = (
    0.0,
    0.0,
    1.0,
    0.0,
)

MICRO_MOTOR_ROTOR_STATOR = InsertionRelation(
    name="micro_motor_rotor_stator",
    # A seat offset along Z is unchanged by the stator yaw.
    object_position_in_fixture_m=(0.0, 0.0, 0.0201352387098168),
    # The seated rotor shares the stator frame.
    object_quat_in_fixture_xyzw=IDENTITY_QUAT_XYZW,
    insertion_axis_local=DOWN_AXIS,
)
"""The micro-motor rotor seated in its stator."""

_ROTOR_HALF_EXTENTS: Vec3 = (0.0472, 0.0472, 0.024615)
_ROTOR_BOUNDING_RADIUS = math.sqrt(sum(value**2 for value in _ROTOR_HALF_EXTENTS))

MOTOR_ROTOR_SPAWN = posttrain_spawn(POSTTRAIN_OBJECT_MAX_RANGE)
"""The motor task's scene spawn."""


def rizon_sharpa_motor_rotor_insertion() -> InsertionSpec:
    """Insert the micro-motor rotor into its stator.

    The seated rotor shares the stator frame, including its 180-degree yaw."""
    return InsertionSpec(
        name="rizon_sharpa_motor_rotor",
        relation=MICRO_MOTOR_ROTOR_STATOR,
        fixture=posttrain_fixture(
            STATOR_USD,
            position_m=(*POSTTRAIN_FIXTURE_XY, RS_TABLE_TOP_Z),
            quat_xyzw=_STATOR_ROT,
            contact_offset=0.0007,
            footprint_xy_m=(0.1766, 0.1460),
        ),
        object=posttrain_object(
            ROTOR_USD,
            clearance_m=_ROTOR_BOUNDING_RADIUS + 0.01,
            footprint_xy_m=(2.0 * _ROTOR_BOUNDING_RADIUS,) * 2,
            half_extents_m=_ROTOR_HALF_EXTENTS,
            grasp_offset_m=0.02,
            physics=POSTTRAIN_PHYSICS,
        ),
        spawn=MOTOR_ROTOR_SPAWN,
        reward=FMB_REWARD,
        goal=POSTTRAIN_GOAL,
    )
