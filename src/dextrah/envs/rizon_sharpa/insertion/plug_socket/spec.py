"""Rizon-Sharpa power plug geometry and mounted-asset factory.

Shared spawn, goal and physics records live in insertion/spec.py.
"""

from __future__ import annotations

import math
from dataclasses import replace

from dextrah.assets.tree_paths import PLUG_SOCKET_TREE, tree_reference
from dextrah.envs.rizon_sharpa.insertion.spec import (
    DOWN_AXIS,
    IDENTITY_QUAT_XYZW,
    POSTTRAIN_FIXTURE_XY,
    POSTTRAIN_GOAL,
    POSTTRAIN_OBJECT_MAX_RANGE,
    POSTTRAIN_PHYSICS,
    RS_TABLE_TOP_Z,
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

_ROT_Z_NEG_90: tuple[float, float, float, float] = (
    0.0,
    0.0,
    -0.7071067811865476,
    0.7071067811865476,
)

POWER_PLUG_SOCKET = InsertionRelation(
    name="power_plug_socket",
    # The authored socket-to-plug vector is the seat offset in the socket frame.
    object_position_in_fixture_m=(-0.04785, -0.019, 0.034295),
    # The seated plug shares the socket frame.
    object_quat_in_fixture_xyzw=IDENTITY_QUAT_XYZW,
    insertion_axis_local=DOWN_AXIS,
)
"""The power plug seated in its socket."""

_PLUG_HALF_EXTENTS: Vec3 = (0.0285, 0.053, 0.031215)
_PLUG_CLEARANCE = math.sqrt(sum(half_extent**2 for half_extent in _PLUG_HALF_EXTENTS)) + 0.01

# One USD holds both, resolved when the scene spawns.
PLUG_SOCKET_USD = tree_reference(PLUG_SOCKET_TREE, "plug_socket.usd")

POWER_PLUG_SOCKET_SPAWN = posttrain_spawn(POSTTRAIN_OBJECT_MAX_RANGE)
"""The plug/socket task's scene spawn."""


def rizon_sharpa_plug_socket_insertion() -> InsertionSpec:
    """Insert the power plug into its socket, selecting two sub-prims from one USD."""
    return InsertionSpec(
        name="rizon_sharpa_plug_socket",
        relation=POWER_PLUG_SOCKET,
        fixture=replace(
            posttrain_fixture(
                PLUG_SOCKET_USD,
                position_m=(
                    *POSTTRAIN_FIXTURE_XY,
                    RS_TABLE_TOP_Z + 0.0175,
                ),
                quat_xyzw=_ROT_Z_NEG_90,
                contact_offset=0.0001,
                footprint_xy_m=(0.10, 0.1507),
            ),
            usd_subprim_path="/World/Female",
        ),
        object=replace(
            posttrain_object(
                PLUG_SOCKET_USD,
                clearance_m=_PLUG_CLEARANCE,
                footprint_xy_m=(2.0 * (_PLUG_CLEARANCE - 0.01),) * 2,
                half_extents_m=_PLUG_HALF_EXTENTS,
                grasp_offset_m=0.02,
                physics=replace(POSTTRAIN_PHYSICS, contact_offset=0.0001),
            ),
            spawn_quat_xyzw=_ROT_Z_NEG_90,
            usd_subprim_path="/World/Male",
        ),
        spawn=POWER_PLUG_SOCKET_SPAWN,
        reward=FMB_REWARD,
        goal=POSTTRAIN_GOAL,
    )
