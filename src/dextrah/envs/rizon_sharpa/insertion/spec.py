"""Shared geometry, asset-tree USDs and physics of the insertion flavours.

Each flavour's spec owns its seat relation and factory. The USDs are in published dataset
trees (``asset-tree://`` references, resolved through the run's binding when the scene
spawns). The power plug and socket select different sub-prims of one USD; other tasks
load whole files. All use the FMB reward and the post-training goal path and success
dwell (POSTTRAIN_GOAL); only the test tube enables a contact penalty.
Receptacle-side penalties are unsupported.

Objects use POSTTRAIN_PHYSICS, with a smaller contact offset for the power plug.
The scene workspace sets the
shared out-of-bounds floor at 0.20 m and the XY bounds. Fixtures and objects use
the program scene's board/board and object/grasp_object prim paths.
"""

from __future__ import annotations

from dextrah.assets.tree_paths import (
    BOOKSHELF_SHOE_TREE,
    LW_TEST_TUBE_TREE,
    MOTOR_ROTOR_TREE,
    tree_reference,
)
from dextrah.program.mesh_colliders import AuthoredMeshHull
from dextrah.program.specs.insertion import (
    FixtureSpec,
    InsertionGoalSpec,
    ObjectPhysicsSpec,
    ObjectSpec,
    QuatXYZW,
    RangeXY,
    SceneSpawnSpec,
    Vec2,
    Vec3,
)

# Table-top height in metres, checked against the Rizon Fabric world's geometry.
RS_TABLE_TOP_Z = 0.23

SHOE_USD = tree_reference(BOOKSHELF_SHOE_TREE, "bookshelf_shoe.usda")
BOOKSHELF_USD = tree_reference(BOOKSHELF_SHOE_TREE, "bookshelf_design12.usda")
TUBE_USD = tree_reference(LW_TEST_TUBE_TREE, "lw_test_tube_flat_cap.usda")
RACK_USD = tree_reference(LW_TEST_TUBE_TREE, "lw_test_tube_rack.usda")
ROTOR_USD = tree_reference(MOTOR_ROTOR_TREE, "micro_motor_rotor.usda")
STATOR_USD = tree_reference(MOTOR_ROTOR_TREE, "micro_motor_stator.usda")

# ── shared geometry ───────────────────────────────────────────────────────────────

IDENTITY_QUAT_XYZW: tuple[float, float, float, float] = (
    0.0,
    0.0,
    0.0,
    1.0,
)  # upright in the env frame
# The goal path descends along the fixture's negative Z axis onto the seat.
DOWN_AXIS: Vec3 = (0.0, 0.0, -1.0)
POSTTRAIN_FIXTURE_XY = (0.60, -0.20)
_OBJECT_SPAWN_XY = (0.55, 0.25)
_INITIAL_RANGE: RangeXY = ((-0.025, 0.025), (-0.025, 0.025))
# Offset ranges center the object spawn box on the Fabric table at full ADR.
POSTTRAIN_OBJECT_MAX_RANGE: RangeXY = ((-0.065, 0.135), (-0.63, 0.13))
# Fixture offsets use a smaller footprint than the object spawn region.
_FIXTURE_MAX_RANGE: RangeXY = ((-0.115, 0.085), (-0.03, 0.43))

POSTTRAIN_PHYSICS = ObjectPhysicsSpec(
    contact_offset=0.0007,
    linear_damping=0.02,
    angular_damping=0.05,
    solver_position_iterations=32,
    solver_velocity_iterations=4,
    stabilization_threshold=0.001,
    max_depenetration_velocity=5.0,
    max_linear_velocity=100.0,
    max_angular_velocity=100.0,
)
"""Object physics shared by the post-training tasks; the power plug overrides only
the contact offset."""

POSTTRAIN_GOAL = InsertionGoalSpec(
    above_height=0.2,
    initial_goal_height=0.65,
    midpoint_increment=15,
    max_increment=45,
    tolerance_initial=0.03,
    tolerance_final=0.005,
    anneal_goal_path=True,
    success_timeout=2.0,
    truncate_on_success=True,
)
"""The post-training goal path and success criterion, shared by the four."""


def posttrain_spawn(object_max_range: RangeXY) -> SceneSpawnSpec:
    return SceneSpawnSpec(
        peg_initial_range=_INITIAL_RANGE,
        peg_max_range=object_max_range,
        board_initial_range=_INITIAL_RANGE,
        board_max_range=_FIXTURE_MAX_RANGE,
        rejection_sampling_max_tries=32,
        rejection_sampling_padding=0.0,
    )


def posttrain_fixture(
    usd: str, position_m: Vec3, quat_xyzw: QuatXYZW, contact_offset: float, footprint_xy_m: Vec2
) -> FixtureSpec:
    """Build an untinted, collidable receptacle at unit scale that follows the table."""
    return FixtureSpec(
        usd_path=usd,
        position_m=position_m,
        quat_xyzw=quat_xyzw,
        scale_min=1.0,
        scale_max=1.0,
        collision_enabled=True,
        contact_offset=contact_offset,
        follow_table_translation=True,
        footprint_xy_m=footprint_xy_m,
        diffuse_tint=None,
    )


def posttrain_object(
    usd: str,
    clearance_m: float,
    footprint_xy_m: Vec2,
    half_extents_m: Vec3,
    grasp_offset_m: float,
    physics: ObjectPhysicsSpec,
) -> ObjectSpec:
    """Build a unit-scale object following the table at its rotation-safe clearance.

    Physical and auxiliary keypoint boxes share the supplied metre half extents."""
    return ObjectSpec(
        usd_path=usd,
        spawn_position_m=(*_OBJECT_SPAWN_XY, RS_TABLE_TOP_Z + clearance_m),
        spawn_quat_xyzw=IDENTITY_QUAT_XYZW,
        scale_min=1.0,
        scale_max=1.0,
        follow_table_translation=True,
        footprint_xy_m=footprint_xy_m,
        physical_half_extents_m=half_extents_m,
        aux_keypoint_half_extents_m=half_extents_m,
        grasp_offset_m=grasp_offset_m,
        physics=physics,
        newton_collider=AuthoredMeshHull(),
    )
