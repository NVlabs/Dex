"""Kuka-Allegro FMB peg-in-board geometry, spawn and goal specification."""

from dextrah.program.specs.insertion import (
    BOARD571_USD,
    FMB_BOARD_FOOTPRINT_XY,
    FMB_PEG_FOOTPRINT_XY,
    FMB_PEG_HALF_EXTENTS,
    FMB_PEG_TIGHT_AUX_HALF_EXTENTS,
    FMB_REWARD,
    FMB_SPAWN_INITIAL_RANGE,
    PEG93_BOARD571,
    PEG93_CONVEX_PARTS,
    PEG93_PHYSICS,
    PEG93_USD,
    FixtureSpec,
    InsertionSpec,
    ObjectSpec,
    SceneSpawnSpec,
    fmb_goal,
)

# The table top of the ``kuka_allegro_boxes`` fabric world (``load_fabric_table_geometry``:
# centre z 0.235 + half height 0.015); a test pins it against the world (``test_insertion_scene.py``).
KA_TABLE_TOP_Z = 0.25

KUKA_ALLEGRO_FMB_INSERTION = InsertionSpec(
    name="kuka_allegro_fmb",
    relation=PEG93_BOARD571,
    fixture=FixtureSpec(
        usd_path=BOARD571_USD,
        position_m=(-0.6, 0.2, KA_TABLE_TOP_Z + 0.025),
        quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        scale_min=1.0,
        scale_max=1.0,
        collision_enabled=True,
        contact_offset=0.001,
        follow_table_translation=False,
        footprint_xy_m=FMB_BOARD_FOOTPRINT_XY,
        diffuse_tint=None,
    ),
    object=ObjectSpec(
        usd_path=PEG93_USD,
        spawn_position_m=(
            -0.55,
            -0.1,
            KA_TABLE_TOP_Z + 0.100,
        ),
        spawn_quat_xyzw=(1.0, 0.0, 0.0, 0.0),
        scale_min=1.0,
        scale_max=1.0,
        follow_table_translation=False,
        footprint_xy_m=FMB_PEG_FOOTPRINT_XY,
        physical_half_extents_m=FMB_PEG_HALF_EXTENTS,
        aux_keypoint_half_extents_m=FMB_PEG_TIGHT_AUX_HALF_EXTENTS,
        grasp_offset_m=0.025,
        physics=PEG93_PHYSICS,
        newton_collider=PEG93_CONVEX_PARTS,
    ),
    spawn=SceneSpawnSpec(
        peg_initial_range=FMB_SPAWN_INITIAL_RANGE,
        peg_max_range=((-0.12, 0.07), (-0.15, 0.55)),
        board_initial_range=FMB_SPAWN_INITIAL_RANGE,
        board_max_range=((-0.07, 0.12), (-0.30, 0.10)),
        rejection_sampling_max_tries=32,
        rejection_sampling_padding=0.0,
    ),
    reward=FMB_REWARD,
    # Use the seated goal from the start and reset after a stable insertion.
    goal=fmb_goal(anneal_goal_path=False, truncate_on_success=True),
)
"""Kuka-Allegro FMB insertion with success truncation."""
