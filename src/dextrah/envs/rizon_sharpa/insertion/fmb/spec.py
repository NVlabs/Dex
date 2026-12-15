"""Rizon-Sharpa FMB peg-in-board geometry, spawn and goal specification."""

from dataclasses import replace

from dextrah.envs.rizon_sharpa.insertion.spec import RS_TABLE_TOP_Z
from dextrah.program.specs.insertion import (
    BOARD571_USD,
    FMB_BOARD_FOOTPRINT_XY,
    FMB_PEG_FOOTPRINT_XY,
    FMB_PEG_HALF_EXTENTS,
    FMB_PEG_TIGHT_AUX_HALF_EXTENTS,
    FMB_REWARD,
    FMB_SPAWN_INITIAL_RANGE,
    NO_PENALTIES,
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

RIZON_SHARPA_FMB_INSERTION = InsertionSpec(
    name="rizon_sharpa_fmb",
    relation=PEG93_BOARD571,
    fixture=FixtureSpec(
        usd_path=BOARD571_USD,
        position_m=(
            0.60,
            -0.20,
            RS_TABLE_TOP_Z + 0.025,
        ),
        quat_xyzw=(0.0, 0.0, 1.0, 0.0),
        scale_min=1.0,
        scale_max=1.0,
        collision_enabled=True,
        contact_offset=0.001,
        follow_table_translation=True,
        footprint_xy_m=FMB_BOARD_FOOTPRINT_XY,
        diffuse_tint=None,
    ),
    object=ObjectSpec(
        usd_path=PEG93_USD,
        spawn_position_m=(
            0.55,
            0.10,
            RS_TABLE_TOP_Z + 0.100,
        ),
        spawn_quat_xyzw=(0.0, 1.0, 0.0, 0.0),
        scale_min=1.0,
        scale_max=1.0,
        follow_table_translation=True,
        footprint_xy_m=FMB_PEG_FOOTPRINT_XY,
        physical_half_extents_m=FMB_PEG_HALF_EXTENTS,
        aux_keypoint_half_extents_m=FMB_PEG_TIGHT_AUX_HALF_EXTENTS,
        grasp_offset_m=0.04,
        physics=PEG93_PHYSICS,
        newton_collider=PEG93_CONVEX_PARTS,
    ),
    spawn=SceneSpawnSpec(
        peg_initial_range=FMB_SPAWN_INITIAL_RANGE,
        # Full-ADR offsets center the peg spawn region on the Fabric table.
        peg_max_range=((-0.065, 0.135), (-0.48, 0.28)),
        board_initial_range=FMB_SPAWN_INITIAL_RANGE,
        # The board has a smaller spawn footprint than the peg.
        board_max_range=((-0.115, 0.085), (-0.03, 0.43)),
        rejection_sampling_max_tries=32,
        rejection_sampling_padding=0.0,
    ),
    reward=FMB_REWARD,
    goal=fmb_goal(anneal_goal_path=True, truncate_on_success=True),
)
"""Rizon-Sharpa FMB insertion with an annealed goal path."""

RIZON_SHARPA_FMB_INSERTION_STUDENT = replace(
    RIZON_SHARPA_FMB_INSERTION,
    goal=replace(
        RIZON_SHARPA_FMB_INSERTION.goal,
        tolerance_initial=RIZON_SHARPA_FMB_INSERTION.goal.tolerance_final,
    ),
)
"""The vision and visuotactile recipes hold the success tolerance at 0.02 m at every ADR level.
A teacher checkpoint can pin the student's curriculum below the final level."""

RIZON_SHARPA_FMB_INSERTION_CONTACT_PENALTIES = replace(
    RIZON_SHARPA_FMB_INSERTION,
    name="rizon_sharpa_fmb_contact_penalties",
    penalty=replace(
        NO_PENALTIES,
        contact_penalty_scale=1e-4,
        fingertip_force_penalty_scale=1e-4,
    ),
)
"""Shaped fixture-contact and fingertip-force penalties, with the receptacle penalty off."""
