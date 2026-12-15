"""Rizon-Sharpa peg-lift task: an FMB peg lifted to a fixed goal.

Vision and visuotactile students share this geometry and action contract.
"""

import math

from dextrah.envs.rizon_sharpa.cspace_reposing.spec import RS_TABLE_XY
from dextrah.program.specs.insertion import (
    FMB_PEG_TIGHT_AUX_HALF_EXTENTS,
    PEG93_PHYSICS,
    PEG93_USD,
    QuatXYZW,
)
from dextrah.program.specs.reposing import (
    CENTER_ERROR,
    RELATIVE_ACTIONS,
    ReposingGoalSpec,
    ReposingObjectSpec,
    ReposingSpawnSpec,
    ReposingSpec,
    ReposingStartSpec,
)

# The peg's native orientation is 180 degrees about X; spawn noise composes on top.
FMB_PEG_BASE_QUAT_XYZW: QuatXYZW = (1.0, 0.0, 0.0, 0.0)

RIZON_SHARPA_FIXED_GOAL = ReposingGoalSpec(
    kind="fixed",
    inset_m=None,
    z_range_m=None,
    fixed_position_m=(*RS_TABLE_XY, 0.75),
    roll_range_rad=(0.0, 0.0),
    pitch_range_rad=(math.pi, math.pi),
    yaw_range_rad=(0.0, 0.0),
    resample_threshold_m=0.0,
)
"""Fixed goal paired with center-distance error."""

RIZON_SHARPA_PEG_LIFT = ReposingSpec(
    name="rizon_sharpa_peg_lift",
    object=ReposingObjectSpec(
        kind="fmb_peg",
        spheres_only=False,  # the peg has no shape set
        fmb_peg_usd_path=PEG93_USD,
        peg_base_quat_xyzw=FMB_PEG_BASE_QUAT_XYZW,
        peg_physics=PEG93_PHYSICS,  # share physics authoring with the FMB insertion peg
        aux_keypoint_half_extents_m=FMB_PEG_TIGHT_AUX_HALF_EXTENTS,
    ),
    spawn=ReposingSpawnSpec(
        x_center_m=RS_TABLE_XY[0],
        y_center_m=RS_TABLE_XY[1],
        height_above_table_m=0.065,
        scale_min=1.0,
        scale_max=1.0,
    ),
    start=ReposingStartSpec(
        randomize_joint_pos=False,
        joint_pos_lower=None,
        joint_pos_upper=None,
    ),
    goal=RIZON_SHARPA_FIXED_GOAL,
    error=CENTER_ERROR,
    action=RELATIVE_ACTIONS,
    contact_sensing=True,
    contact_gate=None,  # reward is independent of grasp contact
    gravity_anneal=None,
    fingertip_force_penalty=None,
)
"""Fixed-goal peg-lift spec shared by its students."""
