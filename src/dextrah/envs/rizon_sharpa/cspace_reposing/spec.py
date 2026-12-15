"""Rizon-Sharpa reposing specs and the teacher's trained input contract.

The registered variants select gravity and fingertip-force curricula while sharing
the object, reset, goal and action records.
"""

from dextrah.envs.rizon_sharpa.cspace_reposing.obs_layouts import (
    RS_REPOSING_TEACHER,
)
from dextrah.program.specs.reposing import (
    GRAVITY_ANNEAL,
    KEYPOINT_ERROR,
    RELATIVE_ACTIONS,
    SAMPLED_GOAL,
    FingertipForcePenaltySpec,
    ReposingObjectSpec,
    ReposingSpawnSpec,
    ReposingSpec,
    ReposingStartSpec,
    TeacherRecord,
    reposing_variant,
)

# Table center in the env frame; checked against the Fabric world's geometry.
RS_TABLE_XY = (0.585, 0.0)

# fmt: off
_RS_JOINT_POS_LOWER = (
    -1.3265, -0.8378, 1.2915, 1.0123, 0.8727, 0.7679, 0.3491,  # Rizon arm
    -0.1745, -0.65, -0.15, -0.20, -0.15,  # thumb
    -0.15, -0.22, -0.12, -0.12,  # index
    -0.15, -0.22, -0.12, -0.12,  # middle
    -0.15, -0.22, -0.12, -0.12,  # ring
    -0.20, -0.12, -0.22, -0.12, -0.12,  # pinky
)
_RS_JOINT_POS_UPPER = (
    -0.6981, -0.0698, 1.8850, 1.6755, 1.8850, 1.7453, 2.3038,
    1.57, 0.08, 0.40, 0.20, 0.40,
    0.35, 0.22, 0.35, 0.35,
    0.35, 0.22, 0.35, 0.35,
    0.35, 0.22, 0.35, 0.35,
    0.22, 0.35, 0.22, 0.35, 0.35,
)
# fmt: on
# fmt: on

RIZON_SHARPA_REPOSING = ReposingSpec(
    name="rizon_sharpa_reposing",
    object=ReposingObjectSpec(
        kind="primitive",
        spheres_only=False,  # sample the full primitive shape set
        fmb_peg_usd_path=None,
    ),
    spawn=ReposingSpawnSpec(
        x_center_m=RS_TABLE_XY[0],
        y_center_m=RS_TABLE_XY[1],
        height_above_table_m=0.4,
        scale_min=0.5,
        scale_max=1.0,
    ),
    start=ReposingStartSpec(
        randomize_joint_pos=True,
        joint_pos_lower=_RS_JOINT_POS_LOWER,
        joint_pos_upper=_RS_JOINT_POS_UPPER,
    ),
    goal=SAMPLED_GOAL,
    error=KEYPOINT_ERROR,
    action=RELATIVE_ACTIONS,
    contact_sensing=True,
    contact_gate=None,  # reward is independent of grasp contact
    gravity_anneal=None,
    fingertip_force_penalty=None,
)
"""Rizon-Sharpa cspace reposing teacher task."""

RIZON_SHARPA_REPOSING_TEACHER = TeacherRecord(
    policy_layout=RS_REPOSING_TEACHER.roles["policy"],
    hand_action_mode=RIZON_SHARPA_REPOSING.action.hand_action_mode,
)
"""The RS cspace reposing teacher, the peg-lift students' teacher: its recorded
policy input and its task's hand mode."""

RS_FORCE_PENALTY = FingertipForcePenaltySpec(
    # Penalize fingertip force with a cap so large impacts cannot dominate reward.
    scale=1e-4,
    max=0.01,
    threshold=0.0,
    adr_start=20.0,
    adr_end=50.0,
)
"""Capped fingertip-force penalty, ramped over the declared ADR levels."""


RS_REPOSING_GRAVITY_ANNEAL = reposing_variant(
    RIZON_SHARPA_REPOSING, "gravity_anneal", gravity_anneal=GRAVITY_ANNEAL
)
# The force-penalty variant also anneals gravity.
RS_REPOSING_FORCE_PENALTY = reposing_variant(
    RIZON_SHARPA_REPOSING,
    "force_penalty",
    gravity_anneal=GRAVITY_ANNEAL,
    fingertip_force_penalty=RS_FORCE_PENALTY,
)
