"""Kuka-Allegro reposing specs.

The registered variants select contact gating and gravity curricula while sharing
the object, reset, goal and action records.
"""

from dextrah.program.specs.reposing import (
    GRAVITY_ANNEAL,
    KEYPOINT_ERROR,
    RELATIVE_ACTIONS,
    SAMPLED_GOAL,
    ContactGateSpec,
    ReposingObjectSpec,
    ReposingSpawnSpec,
    ReposingSpec,
    ReposingStartSpec,
    reposing_variant,
)

# The per-joint reset bands, profile joint order (``randomize_robot_joint_pos``).
# fmt: off
_KA_JOINT_POS_LOWER = (
    -1.2, -0.67, 0.09, 1.0, -2.43, 0.40, 0.5,  # KUKA arm
    -0.20, 0.10, 0.10, 0.10,  # index
    -0.20, 0.10, 0.10, 0.10,  # middle
    -0.20, 0.10, 0.10, 0.10,  # ring
    1.0, 0.1, -0.2, -0.2,  # thumb
)
_KA_JOINT_POS_UPPER = (
    -0.80, 0.05, 0.81, 1.4, -1.71, 1.40, 2.00,
    0.20, 0.60, 0.60, 0.60,
    0.20, 0.60, 0.60, 0.60,
    0.20, 0.60, 0.60, 0.60,
    1.57, 0.90, 0.60, 0.90,
)
# fmt: on

KUKA_ALLEGRO_CONTACT_GATE = ContactGateSpec(
    threshold_n=1.0,
    good_contact_weight=0.01,
    thumb="thumb",  # thumb contact gates reward together with an opposing finger
    other_fingers=("index", "middle", "ring"),
)
"""Thumb-plus-finger contact gate on the object-to-goal reward."""

KUKA_ALLEGRO_REPOSING = ReposingSpec(
    name="kuka_allegro_reposing",
    object=ReposingObjectSpec(
        kind="primitive",
        spheres_only=False,
        fmb_peg_usd_path=None,
    ),
    spawn=ReposingSpawnSpec(
        x_center_m=-0.60,
        y_center_m=0.1,
        height_above_table_m=0.4,
        scale_min=0.5,
        scale_max=1.1,
    ),
    start=ReposingStartSpec(
        randomize_joint_pos=True,
        joint_pos_lower=_KA_JOINT_POS_LOWER,
        joint_pos_upper=_KA_JOINT_POS_UPPER,
    ),
    goal=SAMPLED_GOAL,
    error=KEYPOINT_ERROR,
    action=RELATIVE_ACTIONS,
    contact_sensing=True,
    contact_gate=None,  # enabled only by the contact-gated variants
    gravity_anneal=None,
    fingertip_force_penalty=None,  # no force penalty on the base task
)
"""Kuka-Allegro cspace reposing teacher task."""

KA_REPOSING_GRAVITY_ANNEAL = reposing_variant(
    KUKA_ALLEGRO_REPOSING, "gravity_anneal", gravity_anneal=GRAVITY_ANNEAL
)
KA_REPOSING_CONTACT_GATED = reposing_variant(
    KUKA_ALLEGRO_REPOSING, "contact_gated", contact_gate=KUKA_ALLEGRO_CONTACT_GATE
)
KA_REPOSING_CONTACT_GATED_GRAVITY_ANNEAL = reposing_variant(
    KUKA_ALLEGRO_REPOSING,
    "contact_gated_gravity_anneal",
    contact_gate=KUKA_ALLEGRO_CONTACT_GATE,
    gravity_anneal=GRAVITY_ANNEAL,
)
