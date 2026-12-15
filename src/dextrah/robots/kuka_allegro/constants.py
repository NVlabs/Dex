"""KUKA-Allegro robot constants.

Single-arm robot with KUKA LBR iiwa 7 arm and Allegro hand.
"""

import math
from typing import List, Tuple

# Contact sensors read forces at the proximal *_link_3 bodies, not the distal
# *_biotac_tip frames that fingertip FK uses: the reorient checkpoints were
# trained reading forces at link_3, a different physical location, so moving
# these bodies silently produces semantically wrong contact observations rather
# than a failure. One source for FMB, reposing and KUKA_ALLEGRO_CELL.contacts.
KA_FINGER_BODIES: dict[str, str] = {
    "index": "index_link_3",
    "middle": "middle_link_3",
    "palm": "palm_link",
    "ring": "ring_link_3",
    "thumb": "thumb_link_3",
}
KA_CONTACT_FINGER_ORDER = ("palm", "index", "middle", "ring", "thumb")

# =============================================================================
# Joint Configuration
# =============================================================================

# Base joint counts
NUM_ARM_JOINTS = 7  # KUKA LBR iiwa 7
NUM_HAND_JOINTS = 16  # Allegro hand (4 fingers x 4 joints)

# Total joints
NUM_JOINTS = NUM_ARM_JOINTS + NUM_HAND_JOINTS  # 23

# Public joint order (model parser order is mapped by name).
ARM_JOINT_NAMES: List[str] = [
    "iiwa7_joint_1",
    "iiwa7_joint_2",
    "iiwa7_joint_3",
    "iiwa7_joint_4",
    "iiwa7_joint_5",
    "iiwa7_joint_6",
    "iiwa7_joint_7",
]

# fmt: off
HAND_JOINT_NAMES: List[str] = [
    # Index finger (4)
    "index_joint_0", "index_joint_1", "index_joint_2", "index_joint_3",
    # Middle finger (4)
    "middle_joint_0", "middle_joint_1", "middle_joint_2", "middle_joint_3",
    # Ring finger (4)
    "ring_joint_0", "ring_joint_1", "ring_joint_2", "ring_joint_3",
    # Thumb (4)
    "thumb_joint_0", "thumb_joint_1", "thumb_joint_2", "thumb_joint_3",
]
# fmt: on

JOINT_NAMES: List[str] = ARM_JOINT_NAMES + HAND_JOINT_NAMES

# =============================================================================
# Joint Limits / Effort / Gains
# =============================================================================
# Joint position limits come from the profile's fabric USD.
# profile.joint_position_limits retains URDF limits for URDF profiles.

# =============================================================================
# Nominal Configurations
# =============================================================================

# Home position (radians)
# fmt: off
HOME_POSITION: List[float] = [
    # KUKA arm — reaching forward over table
    -0.85, 0.0, 0.76, 1.25, -1.76, 0.90, 0.64,
    # Allegro hand — fingers slightly open
    0.0, 0.3, 0.3, 0.3,   # Index
    0.0, 0.3, 0.3, 0.3,   # Middle
    0.0, 0.3, 0.3, 0.3,   # Ring
    1.5, 0.60147215, 0.33795027, 0.60845138,  # Thumb
]
# fmt: on

# Curled hand configuration for finger_curl regularization penalty
# Historical name: the three long fingers are straight; the thumb is curled.
# fmt: off
CURLED_Q: List[float] = [
    0.0, 0.0, 0.0, 0.0,  # Index
    0.0, 0.0, 0.0, 0.0,  # Middle
    0.0, 0.0, 0.0, 0.0,  # Ring
    1.5, 0.60147215, 0.33795027, 0.60845138,  # Thumb
]
# fmt: on

# Hand-only targets in radians, in HAND_JOINT_NAMES order (index, middle,
# ring, thumb; four joints each). These are rest targets, not motion paths.
# fmt: off
POINTER_OUT_Q: list[float] = [
    0.0, 0.0, 0.0, 0.0,
    0.0, 1.2, 1.4, 1.2,
    0.0, 1.2, 1.4, 1.2,
    *CURLED_Q[12:16],
]
# fmt: on
"""Index straight; middle and ring folded into the palm, thumb curled clear."""

# fmt: off
POINTER_MIDDLE_OUT_Q: list[float] = [
    0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0,
    0.0, 1.2, 1.4, 1.2,
    *CURLED_Q[12:16],
]
# fmt: on
"""Index and middle straight; ring folded into the palm, thumb curled clear."""

THREE_FINGERS_OUT_Q: list[float] = list(CURLED_Q)
"""Index, middle and ring straight, thumb curled; equal to ``CURLED_Q``."""

# fmt: off
CLAW_Q: list[float] = [
    0.0, 0.3, 0.5, 0.3,
    0.0, 0.3, 0.5, 0.3,
    0.0, 0.3, 0.5, 0.3,
    1.5, 0.3, 0.8, 0.8,
]
# fmt: on
"""Four partially flexed fingers; all tips ahead of the palm in positive X."""

# fmt: off
MIDDLE_OUT_Q: list[float] = [
    0.0, 1.2, 1.4, 1.2,
    0.0, 0.0, 0.0, 0.0,
    0.0, 1.2, 1.4, 1.2,
    *CURLED_Q[12:16],
]
# fmt: on
"""Middle straight; index and ring folded into the palm, thumb curled clear."""

# fmt: off
RING_OUT_Q: list[float] = [
    0.0, 1.2, 1.4, 1.2,
    0.0, 1.2, 1.4, 1.2,
    0.0, 0.0, 0.0, 0.0,
    *CURLED_Q[12:16],
]
# fmt: on
"""Ring straight; index and middle folded into the palm, thumb curled clear."""

# fmt: off
MIDDLE_RING_OUT_Q: list[float] = [
    0.0, 1.2, 1.4, 1.2,
    0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0,
    *CURLED_Q[12:16],
]
# fmt: on
"""Middle and ring straight as pushing surfaces; index folded, thumb curled."""

# fmt: off
THUMB_OUT_Q: list[float] = [
    0.0, 1.2, 1.4, 1.2,
    0.0, 1.2, 1.4, 1.2,
    0.0, 1.2, 1.4, 1.2,
    1.5, 0.0, 0.0, 0.0,
]
# fmt: on
"""Thumb straight, base opposed: tip extends along palm +Z; long fingers folded."""

THUMB_ONLY_OUT_Q: list[float] = list(THUMB_OUT_Q)
"""Thumb-only +Z pushing surface; same geometry as THUMB_OUT_Q, independent list."""

HAND_POSTURE_Q: dict[str, list[float]] = {
    "pointer_out": POINTER_OUT_Q,
    "pointer_middle_out": POINTER_MIDDLE_OUT_Q,
    "three_fingers_out": THREE_FINGERS_OUT_Q,
    "claw": CLAW_Q,
    "middle_out": MIDDLE_OUT_Q,
    "ring_out": RING_OUT_Q,
    "middle_ring_out": MIDDLE_RING_OUT_Q,
    "thumb_out": THUMB_OUT_Q,
    "thumb_only_out": THUMB_ONLY_OUT_Q,
}

# Active fingertip indices, NOT joint indices: index=0, middle=1, ring=2,
# thumb=3. Match FK_BODY_NAMES["primary"][1:] (palm itself is excluded).
HAND_POSTURE_ACTIVE_FINGERS: dict[str, tuple[int, ...]] = {
    "pointer_out": (0,),
    "pointer_middle_out": (0, 1),
    "three_fingers_out": (0, 1, 2),
    "claw": (0, 1, 2, 3),
    "middle_out": (1,),
    "ring_out": (2,),
    "middle_ring_out": (1, 2),
    "thumb_out": (3,),
    "thumb_only_out": (3,),
}

# FK snapshots in meters, expressed in palm_link, rows index/middle/ring/thumb.
# These are biotac_tip frame origins, not collision-mesh centers. The palm's
# +X runs toward straight fingertips; +Y runs from index toward ring.
# This is NOT the rotated fabric r_palm_ctrl frame or its thumb-first order.
# Regenerate with the fabrics-sim kuka_allegro URDF if any target changes;
# tests/test_allegro_postures.py checks these against FK and USD conventions.
HAND_POSTURE_FINGERTIPS_PALM: dict[str, tuple[tuple[float, float, float], ...]] = {
    "pointer_out": (
        (0.1982684, -0.0491848, 0.0036932),
        (0.0060761, 0.0087871, 0.0133109),
        (0.0039493, 0.0497311, 0.0133109),
        (0.0322060, 0.0262887, 0.1104035),
    ),
    "pointer_middle_out": (
        (0.1982684, -0.0491848, 0.0036932),
        (0.2011382, 0.0087587, 0.0036932),
        (0.0039493, 0.0497311, 0.0133109),
        (0.0322060, 0.0262887, 0.1104035),
    ),
    "three_fingers_out": (
        (0.1982684, -0.0491848, 0.0036932),
        (0.2011382, 0.0087587, 0.0036932),
        (0.1982716, 0.0667030, 0.0036932),
        (0.0322060, 0.0262887, 0.1104035),
    ),
    "claw": (
        (0.1410141, -0.0441560, 0.0880207),
        (0.1436635, 0.0087784, 0.0880207),
        (0.1410139, 0.0617135, 0.0880207),
        (0.0673383, 0.0136745, 0.0520564),
    ),
    "middle_out": (
        (0.0039510, -0.0321561, 0.0133109),
        (0.2011382, 0.0087587, 0.0036932),
        (0.0039493, 0.0497311, 0.0133109),
        (0.0322060, 0.0262887, 0.1104035),
    ),
    "ring_out": (
        (0.0039510, -0.0321561, 0.0133109),
        (0.0060761, 0.0087871, 0.0133109),
        (0.1982716, 0.0667030, 0.0036932),
        (0.0322060, 0.0262887, 0.1104035),
    ),
    "middle_ring_out": (
        (0.0039510, -0.0321561, 0.0133109),
        (0.2011382, 0.0087587, 0.0036932),
        (0.1982716, 0.0667030, 0.0036932),
        (0.0322060, 0.0262887, 0.1104035),
    ),
    "thumb_out": (
        (0.0039510, -0.0321561, 0.0133109),
        (0.0060761, 0.0087871, 0.0133109),
        (0.0039493, 0.0497311, 0.0133109),
        (-0.0274486, -0.0164764, 0.1472119),
    ),
}
# The reach and push thumb targets share geometry; tuples are immutable.
HAND_POSTURE_FINGERTIPS_PALM["thumb_only_out"] = HAND_POSTURE_FINGERTIPS_PALM["thumb_out"]

# Nominal reach point for each posture. Live FK must be used once fingers move.
HAND_POSTURE_REACH_POINT_PALM: dict[str, tuple[float, float, float]] = {
    name: tuple(
        sum(HAND_POSTURE_FINGERTIPS_PALM[name][i][axis] for i in active) / len(active)
        for axis in range(3)
    )
    for name, active in HAND_POSTURE_ACTIVE_FINGERS.items()
}

# Palm pose corresponding to HOME_POSITION joint angles — i.e. FK(HOME_POSITION).
# Used as the deploy-time default arm_target in pose / pose_pca action modes,
# so cortex/fabric start with "palm at home" before policy / user takes over.
# fmt: off
HOME_PALM_POSE: List[float] = [
    -0.6868, 0.0320, 0.6685, -2.3873, -0.0824, 3.1301,
]
# fmt: on

# Palm pose limits for pose control mode
# Rotation limits have -135° and 180° offsets on roll/yaw axes
_MAX_ANGLE_DEG = 45.0
_D2R = math.pi / 180.0
# fmt: off
PALM_POSE_LIMITS: Tuple[List[float], List[float]] = (
    # lower: [x, y, z, roll, pitch, yaw]
    [-1.2, -0.7, 0.0,
     (-135.0 - _MAX_ANGLE_DEG) * _D2R,    # -pi
     -_MAX_ANGLE_DEG * _D2R,                # -pi/4
     (180.0 - _MAX_ANGLE_DEG) * _D2R],     # 3pi/4
    # upper: [x, y, z, roll, pitch, yaw]
    [0.0, 0.7, 1.0,
     (-135.0 + _MAX_ANGLE_DEG) * _D2R,     # -pi/2
     _MAX_ANGLE_DEG * _D2R,                 # pi/4
     (180.0 + _MAX_ANGLE_DEG) * _D2R],     # 5pi/4
)
# fmt: on

# Hand PCA limits (from trained PCA decomposition of Allegro hand workspace)
HAND_PCA_MINS: List[float] = [0.2475, -0.3286, -0.7238, -0.0192, -0.5532]
HAND_PCA_MAXS: List[float] = [3.8336, 3.0025, 0.8977, 1.0243, 0.0629]

# PCA eigenvectors: 5 principal axes x 16 hand joints.
# Coefficients sampled within [PCA_MINS, PCA_MAXS] are multiplied by
# eigenvectors (transposed) to produce 16 joint angle targets.
# GlobalFabric targets joint angles, so the hand cell reads the eigenvectors from here.
# fmt: off
HAND_PCA_EIGENVECTORS: List[List[float]] = [
    [-3.8872e-02,  3.7917e-01,  4.4703e-01,  7.1016e-03,  2.1159e-03,
      3.2014e-01,  4.4660e-01,  5.2108e-02,  5.6869e-05,  2.9845e-01,
      3.8575e-01,  7.5774e-03, -1.4790e-02,  9.8163e-02,  4.3551e-02,
      3.1699e-01],
    [-5.1148e-02, -1.3007e-01,  5.7727e-02,  5.7914e-01,  1.0156e-02,
     -1.8469e-01,  5.3809e-02,  5.4888e-01,  1.3351e-04, -1.7747e-01,
      2.7809e-02,  4.8187e-01,  2.9753e-02,  2.6149e-02,  6.6994e-02,
      1.8117e-01],
    [-5.7137e-02, -3.4707e-01,  3.3365e-01, -1.8029e-01, -4.3560e-02,
     -4.7666e-01,  3.2517e-01, -1.5208e-01, -5.9691e-05, -4.5790e-01,
      3.6536e-01, -1.3916e-01,  2.3925e-03,  3.7238e-02, -1.0124e-01,
     -1.7442e-02],
    [ 2.2795e-02, -3.4090e-02,  3.4366e-02, -2.6531e-02,  2.3471e-02,
      4.6123e-02,  9.8059e-02, -1.2619e-03, -1.6452e-04, -1.3741e-02,
      1.3813e-01,  2.8677e-02,  2.2661e-01, -5.9911e-01,  7.0257e-01,
     -2.4525e-01],
    [-4.4911e-02, -4.7156e-01,  9.3124e-02,  2.3135e-01, -2.4607e-03,
      9.5564e-02,  1.2470e-01,  3.6613e-02,  1.3821e-04,  4.6072e-01,
      9.9315e-02, -8.1080e-02, -4.7617e-01, -2.7734e-01, -2.3989e-01,
     -3.1222e-01],
]
# fmt: on

# PCA offset: thumb abduction bias. The PCA was computed around a pose
# where thumb_joint_0 ≈ 1.57 rad. Without this offset the thumb stays flat.
# Format: list of (joint_index, value) pairs for sparse offset specification.
HAND_PCA_OFFSET: List[Tuple[int, float]] = [(12, 1.57)]  # thumb_joint_0

# =============================================================================
# FK Configuration
# =============================================================================

# FK body names (palm + 4 fingertips — all primary, no collision spheres)
FK_BODY_NAMES = {
    "primary": [
        "palm_link",
        "index_biotac_tip",
        "middle_biotac_tip",
        "ring_biotac_tip",
        "thumb_biotac_tip",
    ],
    "collision": [],
}
