"""Rizon4s + Sharpa robot constants.

Single-arm robot with Flexiv Rizon 4s arm and Sharpa hand.
"""

import math

from dextrah.robots import sharpa_hand

# The generated USD preserves distal and elastomer bodies independently.
RIZON_FINGER_BODIES: dict[str, str] = {
    "palm": "right_hand_C_MC",
    "index": "right_index_(DP|elastomer)",
    "middle": "right_middle_(DP|elastomer)",
    "pinky": "right_pinky_(DP|elastomer)",
    "ring": "right_ring_(DP|elastomer)",
    "thumb": "right_thumb_(DP|elastomer)",
}
# The palm force is observed separately from the five-finger flat contact vector.
RIZON_FINGER_ORDER = ("index", "middle", "pinky", "ring", "thumb")

# =============================================================================
# Joint Configuration
# =============================================================================

NUM_ARM_JOINTS = 7  # Flexiv Rizon 4s
NUM_HAND_JOINTS = sharpa_hand.NUM_JOINTS
NUM_JOINTS = NUM_ARM_JOINTS + NUM_HAND_JOINTS  # 29

# Public joint order: the URDF's DFS order. The USD parser orders the hand joints
# differently; the profile maps them by name (RobotProfile.get_kinematics).
ARM_JOINT_NAMES: list[str] = [
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
    "joint7",
]

HAND_JOINT_NAMES: list[str] = [
    "right_thumb_CMC_FE",
    "right_thumb_CMC_AA",
    "right_thumb_MCP_FE",
    "right_thumb_MCP_AA",
    "right_thumb_IP",
    "right_index_MCP_FE",
    "right_index_MCP_AA",
    "right_index_PIP",
    "right_index_DIP",
    "right_middle_MCP_FE",
    "right_middle_MCP_AA",
    "right_middle_PIP",
    "right_middle_DIP",
    "right_ring_MCP_FE",
    "right_ring_MCP_AA",
    "right_ring_PIP",
    "right_ring_DIP",
    "right_pinky_CMC",
    "right_pinky_MCP_FE",
    "right_pinky_MCP_AA",
    "right_pinky_PIP",
    "right_pinky_DIP",
]

JOINT_NAMES: list[str] = ARM_JOINT_NAMES + HAND_JOINT_NAMES

# =============================================================================
# Joint Limits
# =============================================================================
# Joint position limits come from the USD via profile.joint_position_limits.
# No hand-typed duplicates here — the USD is the single source of truth.

# =============================================================================
# Nominal Configurations
# =============================================================================

SHARPA_OPEN: list[float] = [
    1.5700,
    -0.3489,
    0.0000,
    0.0000,
    0.0000,
    0.0000,
    0.0000,
    0.0000,
    0.0000,
    0.0000,
    0.0000,
    0.0000,
    0.0000,
    0.0000,
    0.0000,
    0.0000,
    0.0000,
    0.0000,
    0.0000,
    0.0000,
    0.0000,
    0.0000,
]

SHARPA_CLOSED: list[float] = list(sharpa_hand.CLOSED_POSITION)

# Nominal control state: the arm home the deployment stack commands on the
# physical robot, plus an open hand, so training spawns where the real robot
# starts rather than from a separately maintained pose.
#
# The hand is carried well above the table here. Episodes spawn from this pose
# with up to +/-0.35 rad of per-joint ADR noise while the table is randomized
# +/-5 cm in z, so it has to clear the highest table draw by more than that
# noise can swing the wrist. A pose staged at the tabletop instead puts an arm
# or palm link under it on a large fraction of resets, and a link below the
# tabletop cannot recover: the fabric's environment collision term operates on
# closed meshes and pushes it further down.
#
# The reposing and FMB envs reset here too, and their bootstrap checkpoint was
# trained against this pose: it points the palm down/forward over the table, and
# a vertical arm config would leave that policy in a state-space region it never
# saw. Moving this pose invalidates that checkpoint.
HOME_POSITION: list[float] = [
    math.radians(-52.0),
    math.radians(-35.0),
    math.radians(96.0),
    math.radians(85.0),
    math.radians(56.0),
    math.radians(82.0),
    math.radians(55.0),
] + SHARPA_OPEN

# Finger-curl regularization reference: the open hand, so the penalty pulls
# fingers toward open rather than curled.
CURLED_Q: list[float] = list(SHARPA_OPEN)

# =============================================================================
# Hand Grasp Synergy
# =============================================================================

# Grasp synergy expressed through the pose_pca action machinery. The hand
# action is 22 per-joint residual offsets plus a final principal open->close
# coefficient t in [0, 1]. The fabric adapter expands
#   offset + coeffs @ eigenvectors
#     = SHARPA_OPEN + residuals + t * (SHARPA_CLOSED - SHARPA_OPEN)
# via identity basis rows for the residuals and the open->close travel as the
# last row. Not a statistical PCA — a hand-designed synergy basis.
HAND_RESIDUAL_LIMIT = sharpa_hand.RESIDUAL_LIMIT


HAND_PCA_EIGENVECTORS: list[list[float]] = sharpa_hand.synergy_eigenvectors(SHARPA_OPEN)

# Residual offsets first, principal coefficient last.
HAND_PCA_MINS: list[float] = [-HAND_RESIDUAL_LIMIT] * NUM_HAND_JOINTS + [0.0]
HAND_PCA_MAXS: list[float] = [HAND_RESIDUAL_LIMIT] * NUM_HAND_JOINTS + [1.0]

# The open pose enters as the expansion offset (sparse (index, value) pairs).
HAND_PCA_OFFSET: list[tuple[int, float]] = [(i, v) for i, v in enumerate(SHARPA_OPEN) if v != 0.0]

# =============================================================================
# Palm Pose Limits
# =============================================================================

# Palm pose limits for pose control mode: [x, y, z, rz, ry, rx] (Euler ZYX),
# rotations ± 45° around the GRASP-READY palm orientation, in the euler_zyx
# convention of the r_palm_ctrl frame (fabrics-sim matrix_to_euler — the
# exact convention GlobalFabric consumes for palm pose targets).
#
# Centers are the palm orientation at HOME_POSITION, which is palm-down: the
# palm side (+z of r_palm_ctrl, the face the fingers close toward) points
# within 11° of straight down at the table. A zero action therefore holds the
# grasp-ready attitude the task wants, and the whole ±45° box stays palm-down,
# so every commandable orientation is usable for grasping from above.
#
# Identity rotation is NOT palm-down — it points the palm straight up — so
# centering on it puts the useful attitude at one box edge and leaves the
# policy clamped there. Values are FK(HOME_POSITION) of r_palm_ctrl in the
# euler_zyx convention above; the profile test pins them to that FK.
PALM_EULER_Z_CENTER = 59.8
PALM_EULER_Y_CENTER = -9.2
PALM_EULER_X_CENTER = -174.5
_MAX_ANGLE_DEG = 45.0
_D2R = math.pi / 180.0
PALM_POSE_LIMITS: tuple[list[float], list[float]] = (
    [
        0.1,
        # The fabric world's right wall stops the palm between y = -0.52 and
        # -0.575, depending on its yaw, so range beyond this is dead action
        # space. The hand's grasp centre sits 0.04 to 0.14 m toward +y of the
        # control point: at this bound it gets as far right of the base
        # (y = -0.46) as the left wall lets it go left, with the palm turned
        # some 10 degrees or more toward the right.
        -0.55,
        0.15,
        (PALM_EULER_Z_CENTER - _MAX_ANGLE_DEG) * _D2R,
        (PALM_EULER_Y_CENTER - _MAX_ANGLE_DEG) * _D2R,
        (PALM_EULER_X_CENTER - _MAX_ANGLE_DEG) * _D2R,
    ],
    [
        0.85,
        # The fabric world's left wall sits at y = 0.53 and the palm keeps a
        # ~10 cm collision standoff from it, so the palm cannot cross y = 0.43
        # whatever is commanded. Range beyond that is dead action space, where
        # many action values map to the same clamped pose.
        0.42,
        1.0,
        (PALM_EULER_Z_CENTER + _MAX_ANGLE_DEG) * _D2R,
        (PALM_EULER_Y_CENTER + _MAX_ANGLE_DEG) * _D2R,
        (PALM_EULER_X_CENTER + _MAX_ANGLE_DEG) * _D2R,
    ],
)

# =============================================================================
# FK Configuration
# =============================================================================

PALM_FK_BODY_NAME = "right_hand_C_MC"

PRIMARY_FK_BODY_NAMES: list[str] = [
    "right_thumb_fingertip",
    "right_index_fingertip",
    "right_middle_fingertip",
    "right_ring_fingertip",
    "right_pinky_fingertip",
    PALM_FK_BODY_NAME,
]

COLLISION_FK_BODY_NAMES: list[str] = [
    "right_thumb_PP",
    "right_index_PP",
    "right_middle_PP",
    "right_ring_PP",
    "right_pinky_PP",
    "right_index_MP",
    "right_middle_MP",
    "right_ring_MP",
    "right_pinky_MP",
]

FK_BODY_NAMES: dict[str, list[str]] = {
    "primary": list(PRIMARY_FK_BODY_NAMES),
    "collision": list(COLLISION_FK_BODY_NAMES),
}

# =============================================================================
# Asset Paths
# =============================================================================

# Resolved against fabrics-sim's models tree by profile.load_urdf().
URDF_DIR = "rizon4s_sharpa"
URDF_MODEL = "rizon4s_sharpa_spheres"
# The composed USD fabrics-sim's rizon4s_sharpa robot config also loads; the profile's
# joint limits and kinematics come from it.
USD_DIR = "rizon4s_sharpa"
USD_MODEL = "rizon4s_sharpa_fabric"
