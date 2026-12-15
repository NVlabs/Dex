"""The FMB vision and visuotactile students' tables.

Their policy reads the stereo pair, then the robot-side state: the noisy joint and FK
positions and the fabric position. The visuotactile student adds the Sharpa TacMap channels
between the images and the state: the deformation maps (in the yaml's ``ignore_keys`` like the
images) and the per-finger anchor positions (normalized). They train no critic and imitate the
family's teacher policy (``dextrah.envs.rizon_sharpa.insertion.obs_layouts``).
``tests/program/test_insertion_students.py`` pins both against their yamls.
"""

from dextrah.envs.observation_basis import FK_POINTS, JOINTS, TACTILE, camera_key
from dextrah.envs.rizon_sharpa.insertion.obs_layouts import RS_FMB_TEACHER
from dextrah.program.contract import image_port
from dextrah.program.obs_layout import ObsLayout, ObsPart, RoleObs

_FMB_STUDENT_STATE = (
    ObsPart("joint_pos_noisy", 29, basis=(JOINTS,)),
    ObsPart("arm_0_fk_pos_noisy", 18, basis=(FK_POINTS,)),
    ObsPart("fabric_q", 29, basis=(JOINTS,)),
)

_FMB_STEREO = (
    ObsPart(image_port("left"), None, kind="vision", basis=(camera_key("left"),)),
    ObsPart(image_port("right"), None, kind="vision", basis=(camera_key("right"),)),
)

_FMB_VISION_STUDENT_POLICY = ObsLayout(
    "rs_fmb_vision_student_policy", (*_FMB_STEREO, *_FMB_STUDENT_STATE)
)

_FMB_VISUOTACTILE_STUDENT_POLICY = ObsLayout(
    "rs_fmb_visuotactile_student_policy",
    (
        *_FMB_STEREO,
        # (N, 5, H, W) and (N, 5, 3): shaped by the sensor and the finger count, not columns
        ObsPart("sharpa_tactile_deform", None, kind="tactile", basis=(TACTILE,)),
        ObsPart("sharpa_tactile_anchor_xyz", None, kind="tactile", basis=(TACTILE,)),
        *_FMB_STUDENT_STATE,
    ),
)

_FMB_TEACHER_POLICY = RS_FMB_TEACHER.roles["policy"]

RS_FMB_VISION_STUDENT = RoleObs(policy=_FMB_VISION_STUDENT_POLICY, teacher=_FMB_TEACHER_POLICY)
RS_FMB_VISUOTACTILE_STUDENT = RoleObs(
    policy=_FMB_VISUOTACTILE_STUDENT_POLICY, teacher=_FMB_TEACHER_POLICY
)
