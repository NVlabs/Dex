"""Kuka-Allegro lift observation tables, channel by channel.

The widths follow from the robot: 23 joints (7 arm + 16 hand), 5 primary FK bodies (4
fingertips + palm), and the action width of the task's mode (``ACTION_DIM``: pose_pca 11,
cspace 23). The policy reads the noisy joint and FK positions and the fabric position: the
noisy velocities and the fabric velocity and acceleration are zero under the observation
annealing coefficient (0, 0) every program task states, so no table carries them. The critic
reads the clean proprioception, velocities included.

Three DAgger students share the student critic and take the teacher's policy channels as
their ``teacher`` role: the stereo RGB student, the state student
(``src/dextrah/envs/kuka_allegro/lift/agents/dex_rl_dagger_state_cfg.yaml``) and the mono
depth student (the depth image in place of the stereo pair).
``tests/program/test_task_kuka_allegro_lift.py`` pins the tables.
"""

from dextrah.envs.observation_basis import (
    ACTION,
    FK_POINTS,
    JOINTS,
    camera_key,
)
from dextrah.program.contract import depth_port, image_port
from dextrah.program.obs_layout import ACTION_DIM, ObsLayout, ObsPart, RoleObs

_TEACHER_POLICY = ObsLayout(
    "ka_lift_teacher_policy",
    (
        ObsPart("joint_pos_noisy", 23, basis=(JOINTS,)),
        ObsPart("arm_0_fk_pos_noisy", 15, basis=(FK_POINTS,)),
        ObsPart("object_state_noisy", 7),
        ObsPart("object_goal", 3),
        ObsPart("hand2object", 5, basis=(FK_POINTS,)),
        ObsPart("last_actions", ACTION_DIM, basis=(JOINTS, ACTION)),
        ObsPart("fabric_q", 23, basis=(JOINTS,)),
        ObsPart(
            "nominal_delta_noisy",
            38,
            basis=(JOINTS, FK_POINTS),
        ),
    ),
)

_CRITIC = ObsLayout(
    "ka_lift_critic",
    (
        ObsPart("proprio", 76, basis=(JOINTS, FK_POINTS)),
        ObsPart("measured_joint_torque", 23),
        ObsPart("object_state", 13),
        ObsPart("object_goal", 3),
        ObsPart("hand2object", 5, basis=(FK_POINTS,)),
        ObsPart("last_actions", ACTION_DIM, basis=(JOINTS, ACTION)),
        ObsPart("fabric_q", 23, basis=(JOINTS,)),
        ObsPart("nominal_delta", 38, basis=(JOINTS, FK_POINTS)),
    ),
)

KA_LIFT_TEACHER = RoleObs(policy=_TEACHER_POLICY, critic=_CRITIC)

_STUDENT_POLICY = ObsLayout(
    "ka_lift_student_policy",
    (
        ObsPart(image_port("left"), None, kind="vision", basis=(camera_key("left"),)),
        ObsPart(image_port("right"), None, kind="vision", basis=(camera_key("right"),)),
        ObsPart("joint_pos_noisy", 23, basis=(JOINTS,)),
        ObsPart("arm_0_fk_pos_noisy", 15, basis=(FK_POINTS,)),
        ObsPart("object_goal", 3),
        ObsPart("last_actions", ACTION_DIM, basis=(JOINTS, ACTION)),
        ObsPart("fabric_q", 23, basis=(JOINTS,)),
        ObsPart(
            "nominal_delta_noisy",
            38,
            basis=(JOINTS, FK_POINTS),
        ),
    ),
)

_STUDENT_CRITIC = ObsLayout(
    "ka_lift_student_critic",
    (
        ObsPart("proprio", 76, basis=(JOINTS, FK_POINTS)),
        ObsPart("measured_joint_torque", 23),
        ObsPart("object_state", 13),
        ObsPart("object_goal", 3),
        ObsPart("5pt_hand2object", 5, basis=(FK_POINTS,)),
        ObsPart("last_actions", ACTION_DIM, basis=(JOINTS, ACTION)),
        ObsPart("fabric_q", 23, basis=(JOINTS,)),
        ObsPart(
            "proprio_nominal_delta",
            38,
            basis=(JOINTS, FK_POINTS),
        ),
    ),
)

# the student's `teacher` role is the teacher's policy input, for DAgger
KA_LIFT_STUDENT = RoleObs(policy=_STUDENT_POLICY, critic=_STUDENT_CRITIC, teacher=_TEACHER_POLICY)

# The state student reads the teacher's policy channels under their names, so DAgger surgery
# seeds every channel's normalizer from the teacher's.
_STATE_STUDENT_POLICY = ObsLayout("ka_lift_state_student_policy", _TEACHER_POLICY.parts)

KA_LIFT_STATE_STUDENT = RoleObs(
    policy=_STATE_STUDENT_POLICY, critic=_STUDENT_CRITIC, teacher=_TEACHER_POLICY
)

# One depth image (the camera's shape, (1, H, W) meters) and the stereo student's state
# channels.
_DEPTH_STUDENT_POLICY = ObsLayout(
    "ka_lift_depth_student_policy",
    (
        ObsPart(depth_port("left"), None, kind="vision", basis=(camera_key("left"),)),
        ObsPart("joint_pos_noisy", 23, basis=(JOINTS,)),
        ObsPart("arm_0_fk_pos_noisy", 15, basis=(FK_POINTS,)),
        ObsPart("object_goal", 3),
        ObsPart("last_actions", ACTION_DIM, basis=(JOINTS, ACTION)),
        ObsPart("fabric_q", 23, basis=(JOINTS,)),
        ObsPart(
            "nominal_delta_noisy",
            38,
            basis=(JOINTS, FK_POINTS),
        ),
    ),
)

KA_LIFT_DEPTH_STUDENT = RoleObs(
    policy=_DEPTH_STUDENT_POLICY, critic=_STUDENT_CRITIC, teacher=_TEACHER_POLICY
)
