"""Droid lift layouts after removing annealed-zero velocity columns.

The 62-column policy and 99-column critic keep the live finger forces.
The stereo policy has 52 state columns.
"""

from dextrah.envs.observation_basis import (
    ACTION,
    CONTACTS,
    FK_POINTS,
    JOINTS,
    camera_key,
)
from dextrah.program.obs_layout import ACTION_DIM, ObsLayout, ObsPart, RoleObs

# ACTION_DIM resolves to 7 in pose mode: create_action_layout(profile).total_dim

_TEACHER_POLICY = ObsLayout(
    "droid_lift_teacher_policy",
    (
        ObsPart("joint_pos_noisy", 8, basis=(JOINTS,)),
        ObsPart("arm_0_fk_pos_noisy", 9, basis=(FK_POINTS,)),
        ObsPart("object_state_noisy", 7),
        ObsPart("object_goal", 3),
        ObsPart("3pt_hand2object", 3, basis=(FK_POINTS,)),
        ObsPart("last_actions", ACTION_DIM, basis=(JOINTS, ACTION)),
        ObsPart("fabric_q", 8, basis=(JOINTS,)),
        ObsPart(
            "nominal_delta_noisy",
            17,
            basis=(JOINTS, FK_POINTS),
        ),
    ),
)

_CRITIC = ObsLayout(
    "droid_lift_critic",
    (
        ObsPart("proprio", 34, basis=(JOINTS, FK_POINTS)),
        ObsPart("hand_forces", 6, basis=(CONTACTS,)),
        ObsPart("measured_joint_torque", 8),
        ObsPart("object_state", 13),
        ObsPart("object_goal", 3),
        ObsPart("3pt_hand2object", 3, basis=(FK_POINTS,)),
        ObsPart("last_actions", ACTION_DIM, basis=(JOINTS, ACTION)),
        ObsPart("fabric_q", 8, basis=(JOINTS,)),
        ObsPart(
            "proprio_nominal_delta",
            17,
            basis=(JOINTS, FK_POINTS),
        ),
    ),
)

DROID_LIFT_TEACHER = RoleObs(policy=_TEACHER_POLICY, critic=_CRITIC)

_STUDENT_POLICY = ObsLayout(
    "droid_lift_student_policy",
    (
        ObsPart("img_left", None, kind="vision", basis=(camera_key("left"),)),
        ObsPart("img_right", None, kind="vision", basis=(camera_key("right"),)),
        ObsPart("joint_pos_noisy", 8, basis=(JOINTS,)),
        ObsPart("arm_0_fk_pos_noisy", 9, basis=(FK_POINTS,)),
        ObsPart("object_goal", 3),
        ObsPart("last_actions", ACTION_DIM, basis=(JOINTS, ACTION)),
        ObsPart("fabric_q", 8, basis=(JOINTS,)),
        ObsPart(
            "nominal_delta_noisy",
            17,
            basis=(JOINTS, FK_POINTS),
        ),
    ),
)

# The stereo student keeps the teacher's critic, and its `teacher` role is the teacher's policy
# input, for DAgger.
DROID_LIFT_STUDENT = RoleObs(policy=_STUDENT_POLICY, critic=_CRITIC, teacher=_TEACHER_POLICY)
