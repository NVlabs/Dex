"""Kuka-Allegro FMB peg-insertion observation tables, channel by channel.

The task is cspace only (``ACTION_DIM`` 23). The widths follow from the robot: 23 joints,
5 primary FK bodies, 5 contact fingers. The policy reads the noisy joint and FK positions and
the fabric position: the noisy velocities and the fabric velocity and acceleration are zero
under the observation annealing coefficient (0, 0) every program task states, so no table
carries them. The critic reads the clean proprioception, velocities included.

The BC student trains no critic: its ``teacher`` role is the trained reposing teacher's
input (``dextrah.envs.kuka_allegro.cspace_reposing.obs_layouts``), with the same trimmed
channels. ``tests/program/test_task_insertion.py`` pins the tables.
"""

from dextrah.envs.kuka_allegro.cspace_reposing.obs_layouts import (
    KA_REPOSING_TEACHER,
)
from dextrah.envs.observation_basis import (
    ACTION,
    CONTACTS,
    FK_POINTS,
    JOINTS,
    camera_key,
)
from dextrah.program.obs_layout import ACTION_DIM, ObsLayout, ObsPart, RoleObs

_FMB_POLICY = ObsLayout(
    "ka_fmb_teacher_policy",
    (
        ObsPart("joint_pos_noisy", 23, basis=(JOINTS,)),
        ObsPart("arm_0_fk_pos_noisy", 15, basis=(FK_POINTS,)),
        ObsPart("object_goal", 3),
        ObsPart("last_actions", ACTION_DIM, basis=(JOINTS, ACTION)),
        ObsPart("fabric_q", 23, basis=(JOINTS,)),
        ObsPart("contact_forces_obs", 15, basis=(CONTACTS,)),
        ObsPart("object_goal_quat", 4),
        ObsPart("pc_obs", 192),  # 64 points x 3
        ObsPart("board_pose", 7),
        ObsPart("object_target_contact_force", 3),
    ),
)

_FMB_CRITIC = ObsLayout(
    "ka_fmb_teacher_critic",
    (
        ObsPart("proprio", 76, basis=(JOINTS, FK_POINTS)),
        ObsPart("measured_joint_torque", 23),
        ObsPart("object_state", 13),
        ObsPart("object_goal", 3),
        ObsPart("object_goal_quat", 4),
        ObsPart("last_actions", ACTION_DIM, basis=(JOINTS, ACTION)),
        ObsPart("fabric_q", 23, basis=(JOINTS,)),
        ObsPart(
            "proprio_nominal_delta",
            38,
            basis=(JOINTS, FK_POINTS),
        ),
        ObsPart("contact_forces_obs", 15, basis=(CONTACTS,)),
        ObsPart("board_pose", 7),
        ObsPart("object_target_contact_force", 3),
    ),
)

KA_FMB_TEACHER = RoleObs(policy=_FMB_POLICY, critic=_FMB_CRITIC)

KA_FMB_BC = RoleObs(policy=_FMB_POLICY, teacher=KA_REPOSING_TEACHER.roles["policy"])

# The stereo student sees only what the robot can measure, the stereo pair and noisy robot
# state; the teacher it imitates reads the task policy observation.
KA_FMB_VISION_STUDENT = RoleObs(
    policy=ObsLayout(
        "ka_fmb_vision_student_policy",
        (
            ObsPart("img_left", None, kind="vision", basis=(camera_key("left"),)),
            ObsPart("img_right", None, kind="vision", basis=(camera_key("right"),)),
            ObsPart("joint_pos_noisy", 23, basis=(JOINTS,)),
            ObsPart("arm_0_fk_pos_noisy", 15, basis=(FK_POINTS,)),
            ObsPart("fabric_q", 23, basis=(JOINTS,)),
        ),
    ),
    teacher=_FMB_POLICY,
)
