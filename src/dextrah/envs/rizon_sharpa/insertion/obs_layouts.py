"""The Rizon-Sharpa insertion tables every task of the family trains on (FMB and the five
post-training flavours), channel by channel.

The widths follow from the robot: 29 joints, 6 primary FK bodies, 5 contact fingers and the
palm. The policy reads the noisy joint and FK positions and the fabric position: the noisy
velocities and the fabric velocity and acceleration are zero under the observation annealing
coefficient (0, 0) every program task states, so no table carries them. The critic reads the
clean proprioception, velocities included.

The BC student trains no critic: its ``teacher`` role is the trained reposing teacher's
input (``dextrah.envs.rizon_sharpa.cspace_reposing.obs_layouts``), with the same trimmed
channels. ``tests/program/test_task_insertion.py`` pins the tables.
"""

from dextrah.envs.observation_basis import ACTION, CONTACTS, FK_POINTS, JOINTS
from dextrah.envs.rizon_sharpa.cspace_reposing.obs_layouts import (
    RS_REPOSING_TEACHER,
)
from dextrah.program.obs_layout import ObsLayout, ObsPart, RoleObs

_FMB_POLICY = ObsLayout(
    "rs_fmb_teacher_policy",
    (
        ObsPart("joint_pos_noisy", 29, basis=(JOINTS,)),
        ObsPart("arm_0_fk_pos_noisy", 18, basis=(FK_POINTS,)),
        ObsPart("object_goal", 3),
        ObsPart("last_actions", 29, basis=(JOINTS, ACTION)),
        ObsPart("fabric_q", 29, basis=(JOINTS,)),
        ObsPart("object_goal_quat", 4),
        ObsPart("pc_obs", 192),  # 64 points x 3
        ObsPart("board_pose", 7),
        ObsPart("object_target_contact_force", 3),
        ObsPart("contact_forces_obs", 15, basis=(CONTACTS,)),
        ObsPart("contact_force_palm", 3, basis=(CONTACTS,)),
    ),
)

_FMB_CRITIC = ObsLayout(
    "rs_fmb_teacher_critic",
    (
        ObsPart("proprio", 94, basis=(JOINTS, FK_POINTS)),
        ObsPart("measured_joint_torque", 29),
        ObsPart("object_state", 13),
        ObsPart("object_goal", 3),
        ObsPart("multi_object_idx_onehot", 1),
        ObsPart("object_scale", 1),
        ObsPart("last_actions", 29, basis=(JOINTS, ACTION)),
        ObsPart("fabric_q", 29, basis=(JOINTS,)),
        ObsPart("object_goal_quat", 4),
        ObsPart("pc_obs", 192),
        ObsPart("board_pose", 7),
        ObsPart("object_target_contact_force", 3),
        ObsPart("contact_forces_obs", 15, basis=(CONTACTS,)),
        ObsPart("contact_force_palm", 3, basis=(CONTACTS,)),
    ),
)

RS_FMB_TEACHER = RoleObs(policy=_FMB_POLICY, critic=_FMB_CRITIC)

RS_FMB_BC = RoleObs(policy=_FMB_POLICY, teacher=RS_REPOSING_TEACHER.roles["policy"])
