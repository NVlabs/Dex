"""Kuka Allegro reposing policy and critic observation layouts."""

from dextrah.envs.observation_basis import ACTION, CONTACTS, FK_POINTS, JOINTS
from dextrah.program.obs_layout import ACTION_DIM, ObsLayout, ObsPart, RoleObs

_KA_POLICY = ObsLayout(
    "ka_reposing_teacher_policy",
    (
        ObsPart("joint_pos_noisy", 23, basis=(JOINTS,)),
        ObsPart("arm_0_fk_pos_noisy", 15, basis=(FK_POINTS,)),
        ObsPart("object_pos_noisy", 3),
        ObsPart("object_rot_noisy", 4),
        ObsPart("object_goal", 3),
        ObsPart("multi_object_idx_onehot", 1),
        ObsPart("object_scale", 1),
        ObsPart("last_actions", ACTION_DIM, basis=(JOINTS, ACTION)),
        ObsPart("fabric_q", 23, basis=(JOINTS,)),
        ObsPart("contact_forces_obs", 15, basis=(CONTACTS,)),
        ObsPart("object_goal_quat", 4),
        ObsPart("pc_obs", 192),  # 64 points x 3
    ),
)

_KA_CRITIC = ObsLayout(
    "ka_reposing_teacher_critic",
    (
        ObsPart("proprio", 76, basis=(JOINTS, FK_POINTS)),
        ObsPart("object_state", 13),
        ObsPart("object_goal", 3),
        ObsPart("multi_object_idx_onehot", 1),
        ObsPart("object_scale", 1),
        ObsPart("last_actions", ACTION_DIM, basis=(JOINTS, ACTION)),
        ObsPart("fabric_q", 23, basis=(JOINTS,)),
        ObsPart("measured_joint_torque", 23),
        ObsPart("contact_forces_obs", 15, basis=(CONTACTS,)),
        ObsPart("object_goal_quat", 4),
        ObsPart("pc_obs", 192),
    ),
)

KA_REPOSING_TEACHER = RoleObs(policy=_KA_POLICY, critic=_KA_CRITIC)
