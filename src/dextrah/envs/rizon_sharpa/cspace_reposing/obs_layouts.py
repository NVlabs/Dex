"""Rizon Sharpa reposing policy and critic observation layouts."""

from dextrah.envs.observation_basis import ACTION, CONTACTS, FK_POINTS, JOINTS
from dextrah.program.obs_layout import ObsLayout, ObsPart, RoleObs

_RS_POLICY = ObsLayout(
    "rs_reposing_teacher_policy",
    (
        ObsPart("joint_pos_noisy", 29, basis=(JOINTS,)),
        ObsPart("arm_0_fk_pos_noisy", 18, basis=(FK_POINTS,)),
        ObsPart("object_pos_noisy", 3),
        ObsPart("object_rot_noisy", 4),
        ObsPart("object_goal", 3),
        ObsPart("multi_object_idx_onehot", 1),
        ObsPart("object_scale", 1),
        ObsPart("last_actions", 29, basis=(JOINTS, ACTION)),
        ObsPart("fabric_q", 29, basis=(JOINTS,)),
        ObsPart("contact_forces_obs", 15, basis=(CONTACTS,)),
        ObsPart("contact_force_palm", 3, basis=(CONTACTS,)),
        ObsPart("object_goal_quat", 4),
        ObsPart("pc_obs", 192),  # 64 points x 3
    ),
)

_RS_CRITIC = ObsLayout(
    "rs_reposing_teacher_critic",
    (
        ObsPart("proprio", 94, basis=(JOINTS, FK_POINTS)),
        ObsPart("object_state", 13),
        ObsPart("object_goal", 3),
        ObsPart("multi_object_idx_onehot", 1),
        ObsPart("object_scale", 1),
        ObsPart("last_actions", 29, basis=(JOINTS, ACTION)),
        ObsPart("fabric_q", 29, basis=(JOINTS,)),
        ObsPart("measured_joint_torque", 29),
        ObsPart("contact_forces_obs", 15, basis=(CONTACTS,)),
        ObsPart("contact_force_palm", 3, basis=(CONTACTS,)),
        ObsPart("object_goal_quat", 4),
        ObsPart("pc_obs", 192),
    ),
)

RS_REPOSING_TEACHER = RoleObs(policy=_RS_POLICY, critic=_RS_CRITIC)
