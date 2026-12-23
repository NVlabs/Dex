"""Rizon-Sharpa clutter-lift observation layouts, channel by channel.

The state teacher reads the lift teacher's channels with every object's state, target first,
in place of the one object's; the object-state channels' width follows the object count. The
foveated policy reads the vision tokens, the instruction's code and its gaze in place of the
objects' states and the goal, beside the teacher's critic with the gaze added. The
fixed-camera policy reads the foveated policy's channels without a gaze, beside the teacher's
critic. With touch either policy reads the hand's TacMap maps after its channels.
"""

from functools import cache

from dextrah.envs.observation_basis import ACTION, FK_POINTS, JOINTS, TACTILE
from dextrah.nodes.clutter import clutter_state_width
from dextrah.nodes.language import INSTRUCTION_CODE_BITS
from dextrah.program.obs_layout import ObsLayout, ObsPart, RoleObs

LAYOUT_NUM_OBJECTS = 5
"""The object count the unsuffixed layout names stand for."""


def _layout_tag(num_objects: int) -> str:
    """The part of a layout's display name that tells its object count apart: the
    object-state channels' width follows the count."""
    return "" if num_objects == LAYOUT_NUM_OBJECTS else f"_{num_objects}obj"


@cache
def rs_clutter_teacher(num_objects: int) -> RoleObs:
    """The state teacher's role layouts for ``num_objects`` objects per env. Cached: a
    count's table is one object, as a module constant would be."""
    states = clutter_state_width(num_objects)
    tag = _layout_tag(num_objects)
    policy = ObsLayout(
        f"rs_clutter_teacher{tag}_policy",
        (
            ObsPart("joint_pos_noisy", 29, basis=(JOINTS,)),
            ObsPart("arm_0_fk_pos_noisy", 18, basis=(FK_POINTS,)),
            ObsPart("clutter_object_states_noisy", states),
            ObsPart("object_goal", 3),
            ObsPart("hand2object", 6, basis=(FK_POINTS,)),  # one distance per primary FK body
            ObsPart("last_actions", 29, basis=(JOINTS, ACTION)),
            ObsPart("fabric_q", 29, basis=(JOINTS,)),
            # joint delta 29 + fk delta 18
            ObsPart("nominal_delta_noisy", 47, basis=(JOINTS, FK_POINTS)),
        ),
    )
    critic = ObsLayout(
        f"rs_clutter{tag}_critic",
        (
            # q 29 + qd 29 + fk pos 18 + fk vel 18
            ObsPart("proprio", 94, basis=(JOINTS, FK_POINTS)),
            ObsPart("measured_joint_torque", 29),
            ObsPart("clutter_object_states", states),
            ObsPart("object_goal", 3),
            ObsPart("hand2object", 6, basis=(FK_POINTS,)),
            ObsPart("last_actions", 29, basis=(JOINTS, ACTION)),
            ObsPart("fabric_q", 29, basis=(JOINTS,)),
            ObsPart("nominal_delta", 47, basis=(JOINTS, FK_POINTS)),
        ),
    )
    return RoleObs(policy=policy, critic=critic)


@cache
def rs_foveated_clutter_student(num_objects: int) -> RoleObs:
    """The foveated policy's role layouts for ``num_objects`` objects per env: the policy's
    channels do not follow the count, the critic's object states do."""
    teacher = rs_clutter_teacher(num_objects)
    policy = ObsLayout(
        "rs_foveated_clutter_policy",
        (
            ObsPart("vision_tokens", None, kind="vision"),
            ObsPart("instruction_code", INSTRUCTION_CODE_BITS),
            ObsPart("joint_pos_noisy", 29, basis=(JOINTS,)),
            ObsPart("arm_0_fk_pos_noisy", 18, basis=(FK_POINTS,)),
            ObsPart("gaze_state", 4),
            ObsPart("last_actions", 29, basis=(JOINTS, ACTION)),
            ObsPart("fabric_q", 29, basis=(JOINTS,)),
            ObsPart("nominal_delta_noisy", 47, basis=(JOINTS, FK_POINTS)),
        ),
    )
    critic = ObsLayout(
        f"rs_foveated_clutter{_layout_tag(num_objects)}_critic",
        (*teacher.roles["critic"].parts, ObsPart("gaze_state", 4)),
    )
    return RoleObs(policy=policy, critic=critic)


def _with_touch(policy_name: str, camera: RoleObs) -> RoleObs:
    """A camera policy's role layouts with touch: the hand's TacMap maps and where each
    finger's map is, after the camera policy's channels; the critic is the camera task's."""
    policy = ObsLayout(
        policy_name,
        (
            *camera.roles["policy"].parts,
            ObsPart("sharpa_tactile_deform", None, kind="tactile", basis=(TACTILE,)),
            ObsPart("sharpa_tactile_anchor_xyz", None, kind="tactile", basis=(TACTILE,)),
        ),
    )
    return RoleObs(policy=policy, critic=camera.roles["critic"])


@cache
def rs_tactile_foveated_clutter_student(num_objects: int) -> RoleObs:
    """The foveated policy's role layouts with touch."""
    return _with_touch(
        "rs_tactile_foveated_clutter_policy", rs_foveated_clutter_student(num_objects)
    )


@cache
def rs_tactile_fixed_camera_clutter_student(num_objects: int) -> RoleObs:
    """The fixed-camera policy's role layouts with touch."""
    return _with_touch(
        "rs_tactile_fixed_camera_clutter_policy", rs_fixed_camera_clutter_student(num_objects)
    )


@cache
def rs_fixed_camera_clutter_student(num_objects: int) -> RoleObs:
    """The fixed-camera policy's role layouts for ``num_objects`` objects per env: the
    foveated policy's channels without the gaze, beside the teacher's critic."""
    foveated = rs_foveated_clutter_student(num_objects).roles["policy"]
    policy = ObsLayout(
        "rs_fixed_camera_clutter_policy",
        tuple(part for part in foveated.parts if part.name != "gaze_state"),
    )
    return RoleObs(policy=policy, critic=rs_clutter_teacher(num_objects).roles["critic"])
