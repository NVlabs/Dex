"""Rizon-Sharpa lift observation layouts, channel by channel.

The widths follow from the robot: 29 joints (7 arm + 22 hand), 6 primary FK bodies
(5 fingertips + palm) and the 29-D pose+synergy action, the robot's only action mode, so
``last_actions`` is a fixed width. The policy reads the noisy joint and FK positions and the
fabric position: the noisy velocities and the fabric velocity and acceleration are zero under
the observation annealing coefficient (0, 0) every program task states, so no table carries
them. The critic reads the clean proprioception, velocities included.

The students' policy is the images, then the teacher's state channels minus the object state
and the hand-to-object distances, under the teacher's names, so DAgger surgery seeds each from
the teacher's normalizer. ``rs_lift_student`` derives a student's table from its
declared camera rig (``contract.LIFT_DISTILL_RIGS``): one image per stream in the rig's order,
so the stereo student sees the fixed pair (``img_left``, ``img_right``), the left + wrist student
the left eye and the hand-mounted camera (``img_left``, ``img_wrist``).
Both use the same state and critic channels and imitate the teacher's policy channels.
``tests/program/test_rs_lift_students.py`` pins the students;
``tests/program/test_rs_lift_layouts.py`` pins the tables and checkpoint contracts.
"""

from functools import cache

from dextrah.envs.observation_basis import (
    ACTION,
    FK_POINTS,
    JOINTS,
    camera_key,
)
from dextrah.program.contract import LIFT_DISTILL_RIGS, image_port
from dextrah.program.obs_layout import ObsLayout, ObsPart, RoleObs

_TEACHER_POLICY = ObsLayout(
    "rs_lift_teacher_policy",
    (
        ObsPart("joint_pos_noisy", 29, basis=(JOINTS,)),
        ObsPart("arm_0_fk_pos_noisy", 18, basis=(FK_POINTS,)),
        ObsPart("object_state_noisy", 7),
        ObsPart("object_goal", 3),
        ObsPart("hand2object", 6, basis=(FK_POINTS,)),  # one distance per primary FK body
        ObsPart("last_actions", 29, basis=(JOINTS, ACTION)),
        ObsPart("fabric_q", 29, basis=(JOINTS,)),
        # joint delta 29 + fk delta 18
        ObsPart(
            "nominal_delta_noisy",
            47,
            basis=(JOINTS, FK_POINTS),
        ),
    ),
)

_CRITIC = ObsLayout(
    "rs_lift_critic",
    (
        ObsPart("proprio", 94, basis=(JOINTS, FK_POINTS)),  # q 29 + qd 29 + fk pos 18 + fk vel 18
        ObsPart("measured_joint_torque", 29),
        ObsPart("object_state", 13),
        ObsPart("object_goal", 3),
        ObsPart("hand2object", 6, basis=(FK_POINTS,)),
        ObsPart("last_actions", 29, basis=(JOINTS, ACTION)),
        ObsPart("fabric_q", 29, basis=(JOINTS,)),
        ObsPart("nominal_delta", 47, basis=(JOINTS, FK_POINTS)),
    ),
)

RS_LIFT_TEACHER = RoleObs(policy=_TEACHER_POLICY, critic=_CRITIC)

# The students' state channels, after the images.
_STUDENT_STATE = (
    ObsPart("joint_pos_noisy", 29, basis=(JOINTS,)),
    ObsPart("arm_0_fk_pos_noisy", 18, basis=(FK_POINTS,)),
    ObsPart("object_goal", 3),
    ObsPart("last_actions", 29, basis=(JOINTS, ACTION)),
    ObsPart("fabric_q", 29, basis=(JOINTS,)),
    ObsPart(
        "nominal_delta_noisy",
        47,
        basis=(JOINTS, FK_POINTS),
    ),
)

_STUDENT_CRITIC = ObsLayout(
    "rs_lift_student_critic",
    (
        ObsPart("proprio", 94, basis=(JOINTS, FK_POINTS)),
        ObsPart("measured_joint_torque", 29),
        ObsPart("object_state", 13),
        ObsPart("object_goal", 3),
        ObsPart("6pt_hand2object", 6, basis=(FK_POINTS,)),
        ObsPart("last_actions", 29, basis=(JOINTS, ACTION)),
        ObsPart("fabric_q", 29, basis=(JOINTS,)),
        ObsPart(
            "proprio_nominal_delta",
            47,
            basis=(JOINTS, FK_POINTS),
        ),
    ),
)

# A rig's policy layout is named for its graph (``LIFT_DISTILL_RIGS``):
# ``lift_distill<tag>`` -> ``rs_lift_student<tag>_policy``, the stereo pair's tag is empty.


@cache
def rs_lift_student(streams: tuple[str, ...]) -> RoleObs:
    """The RGB lift student's table for a declared camera rig: each stream's image in the
    rig's declaration order, then the state channels; the critic and the ``teacher`` role
    (the teacher's policy input, for DAgger) are shared by every rig. Cached: a rig's table
    is one object, as a module constant would be.

    Raises:
        ValueError: ``streams`` is no declared rig.
    """
    if streams not in LIFT_DISTILL_RIGS:
        raise ValueError(
            f"the lift vision student's cameras {list(streams)} are no declared rig; the "
            f"declared rigs are {[list(rig) for rig in LIFT_DISTILL_RIGS]}"
        )
    tag = LIFT_DISTILL_RIGS[streams].removeprefix("lift_distill")
    images = tuple(
        ObsPart(image_port(stream), None, kind="vision", basis=(camera_key(stream),))
        for stream in streams
    )
    policy = ObsLayout(f"rs_lift_student{tag}_policy", (*images, *_STUDENT_STATE))
    return RoleObs(policy=policy, critic=_STUDENT_CRITIC, teacher=_TEACHER_POLICY)
