"""The deployment export's process membership: which nodes run on the robot, which in the sim.

``validate_deployment`` derives each robot process's members as the backward closure from its
declared outputs, cut at its declared inputs, makes every node no robot process claims a member
of the sim complement except the training-only nodes (each stand-in's served node and every node
wired downstream of it, which no process runs), and refuses a plan in which one of them reads a
robot member's product its process does not declare; the export ships the validated regions.
For a plan without a stand-in the complement makes the processes a partition of the graph
whatever the closures are, so a plan whose policy closure lost a node still validates, with
that node in the sim.

``ROBOT_MEMBERS`` therefore states the nodes each robot process of every deployable case runs,
and each case's exported robot members must equal it; the sim's members are every other node of
the graph but the training-only ones (``TRAINED_ONLY_BY_CASE``). A negative case cuts one
visuotactile policy node out of its closure, which still
validates and still partitions the graph, and the stated members no longer match. A focused
regression pins the RS insertion students' position output without a retired teacher velocity.
"""

from __future__ import annotations

import copy
from itertools import chain
from typing import TYPE_CHECKING

import pytest

from dextrah.program.contract import PROCESS
from dextrah.program.deploy import export_deployment_plan, validate_deployment
from tests.program.test_program_deploy_schema import (
    DEPLOY_CASES,
    KA_LIFT,
    Head,
    _export,
)

if TYPE_CHECKING:
    from typing import Any

    from dextrah.program.deploy import ComplementProcess, Process

STUDENTS = (
    "Dextrah-RizonSharpa-Cspace-FMB-Distill-Vision-Program",
    "Dextrah-RizonSharpa-Cspace-FMB-Distill-Visuotactile-Program",
)

FABRIC = ("fabric", "fabric_targets", "fk_palm", "palm_pose")
LIFT_POLICY = (
    "action_mapping",
    "fk_noisy",
    "left_image_preproc",
    "right_image_preproc",
    "last_actions",
    "nominal_delta_noisy",
)
# The students read fabric position directly; proprioception is their sim-side teacher's.
STUDENT_POLICY = ("action_mapping", "fk_noisy", "left_image_preproc", "right_image_preproc")
TACTILE = ("tactile_anchor", "tactile_anchor_fk", "tactile_preproc")
# The foveated policy turns its own gaze, samples its image out of the lens's frame and
# encodes it and its instruction; the lens camera and the episode's instruction are the sim's,
# and the traced camera and the gaze's teacher run on no plant.
FOVEATED_POLICY = (
    "action_mapping",
    "action_split",
    "fk_noisy",
    "frozen_vision_encoder",
    "gaze",
    "instruction_code",
    "last_actions",
    "nominal_delta_noisy",
    "retina_sampler",
)
GAZED = ("action_split", "gaze", "retina_sampler")


# The traced camera and the gaze's teacher only train: no process runs them.
TRAINING_ONLY = ("foveated_camera", "gaze_teacher")
TRAINED_ONLY_BY_CASE = {
    "Dextrah-RizonSharpa-FoveatedClutterLift-Program": TRAINING_ONLY,
    "Dextrah-RizonSharpa-TactileFoveatedClutterLift-Program": TRAINING_ONLY,
}


def _on_robot(*policy: str) -> dict[str, tuple[str, ...]]:
    return {PROCESS.POLICY: policy, PROCESS.FABRIC: FABRIC}


ROBOT_MEMBERS = {
    "Dextrah-RizonSharpa-FoveatedClutterLift-Program": _on_robot(*FOVEATED_POLICY),
    # The foveated policy without a gaze to turn or a retina to sample through.
    "Dextrah-RizonSharpa-FixedCameraClutterLift-Program": _on_robot(
        *(name for name in FOVEATED_POLICY if name not in GAZED)
    ),
    "Dextrah-RizonSharpa-TactileFoveatedClutterLift-Program": _on_robot(*FOVEATED_POLICY, *TACTILE),
    "Dextrah-RizonSharpa-TactileFixedCameraClutterLift-Program": _on_robot(
        *(name for name in FOVEATED_POLICY if name not in GAZED), *TACTILE
    ),
    KA_LIFT: _on_robot(*LIFT_POLICY),
    "Dextrah-RizonSharpa-Lift-Distill-Program": _on_robot(*LIFT_POLICY),
    "Dextrah-RizonSharpa-Lift-Distill-LeftWrist-Program": _on_robot(
        *(name for name in LIFT_POLICY if name != "right_image_preproc"), "wrist_image_preproc"
    ),
    "Dextrah-Droid-Lift-Distill": _on_robot(*LIFT_POLICY),
    "Dextrah-KukaAllegro-Cspace-FMB-Distill-Vision-Program": _on_robot(*STUDENT_POLICY),
    "Dextrah-RizonSharpa-Cspace-FMB-Distill-Vision-Program": _on_robot(*STUDENT_POLICY),
    "Dextrah-RizonSharpa-Cspace-FMB-Distill-Visuotactile-Program": _on_robot(
        *STUDENT_POLICY, *TACTILE
    ),
}
VISUOTACTILE_STUDENT = "Dextrah-RizonSharpa-Cspace-FMB-Distill-Visuotactile-Program"
MOVED = "tactile_anchor_fk"
"""A visuotactile student's policy member owning no declared output: cutting the policy's reads of
it moves it into the sim and leaves a plan that validates."""


def _cases(ids: tuple[str, ...]) -> list[Any]:
    cases = {case.id: case for case in DEPLOY_CASES}
    return [pytest.param(cases[task_id], id=task_id) for task_id in ids]


def _robot_members(plan: dict[str, Any]) -> dict[str, list[str]]:
    return {
        name: proc["members"] for name, proc in plan["processes"].items() if not proc["privileged"]
    }


def _stated(task_id: str) -> dict[str, list[str]]:
    return {name: sorted(members) for name, members in ROBOT_MEMBERS[task_id].items()}


def _plan_copy(head: Head) -> list[Process | ComplementProcess]:
    """The trained plan's processes, each with port maps of its own: ``validate_deployment`` adds
    the complement's ports to its maps, which must not reach the module's shared head."""
    plan = [copy.copy(proc) for proc in head.program.deployment_plan]
    for proc in plan:
        proc.inputs, proc.outputs = dict(proc.inputs), dict(proc.outputs)
    return plan


@pytest.fixture(scope="module")
def head(request: pytest.FixtureRequest) -> Head:
    return _export(request.param)


def test_the_robot_members_are_stated_for_every_deployable_case() -> None:
    assert set(ROBOT_MEMBERS) == {case.id for case in DEPLOY_CASES}


@pytest.mark.parametrize(
    "head", DEPLOY_CASES, ids=[case.id for case in DEPLOY_CASES], indirect=True
)
def test_every_plan_runs_the_stated_members_on_the_robot(head: Head) -> None:
    processes = head.plan["processes"]
    assert _robot_members(head.plan) == _stated(head.case.id)
    assert processes[PROCESS.SIM]["members"] == sorted(
        set(head.program.graph.nodes).difference(
            *ROBOT_MEMBERS[head.case.id].values(), TRAINED_ONLY_BY_CASE.get(head.case.id, ())
        )
    )


@pytest.mark.parametrize("head", _cases((VISUOTACTILE_STUDENT,)), indirect=True)
def test_a_policy_node_cut_into_the_sim_breaks_the_stated_members(head: Head) -> None:
    graph = head.program.graph
    plan = _plan_copy(head)
    policy = next(proc for proc in plan if proc.name == PROCESS.POLICY)
    cuts = {
        key
        for member in head.plan["processes"][PROCESS.POLICY]["members"]
        for key in graph.reads(member)
        if key.rpartition(".")[0] == MOVED
    }
    assert cuts, f"no policy member reads {MOVED!r}"
    policy.inputs.update({f"cut_{key}": graph.ref(key) for key in sorted(cuts)})
    moved = export_deployment_plan(graph, head.program, plan, validate_deployment(graph, plan))
    members = chain.from_iterable(proc["members"] for proc in moved["processes"].values())
    assert sorted(members) == sorted(graph.nodes)
    assert MOVED in moved["processes"][PROCESS.SIM]["members"]
    stated = _stated(VISUOTACTILE_STUDENT)
    stated[PROCESS.POLICY].remove(MOVED)
    assert _robot_members(moved) == stated


@pytest.mark.parametrize("head", _cases(STUDENTS), indirect=True)
def test_rs_students_declare_position_without_retired_teacher_velocity(head: Head) -> None:
    processes = head.plan["processes"]
    assert "proprio_noisy" not in processes[PROCESS.SIM]["members"]
    assert processes[PROCESS.POLICY]["outputs"]["arm_0_fk_pos_noisy"] == "fk_noisy.arm_0_pos"
    assert "arm_0_fk_vel_noisy" not in processes[PROCESS.POLICY]["outputs"]
    assert "fk_noisy.arm_0_vel" not in processes[PROCESS.SIM]["inputs"]
