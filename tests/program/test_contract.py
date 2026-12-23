"""Pins ``src/dextrah/program/contract.py`` against the built lift programs.

Both programs are built on the CPU fake envs in ``tests/program/fakes.py``;
no wave runs, so buffer-backed handle reads are pinned by the
key they ask for (a raw read before the first reset names the key in its
error), and the ``get_rewards`` extras keys are read from the task's source.
"""

import ast
import inspect
import re
from types import SimpleNamespace

import pytest
import torch
from dex_tensors import engine
from dex_tensors.engine import GraphError

from dextrah.envs.kuka_allegro.lift.obs_layouts import KA_LIFT_STUDENT, KA_LIFT_TEACHER
from dextrah.nodes.fabric import FabricNode
from dextrah.nodes.scene.adr_stepper import ADRStepperNode
from dextrah.program import contract
from dextrah.program.contract import (
    EXTRAS,
    NODE,
    OBJECT_POSE_KEYS,
    PORT,
    PROCESS,
    PROGRAM_NODES,
    SOURCE,
    ADRHandle,
    FabricHandle,
    ImageStreamHandle,
    PlanHandle,
    buffer_key,
    camera_node,
    check_contract,
    image_preproc_node,
)
from dextrah.program.deploy import Sourced
from dextrah.tasks.lift import DistillLiftTask, Info, LiftTask, build_lift_program
from tests.program.fakes import _fake_distill_env, _fake_lift_env


@pytest.mark.parametrize(
    "stream, expected_port",
    [
        ("left", "img_left_raw"),
        ("right", "img_right_raw"),
        ("wrist", "img_wrist_raw"),
        ("overhead_camera", "img_overhead_camera_raw"),
    ],
)
def test_raw_image_ports_round_trip(stream: str, expected_port: str) -> None:
    port = contract.raw_image_port(stream)
    assert port == expected_port
    assert contract.camera_stream(port) == stream


@pytest.mark.parametrize("port", ["img_left", "depth_left", "q", "left_raw"])
def test_other_ports_are_not_raw_camera_inputs(port: str) -> None:
    assert contract.camera_stream(port) is None


@pytest.fixture(scope="module")
def lift_program():
    return build_lift_program(_fake_lift_env(), obs=KA_LIFT_TEACHER)


@pytest.fixture(scope="module")
def distill_program():
    env = _fake_distill_env()
    cfg = env.cfg
    with engine.build(
        "lift_distill", profile=env.profile, info=Info(cfg.scene.num_envs, cfg.sim.device)
    ) as g:
        task = DistillLiftTask(env, obs=KA_LIFT_STUDENT)
    return task.program(g)


def _fake_program(nodes: dict[str, object], name: str = "lift", plan=None):
    """The shape the tools' unit tests fake: graph.nodes, buffer(), a plan."""
    reads: list[str] = []

    def buffer(key: str) -> torch.Tensor:
        reads.append(key)
        return torch.tensor([3.0])

    graph = SimpleNamespace(name=name, nodes=nodes, buffer=buffer)
    program = SimpleNamespace(graph=graph, buffer=buffer, deployment_plan=plan)
    return program, reads


def _class_constants(cls: type) -> dict[str, str]:
    return {k: v for k, v in vars(cls).items() if k.isupper()}


# ── node names ────────────────────────────────────────────────────────────


def test_lift_graph_matches_contract(lift_program):
    graph = lift_program.graph
    assert graph.name == "lift"
    check_contract(graph)
    assert set(graph.nodes) == PROGRAM_NODES["lift"] == contract.LIFT_NODES


def test_lift_distill_graph_matches_contract(distill_program):
    graph = distill_program.graph
    assert graph.name == "lift_distill"
    check_contract(graph)
    assert (
        set(graph.nodes)
        == PROGRAM_NODES["lift_distill"]
        == contract.lift_distill_nodes(("left", "right"))
    )
    assert contract.lift_distill_nodes(("left", "right")) - contract.LIFT_NODES == {
        camera_node("left"),
        camera_node("right"),
        image_preproc_node("left"),
        image_preproc_node("right"),
        NODE.VISUAL_RANDOMIZATION,
    }


def test_node_constants_are_exactly_the_program_names():
    built = set().union(*PROGRAM_NODES.values())
    names = set(_class_constants(NODE).values())
    stream_nodes = {
        name_fn(side)
        for side in ("left", "right", "wrist")
        for name_fn in (camera_node, image_preproc_node)
    }
    assert names | stream_nodes == built
    # the tactile source is the visuotactile insertion student's (built by no program before it)
    assert NODE.SHARPA_TACTILE in PROGRAM_NODES["insertion_distill_visuotactile"]
    # the contact sensors are the insertion's (they were built by no program before it)
    assert NODE.CONTACT_SENSORS in PROGRAM_NODES["insertion"]
    assert PROGRAM_NODES["lift_distill_left_wrist"] ^ contract.lift_distill_nodes(
        ("left", "right")
    ) == {
        camera_node("right"),
        image_preproc_node("right"),
        camera_node("wrist"),
        image_preproc_node("wrist"),
    }
    # the bare engine Tick registers under its class name
    assert NODE.TICK == "Tick"


def test_check_contract_rejects_extra_and_missing_nodes():
    nodes = dict.fromkeys(contract.LIFT_NODES)
    nodes["stray"] = None
    del nodes[NODE.FABRIC]
    with pytest.raises(ValueError) as excinfo:
        check_contract(SimpleNamespace(name="lift", nodes=nodes))
    assert str(excinfo.value) == (
        "program 'lift' graph does not match contract: missing ['fabric']; unexpected ['stray']"
    )


def test_check_contract_rejects_unknown_program_name():
    with pytest.raises(ValueError, match=r"'lift', 'lift_distill'"):
        check_contract(SimpleNamespace(name="no_such_program", nodes={}))


def test_buffer_key():
    assert buffer_key(NODE.ADR_STEPPER, "adr_level") == "adr_stepper.adr_level"


def test_object_pose_keys_name_the_object_state_outputs(lift_program):
    # an output a reset has not seeded names its key; an unknown one says "has no output"
    for key in OBJECT_POSE_KEYS:
        with pytest.raises(GraphError, match=f"^{re.escape(key)} has no value"):
            lift_program.buffer(key)


@pytest.mark.parametrize("stream", ["left", "right", "wrist", "top", "head_left"])
def test_deployment_camera_stream_inverts_raw_port(stream: str) -> None:
    assert contract.camera_stream(contract.raw_image_port(stream)) == stream


@pytest.mark.parametrize("port", ["img_left", "depth_left", "img__raw", "q", "raw", ""])
def test_non_camera_port_has_no_stream(port: str) -> None:
    assert contract.camera_stream(port) is None


# ── handles on the built graphs ───────────────────────────────────────────


def test_adr_handle_resolves_both_sides_on_lift(lift_program):
    adr = ADRHandle(lift_program)
    assert isinstance(adr.stepper, ADRStepperNode)
    assert adr.stepper is lift_program.graph.nodes[NODE.ADR_STEPPER]
    # the stepper seeds adr_level at construction; the provider publishes only on reset,
    # so its raw read before the first wave names the key it asks for
    assert adr.level_buffer() is lift_program.buffer("adr_stepper.adr_level")
    with pytest.raises(GraphError, match="adr.adr_num_increments has no value"):
        adr.num_increments()


def test_adr_handle_keeps_the_two_presences_separate():
    stepper = object()
    program, reads = _fake_program({NODE.ADR_STEPPER: stepper})
    adr = ADRHandle(program)
    assert adr.stepper is stepper
    assert adr.num_increments() is None
    assert adr.level_buffer().tolist() == [3.0]
    assert reads == ["adr_stepper.adr_level"]

    program, reads = _fake_program({NODE.ADR: object()})
    adr = ADRHandle(program)
    assert adr.stepper is None
    assert adr.num_increments().tolist() == [3.0]
    assert reads == ["adr.adr_num_increments"]


def test_fabric_handle(lift_program):
    node = FabricHandle.resolve(lift_program).node
    assert isinstance(node, FabricNode)
    assert node is lift_program.graph.nodes[NODE.FABRIC]
    program, _ = _fake_program({NODE.ADR_STEPPER: object()})
    with pytest.raises(RuntimeError, match="requires a 'fabric' node in the program graph"):
        FabricHandle.resolve(program)


@pytest.mark.parametrize("name", ["left", "right"])
def test_image_stream_handle(lift_program, distill_program, name):
    assert not ImageStreamHandle.present(set(lift_program.graph.nodes), name)
    with pytest.raises(KeyError, match=f"'{name}_image_preproc'"):
        ImageStreamHandle.resolve(lift_program, name)
    assert ImageStreamHandle.present(set(distill_program.graph.nodes), name)
    stream = ImageStreamHandle.resolve(distill_program, name)
    assert stream.key == f"{name}_image_preproc.out"
    assert stream.node is distill_program.graph.nodes[image_preproc_node(name)]
    assert stream.flip == ("rotate180" if name == "right" else "none")


def test_image_stream_handle_resolves_the_declared_stream_only():
    nodes = PROGRAM_NODES["lift_distill_left_wrist"]
    assert ImageStreamHandle.present(nodes, "left")
    assert ImageStreamHandle.present(nodes, "wrist")
    assert not ImageStreamHandle.present(nodes, "right")
    program, _ = _fake_program({image_preproc_node("wrist"): object()})
    with pytest.raises(TypeError, match="'wrist_image_preproc' is object, not an ImagePreprocNode"):
        ImageStreamHandle.resolve(program, "wrist")


def test_plan_handle(lift_program, distill_program):
    assert not lift_program.deployment_plan
    assert PlanHandle.find(lift_program) is None
    plan = PlanHandle.find(distill_program)
    assert plan is not None
    assert [p.name for p in plan.processes] == [PROCESS.POLICY, PROCESS.FABRIC, PROCESS.SIM]
    assert [p.name for p in plan.robot_processes()] == [PROCESS.POLICY, PROCESS.FABRIC]
    fabric = plan.robot_processes()[1]
    assert plan.frozen_ref_key(fabric, PORT.DAMPING) == buffer_key(
        NODE.ADR, "fabric_params_damping_gain"
    )
    assert plan.frozen_ref_key(fabric, PORT.HOME_TARGET) == "home_target"


# ── ports, sources, extras ────────────────────────────────────────────────


def test_ports_match_the_declared_plan(distill_program):
    policy, fabric, sim = distill_program.deployment_plan
    assert set(policy.inputs) == contract.policy_inputs(("left", "right"))
    assert set(policy.frozen) == contract.POLICY_FROZEN
    assert set(policy.outputs) == contract.policy_outputs(0, ("left", "right"))
    assert set(fabric.inputs) == contract.FABRIC_INPUTS
    assert set(fabric.frozen) == contract.FABRIC_FROZEN
    assert set(fabric.frozen_nominals) == contract.FABRIC_NOMINALS
    assert set(fabric.outputs) == contract.FABRIC_OUTPUTS
    assert sim.privileged
    assert contract.SIM_EXTRA_OUTPUTS <= set(sim.outputs)
    rigs = contract.LIFT_DISTILL_RIGS
    declared = (
        frozenset().union(
            *(contract.policy_inputs(rig) | contract.policy_outputs(0, rig) for rig in rigs)
        )
        | {PORT.TACTILE_DEFORM_RAW, PORT.TACTILE_DEFORM, PORT.TACTILE_ANCHOR_XYZ}
        # the foveated policy's (its plan pins them, tests/program/test_task_clutter_lift.py)
        | {PORT.INSTRUCTION_INDEX, PORT.VISION_TOKENS}
        | {PORT.INSTRUCTION_CODE, PORT.GAZE_STATE, PORT.GAZE_ANGLES_DEG}
        | contract.FABRIC_INPUTS
        | contract.FABRIC_OUTPUTS
        | contract.SIM_EXTRA_OUTPUTS
    )
    # the students' per-arm FK channels are named by ``arm_port``, not PORT
    per_arm = {contract.arm_port(0, "fk_pos_noisy"), contract.arm_port(0, "fk_vel_noisy")}
    assert set(_class_constants(PORT).values()) == declared - per_arm
    # each rig's sets differ from another's exactly by the raw frame and the policy image of the
    # streams one declares and the other does not (every rig's sets are pinned to its built plan
    # by tests/program/test_rs_lift_students.py and test_rs_lift_camera_rigs.py, as the stereo
    # sets are to the distill plan above)
    stream_ports = {
        "left": (PORT.IMG_LEFT_RAW, PORT.IMG_LEFT),
        "right": (PORT.IMG_RIGHT_RAW, PORT.IMG_RIGHT),
        "wrist": (PORT.IMG_WRIST_RAW, PORT.IMG_WRIST),
    }
    for rig in rigs:
        for other in rigs:
            only = set(rig) ^ set(other)
            assert contract.policy_inputs(rig) ^ contract.policy_inputs(other) == {
                stream_ports[stream][0] for stream in only
            }, (rig, other)
            assert contract.policy_outputs(0, rig) ^ contract.policy_outputs(0, other) == {
                stream_ports[stream][1] for stream in only
            }, (rig, other)


def test_sources_match_the_fabric_sourced_ports(distill_program):
    _, fabric, _ = distill_program.deployment_plan
    for port, cortex_topic in (
        (PORT.ARM_TARGET, SOURCE.CORTEX_ARM_TARGET),
        (PORT.HAND_TARGET, SOURCE.CORTEX_HAND_TARGET),
    ):
        sourced = fabric.inputs[port]
        assert isinstance(sourced, Sourced)
        assert set(sourced.sources) == {SOURCE.POLICY, SOURCE.CORTEX}
        assert sourced.sources[SOURCE.CORTEX] == cortex_topic
        assert sourced.initial == SOURCE.CORTEX


def _reward_extras_keys() -> set[str]:
    """The literal keys of the ``extras`` dict ``LiftTask.get_rewards`` builds."""
    tree = ast.parse(inspect.getsource(LiftTask.get_rewards).lstrip())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
            if any(isinstance(t, ast.Name) and t.id == "extras" for t in node.targets):
                return {k.value for k in node.value.keys}
    raise AssertionError("LiftTask.get_rewards no longer assigns a literal extras dict")


def test_extras_match_get_rewards():
    assert set(_class_constants(EXTRAS).values()) == _reward_extras_keys()
    assert EXTRAS.TRUE_OBJECTIVE == "true_objective"
