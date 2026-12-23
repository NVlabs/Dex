"""The program deployment artifact and the robot side that reads it.

``export_deployment_plan`` stamps the declaration digest the checkpoint
sidecar carries, and records for every port of every process the training buffer's per-env shape
and dtype (``unbatched_ports``: the 0-d ones). ``schema`` refuses at load a plan
missing a field or a port's entry, or one exported from another declaration — no
default is ever substituted. ``program_scaffold`` rebuilds the trained cfg Kit-free from the
run's recorded env tokens before the freeze, ``resolve_frozen_statics`` pins the frozen ports,
and ``ports`` sizes every buffer from the plan alone.

The oracle for every recorded shape and dtype is the training graph's own buffer after the dry
cycle, over every case with a deployment plan. CPU only: the generic suite's CPU boundary
stands in for the simulator.
"""

from __future__ import annotations

import ast
import copy
import inspect
import json
import math
import subprocess
import sys
from dataclasses import FrozenInstanceError, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
import torch
from dex_tensors.engine import Node, NodeCfg, OutTensor, ProgressiveStatefulNode, build, external

from dextrah.deployment.checkpoint_metadata import CheckpointMetadata, plan_declaration_digest
from dextrah.deployment.program import ports
from dextrah.deployment.program.ports import PortSpec, input_specs, output_specs
from dextrah.deployment.program.scaffold import (
    FrozenPortError,
    ScaffoldError,
    program_scaffold,
    resolve_frozen_statics,
)
from dextrah.deployment.program.schema import (
    REEXPORT,
    PlanSchemaError,
    load_plan,
    port_dtype,
    validate_plan,
    verify_plan_digest,
)
from dextrah.nodes import frozen_vision_encoder
from dextrah.program import registry
from dextrah.program.contract import PORT, PROCESS
from dextrah.program.deploy import (
    Frozen,
    Process,
    Sourced,
    choices_digest,
    declared_plan,
    deploy_build_for,
    export_deployment_plan,
    validate_deployment,
)
from dextrah.robots.base import create_action_layout
from dextrah.training.dex_rl_artifacts import deployment_env_hydra_args
from tests.program.conftest import CASES, cpu_stand_ins
from tests.program.test_generic_suite import _build_case, _setup_case

if TYPE_CHECKING:
    from collections.abc import Callable

    from dex_tensors.engine import Program
    from fovi.sensing.coords import SamplingCoords

    from tests.program.conftest import TaskCase

DEPLOY_CASES = tuple(case for case in CASES if case.deploy_ids)
KA_LIFT = "Dextrah-KukaAllegro-Pose-Lift-Distill-Program"
ROBOT_PROCESSES = (PROCESS.POLICY, PROCESS.FABRIC)
PROCESS_KEYS = (
    "members",
    "inputs",
    "outputs",
    "entries",
    "frozen",
    "frozen_nominals",
    "privileged",
    "input_shapes",
    "input_dtypes",
    "output_shapes",
    "output_dtypes",
    "unbatched_ports",
)
PORT_MAPS = ("input_shapes", "input_dtypes", "output_shapes", "output_dtypes")
PORT_NAMES = frozenset(value for name, value in vars(PORT).items() if name.isupper())


@dataclass(frozen=True)
class Head:
    """One deployable case after the training dry cycle, and the plan it exports."""

    case: TaskCase
    env: SimpleNamespace
    program: Program
    plan: dict[str, Any]
    stated: dict[str, torch.Tensor]
    """What the training program states beside its observations at training start."""
    commanded_ports: dict[str, set[str]]


def _export(case: TaskCase) -> Head:
    """Build, pin the simulator stand-ins, run the dry cycle and export — training start.
    The build takes the CPU stand-ins itself: a module's fixture exports before any test's."""
    with pytest.MonkeyPatch.context() as patch:
        cpu_stand_ins(patch)
        env, program = _build_case(case)
        program = _setup_case(case, env, program, patch)
        commanded_ports = {proc.name: set(proc.commanded) for proc in program.deployment_plan}
        plan = export_deployment_plan(
            program.graph, program, program.deployment_plan, program.deployment_regions
        )
        _, stated = program.warmup_returns["get_observations"]
    return Head(case, env, program, plan, stated, commanded_ports)


@pytest.fixture(scope="module", params=DEPLOY_CASES, ids=[case.id for case in DEPLOY_CASES])
def head(request: pytest.FixtureRequest) -> Head:
    return _export(request.param)


@pytest.fixture(scope="module")
def ka_head() -> Head:
    (case,) = (case for case in DEPLOY_CASES if case.id == KA_LIFT)
    return _export(case)


@pytest.fixture
def plan(ka_head: Head) -> dict[str, Any]:
    """A fresh copy of the KA lift student's exported plan, for a test to break."""
    return copy.deepcopy(ka_head.plan)


def _port_buffers(head: Head, process: str, direction: str) -> dict[str, torch.Tensor]:
    """Each declared port's training buffer, read off the live declaration (a Sourced port's is
    its one wired source's; its string sources are runtime topics with no training buffer). A
    stand-in member never runs in training: its port's buffer is a frame of the camera record
    of the port its output is named for (a camera source's output is its port)."""
    graph = head.program.graph
    (declared,) = (proc for proc in head.program.deployment_plan if proc.name == process)
    stand_in_members = {name for scope in graph.stand_ins() for name in scope.members}
    buffers = {}
    for port, value in getattr(declared, direction).items():
        key = graph.ref_key(value.wired if isinstance(value, Sourced) else value)
        if key.partition(".")[0] in stand_in_members:
            record = head.plan["camera_records"][key.rpartition(".")[2]]
            buffers[port] = torch.empty(1, record["height"], record["width"], 3, dtype=torch.uint8)
        else:
            buffers[port] = graph.buffer(key)
    assert set(buffers) == set(head.plan["processes"][process][direction]), (process, direction)
    return buffers


# ── c1: the export ────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "case", [case for case in DEPLOY_CASES if "Foveated" in case.id], ids=lambda case: case.id
)
def test_export_builds_a_foveated_head_without_its_checkpoint(
    case: TaskCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A module's fixture exports before any test's stand-ins exist, so the export takes the
    CPU stand-ins itself: it never reaches the loader that downloads the checkpoint."""

    def refuse(weights: str, sensor: SamplingCoords, patch_size: int) -> None:
        raise AssertionError(f"the CPU export loaded {weights}")

    monkeypatch.setattr(frozen_vision_encoder, "load_foveated_dinov3", refuse)
    head = _export(case)
    assert head.plan["plan_digest"].startswith("v2:")
    assert frozen_vision_encoder.load_foveated_dinov3 is refuse


def test_export_stamps_declaration_digest_without_format_version(head: Head) -> None:
    assert "schema_version" not in head.plan
    digest = plan_declaration_digest(head.program.graph, head.program.deployment_plan)
    assert head.plan["plan_digest"] == digest
    assert digest.startswith("v2:")


def test_every_registered_rig_resolves_recorded_cameras(head: Head) -> None:
    from dextrah.deployment.cameras import program_cameras
    from dextrah.program.contract import camera_stream, raw_image_port
    from dextrah.robots import robot_cell

    cell = robot_cell(head.env.profile.cfg.name)
    cameras = program_cameras(head.plan, cell)
    expected = {
        port
        for proc in head.plan["processes"].values()
        if not proc["privileged"]
        for port in proc["inputs"]
        if camera_stream(port) is not None
    }
    assert {camera.port for camera in cameras} == expected
    assert head.plan["camera_pairs"] == [
        [raw_image_port(stream.pair_with), raw_image_port(name)]
        for name, stream in head.env.cfg.cameras.items()
        if stream.pair_with is not None
    ]
    for camera in cameras:
        source = head.program.graph.ref(
            head.plan["processes"]["policy"]["inputs"][camera.port]
        ).node
        size = (source.cfg.img_height, source.cfg.img_width)
        np_matrix = source.cfg.intrinsic_matrix
        assert (camera.height, camera.width) == size
        assert camera.record["intrinsic_matrix"] == (
            None if np_matrix is None else [list(row) for row in np_matrix]
        )


def test_export_records_every_port_of_every_process(head: Head) -> None:
    processes = head.plan["processes"]
    assert tuple(name for name in processes if not processes[name]["privileged"]) == (
        head.case.deploy_ids
    )
    for name, proc in processes.items():
        expected_keys: set[str] = set(PROCESS_KEYS)
        if head.commanded_ports[name]:
            expected_keys.add("commanded")
            assert set(proc["commanded"]) == head.commanded_ports[name]
            # Training states each choice set's identity itself; the plan must carry that one.
            for port, block in proc["commanded"].items():
                assert port in proc["inputs"], (name, port)
                assert block["digest"] == choices_digest(block["choices"]), (name, port)
                assert head.stated[block["stated_as"]].eq(block["digest"]).all(), (name, port)
        if PORT.ARM_SPEED_SCALE in proc["frozen_nominals"]:
            expected_keys.add("frozen_ranges")
            assert proc["frozen_ranges"] == {
                PORT.ARM_SPEED_SCALE: list(head.env.cfg.arm_speed.scale_range)
            }
        assert set(proc) == expected_keys, name
        for field in ("input_shapes", "input_dtypes"):
            assert set(proc[field]) == set(proc["inputs"]), (name, field)
        for field in ("output_shapes", "output_dtypes"):
            assert set(proc[field]) == set(proc["outputs"]), (name, field)


@pytest.mark.parametrize("bounds", [(1.0, 0.3), (0.3, float("inf")), (float("nan"), 1.0)])
def test_frozen_refuses_invalid_training_range(bounds: tuple[float, float]) -> None:
    with build("bounded"):
        ref = external("speed")
        with pytest.raises(ValueError, match="Frozen.training_range.*finite ordered"):
            Frozen(ref, nominal=[0.65], training_range=bounds)


def test_frozen_range_requires_a_nominal() -> None:
    with build("bounded"):
        with pytest.raises(ValueError, match="Frozen.training_range requires a nominal"):
            Frozen(external("speed"), training_range=(0.3, 1.0))


@pytest.mark.parametrize("bounds", [(False, 1.0), (0.0, True)])
def test_frozen_range_refuses_boolean_bounds(bounds: tuple[float, float]) -> None:
    with build("bounded"):
        with pytest.raises(ValueError, match="Frozen.training_range.*bool"):
            Frozen(external("speed"), nominal=[0.65], training_range=bounds)


def test_frozen_range_normalizes_numeric_bounds() -> None:
    with build("bounded"):
        frozen = Frozen(external("speed"), nominal=[0.65], training_range=(0, 1))
    assert frozen.training_range == (0.0, 1.0)
    assert all(type(bound) is float for bound in frozen.training_range)


def test_export_shapes_and_dtypes_are_the_training_buffers(head: Head) -> None:
    for name, proc in head.plan["processes"].items():
        unbatched = set()
        for direction in ("inputs", "outputs"):
            prefix = direction.removesuffix("s")
            for port, buffer in _port_buffers(head, name, direction).items():
                assert proc[f"{prefix}_shapes"][port] == list(buffer.shape[1:]), (name, port)
                assert proc[f"{prefix}_dtypes"][port] == str(buffer.dtype), (name, port)
                if buffer.dim() == 0:
                    unbatched.add(port)
        assert proc["unbatched_ports"] == sorted(unbatched), name


def test_export_unbatched_ports_are_frozen_scalars(head: Head) -> None:
    for process in head.case.deploy_ids:
        proc = head.plan["processes"][process]
        buffers = _port_buffers(head, process, "inputs")
        frozen_scalars = sorted(port for port in proc["frozen"] if buffers[port].ndim == 0)
        assert proc["unbatched_ports"] == frozen_scalars, process


def test_export_palm_pose_declaration_is_the_computed_buffer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fabric's palm pose is a plan output no training reader computes, so its node
    declares the buffer; forcing the compute after the dry cycle writes every element through
    the engine's strict copy, which refuses any other shape or dtype than the declared one."""
    for case in DEPLOY_CASES:
        env, program = _build_case(case)
        program = _setup_case(case, env, program, monkeypatch)
        (fabric,) = (proc for proc in program.deployment_plan if proc.name == PROCESS.FABRIC)
        key = program.graph.ref_key(fabric.outputs[PORT.PALM_POSE])
        declared = program.graph.buffer(key)
        assert (tuple(declared.shape), declared.dtype) == ((env.num_envs, 6), torch.float32)
        declared.fill_(float("nan"))
        node, _, attr = key.partition(".")
        getattr(program.graph.nodes[node], attr)  # a resolving read: the node computes now
        assert torch.isfinite(declared).all(), case.id


def test_fabric_ready_targets_are_the_profiles_ready_targets(head: Head) -> None:
    """The fabric comes up alone at the profile's ready targets, so a task states no ready
    pose of its own. The oracle reads the profile alone: a pose-mode profile comes up at its
    home palm pose and home hand joints, every other mode at the float32 midpoints of its
    action layout's arm and hand limits."""
    (fabric,) = (proc for proc in head.program.deployment_plan if proc.name == PROCESS.FABRIC)
    profile = head.env.profile
    if profile.cfg.action_mode == "pose":
        hand_joints = profile.get_arm_config(profile.active_arms[0]).hand_joint_slice
        expected_arm = [[float(value) for value in profile.cfg.home_palm_pose]]
        expected_hand = [[float(value) for value in profile.cfg.home_position[hand_joints]]]
    else:
        arm_layout = create_action_layout(profile).arm_layouts[0]

        def midpoint(limits: tuple[list[float], list[float]]) -> list[list[float]]:
            lower, upper = (torch.tensor(bound, dtype=torch.float32) for bound in limits)
            return ((lower + upper) / 2)[None].tolist()

        expected_arm = midpoint(arm_layout.arm_limits)
        expected_hand = midpoint(arm_layout.hand_limits)
    assert fabric.inputs[PORT.ARM_TARGET].default == expected_arm
    assert fabric.inputs[PORT.HAND_TARGET].default == expected_hand


def test_round_trip_through_json_preserves_every_dtype(head: Head, tmp_path: Path) -> None:
    path = tmp_path / "deployment_plan.json"
    path.write_text(json.dumps(head.plan))
    loaded = load_plan(path)
    assert loaded == head.plan
    for name, proc in loaded["processes"].items():
        for direction in ("inputs", "outputs"):
            dtypes = proc[f"{direction.removesuffix('s')}_dtypes"]
            for port, buffer in _port_buffers(head, name, direction).items():
                assert port_dtype(dtypes[port]) == buffer.dtype, (name, port)


# ── c2: the refusals ──────────────────────────────────────────────────────────────────────


def test_export_records_the_trained_tactile_rig(head: Head) -> None:
    """A plan carries a tactile record iff its policy reads the TacMap port, holding the
    cell rig's facts and the stride its port's maps were sampled at."""
    from dextrah.robots.cell import active_hand

    policy = head.plan["processes"][PROCESS.POLICY]
    if PORT.TACTILE_DEFORM_RAW not in policy["inputs"]:
        assert "tactile_record" not in head.plan
        return
    rig = active_hand(head.env.profile.cfg).tactile
    step = head.env.cfg.tactile.resolution_step
    assert head.plan["tactile_record"] == {
        "version": 2,
        "port": PORT.TACTILE_DEFORM_RAW,
        "finger_order": list(rig.finger_order),
        "driver_finger_order": list(rig.driver_finger_order),
        "anchor_link_names": list(rig.anchor_link_names),
        "blur": rig.blur,
        "resolution_step": step,
    }
    grid = 240 // step
    assert policy["input_shapes"][PORT.TACTILE_DEFORM_RAW] == [len(rig.finger_order), grid, grid]
    assert policy["input_dtypes"][PORT.TACTILE_DEFORM_RAW] == "torch.uint8"


def test_export_refuses_conflicting_tactile_records(ka_head: Head) -> None:
    record = {
        "port": PORT.TACTILE_DEFORM_RAW,
        "finger_order": ["thumb"],
        "anchor_link_names": ["a"],
        "blur": True,
        "resolution_step": 4,
    }
    program = ka_head.program
    processes = [
        *program.deployment_plan,
        Process("one", inputs={}, outputs={}, tactile_record=record),
        Process("two", inputs={}, outputs={}, tactile_record={**record, "blur": False}),
    ]
    regions = {**program.deployment_regions, "one": set(), "two": set()}
    with pytest.raises(ValueError, match="conflicting tactile records"):
        export_deployment_plan(program.graph, program, processes, regions)


def _refusal(plan: dict[str, Any]) -> str:
    with pytest.raises(PlanSchemaError) as caught:
        validate_plan(plan, source="runs/a/deployment_plan.json")
    message = str(caught.value)
    assert "runs/a/deployment_plan.json" in message
    assert REEXPORT in message
    return message


def _problems(plan: dict[str, Any]) -> list[str]:
    """The refusal's problem lines, in order."""
    return _refusal(plan).split("\n  ")[1:]


# a JSON value that is not a mapping where one is read as a mapping
NOT_MAPPINGS = pytest.mark.parametrize(
    "value", [None, [["q", [23]]], "{}"], ids=["null", "list", "string"]
)


@pytest.mark.parametrize("field", ["camera_records", "camera_pairs"])
def test_refuse_plan_predating_camera_records(plan: dict[str, Any], field: str) -> None:
    del plan[field]
    message = _refusal(plan)
    assert repr(field) in message
    assert "predates camera records" in message
    assert "export the run again" in message


@pytest.mark.parametrize("field", ["plan_digest", "graph", "entry_order", "processes"])
def test_refuse_plan_missing_a_top_level_field(plan: dict[str, Any], field: str) -> None:
    del plan[field]
    assert repr(field) in _refusal(plan)


@pytest.mark.parametrize("field", PROCESS_KEYS)
@pytest.mark.parametrize("process", [PROCESS.POLICY, PROCESS.FABRIC, PROCESS.SIM])
def test_refuse_process_missing_a_field(plan: dict[str, Any], process: str, field: str) -> None:
    del plan["processes"][process][field]
    message = _refusal(plan)
    assert f"process {process!r} has no {field!r}" in message


@pytest.mark.parametrize("field", PORT_MAPS)
def test_refuse_map_missing_a_port(plan: dict[str, Any], field: str) -> None:
    entries = plan["processes"][PROCESS.FABRIC][field]
    port = sorted(entries)[0]
    del entries[port]
    message = _refusal(plan)
    assert field in message
    assert repr(port) in message


@pytest.mark.parametrize("field", PORT_MAPS)
def test_refuse_map_naming_an_undeclared_port(plan: dict[str, Any], field: str) -> None:
    entries = plan["processes"][PROCESS.POLICY][field]
    entries["not_a_port"] = next(iter(entries.values()))
    message = _refusal(plan)
    assert field in message
    assert "'not_a_port'" in message


@NOT_MAPPINGS
@pytest.mark.parametrize("field", PORT_MAPS)
def test_refuse_map_that_is_not_a_mapping(plan: dict[str, Any], field: str, value: object) -> None:
    """The map's own problem is the only one: its entry checks and the unbatched-shape
    check skip it instead of raising on it."""
    plan["processes"][PROCESS.FABRIC][field] = value
    assert _problems(plan) == [
        f"process {PROCESS.FABRIC!r} {field!r} is a {type(value).__name__}, not a mapping"
    ]


@NOT_MAPPINGS
@pytest.mark.parametrize("field", ["inputs", "outputs"])
def test_refuse_declaration_that_is_not_a_mapping(
    plan: dict[str, Any], field: str, value: object
) -> None:
    """A port declaration that is not a mapping is its own problem and is otherwise read as
    absent: the rest of the refusal is the one a missing declaration gets."""
    absent = copy.deepcopy(plan)
    del absent["processes"][PROCESS.POLICY][field]
    plan["processes"][PROCESS.POLICY][field] = value
    missing = f"process {PROCESS.POLICY!r} has no {field!r}"
    assert _problems(plan) == [
        f"process {PROCESS.POLICY!r} {field!r} is a {type(value).__name__}, not a mapping",
        *(problem for problem in _problems(absent) if problem != missing),
    ]


@NOT_MAPPINGS
def test_refuse_process_that_is_not_a_mapping(plan: dict[str, Any], value: object) -> None:
    plan["processes"][PROCESS.POLICY] = value
    assert _problems(plan) == [
        f"process {PROCESS.POLICY!r} is a {type(value).__name__}, not a mapping"
    ]


@NOT_MAPPINGS
def test_refuse_plan_that_is_not_a_mapping(value: object) -> None:
    """Refused alone, before the version: nothing else in it can be read."""
    assert _refusal(value) == (
        f"deployment plan runs/a/deployment_plan.json is a {type(value).__name__}, "
        f"not a mapping — {REEXPORT}"
    )


@pytest.mark.parametrize("dtype", ["float32", "torch.float", "torch.Size", "torch.flaot32", 32])
def test_refuse_dtype_torch_does_not_print(plan: dict[str, Any], dtype: object) -> None:
    plan["processes"][PROCESS.POLICY]["input_dtypes"][PORT.IMG_LEFT_RAW] = dtype
    message = _refusal(plan)
    assert repr(PORT.IMG_LEFT_RAW) in message
    assert repr(dtype) in message


@pytest.mark.parametrize("shape", [[-1], "23", [23.0], None, [True], [23, False]])
def test_refuse_shape_that_is_not_a_shape(plan: dict[str, Any], shape: object) -> None:
    plan["processes"][PROCESS.FABRIC]["output_shapes"][PORT.FABRIC_Q] = shape
    assert _problems(plan) == [
        f"process {PROCESS.FABRIC!r} 'output_shapes' port {PORT.FABRIC_Q!r}: {shape!r} is not a shape"
    ]


def test_refuse_unbatched_port_with_a_per_env_shape(plan: dict[str, Any]) -> None:
    plan["processes"][PROCESS.POLICY]["unbatched_ports"].append(PORT.Q)
    message = _refusal(plan)
    assert repr(PORT.Q) in message
    assert "not []" in message


def test_refuse_unbatched_port_the_process_does_not_declare(plan: dict[str, Any]) -> None:
    plan["processes"][PROCESS.POLICY]["unbatched_ports"].append(PORT.DAMPING)
    assert repr(PORT.DAMPING) in _refusal(plan)


@pytest.mark.parametrize("item", [[PORT.Q], None, 1], ids=["list", "null", "int"])
def test_refuse_unbatched_port_that_is_not_a_string(plan: dict[str, Any], item: object) -> None:
    plan["processes"][PROCESS.POLICY]["unbatched_ports"].append(item)
    assert _problems(plan) == [
        f"process {PROCESS.POLICY!r} 'unbatched_ports' is not a list of ports"
    ]


def test_refuse_names_every_missing_field_at_once(plan: dict[str, Any]) -> None:
    del plan["plan_digest"]
    del plan["processes"][PROCESS.FABRIC]["output_dtypes"]
    del plan["processes"][PROCESS.POLICY]["input_shapes"][PORT.IMG_RIGHT_RAW]
    message = _refusal(plan)
    assert "'plan_digest'" in message
    assert "'output_dtypes'" in message
    assert repr(PORT.IMG_RIGHT_RAW) in message


def test_refuse_nothing_in_a_complete_plan_and_substitute_nothing(
    plan: dict[str, Any],
) -> None:
    before = copy.deepcopy(plan)
    assert validate_plan(plan, source="runs/a/deployment_plan.json") is plan
    assert plan == before


@pytest.fixture(scope="module")
def tactile_head() -> Head:
    case = next(case for case in DEPLOY_CASES if "Visuotactile" in case.id)
    return _export(case)


@pytest.fixture
def tactile_plan(tactile_head: Head) -> dict[str, Any]:
    """A fresh copy of a visuotactile student's exported plan, for a test to break."""
    return copy.deepcopy(tactile_head.plan)


def test_refuse_tactile_plan_without_its_record(tactile_plan: dict[str, Any]) -> None:
    validate_plan(copy.deepcopy(tactile_plan), source="runs/a/deployment_plan.json")
    del tactile_plan["tactile_record"]
    assert _problems(tactile_plan) == [
        f"no 'tactile_record': process 'policy' inputs {PORT.TACTILE_DEFORM_RAW!r}"
    ]


@pytest.mark.parametrize(
    "key",
    ["port", "finger_order", "driver_finger_order", "anchor_link_names", "blur", "resolution_step"],
)
def test_refuse_tactile_record_missing_a_key(tactile_plan: dict[str, Any], key: str) -> None:
    del tactile_plan["tactile_record"][key]
    assert _problems(tactile_plan) == [f"tactile_record has no {key!r}"]


@pytest.mark.parametrize(
    ("edit", "shown"),
    [
        (lambda r: r.pop("version"), "missing"),
        (lambda r: r.update(version=None), "missing"),
        (lambda r: r.update(version=1), "1"),
    ],
    ids=["version-less", "version-null", "version-1"],
)
def test_refuse_tactile_record_of_an_older_version(
    tactile_plan: dict[str, Any], edit: Callable[[dict[str, Any]], object], shown: str
) -> None:
    """A plan exported while the port carried blurred maps is refused in words, never
    translated: its preprocessing would blur the maps a second time."""
    edit(tactile_plan["tactile_record"])
    assert _problems(tactile_plan) == [
        f"tactile_record version {shown} is not 2, the only version this build reads; the plan "
        "was exported by an older build: re-export it from the run's task"
    ]


@pytest.mark.parametrize("version", [3, 2.0, "2", True])
def test_refuse_tactile_record_of_an_unknown_version(
    tactile_plan: dict[str, Any], version: int | float | str | bool
) -> None:
    """Only an int below 2 or no version is called older; ``True`` is not version 1."""
    tactile_plan["tactile_record"]["version"] = version
    assert _problems(tactile_plan) == [
        f"tactile_record version {version!r} is not 2, the only version this build reads"
    ]


def test_refuse_tactile_record_without_a_tactile_port(
    plan: dict[str, Any], tactile_plan: dict[str, Any]
) -> None:
    plan["tactile_record"] = tactile_plan["tactile_record"]
    assert _problems(plan) == [
        f"tactile_record names {PORT.TACTILE_DEFORM_RAW!r}, which no robot process inputs"
    ]


def _shape(plan: dict[str, Any]) -> list[int]:
    return plan["processes"][PROCESS.POLICY]["input_shapes"][PORT.TACTILE_DEFORM_RAW]


@pytest.mark.parametrize(
    ("edit", "problem"),
    [
        (lambda p: p["tactile_record"].update(port="img_left_raw"), "port 'img_left_raw' is not"),
        (lambda p: p["tactile_record"]["anchor_link_names"].pop(), "one anchor link per finger"),
        (
            lambda p: p["tactile_record"].update(finger_order=[]),
            "'finger_order' must be a non-empty",
        ),
        (
            lambda p: p["tactile_record"]["anchor_link_names"].__setitem__(
                1, p["tactile_record"]["anchor_link_names"][0]
            ),
            "'anchor_link_names' must be a non-empty list of distinct names",
        ),
        (
            lambda p: p["tactile_record"]["finger_order"].__setitem__(0, 3),
            "'finger_order' must be a non-empty list of distinct names",
        ),
        (
            lambda p: p["tactile_record"]["driver_finger_order"].pop(),
            "driver_finger_order ['pinky', 'ring', 'middle', 'index'] does not name the fingers",
        ),
        (
            lambda p: p["tactile_record"]["driver_finger_order"].__setitem__(0, "palm"),
            "driver_finger_order ['palm', 'ring', 'middle', 'index', 'thumb'] does not name",
        ),
        (
            lambda p: p["tactile_record"]["driver_finger_order"].__setitem__(0, "ring"),
            "'driver_finger_order' must be a non-empty list of distinct names",
        ),
        (lambda p: p["tactile_record"].update(blur=1), "'blur' must be a bool"),
        (lambda p: p["tactile_record"].update(resolution_step=7), "7 is no integer stride"),
        (lambda p: p["tactile_record"].update(resolution_step=True), "True is no integer stride"),
        (lambda p: p["tactile_record"].update(resolution_step=2), "not the tactile_record's"),
        (lambda p: _shape(p).__setitem__(0, 4), "not the tactile_record's"),
        (
            lambda p: p["processes"][PROCESS.POLICY]["input_dtypes"].update(
                {PORT.TACTILE_DEFORM_RAW: "torch.float32"}
            ),
            "must carry torch.uint8",
        ),
    ],
    ids=[
        "port",
        "anchors",
        "empty",
        "duplicate",
        "non-string",
        "driver-missing",
        "driver-other",
        "driver-duplicate",
        "blur",
        "stride",
        "bool-stride",
        "grid",
        "fingers",
        "dtype",
    ],
)
def test_refuse_tactile_record_disagreeing_with_its_port(
    tactile_plan: dict[str, Any], edit: Callable[[dict[str, Any]], object], problem: str
) -> None:
    edit(tactile_plan)
    (line,) = _problems(tactile_plan)
    assert problem in line


def test_refuse_plan_file_naming_the_file(plan: dict[str, Any], tmp_path: Path) -> None:
    del plan["camera_records"]
    path = tmp_path / "deployment_plan.json"
    path.write_text(json.dumps(plan))
    with pytest.raises(PlanSchemaError, match=str(path)):
        load_plan(path)


def test_drift_running_declaration_is_accepted(ka_head: Head) -> None:
    program = ka_head.program
    verify_plan_digest(
        ka_head.plan, plan_declaration_digest(program.graph, program.deployment_plan)
    )


@pytest.mark.parametrize(
    "recorded",
    ["v2:0123456789abcdef", "0123456789abcdef"],
    ids=["another_declaration", "v1_digest"],
)
def test_drift_digest_is_refused_naming_both(
    plan: dict[str, Any], ka_head: Head, recorded: str
) -> None:
    program = ka_head.program
    running = plan_declaration_digest(program.graph, program.deployment_plan)
    plan["plan_digest"] = recorded
    with pytest.raises(PlanSchemaError) as caught:
        verify_plan_digest(plan, running)
    message = str(caught.value)
    assert repr(recorded) in message
    assert repr(running) in message
    assert REEXPORT in message


class _StepNode(ProgressiveStatefulNode):
    def __init__(self, cfg: NodeCfg, *, u: Any) -> None:
        self.u = u
        self.q = OutTensor()

    def reset(self, env_ids: Any = None) -> None:
        self.q = torch.zeros(2)

    def step(self) -> None:
        self.q = self.q + self.u


@dataclass(kw_only=True)
class _StepCfg(NodeCfg):
    class_type = _StepNode


class _DoubleNode(Node):
    """An output no training reader computes, its buffer undeclared."""

    def __init__(self, cfg: NodeCfg, *, x: Any) -> None:
        self.x = x
        self.out = OutTensor()

    def compute(self) -> None:
        self.out = 2.0 * self.x


@dataclass(kw_only=True)
class _DoubleCfg(NodeCfg):
    class_type = _DoubleNode


class _DeclaredDoubleNode(_DoubleNode):
    """The same output with its buffer declared."""

    def __init__(self, cfg: NodeCfg, *, x: Any) -> None:
        self.x = x
        self.out = OutTensor(shape=(2,), dtype=torch.float32)


@dataclass(kw_only=True)
class _DeclaredDoubleCfg(NodeCfg):
    class_type = _DeclaredDoubleNode


def _export_unread_output(doubled_cfg: NodeCfg) -> dict[str, Any]:
    with build("unread_output") as g:
        u = external("u", shape=(2,))
        stepped = _StepCfg().make(u=u)
        doubled = doubled_cfg.make(x=stepped.q)
        processes = [
            Process("robot", inputs={"u": u}, outputs={"q": stepped.q, "doubled": doubled.out})
        ]
    regions = validate_deployment(g, processes)

    def pre_physics_step(actions: torch.Tensor) -> None:
        u.set(actions)
        stepped.step()

    program = g.program(pre_physics_step=pre_physics_step)
    program.setup(warmup_args={"pre_physics_step": (torch.zeros(2),)})
    return export_deployment_plan(g, program, processes, regions)


def test_refuse_port_without_a_buffer_at_export() -> None:
    with pytest.raises(
        RuntimeError,
        match=r"port 'doubled' \(ref 'doubled\.out'\) of process 'robot' has no buffer at plan "
        r"export",
    ):
        _export_unread_output(_DoubleCfg())


def test_export_of_a_declared_unread_output_records_it() -> None:
    proc = _export_unread_output(_DeclaredDoubleCfg())["processes"]["robot"]
    assert proc["output_shapes"] == {"q": [], "doubled": []}
    assert proc["output_dtypes"] == {"q": "torch.float32", "doubled": "torch.float32"}


# ── c3: the scaffold and the frozen ports ─────────────────────────────────────────────────


def test_scaffold_is_the_registered_cfg_on_one_env() -> None:
    env = program_scaffold(KA_LIFT, "cpu", [])
    cfg = env.cfg
    assert (env.num_envs, cfg.scene.num_envs, cfg.sim.device, env.device) == (1, 1, "cpu", "cpu")
    assert env.episode_length_buf.shape == (1,)
    assert env.episode_length_buf.dtype == torch.long
    assert env.step_dt == cfg.sim.dt * cfg.decimation
    assert env.max_episode_length == math.ceil(cfg.episode_length_s / env.step_dt)
    # the registered task's own timing: 10 s at a 1/120 s physics step and decimation 2
    assert (cfg.episode_length_s, cfg.decimation, env.max_episode_length) == (10.0, 2, 600)


def test_scaffold_override_lands_before_the_freeze() -> None:
    env = program_scaffold(KA_LIFT, "cpu", ["env.episode_length_s=5.0"])
    assert env.cfg.episode_length_s == 5.0
    assert env.max_episode_length == 300
    with pytest.raises(FrozenInstanceError, match="frozen"):
        env.cfg.episode_length_s = 6.0


def test_scaffold_override_of_the_physics_step_moves_the_control_period() -> None:
    env = program_scaffold(KA_LIFT, "cpu", ["env.sim_dt=0.01", "env.sim.dt=0.01"])
    assert env.step_dt == pytest.approx(0.02)
    assert env.max_episode_length == 500


def test_scaffold_replays_the_tokens_the_training_entry_records() -> None:
    run = SimpleNamespace(
        env={"episode_length_s": 5.0, "enable_adr": False, "sim_dt": 0.01, "sim": {"dt": 0.01}},
        task_overrides=[],
    )
    tokens = deployment_env_hydra_args(run, [])
    env = program_scaffold(KA_LIFT, "cpu", tokens)
    cfg = env.cfg
    assert (cfg.episode_length_s, cfg.enable_adr, cfg.sim_dt, cfg.sim.dt) == (
        5.0,
        False,
        0.01,
        0.01,
    )
    assert env.max_episode_length == 250


def test_scaffold_selects_a_preset_by_name() -> None:
    assert program_scaffold(KA_LIFT, "cpu", []).cfg.renderer_cfg.renderer_type == "isaac_rtx"
    env = program_scaffold(KA_LIFT, "cpu", ["presets=newton_renderer"])
    assert env.cfg.renderer_cfg.renderer_type == "newton_warp"


@pytest.mark.parametrize(
    ("tokens", "named"),
    [
        (["env.no_such_field=1"], "no_such_field"),
        (["env.robot_cfg={}"], "structural"),
        (["env.hand_pca_offset=[0]"], "declares no field 'hand_pca_offset'"),
        (["agent.lr=1"], "agent.lr=1"),
        (["env.renderer_cfg=newton_renderer"], "env.renderer_cfg=newton_renderer"),
    ],
    ids=["unknown_field", "structural_field", "retired_field", "non_env_token", "preset_by_path"],
)
def test_scaffold_override_it_cannot_apply_fails_loud(tokens: list[str], named: str) -> None:
    with pytest.raises(ScaffoldError, match=named):
        program_scaffold(KA_LIFT, "cpu", tokens)


def test_scaffold_builds_each_robot_process_of_the_plan(ka_head: Head) -> None:
    for process in ROBOT_PROCESSES:
        env = program_scaffold(KA_LIFT, "cpu", [])
        env.cfg.deploy_build = deploy_build_for(ka_head.plan, process)
        program = env.cfg.build_program(env)
        assert program.graph.name == ka_head.plan["graph"]


_KIT_FREE = r"""
import sys

class _KitBlocker:
    # pxr (usd-core) is not Kit: a USD-backed profile parses its model at build.
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("isaaclab", "isaacsim", "omni", "carb"):
            raise ImportError(f"BLOCKED (Kit-free program scaffold test): {name}")
        return None

sys.meta_path.insert(0, _KitBlocker())

from dextrah.assets.trees import bind_trees, fabrics_tree_pins, task_trees
from dextrah.deployment.program.ports import input_specs, output_specs
from dextrah.deployment.program.scaffold import program_scaffold
from dextrah.deployment.program.schema import load_plan
from dextrah.envs import register_task
from dextrah.program.deploy import deploy_build_for

plan_path, task = sys.argv[1:]
register_task(task)
bind_trees(fabrics_tree_pins(task_trees(task)), pinned_by="fabrics-sim robot_trees.yaml")
plan = load_plan(plan_path)
for process in ("policy", "fabric"):
    env = program_scaffold(task, "cpu", ["env.episode_length_s=5.0", "presets=newton_renderer"])
    assert env.max_episode_length == 300, env.max_episode_length
    env.cfg.deploy_build = deploy_build_for(plan, process)
    env.cfg.build_program(env)
    assert input_specs(plan, process) and output_specs(plan, process)
print("KIT-FREE-PROGRAM-SCAFFOLD-OK")
"""


def test_scaffold_schema_and_ports_run_without_isaaclab(ka_head: Head, tmp_path: Path) -> None:
    """The robot hosts have no Isaac Lab: the scaffold adds dex-rl's override applier and the
    training override checks to the robot import path, and the deploy build runs on it."""
    path = tmp_path / "deployment_plan.json"
    path.write_text(json.dumps(ka_head.plan))
    result = subprocess.run(
        [sys.executable, "-c", _KIT_FREE, str(path), KA_LIFT],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert "KIT-FREE-PROGRAM-SCAFFOLD-OK" in result.stdout, (
        f"stdout: {result.stdout[-800:]}\nstderr: {result.stderr[-1500:]}"
    )


def _frozen_plan(**over: Any) -> dict[str, Any]:
    proc_plan = {"frozen": ["cal"], "frozen_nominals": {}, "inputs": {"cal": "calib.out"}}
    proc_plan.update(over)
    return proc_plan


@pytest.mark.parametrize("field", ["frozen", "frozen_nominals"])
def test_frozen_resolution_requires_exported_fields(field: str) -> None:
    proc = _frozen_plan()
    del proc[field]
    meta = CheckpointMetadata(frozen_ports={"calib.out": [9.0]})
    with pytest.raises(KeyError, match=field):
        resolve_frozen_statics(proc, "fabric", meta, "meta.pkl", "cpu")


def test_frozen_plan_nominal_wins_over_the_sidecar() -> None:
    meta = CheckpointMetadata(frozen_ports={"calib.out": [9.0]})
    values, sources = resolve_frozen_statics(
        _frozen_plan(frozen_nominals={"cal": [[1.0, 2.0]]}), "fabric", meta, "m_meta.pkl", "cpu"
    )
    assert sources == {"cal": "plan-nominal"}
    assert values["cal"].tolist() == [[1.0, 2.0]]


def test_frozen_sidecar_value_pins_the_port() -> None:
    meta = CheckpointMetadata(frozen_ports={"calib.out": [9.0]})
    values, sources = resolve_frozen_statics(_frozen_plan(), "fabric", meta, "m_meta.pkl", "cpu")
    assert sources == {"cal": "sidecar"}
    assert values["cal"].tolist() == [9.0]


@pytest.mark.parametrize(
    ("meta", "cause"),
    [
        (None, "MISSING SIDECAR"),
        (
            CheckpointMetadata(frozen_ports_errors={"calib.out": "GraphError: never computed"}),
            "SIDECAR OMITTED.*never computed.*NOT a stale sidecar",
        ),
        (CheckpointMetadata(frozen_ports={"other.out": [1.0]}), "STALE SIDECAR"),
    ],
    ids=["no_sidecar", "save_time_failure", "stale_sidecar"],
)
def test_frozen_port_neither_pins_raises_naming_it(
    meta: CheckpointMetadata | None, cause: str
) -> None:
    with pytest.raises(FrozenPortError, match=cause) as caught:
        resolve_frozen_statics(_frozen_plan(), "fabric", meta, "m_meta.pkl", "cpu")
    assert "'cal'" in str(caught.value)
    assert "'fabric'" in str(caught.value)


def test_frozen_values_of_every_deployable_case_fit_the_plan(head: Head) -> None:
    """Every frozen port of each robot process pins from the plan's nominal or the sidecar a
    checkpoint save writes, at the shape and dtype the plan sizes its buffer with."""
    meta = CheckpointMetadata.from_program(head.program, task=head.case.id)
    for process in ROBOT_PROCESSES:
        proc_plan = head.plan["processes"][process]
        values, sources = resolve_frozen_statics(proc_plan, process, meta, "m_meta.pkl", "cpu")
        assert set(values) == set(proc_plan["frozen"]), process
        for port, value in values.items():
            nominal = port in proc_plan["frozen_nominals"]
            assert sources[port] == ("plan-nominal" if nominal else "sidecar"), (process, port)
            spec = input_specs(head.plan, process)[port]
            assert (tuple(value.shape), value.dtype) == (spec.shape, spec.dtype), (process, port)


# ── c4: the port specs ────────────────────────────────────────────────────────────────────


def test_every_program_cfg_reads_its_deploy_build_from_the_cfg(task_case: TaskCase) -> None:
    """A deploy host selects its process one way only: it sets ``cfg.deploy_build`` and calls
    ``build_program(env)``. No builder takes the build as an argument."""
    build_program = type(task_case.cfg_factory()).build_program
    assert list(inspect.signature(build_program).parameters) == ["self", "env"]


def test_no_program_builder_takes_a_deploy_build() -> None:
    """The registered builders read the host's build from the cfg (``deployment_build``)."""
    registry.get_program_builder("lift")  # loads the installed task package
    takers = {
        name
        for name, registration in registry.registered_builders().items()
        if registration.module.startswith("dextrah.")
        and "deploy" in inspect.signature(registration.builder).parameters
    }
    assert takers == set()


def test_heads_are_every_case_with_a_deployment_plan(task_case: TaskCase) -> None:
    _, program = _build_case(task_case)
    plan = declared_plan(program, task_case.id)
    if plan is None:
        robot_processes = ()
    else:
        robot_processes = tuple(proc.name for proc in plan if not proc.privileged)
    assert task_case.deploy_ids == robot_processes
    assert (task_case in DEPLOY_CASES) == bool(robot_processes)


def test_ports_specs_are_the_training_buffers_at_batch_one(head: Head) -> None:
    for process in head.case.deploy_ids:
        for direction, specs in (
            ("inputs", input_specs(head.plan, process)),
            ("outputs", output_specs(head.plan, process)),
        ):
            buffers = _port_buffers(head, process, direction)
            assert set(specs) == set(buffers), (process, direction)
            for port, buffer in buffers.items():
                shape = () if buffer.dim() == 0 else (1, *buffer.shape[1:])
                assert specs[port] == PortSpec(shape, buffer.dtype), (process, port)
        # the streams the robot host is fed are PORT names, the vocabulary its transports key on.
        # Outputs are not held to it: PORT is exactly the contract's port sets (test_contract.py).
        frozen = head.plan["processes"][process]["frozen"]
        streams = set(input_specs(head.plan, process)) - set(frozen)
        assert streams <= PORT_NAMES, (process, streams - PORT_NAMES)


def test_ports_specs_follow_the_plan(plan: dict[str, Any]) -> None:
    policy = plan["processes"][PROCESS.POLICY]
    policy["input_shapes"][PORT.IMG_LEFT_RAW] = [7, 9, 3]
    policy["input_dtypes"][PORT.IMG_LEFT_RAW] = "torch.int16"
    policy["output_shapes"][PORT.LAST_ACTIONS] = [5]
    assert input_specs(plan, PROCESS.POLICY)[PORT.IMG_LEFT_RAW] == PortSpec(
        (1, 7, 9, 3), torch.int16
    )
    assert output_specs(plan, PROCESS.POLICY)[PORT.LAST_ACTIONS] == PortSpec((1, 5), torch.float32)


def _string_literals(tree: ast.AST) -> list[str]:
    """Every string constant but the docstrings."""
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                docstrings.add(id(body[0].value))
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
    ]


def test_ports_module_holds_no_robot_name_or_port_name_dtype_table() -> None:
    tree = ast.parse(Path(ports.__file__).read_text())
    robots = ("kuka", "allegro", "rizon", "sharpa")
    named = [
        s for s in _string_literals(tree) if s in PORT_NAMES or any(r in s.lower() for r in robots)
    ]
    assert named == []
    dtypes = {name for name, value in vars(torch).items() if isinstance(value, torch.dtype)}
    spelled = [
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "torch"
        and node.attr in dtypes
    ]
    assert spelled == []
