"""Kit-free contracts shared by every discovered task case."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
import torch
from dex_tensors.engine import (
    AuditError,
    Feedback,
    GraphError,
    Program,
    ProgressiveStatefulNode,
    Tick,
    build,
    external,
)

from dextrah.envs.dex_program_env import DexProgramEnv
from dextrah.envs.renderer_cfg import DextrahRendererCfg
from dextrah.nodes.camera_rig import resolve_camera_rig
from dextrah.nodes.fabric import FabricNode
from dextrah.nodes.kinematics import ConstantsNodeCfg
from dextrah.nodes.scene.adr_stepper import ADRStepperNodeCfg
from dextrah.nodes.scene.articulation import ArticulationSourceNodeCfg
from dextrah.nodes.scene.mesh_object import MeshObjectSourceNodeCfg
from dextrah.nodes.scene.primitive_object import PrimitiveObjectSourceNodeCfg
from dextrah.nodes.scene.table import TableSourceNodeCfg
from dextrah.nodes.scene.visual_randomization import VisualRandomizationNodeCfg
from dextrah.program.bases import Info
from dextrah.program.checks import check_reset_order
from dextrah.program.contract import PlanHandle, check_contract
from dextrah.program.deploy import (
    NO_DEPLOY,
    export_deployment_plan,
    validate_deployment,
)
from dextrah.program.mesh_colliders import AuthoredMeshHull
from dextrah.program.obs_layout import (
    ObsLayout,
    ObsPart,
    RoleObs,
    observation_catalog,
    validate_observation_catalog,
)
from dextrah.program.specs.insertion import PEG93_CONVEX_PARTS
from dextrah.robots import robot_cell
from dextrah.robots.base import RobotProfile, create_action_layout
from dextrah.robots.cell import active_hand
from dextrah.sensors.camera import OpenCvFisheyeLens
from dextrah.tasks.action_fabric import ActionFabric
from dextrah.tasks.curriculum import Curriculum
from dextrah.tasks.deploy_plan import standard_robot_plan
from dextrah.tasks.lift import LiftScene, PrimitiveSpawnFrame
from dextrah.tasks.nodes.actions import LastActionsNodeCfg
from dextrah.tasks.nodes.params import WrenchNode
from dextrah.tasks.nodes.rewards import RewardAggregatorNodeCfg, TrueObjectiveNodeCfg
from dextrah.tasks.robot_sensing import RobotSensing
from dextrah.tasks.success_chain import SuccessChain
from dextrah.tasks.table_workspace import TableWorkspace, widest_spawn_width
from dextrah.tasks.vision import Vision
from dextrah.training.dex_rl_artifacts import checkpoint_metadata_for_env
from tests.program.cpu_boundary import apply_cpu_boundary, simulator_input_keys
from tests.program.fakes import _fake_distill_env, scene_setup

if TYPE_CHECKING:
    from dextrah.envs.program_env_cfg import ProgramEnvCfg
    from tests.program.conftest import TaskCase

# Progressive nodes stepped once per physics substep: the clock, and the wrench
# (re-rolled every substep to follow the physics clock).
PER_SUBSTEP_NODE_TYPES = (Tick, WrenchNode)


def expected_steps_for(program: Program, cfg: ProgramEnvCfg) -> dict[ProgressiveStatefulNode, int]:
    """Steps per cycle (one env step) of every progressive node in ``program.graph``.

    The suite's oracle, stated independently of what a family passes to
    ``Program(expected_steps=...)``: the clock and the wrench fire once per
    physics substep (``cfg.decimation`` times per cycle); the fabric advances
    exactly one target wave per env step; every other progressive node (the
    measurement-side transitions) steps once. Inert stand-ins of a deploy
    build never step and are not listed.
    """
    expected: dict[ProgressiveStatefulNode, int] = {}
    for node in program.graph.nodes.values():
        if not isinstance(node, ProgressiveStatefulNode):
            continue
        if isinstance(node, PER_SUBSTEP_NODE_TYPES):
            expected[node] = cfg.decimation
        else:
            expected[node] = 1
    return expected


def _build_case(task_case: TaskCase) -> tuple[SimpleNamespace, Program]:
    from tests.program.conftest import fake_env_for

    env = fake_env_for(task_case.cfg_factory())
    return env, env.cfg.build_program(env)


def _audit_program(
    program: Program, cfg: ProgramEnvCfg, expected_steps: dict | None = None
) -> Program:
    """The family's program under the suite's own step oracle: the same graph, entries and
    plan, counted against what the suite derives rather than what the family declared."""
    if expected_steps is None:
        expected_steps = expected_steps_for(program, cfg)
    entries = {name: getattr(program, name) for name in program.entry_names}
    return Program(
        program.graph,
        entries,
        expected_steps=expected_steps,
        deployment=program.deployment_plan,
        regions=program.deployment_regions,
    )


def _pin_cut_values(
    task_case: TaskCase, env: SimpleNamespace, program: Program, monkeypatch: pytest.MonkeyPatch
) -> dict[str, torch.Tensor]:
    apply_cpu_boundary(program, monkeypatch)
    values = task_case.cut_values(env.num_envs)
    for key, value in values.items():
        program.graph.pin(program.graph.ref(key), value)
    return values


def _dry_cycle(env: SimpleNamespace, program: Program) -> None:
    actions = torch.zeros(env.num_envs, create_action_layout(env.profile).total_dim)
    program.setup(
        warmup_args={"pre_physics_step": (actions,)},
        warmup_repeats={"apply_action": env.cfg.decimation},
    )


def _setup_case(
    task_case: TaskCase, env: SimpleNamespace, program: Program, monkeypatch: pytest.MonkeyPatch
) -> Program:
    """Pin the simulator stand-ins and run the dry cycle twice at the cadence the suite
    drives: once on the family's own program, whose declared expected_steps the engine
    audits there (the program training and deployment ship with), then on the audited
    program under the suite's oracle; returns the latter, which every driven test runs."""
    values = _pin_cut_values(task_case, env, program, monkeypatch)
    task_case.layouts.check(program.observation_refs())
    _dry_cycle(env, program)
    audit = _audit_program(program, env.cfg)
    _dry_cycle(env, audit)
    required = simulator_input_keys(audit)
    assert set(values) == required, (
        f"simulator inputs: missing {sorted(required - values.keys())}; extra {sorted(values.keys() - required)}"
    )
    return audit


@pytest.fixture
def built_case(task_case: TaskCase) -> tuple[SimpleNamespace, Program]:
    return _build_case(task_case)


@pytest.fixture(scope="module")
def shared_case(
    module_case: tuple[TaskCase, pytest.MonkeyPatch],
) -> tuple[TaskCase, SimpleNamespace, Program]:
    """The case's program built once for the module's checks that only read it."""
    task_case, _ = module_case
    return task_case, *_build_case(task_case)


@pytest.fixture(scope="module")
def shared_ready_case(
    module_case: tuple[TaskCase, pytest.MonkeyPatch],
) -> tuple[TaskCase, SimpleNamespace, Program]:
    """The case's audited program after its dry cycles, set up once for the module's checks
    that only read it; a test that drives cycles takes ``ready_case``."""
    task_case, patch = module_case
    env, program = _build_case(task_case)
    return task_case, env, _setup_case(task_case, env, program, patch)


@pytest.fixture
def ready_case(
    task_case: TaskCase,
    built_case: tuple[SimpleNamespace, Program],
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[SimpleNamespace, Program]:
    env, program = built_case
    return env, _setup_case(task_case, env, program, monkeypatch)


def test_case_builds_and_satisfies_contract(
    shared_case: tuple[TaskCase, SimpleNamespace, Program],
) -> None:
    task_case, env, program = shared_case
    assert isinstance(program, Program)
    assert env.profile.cfg.name == task_case.cell.profile_cfg.name
    check_contract(program.graph)


# The scene-node cfg fields the task builders resolve from ``env.cfg`` (cfg field ->
# ``env.cfg`` attribute path, dotted through its records and ``renderer_cfg``). An attribute
# a cfg may not hold reads as None, as the nodes read it before the move; a reposing cfg's
# spawn facts are its spec's (``REPOSING_SPEC_FIELDS``).
RENDERER_TYPE = "renderer_cfg.renderer_type"
ENV_FIELDS: dict[type, dict[str, str]] = {
    ArticulationSourceNodeCfg: {
        "reset_robots_on_first_only": "reset_robots_on_first_only",
        "robot_cfg": "robot_cfg",
        "renderer_type": RENDERER_TYPE,
    },
    PrimitiveObjectSourceNodeCfg: {"left_right_offset": "spawn.left_right_offset"},
    TableSourceNodeCfg: {
        "max_trans": "table.max_trans",
        "max_z_rotation": "table.max_z_rotation",
        "declared_pose": "table_pose_override",
    },
    MeshObjectSourceNodeCfg: {
        "table_half_extents": "table.half_extents",
        "objects_dir": "objects.dir",
        "spawn_objects_per_env": "objects.spawn_per_env",
        "renderer_type": RENDERER_TYPE,
    },
    VisualRandomizationNodeCfg: {"renderer_type": RENDERER_TYPE},
    ADRStepperNodeCfg: {
        name: name
        for name in (
            "adr_cfg_dict",
            "adr_custom_cfg_dict",
            "starting_adr_increments",
            "enable_adr",
            "enable_adr_advancement",
            "num_adr_increments",
            "success_for_adr",
            "min_steps_for_dr_change",
        )
    },
}


# The spawn facts a reposing builder reads from its spec (a single arm: no left/right
# offset; the spec's USD or primitive, no mesh library; the spec's spawn mode, per backend
# when the spec leaves it unset).
REPOSING_SPEC_FIELDS: dict[str, Callable[[Any], object]] = {
    "objects.spawn_per_env": lambda cfg: cfg.spawns_objects_per_env(),
    "objects.dir": lambda cfg: None,
    "spawn.left_right_offset": lambda cfg: 0.0,
}


def _public(part: object) -> dict[str, object]:
    """A shared part's public attributes: the standard robot plan reads only those."""
    return {name: value for name, value in vars(part).items() if not name.startswith("_")}


def _env_value(env_cfg: object, attr: str) -> object:
    if hasattr(env_cfg, "reposing_spec") and attr in REPOSING_SPEC_FIELDS:
        return REPOSING_SPEC_FIELDS[attr](env_cfg)
    head, _, rest = attr.partition(".")
    value = getattr(env_cfg, head, None)
    return value if value is None or not rest else _env_value(value, rest)


def _check_env_fields(env: SimpleNamespace, program: Program) -> None:
    """Every built scene node's ``ENV_FIELDS`` carry ``env.cfg``'s values, the renderer
    among them."""
    renderers = set()
    for name, node in program.graph.nodes.items():
        cfg = vars(node).get("cfg")
        for field, attr in ENV_FIELDS.get(type(cfg), {}).items():
            node_value, env_value = getattr(cfg, field), _env_value(env.cfg, attr)
            assert node_value == env_value, (
                f"{name}: {field}={node_value!r}, env.cfg.{attr}={env_value!r}"
            )
            if attr == RENDERER_TYPE:
                renderers.add(node_value)
    assert renderers == {_env_value(env.cfg, RENDERER_TYPE)}


def test_scene_node_cfgs_carry_the_env_cfg_values(
    shared_case: tuple[TaskCase, SimpleNamespace, Program],
) -> None:
    """On the cases' own renderer (``fake_env_for``)."""
    _, env, program = shared_case
    _check_env_fields(env, program)


@pytest.mark.parametrize("renderer", ["ovrtx", "newton_warp"])
def test_scene_node_cfgs_carry_the_env_cfg_values_on_every_renderer(
    task_case: TaskCase, renderer: str
) -> None:
    """On the other two renderers; a per-env object spawn and a sub-prim mesh refuse
    newton_warp when the program is built."""
    from tests.program.conftest import fake_env_for

    env = fake_env_for(task_case.cfg_factory())
    presets = DextrahRendererCfg()
    presets = {"ovrtx": presets.ovrtx, "newton_warp": presets.newton_renderer}
    env.cfg.renderer_cfg = presets[renderer]
    if renderer == "ovrtx" and any(
        isinstance(task_case.cell.cameras[stream.camera].lens, OpenCvFisheyeLens)
        for stream in env.cfg.cameras.values()
    ):
        with pytest.raises(ValueError, match="renders on isaac_rtx or newton_warp, not 'ovrtx'"):
            env.cfg.build_program(env)
        return
    try:
        program = env.cfg.build_program(env)
    except ValueError as error:
        assert renderer == "newton_warp", error
        if _env_value(env.cfg, "objects.spawn_per_env"):
            assert "spawn_objects_per_env=True is incompatible with the newton_warp" in str(error)
        else:
            assert "usd_subprim_path='/World/Male' has no newton_warp" in str(error)
        return
    _check_env_fields(env, program)


# The registered tasks whose mesh object Newton collides as peg93's committed convex parts:
# the KA and RS FMB insertion tasks, whose peg the authored mesh's one hull keeps out of the
# board's slot. Every other task's mesh object collides as its authored mesh's hull.
PEG93_CONVEX_PARTS_TASKS = frozenset(
    {
        "Dextrah-KukaAllegro-Cspace-FMB-Program",
        "Dextrah-KukaAllegro-Cspace-FMB-BC-Program",
        "Dextrah-KukaAllegro-Cspace-FMB-Distill-Vision-Program",
        "Dextrah-RizonSharpa-Cspace-FMB-Program",
        "Dextrah-RizonSharpa-Cspace-FMB-BC-Program",
        "Dextrah-RizonSharpa-Cspace-FMB-Contact-Penalties-Program",
        "Dextrah-RizonSharpa-Cspace-FMB-Contact-Penalties-BC-Program",
        "Dextrah-RizonSharpa-Cspace-FMB-Distill-Vision-Program",
        "Dextrah-RizonSharpa-Cspace-FMB-Distill-Visuotactile-Program",
    }
)


def test_mesh_sources_state_their_newton_collider(
    shared_case: tuple[TaskCase, SimpleNamespace, Program],
) -> None:
    """The collider record each built mesh source carries, against the task list above."""
    task_case, _, program = shared_case
    colliders = [
        node.cfg.newton_collider
        for node in program.graph.nodes.values()
        if isinstance(vars(node).get("cfg"), MeshObjectSourceNodeCfg)
    ]
    if task_case.id in PEG93_CONVEX_PARTS_TASKS:
        assert colliders == [PEG93_CONVEX_PARTS]
    else:
        assert all(collider == AuthoredMeshHull() for collider in colliders), colliders


def test_layouts_cover_every_channel(
    shared_case: tuple[TaskCase, SimpleNamespace, Program],
) -> None:
    task_case, _, program = shared_case
    task_case.layouts.check(program.observation_refs())


def test_every_task_stamps_its_table(
    shared_ready_case: tuple[TaskCase, SimpleNamespace, Program],
) -> None:
    """The table a task's builder packs from is the one its checkpoints record."""
    task_case, env, program = shared_ready_case
    assert dict(env.cfg.obs_layouts().roles) == dict(task_case.layouts.roles)
    record = env.cfg.observation_contract(program, env.profile)
    checkpoint_env = object.__new__(DexProgramEnv)
    checkpoint_env.program = program
    checkpoint_env.cfg = env.cfg
    checkpoint_env.observation_contract = record
    meta = checkpoint_metadata_for_env(checkpoint_env, task=task_case.id)
    assert meta.obs_contract == observation_catalog(record)


def test_no_channel_has_two_bindings(
    shared_case: tuple[TaskCase, SimpleNamespace, Program],
) -> None:
    _, _, program = shared_case
    bindings = {}
    for role, emitted in program.observation_refs().items():
        channels = emitted if isinstance(emitted, Mapping) else {role: emitted}
        for name, ref in channels.items():
            binding = (ref.node, ref.attr)
            assert bindings.setdefault(name, binding) == binding, name


def test_layout_guard_rejects_two_bindings() -> None:
    with build("conflicting_channels"):
        actions = external("actions", shape=(2, 1))
        first = LastActionsNodeCfg().make(action=actions)
        second = LastActionsNodeCfg().make(action=actions)
        refs = {"policy": {"shared": first.last_actions}, "critic": {"shared": second.last_actions}}
    layout = ObsLayout("shared", (ObsPart("shared", 1),))
    with pytest.raises(ValueError, match="channel 'shared'.*role 'critic'"):
        RoleObs(policy=layout, critic=layout).check(refs)


def test_setup_refuses_a_case_layout_that_differs_from_the_emitted_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The suite checks a case's declared channels against the role the program emits and
    reports both: the emitted channels, then the case's drifted ones."""
    from tests.program.cases.kuka_allegro_cspace_lift import CASE

    roles = dict(CASE.layouts.roles)
    layout = roles["policy"]
    parts = (replace(layout.parts[0], name="renamed"), *layout.parts[1:])
    roles["policy"] = replace(layout, parts=parts)
    case = replace(CASE, layouts=RoleObs(**roles))
    env, program = _build_case(case)
    with pytest.raises(
        ValueError, match=r"role 'policy' emits \('joint_pos_noisy', .*declares \('renamed', "
    ):
        _setup_case(case, env, program, monkeypatch)


def _case_module(
    directory: Path, monkeypatch: pytest.MonkeyPatch, name: str, case: TaskCase | None
) -> None:
    module = ModuleType(f"tests.program.cases.{name}")
    if case is not None:
        module.CASE = case
    (directory / f"{name}.py").write_text("")
    monkeypatch.setitem(sys.modules, module.__name__, module)


def test_discovery_takes_the_registry_as_the_task_list(
    task_case: TaskCase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One case per registered program task, found from the directory alone: no hand list
    of cases beside ``list_tasks``."""
    from tests.program import conftest as registry

    second = replace(task_case, id="Additional-Program")
    monkeypatch.setattr(registry, "CASES_DIR", tmp_path)
    monkeypatch.setattr(
        registry, "registered_program_task_ids", lambda: ("Additional-Program", task_case.id)
    )
    _case_module(tmp_path, monkeypatch, "first", task_case)
    _case_module(tmp_path, monkeypatch, "second", second)
    assert registry.discover_cases() == (task_case, second)


@pytest.mark.parametrize(
    "invalid",
    (
        "missing_case",
        "multiple_cases",
        "duplicate_id",
        "empty_registry",
        "uncovered_task",
        "unregistered_case",
    ),
)
def test_discovery_rejects_invalid_registry(
    task_case: TaskCase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid: str
) -> None:
    from tests.program import conftest as registry

    monkeypatch.setattr(registry, "CASES_DIR", tmp_path)
    if invalid == "uncovered_task":
        monkeypatch.setattr(
            registry, "registered_program_task_ids", lambda: (task_case.id, "Uncovered-Program")
        )
        _case_module(tmp_path, monkeypatch, "first", task_case)
        with pytest.raises(ValueError, match="without a case module.*Uncovered-Program"):
            registry.discover_cases()
    elif invalid == "unregistered_case":
        monkeypatch.setattr(registry, "registered_program_task_ids", lambda: (task_case.id,))
        _case_module(tmp_path, monkeypatch, "first", task_case)
        _case_module(tmp_path, monkeypatch, "second", replace(task_case, id="Unregistered-Program"))
        with pytest.raises(
            ValueError, match="does not hold as program tasks.*Unregistered-Program"
        ):
            registry.discover_cases()
    elif invalid == "missing_case":
        _case_module(tmp_path, monkeypatch, "broken", None)
        with pytest.raises(TypeError, match="broken.py.*TaskCase"):
            registry.discover_cases()
    elif invalid == "multiple_cases":
        _case_module(tmp_path, monkeypatch, "broken", task_case)
        sys.modules["tests.program.cases.broken"].SECOND = replace(task_case, id="second")
        with pytest.raises(TypeError, match="broken.py.*exactly one TaskCase"):
            registry.discover_cases()
    elif invalid == "duplicate_id":
        _case_module(tmp_path, monkeypatch, "first", task_case)
        _case_module(tmp_path, monkeypatch, "second", task_case)
        with pytest.raises(ValueError, match="case id.*already declared"):
            registry.discover_cases()
    elif invalid == "empty_registry":
        with pytest.raises(ValueError, match="no task cases"):
            registry.discover_cases()
    else:
        raise AssertionError(invalid)


def test_feedback_must_close_before_build_exit() -> None:
    with pytest.raises(GraphError, match="unconnected Feedback"):
        with build("open_feedback"):
            feedback = Feedback()
            LastActionsNodeCfg().make(action=feedback, name="actions")


@pytest.mark.parametrize("drift", ("missing", "extra"))
def test_cpu_boundary_rejects_cut_drift(
    task_case: TaskCase,
    built_case: tuple[SimpleNamespace, Program],
    monkeypatch: pytest.MonkeyPatch,
    drift: str,
) -> None:
    env, program = built_case
    values = task_case.cut_values(env.num_envs)
    if drift == "missing":
        key = sorted(values)[0]
        del values[key]
    elif drift == "extra":
        # Stateless output buffers acquire their shapes during the dry cycle.
        _setup_case(task_case, env, program, monkeypatch)
        key = next(
            program.graph.ref_key(ref)
            for role, emitted in program.observation_refs().items()
            for ref in (emitted.values() if isinstance(emitted, Mapping) else (emitted,))
            if program.graph.ref_key(ref) not in values
        )
        values[key] = torch.zeros_like(program.graph.buffer(key))
        env, program = _build_case(task_case)
    else:
        raise AssertionError(drift)
    broken_case = replace(task_case, cut_values=lambda _: values)
    with pytest.raises(AssertionError, match=rf"simulator inputs: .*{drift}.*{re.escape(key)}"):
        _setup_case(broken_case, env, program, monkeypatch)


def test_two_driven_cycles_complete(
    task_case: TaskCase, ready_case: tuple[SimpleNamespace, Program]
) -> None:
    """Two cycles after the dry one, each counted against the suite's oracle: the fabric
    advances once per target wave, the clock and the wrench once per substep."""
    env, program = ready_case
    action_dim = create_action_layout(env.profile).total_dim
    for value in (0.2, -0.4):
        actions = torch.full((env.num_envs, action_dim), value)
        program.pre_physics_step(actions)
        for _ in range(env.cfg.decimation):
            program.apply_action()
        terminated, truncated = program.get_dones()
        rewards, _ = program.get_rewards()
        observations, _ = program.get_observations()
        assert terminated.shape == truncated.shape == rewards.shape == (env.num_envs,)
        assert torch.isfinite(rewards).all()
        for role, emitted in observations.items():
            for value in emitted.values() if isinstance(emitted, Mapping) else (emitted,):
                assert value.shape[0] == env.num_envs
                assert torch.isfinite(value).all()
        program.assert_cycle_complete()


@pytest.mark.parametrize("drift", ("fabric_twice", "substep_once"))
def test_cycle_audit_rejects_a_wrong_count(
    task_case: TaskCase,
    built_case: tuple[SimpleNamespace, Program],
    monkeypatch: pytest.MonkeyPatch,
    drift: str,
) -> None:
    """The oracle is load-bearing: a count off by one on the fabric or a per-substep node (the
    wrench, or the clock in a program that applies none) fails the dry cycle naming the node,
    its count and the expectation."""
    env, program = built_case
    _pin_cut_values(task_case, env, program, monkeypatch)
    expected = expected_steps_for(program, env.cfg)
    names = {node: name for name, node in program.graph.nodes.items()}
    if drift == "fabric_twice":
        node = next(node for node in expected if isinstance(node, FabricNode))
        expected[node], actual = 2, 1
    elif drift == "substep_once":
        per_substep = [node for node in expected if isinstance(node, PER_SUBSTEP_NODE_TYPES)]
        node = next((node for node in per_substep if isinstance(node, WrenchNode)), per_substep[0])
        expected[node], actual = 1, env.cfg.decimation
    else:
        raise AssertionError(drift)
    audit = _audit_program(program, env.cfg, expected)
    with pytest.raises(
        AuditError,
        match=rf"{names[node]}: {actual} step\(s\) this cycle \(expected {expected[node]}\)",
    ):
        _dry_cycle(env, audit)


def test_reset_reads_are_declared(
    shared_ready_case: tuple[TaskCase, SimpleNamespace, Program],
) -> None:
    """No reset read re-derives onto owned state that resets after it — directly from a
    refreshing source or through a chain — on the CPU build (simulator sources cut); the
    held bindings a task does rely on are pinned per case in test_reset_order.py, and the
    articulation's real reset is audited in test_scene_nodes_reset.py."""
    _, _, program = shared_ready_case
    check_reset_order(program)


def test_dry_cycle_records_the_structural_observation_contract(
    shared_ready_case: tuple[TaskCase, SimpleNamespace, Program],
) -> None:
    """Every declared role's record resolves from the dry cycle's tensors: each channel's basis
    keys name coordinates the case's robot and cameras supply, and its tensors match the
    declared widths, and the record is plain data a checkpoint sidecar carries
    (``ProgramEnvCfg.observation_contract``, which ``DexProgramEnv`` stores)."""
    task_case, env, program = shared_ready_case
    record = env.cfg.observation_contract(program, env.profile)
    assert record.keys() == task_case.layouts.roles.keys()
    validate_observation_catalog(observation_catalog(record), source=task_case.id)


def test_deploy_plan_validates_and_exports(
    shared_ready_case: tuple[TaskCase, SimpleNamespace, Program],
) -> None:
    task_case, _, program = shared_ready_case
    if not task_case.deploy_ids:
        assert program.deployment_plan is NO_DEPLOY
        return
    handle = PlanHandle.find(program)
    assert handle is not None
    assert tuple(proc.name for proc in handle.robot_processes()) == task_case.deploy_ids
    regions = validate_deployment(program.graph, program.deployment_plan)
    assert regions == program.deployment_regions
    exported = export_deployment_plan(program.graph, program, program.deployment_plan, regions)
    assert json.loads(json.dumps(exported)) == exported


@pytest.mark.parametrize(
    "profile_name, action_mode",
    [
        pytest.param("kuka_allegro", "pose_pca", id="kuka_allegro-pose_pca"),
        pytest.param("kuka_allegro", "cspace", id="kuka_allegro-cspace"),
        pytest.param("rizon4s_sharpa", "pose_pca", id="rizon4s_sharpa-pose_pca"),
        pytest.param("rizon4s_sharpa", "cspace", id="rizon4s_sharpa-cspace"),
        pytest.param("droid_fr3", "pose", id="droid_fr3-pose"),
    ],
)
def test_every_block_builds_for_every_cell(profile_name: str, action_mode: str) -> None:
    """Compose the reusable blocks (and the lift's scene) directly for every robot cell and the
    action modes its profile supports, independent of a family's robot guard."""
    robot_cell_cfg = robot_cell(profile_name)
    env = _fake_distill_env()
    env.profile = RobotProfile(robot_cell_cfg.profile_cfg.replace(action_mode=action_mode))
    env.profile.load_urdf()
    profile, cfg = env.profile, env.cfg
    # the robot's own vetted stereo pair (its cell's camera names)
    cfg.cameras["right"].camera = {
        "kuka_allegro": "right",
        "rizon4s_sharpa": "center",
        "droid_fr3": "right",
    }[profile.cfg.name]
    hand = active_hand(profile.cfg)
    # a parallel gripper has no synergy basis: pose mode takes none
    hand_pca_eigenvectors = hand.pca.eigenvectors if hand.pca else None
    hand_pca_offset = hand.pca.offset if hand.pca else None
    world = {
        "kuka_allegro": "kuka_allegro_boxes",
        "rizon4s_sharpa": "rizon4s_sharpa_boxes",
        "droid_fr3": "droid_fr3_boxes",
    }[profile.cfg.name]
    # the table's USD and, inside it, the material shader the visual randomization recolours
    table_usd, table_shader_subpath = {
        "kuka_allegro": ("table.usd", "table/Looks/OmniPBR/Shader"),
        "rizon4s_sharpa": ("table.usd", "table/Looks/OmniPBR/Shader"),
        "droid_fr3": ("droid_table_large.usda", "table/geom/Looks/OmniPBR/Shader"),
    }[profile.cfg.name]
    layout = create_action_layout(profile)
    arm = profile.get_arm_config(0)
    with build("two_cell_blocks", profile=profile, info=Info(env.num_envs, env.device)) as graph:
        tick = Tick()
        curriculum = Curriculum(
            env,
            tick=tick,
            adr_custom_cfg_dict=cfg.adr_custom_cfg_dict,
            num_adr_increments=cfg.num_adr_increments,
            static_params_dict=cfg.static_params_dict,
            log_linear_paths=("fabric_params",),
        )
        scene = LiftScene(
            env,
            tick=tick,
            adr=curriculum.adr,
            reset_robots_on_first_only=False,
            joint_rand_lower=None,
            joint_rand_upper=None,
            use_mesh_objects=False,
            object_scale_min=0.5,
            object_scale_max=1.1,
            primitive_spawn=PrimitiveSpawnFrame(
                x_center=-0.6,
                y_center=0.1,
                left_right_offset=0.0,
                spawn_z=0.4,
                height_above_table=0.4,
            ),
            mesh_spawn=None,
            world_yaml_name=world,
            table_usd=table_usd,
            table_max_trans=0.0,
            table_max_z_rotation=0.0,
            declared_table_pose=None,
            **scene_setup(cfg, objects_dir=cfg.objects.dir),
        )
        constants = ConstantsNodeCfg(produce_object_goal=True, object_goal=(-0.5, 0.0, 0.75)).make()
        sensing = RobotSensing(
            scene=scene,
            curriculum=curriculum,
            constants=constants,
            profile=profile,
            arm=0,
            robot_height=profile.cfg.robot_base_pos[2],
            object_rot_noise_mode="additive",
            fk_point_offsets=hand.fk_point_offsets,
        )
        actions = external("actions", shape=(env.num_envs, layout.total_dim))
        home = external("home", shape=(env.num_envs, arm.num_arm_joints))
        control = ActionFabric(
            profile=profile,
            action_layout=layout,
            device=env.device,
            policy_actions=actions,
            home_target=home,
            scene=scene,
            sensing=sensing,
            adr=curriculum.adr,
            hand_pca_eigenvectors=hand_pca_eigenvectors,
            hand_pca_offset=hand_pca_offset,
            palm_body_name=hand.palm_body,
            camera_collisions=None,
            eager=True,
            robot_config=profile.cfg.name,
            world_name=world,
            policy_period=cfg.sim.dt * cfg.decimation,
            max_delta=0.1,
        )
        error = external("error", shape=(env.num_envs,))
        success = SuccessChain(
            error=error,
            tolerance=0.1,
            object_pos=sensing.object_state.object_pos,
            workspace=TableWorkspace.from_world(
                world,
                table_max_trans=cfg.table.max_trans,
                table_max_z_rotation=cfg.table.max_z_rotation,
                spawn_center_xy=(cfg.spawn.x_center, cfg.spawn.y_center),
                left_right_offset=cfg.spawn.left_right_offset,
                active_arms=profile.active_arms,
                spawn_widths_xy=(
                    widest_spawn_width(cfg.adr_custom_cfg_dict["object_spawn"]["x_width_spawn"]),
                    widest_spawn_width(cfg.adr_custom_cfg_dict["object_spawn"]["y_width_spawn"]),
                ),
            ),
            step_dt=cfg.sim.dt * cfg.decimation,
            success_timeout=2.0,
            truncate_on_success=False,
            episode_timeout=curriculum.episode.episode_timeout,
            mean_success=curriculum.mean_success,
        )
        reward_agg = RewardAggregatorNodeCfg().make(terms=[error])
        TrueObjectiveNodeCfg(max_adr_level=49.0).make(
            adr_level=curriculum.adr_stepper.adr_level,
            in_success_region=success.in_success.in_success_region,
            total_reward=reward_agg.total_reward,
        )
        vision = Vision(
            env,
            tick=tick,
            rig=resolve_camera_rig(
                profile.cfg.name,
                cfg.cameras,
                fabric_camera_mounts=cfg.fabric_camera_mounts,
                renderer_cfg=None,
            ),
            articulation=scene.articulation,
            allow_partial_newton=True,
            texture_curriculum_full_from_start=False,
            num_adr_increments=cfg.num_adr_increments,
            adr_increments=curriculum.adr.adr_num_increments,
            robot_shader_subpaths=(),
            table_shader_subpath=table_shader_subpath,
            board=None,
            randomize_board_materials=False,
        )
        task = SimpleNamespace(
            profile=profile,
            world_yaml_name=world,
            policy_actions=actions,
            home_target=home,
            constants=constants,
            adr=curriculum.adr,
            terminations=success.terminations,
            success=success,
            vision=vision,
            **_public(scene),
            **_public(sensing),
            **_public(control),
            **_public(vision),
        )
        plan = standard_robot_plan(task)

    assert set(validate_deployment(graph, plan)) == {"policy", "fabric", "sim"}
    for node in (
        curriculum.adr_stepper,
        scene.articulation,
        sensing.fk_noisy,
        control.fabric,
        success.terminations,
        reward_agg,
        *(image.node for image in vision.images.values()),
    ):
        assert node in graph.nodes.values()
    assert control.fabric.cfg.hand_pca_eigenvectors == hand_pca_eigenvectors
    assert control.fabric.cfg.robot_config == robot_cell_cfg.profile_cfg.name
    assert scene.articulation.profile.num_joints == profile.num_joints


def test_reward_aggregator_refuses_no_terms() -> None:
    """A program that sums no reward term fails at build, not at its first compute: the
    engine refuses an empty wiring sequence (the refusal the folded RewardComposer stated)."""
    with build("no_terms"), pytest.raises(GraphError, match=r"terms=\[\]"):
        RewardAggregatorNodeCfg().make(terms=[])
