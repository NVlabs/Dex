"""The Rizon-Sharpa post-training insertion tasks on CPU:
``Dextrah-RizonSharpa-Cspace-{BookshelfShoe,LWTestTube,MotorRotorInsertion,PlugSocket}-Program``,
each on the insertion family with its spec from its task's ``spec.py`` under
``src/dextrah/envs/rizon_sharpa/insertion/``.

Each id builds through the fakes on the FMB teacher's channels (``RS_FMB_TEACHER``) and its BC
base on ``RS_FMB_BC``, at the layout widths, and the spec values reach the nodes that read them; a
width mismatch, a missing USD and a cross-family builder request fail
loud. The insertion specs carry portable asset-tree references, which the scene resolves.
The ``gpu`` half builds each id on the simulator in a child using the suite's pinned trees.
"""

from __future__ import annotations

import ast
import importlib
import os
import subprocess
import sys
import traceback
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import gymnasium as gym
import pytest
import torch
from dex_tensors.engine import Tick, build, external

import dextrah.envs.rizon_sharpa.insertion.bookshelf_shoe.gym_setup  # noqa: F401  (gym registration)
import dextrah.envs.rizon_sharpa.insertion.lw_test_tube.gym_setup  # noqa: F401  (gym registration)
import dextrah.envs.rizon_sharpa.insertion.motor_rotor.gym_setup  # noqa: F401  (gym registration)
import dextrah.envs.rizon_sharpa.insertion.plug_socket.gym_setup  # noqa: F401  (gym registration)
from dextrah.assets.tree_paths import LW_TEST_TUBE_TREE, local_path, split_tree_reference
from dextrah.assets.trees import task_trees
from dextrah.envs.program_env_cfg import ProgramEnvCfg, assemble_runtime_cfg
from dextrah.envs.rizon_sharpa.insertion import insertion_base
from dextrah.envs.rizon_sharpa.insertion.bookshelf_shoe.spec import (
    rizon_sharpa_bookshelf_shoe_insertion,
)
from dextrah.envs.rizon_sharpa.insertion.fmb.program_env_cfg import (
    DextrahRizonSharpaCspaceFMBContactPenaltiesBCProgramEnvCfg,
    DextrahRizonSharpaCspaceFMBContactPenaltiesProgramEnvCfg,
    DextrahRizonSharpaCspaceFMBProgramEnvCfg,
)
from dextrah.envs.rizon_sharpa.insertion.fmb.spec import (
    RIZON_SHARPA_FMB_INSERTION,
    RIZON_SHARPA_FMB_INSERTION_CONTACT_PENALTIES,
)
from dextrah.envs.rizon_sharpa.insertion.lw_test_tube.spec import (
    rizon_sharpa_lw_test_tube_insertion,
)
from dextrah.envs.rizon_sharpa.insertion.motor_rotor.spec import (
    rizon_sharpa_motor_rotor_insertion,
)
from dextrah.envs.rizon_sharpa.insertion.obs_layouts import RS_FMB_TEACHER
from dextrah.envs.rizon_sharpa.insertion.plug_socket.spec import (
    rizon_sharpa_plug_socket_insertion,
)
from dextrah.nodes.contact import ContactPenaltyNode, ContactSensorSourceNode
from dextrah.nodes.fixture import FixtureSourceNode
from dextrah.nodes.goal import InsertionGoalNode
from dextrah.nodes.keypoint import GraspFrameNode
from dextrah.nodes.scene.mesh_object import MeshObjectSourceNode
from dextrah.program.bases import Info
from dextrah.program.obs_layout import ObsPart
from dextrah.program.specs.insertion import (
    SCENE_SPAWN_ADR_GROUP,
    InsertionSpec,
    scene_spawn_adr_table,
    seat_in_env_frame,
)
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from dextrah.tasks.insertion import build_insertion_distill_program
from dextrah.tasks.nodes.success import OutOfBoundsNode
from tests.program import test_task_insertion as fmb
from tests.program.asset_bindings import bind_probe_assets
from tests.program.cases.rizon_sharpa_insertion import WORLD_YAML_NAME
from tests.program.conftest import fake_env_for

REPO = Path(__file__).resolve().parents[2]
TEACHER, BC = "RS_FMB_TEACHER", "RS_FMB_BC"


@dataclass(frozen=True)
class PostTrain:
    """One post-training task: its program id, spec factory and package directory."""

    id: str
    factory: Callable[[], InsertionSpec]
    package: str


TASKS = {
    task.id: task
    for task in (
        PostTrain(
            "Dextrah-RizonSharpa-Cspace-BookshelfShoe-Program",
            rizon_sharpa_bookshelf_shoe_insertion,
            "bookshelf_shoe",
        ),
        PostTrain(
            "Dextrah-RizonSharpa-Cspace-LWTestTube-Program",
            rizon_sharpa_lw_test_tube_insertion,
            "lw_test_tube",
        ),
        PostTrain(
            "Dextrah-RizonSharpa-Cspace-MotorRotorInsertion-Program",
            rizon_sharpa_motor_rotor_insertion,
            "motor_rotor",
        ),
        PostTrain(
            "Dextrah-RizonSharpa-Cspace-PlugSocket-Program",
            rizon_sharpa_plug_socket_insertion,
            "plug_socket",
        ),
    )
}
LW_TEST_TUBE = "Dextrah-RizonSharpa-Cspace-LWTestTube-Program"
PLUG_SOCKET = "Dextrah-RizonSharpa-Cspace-PlugSocket-Program"
# The program's out-of-bounds floor: the scene workspace's, under the fixed table.
OOB_Z_MIN = 0.20  # table top 0.23 - table_max_trans 0.0 - OOB_Z_MARGIN 0.03


@pytest.fixture(params=tuple(TASKS))
def task(request: pytest.FixtureRequest) -> PostTrain:
    return TASKS[request.param]


# ── helpers ───────────────────────────────────────────────────────────────────────


def _flat(value: object) -> list[float]:
    if isinstance(value, (tuple, list)):
        return [leaf for item in value for leaf in _flat(item)]
    return [float(value)]


def _close(actual: object, expected: object) -> None:
    """Compare evaluated spec values with independently derived geometry, allowing rounding."""
    assert _flat(actual) == pytest.approx(_flat(expected), rel=0, abs=1e-12)


def _leaves(table: dict) -> dict[tuple[str, str], object]:
    return {
        (group, param): tuple(value) if isinstance(value, (tuple, list)) else value
        for group, params in table.items()
        for param, value in params.items()
    }


def _cfg(task: PostTrain):
    return gym.spec(task.id).kwargs["env_cfg_entry_point"]()


def _cell(task: PostTrain) -> fmb.Cell:
    """The task as the FMB tests' cell record, its spec built now."""
    spec = task.factory()
    return fmb.Cell(
        id=task.id,
        spec=spec,
        cell=RIZON_SHARPA_CELL,
        teacher_name=TEACHER,
        bc_name=BC,
        world_yaml_name=WORLD_YAML_NAME,
    )


def _build(task: PostTrain) -> tuple[SimpleNamespace, object]:
    env = fake_env_for(_cfg(task))
    return env, env.cfg.build_program(env)


# ── task geometry and goal contracts ─────────────────────────────────────────────


def test_plug_socket_selects_two_subprims_of_one_file_and_seats_the_plug() -> None:
    spec = rizon_sharpa_plug_socket_insertion()
    assert spec.name == "rizon_sharpa_plug_socket"
    assert spec.object.usd_path == spec.fixture.usd_path
    assert split_tree_reference(spec.object.usd_path) == (
        "plug_socket_insertion_rl",
        "plug_socket.usd",
    )
    assert spec.object.usd_subprim_path == "/World/Male"
    assert spec.fixture.usd_subprim_path == "/World/Female"
    assert spec.relation.object_position_in_fixture_m == (-0.04785, -0.019, 0.034295)
    assert spec.relation.object_quat_in_fixture_xyzw == (0.0, 0.0, 0.0, 1.0)
    assert spec.relation.insertion_axis_local == (0.0, 0.0, -1.0)
    seat, quat, _ = seat_in_env_frame(
        spec.relation, spec.fixture.position_m, spec.fixture.quat_xyzw
    )
    _close(seat, (0.581, -0.15215, 0.281795))
    _close(quat, (0.0, 0.0, -(0.5**0.5), 0.5**0.5))


@pytest.mark.parametrize("part", ["fixture", "object"])
@pytest.mark.parametrize("task", [task for task in TASKS if task != PLUG_SOCKET], indirect=True)
def test_subprim_defaults_to_the_whole_file(task: PostTrain, part: str) -> None:
    assert getattr(task.factory(), part).usd_subprim_path == ""


@pytest.mark.parametrize("part", ["fixture", "object"])
@pytest.mark.parametrize("path", ["World/Male", "Male"])
def test_subprim_spec_refuses_relative_paths(part: str, path: str) -> None:
    spec = getattr(TASKS[LW_TEST_TUBE].factory(), part)
    with pytest.raises(ValueError, match="usd_subprim_path"):
        replace(spec, usd_subprim_path=path)


def _subprim_source(
    part: str,
    path: str,
    *,
    missing_usd: bool = False,
    per_env: bool = False,
    renderer: str = "rtx",
) -> FixtureSourceNode | MeshObjectSourceNode:
    """Build the actual insertion source, preserving its spec's physics and wiring."""
    env, program = _build(TASKS[LW_TEST_TUBE])
    node_type = FixtureSourceNode if part == "fixture" else MeshObjectSourceNode
    spec_cfg = fmb._one(program, node_type).cfg
    # rebuilt, not mutated: a cfg checks its own fields when it is built
    changes = {"usd_subprim_path": path} | ({"usd_path": None} if missing_usd else {})
    if part == "object":
        changes |= {"spawn_objects_per_env": per_env, "renderer_type": renderer}
    cfg = type(spec_cfg)(**(vars(spec_cfg) | changes))
    env.scene = SimpleNamespace(rigid_objects={})
    with build("subprim", info=Info(env.num_envs, env.device)):
        tick = Tick()
        inputs = dict(
            xy_offset=external("xy", shape=(env.num_envs, 2)),
            table_translation=external("table", shape=(env.num_envs, 3)),
        )
        if part == "object":
            inputs["spawn_rotation"] = external("rotation", shape=())
        return cfg.make(env, refresh_on=tick.tick, **inputs)


@pytest.mark.parametrize("part", ["fixture", "object"])
def test_subprim_node_refuses_relative_paths(part: str) -> None:
    with pytest.raises(ValueError, match="usd_subprim_path"):
        _subprim_source(part, "World/Male")


@pytest.mark.parametrize(
    ("kwargs", "cause"),
    [
        ({"missing_usd": True}, "usd_path"),
        ({"per_env": True}, "objects.spawn_per_env"),
        ({"renderer": "newton_warp"}, "newton_warp"),
    ],
)
def test_subprim_mesh_refuses_paths_that_cannot_consume_it(
    kwargs: dict[str, str | bool], cause: str
) -> None:
    with pytest.raises(ValueError, match=cause):
        _subprim_source("object", "/World/Male", **kwargs)


@pytest.mark.parametrize(
    "part,source_prim", [("fixture", "/World/Female"), ("object", "/World/Male")]
)
@pytest.mark.parametrize("subprim", [False, True], ids=["whole_file", "subtree"])
@pytest.mark.asset_trees(LW_TEST_TUBE_TREE)
def test_subprim_spawner_receives_the_selected_source_and_physics(
    part: str, source_prim: str, subprim: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Drive both real setup_scene paths; only USD authoring and simulator handles are fake."""
    import isaaclab.assets as assets
    import isaaclab.sim as sim_utils
    import isaaclab.sim.schemas as schemas
    from pxr import Usd, UsdPhysics

    from dextrah.assets import usd_subtree

    node = _subprim_source(part, source_prim if subprim else "")
    stage = Usd.Stage.CreateInMemory()
    spawned, disabled = [], []
    whole_file_cfg, subtree_cfg = sim_utils.UsdFileCfg, usd_subtree.UsdSubtreeFileCfg

    def author(prim_path: str, cfg) -> None:
        stage.DefinePrim(prim_path, "Xform")
        child = stage.DefinePrim(prim_path + "/body", "Xform")
        UsdPhysics.ArticulationRootAPI.Apply(child)
        spawned.append((prim_path, cfg))

    def whole_file(**kwargs):
        cfg = whole_file_cfg(**kwargs)
        cfg.func = author
        return cfg

    def subtree(**kwargs):
        cfg = subtree_cfg(**kwargs)
        cfg.func = author
        return cfg

    def rigid_object(cfg) -> SimpleNamespace:
        if cfg.spawn is not None:
            cfg.spawn.func(cfg.prim_path, cfg.spawn)
        return SimpleNamespace(cfg=cfg)

    def disable(prim_path: str, cfg) -> None:
        assert cfg.articulation_enabled is False
        disabled.append(prim_path)

    monkeypatch.setattr(sim_utils, "UsdFileCfg", whole_file)
    monkeypatch.setattr(usd_subtree, "UsdSubtreeFileCfg", subtree)
    monkeypatch.setattr(assets, "RigidObject", rigid_object)
    monkeypatch.setattr(schemas, "modify_articulation_root_properties", disable)
    with sim_utils.use_stage(stage):
        node.setup_scene()

    assert len(spawned) == (node.env.num_envs if part == "fixture" else 1)
    for prim_path, spawn in spawned:
        assert type(spawn) is (subtree_cfg if subprim else whole_file_cfg)
        assert spawn.usd_path == local_path(node.cfg.usd_path)
        assert spawn.scale == (1.0, 1.0, 1.0)
        if subprim:
            assert spawn.source_prim_path == source_prim
        assert spawn.rigid_props.kinematic_enabled is (part == "fixture")
        assert spawn.rigid_props.disable_gravity is (part == "fixture")
        assert spawn.collision_props.rest_offset == 0.0
        if part == "fixture":
            assert spawn.collision_props.contact_offset == node.cfg.contact_offset
            assert spawn.collision_props.collision_enabled is True
            assert spawn.activate_contact_sensors is True
        else:
            assert spawn.collision_props.contact_offset == node.cfg.object_contact_offset
            assert spawn.mass_props.density == 500.0
            assert spawn.rigid_props.linear_damping == node.cfg.linear_damping
            assert spawn.rigid_props.angular_damping == node.cfg.angular_damping
            assert spawn.rigid_props.solver_position_iteration_count == (
                node.cfg.solver_position_iterations
            )
            assert spawn.rigid_props.solver_velocity_iteration_count == (
                node.cfg.solver_velocity_iterations
            )
            for field in (
                "stabilization_threshold",
                "max_depenetration_velocity",
                "max_linear_velocity",
                "max_angular_velocity",
            ):
                assert getattr(spawn.rigid_props, field) == getattr(node.cfg, field)
            if not subprim:
                assert spawn.articulation_props.articulation_enabled is False
                assert spawn.visual_material is None
    expected_disabled = [path + "/body" for path, _ in spawned]
    assert disabled == (expected_disabled if part == "fixture" or subprim else [])


def test_fmb_contact_penalty_spec_is_the_fmb_spec_with_both_shaped_penalties() -> None:
    spec = RIZON_SHARPA_FMB_INSERTION_CONTACT_PENALTIES
    assert asdict(spec.penalty) == {
        "contact_penalty_scale": 1e-4,
        "contact_penalty_rich_region_size": 0.005,
        "receptacle_contact_penalty_scale": 0.0,
        "reduction_scalar": 0.001,
        "fingertip_force_penalty_scale": 1e-4,
        "fingertip_force_penalty_threshold": 0.0,
        "fingertip_force_penalty_adr_start": 20.0,
        "fingertip_force_penalty_adr_end": 50.0,
        "fingertip_force_penalty_max": None,
    }
    assert (
        replace(
            spec, name=RIZON_SHARPA_FMB_INSERTION.name, penalty=RIZON_SHARPA_FMB_INSERTION.penalty
        )
        == RIZON_SHARPA_FMB_INSERTION
    )
    for cfg_type in (
        DextrahRizonSharpaCspaceFMBContactPenaltiesProgramEnvCfg,
        DextrahRizonSharpaCspaceFMBContactPenaltiesBCProgramEnvCfg,
    ):
        assert cfg_type().program_inputs()["spec"] == spec


@pytest.mark.parametrize("task_id", sorted(TASKS))
def test_a_tree_task_names_its_usds_in_its_declared_tree(task_id: str) -> None:
    """A dataset-tree task builds with no tree bound (the scene resolves its USDs when it
    spawns), and each USD it names lies in a tree it declares."""
    spec = TASKS[task_id].factory()
    trees = {
        split_tree_reference(path)[0] for path in (spec.object.usd_path, spec.fixture.usd_path)
    }
    assert len(trees) == 1
    assert trees <= set(task_trees(task_id))


# ── each registered cfg carries its spec's values ─────────────────────────────────


def test_the_registered_cfg_carries_the_spec_rewards_and_success(task: PostTrain) -> None:
    cfg, spec = _cfg(task), task.factory()
    assert cfg.truncate_episodes_on_success is spec.goal.truncate_on_success
    assert cfg.static_params_dict == {"reward_weights": asdict(spec.reward)}


def test_the_curriculum_uses_the_spec_spawn_and_fmb_groups(task: PostTrain) -> None:
    cfg, spec = _cfg(task), task.factory()
    program = _leaves(cfg.adr_custom_cfg_dict)
    spawn = cfg.adr_custom_cfg_dict[SCENE_SPAWN_ADR_GROUP]
    expected = {param: (final, final) for param, (_, final) in scene_spawn_adr_table(spec).items()}
    assert {param: tuple(bounds) for param, bounds in spawn.items()} == expected
    program = {key: value for key, value in program.items() if key[0] != SCENE_SPAWN_ADR_GROUP}
    fmb_program = _leaves(DextrahRizonSharpaCspaceFMBProgramEnvCfg().adr_custom_cfg_dict)
    assert set(program) == {key for key in fmb_program if key[0] != SCENE_SPAWN_ADR_GROUP}


# ── the registered builds ─────────────────────────────────────────────────────────


def test_the_registered_build_emits_each_role_at_its_widths(
    task: PostTrain, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, program = _build(task)
    fmb._assert_roles_at_widths(env, program, TEACHER, _cell(task), monkeypatch)


def test_the_bc_base_builds_through_the_distill_builder(
    task: PostTrain, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, cell = fake_env_for(_cfg(task)), _cell(task)
    assemble_runtime_cfg(env.cfg)
    layout = fmb.LAYOUTS[BC]
    program = fmb._build_with(env, cell, build_insertion_distill_program, obs=layout)
    fmb._assert_roles_at_widths(env, program, BC, cell, monkeypatch)


def test_the_spec_values_reach_the_nodes(task: PostTrain) -> None:
    spec = task.factory()
    _, program = _build(task)
    assert (
        fmb._one(program, FixtureSourceNode).cfg.usd_subprim_path == spec.fixture.usd_subprim_path
    )
    assert (
        fmb._one(program, MeshObjectSourceNode).cfg.usd_subprim_path == spec.object.usd_subprim_path
    )
    _, seat_quat, _ = seat_in_env_frame(
        spec.relation, spec.fixture.position_m, spec.fixture.quat_xyzw
    )
    _close(fmb._one(program, InsertionGoalNode).cfg.goal_quat, seat_quat)
    grasp = fmb._one(program, GraspFrameNode).cfg
    assert grasp.z_offset == spec.object.grasp_offset_m
    assert tuple(grasp.base_rotation) == tuple(spec.object.spawn_quat_xyzw)
    penalty = fmb._one(program, ContactPenaltyNode).cfg
    assert (penalty.scale, penalty.rich_region_size, penalty.reduction_scalar) == (
        spec.penalty.contact_penalty_scale,
        spec.penalty.contact_penalty_rich_region_size,
        spec.penalty.reduction_scalar,
    )
    sensors = fmb._one(program, ContactSensorSourceNode).cfg
    assert sensors.compute_receptacle_unwanted_contact is False


def test_the_out_of_bounds_floor_is_the_workspaces(task: PostTrain) -> None:
    """The program ends an episode under the scene workspace's floor."""
    _, program = _build(task)
    floor = fmb._one(program, OutOfBoundsNode).cfg.z_min
    assert floor == pytest.approx(OOB_Z_MIN)


# ── what fails loud at construction ───────────────────────────────────────────────


@pytest.mark.parametrize(
    ("channel", "width"), [("board_pose", 8), ("pc_obs", 191), ("last_actions", 22)]
)
def test_a_width_mismatch_fails_at_construction(task: PostTrain, channel: str, width: int) -> None:
    env, cell = fake_env_for(_cfg(task)), _cell(task)
    assemble_runtime_cfg(env.cfg)
    bad = fmb._with_part(RS_FMB_TEACHER, "policy", ObsPart(channel, width), replace_name=channel)
    with pytest.raises(ValueError, match=channel) as failure:
        fmb._build_with(env, cell, obs=bad)
    assert str(width) in str(failure.value)


INSERTION_FAMILY = "dextrah.tasks.insertion"


def _foreign_requests(source: str, cfgs: Iterable[ProgramEnvCfg]) -> list[str]:
    """The registry builders ``cfgs`` and ``source`` request that the insertion family does not
    register: each cfg's ``PROGRAM`` (the name ``build_program`` resolves) and every
    ``get_program_builder`` call in ``source``, bare or through a module
    (``registry.get_program_builder``); a call whose name is not a literal is listed as such.
    The task cfgs cross into the hot families by name; that no cold module imports the hot
    subtree at all is ``tests/test_hot_cold_contract.py::test_cold_never_imports_hot``."""
    from dextrah.program.registry import get_registration_info

    foreign = [
        f"{type(cfg).__name__}.PROGRAM={cfg.PROGRAM}"
        for cfg in cfgs
        if get_registration_info(cfg.PROGRAM).module != INSERTION_FAMILY
    ]
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        called = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
        if called != "get_program_builder":
            continue
        name = node.args[0]
        if not (isinstance(name, ast.Constant) and isinstance(name.value, str)):
            foreign.append(f"<non-literal {ast.unparse(name)}>")
        elif get_registration_info(name.value).module != INSERTION_FAMILY:
            foreign.append(name.value)
    return foreign


def _program_cfgs(module: ModuleType) -> list[ProgramEnvCfg]:
    """An instance of each ``ProgramEnvCfg`` class ``module`` defines (``PROGRAM`` is an
    instance field)."""
    return [
        value()
        for value in vars(module).values()
        if isinstance(value, type)
        and issubclass(value, ProgramEnvCfg)
        and value.__module__ == module.__name__
    ]


def test_the_tasks_request_no_family_but_insertion() -> None:
    """The family base and every task package's cfgs request insertion builders only; each
    package defines cfgs, so the check never passes on an empty scan."""
    packages = [
        importlib.import_module(
            f"dextrah.envs.rizon_sharpa.insertion.{task.package}.program_env_cfg"
        )
        for task in TASKS.values()
    ]
    cfgs = {module.__name__: _program_cfgs(module) for module in [insertion_base, *packages]}
    assert all(cfgs[module.__name__] for module in packages), cfgs
    failures = {
        name: foreign
        for name, module_cfgs in cfgs.items()
        if (foreign := _foreign_requests(Path(sys.modules[name].__file__).read_text(), module_cfgs))
    }
    assert not failures, f"cross-family builders: {failures}"


def test_the_family_builder_check_names_a_cross_family_builder() -> None:
    cfg = _cfg(TASKS[LW_TEST_TUBE])
    cfg.PROGRAM = "lift"
    source = (
        'get_program_builder("lift")(env)\n'
        'registry.get_program_builder("lift")(env)\n'
        "get_program_builder(self.PROGRAM)(env)"
    )
    assert _foreign_requests(source, [cfg]) == [
        "DextrahRizonSharpaLWTestTubeProgramEnvCfg.PROGRAM=lift",
        "lift",
        "lift",
        "<non-literal self.PROGRAM>",
    ]


# ── the gpu half: each registered id on the simulator, in a child ─────────────────

# Kit first: this module imports the case discovery, which registers task modules that load
# pxr, and pxr loaded before Kit crashes its launch.
GPU_PROBE_BOOTSTRAP = (
    "import sys; task_id = sys.argv.pop(); "
    "from isaaclab.app import AppLauncher; app = AppLauncher(headless=True, device='cuda:0').app; "
    "from tests.program.test_rs_insertion_specs import run_gpu_probe; run_gpu_probe(app, task_id)"
)
_REQUIRE_GPU = "DEXTRAH_REQUIRE_GPU_TESTS"


def _skip_or_fail(reason: str) -> None:
    if os.environ.get(_REQUIRE_GPU) == "1":
        pytest.fail(reason)
    pytest.skip(reason)


@pytest.mark.gpu
@pytest.mark.parametrize("task_id", tuple(TASKS))
def test_registered_task_on_the_simulator(task_id: str) -> None:
    """Run the task with its mounted datasets or recipe-bound tree in a Kit child.

    Missing CUDA or a mounted USD skips (fails under ``DEXTRAH_REQUIRE_GPU_TESTS=1``).
    A declared tree must be cached and valid before either process builds its spec.
    """
    if not torch.cuda.is_available():
        _skip_or_fail("CUDA is unavailable")
    bind_probe_assets(task_id)
    try:
        TASKS[task_id].factory()
    except FileNotFoundError as err:
        if task_trees(task_id):
            raise
        _skip_or_fail(f"the post-training USDs are not mounted: {err}")
    result = subprocess.run(
        [sys.executable, "-c", GPU_PROBE_BOOTSTRAP, task_id],
        cwd=REPO,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=1200,
        check=False,
    )
    tail = result.stdout[-20000:]
    assert result.returncode == 0, tail
    assert fmb.GPU_PROBE_OK in result.stdout, tail
    print(next(line for line in result.stdout.splitlines() if fmb.GPU_PROBE_OK in line))


def run_gpu_probe(app, task_id: str) -> None:
    """Child body: the FMB tasks' probe (``test_task_insertion.run_gpu_probe``: every role at
    the layout widths, the goal is the fixture seat, a part placed
    on the seat at rest is in the success region, a partial reset re-spawns the reset rows),
    with this task registered in the probe's table for this child only."""
    try:
        # The fresh Kit child has its own process-local asset bindings.
        bind_probe_assets(task_id)
        fmb.REGISTERED[task_id] = (_cell(TASKS[task_id]), TEACHER)
    except BaseException:
        # Kit's close can exit successfully, masking a binding or spec-build error.
        traceback.print_exc()
        os._exit(1)
    fmb.run_gpu_probe(app, task_id)
