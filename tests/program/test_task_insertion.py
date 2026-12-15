"""The FMB insertion tasks on CPU: ``Dextrah-KukaAllegro-Cspace-FMB-Program``,
``Dextrah-RizonSharpa-Cspace-FMB-Program`` and the BC base each cell builds through
``build_insertion_distill_program``.

Every role follows its agent yaml's ordered obs group, and the build emits each channel
at its declared layout width;
the per-cell spec values reach the nodes that read them; and the task refuses, at
construction, every drift the plan names. The ``gpu`` half builds both cells on the
simulator in a child process.
"""

from __future__ import annotations

import os
import subprocess
import sys
import traceback
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import dex_rl  # noqa: F401 — registers the dexrl: include scheme
import gymnasium as gym
import pytest
import torch
import yaml
from dex_tensors.engine import Program, build

import dextrah.envs.kuka_allegro.insertion.fmb.gym_setup  # noqa: F401  (gym registration)
import dextrah.envs.rizon_sharpa.insertion.fmb.gym_setup  # noqa: F401  (gym registration)
from dextrah.assets.tree_paths import local_path
from dextrah.compat.isaaclab_presets import resolve_presets
from dextrah.envs.kuka_allegro.cspace_reposing.obs_layouts import (
    KA_REPOSING_TEACHER,
)
from dextrah.envs.kuka_allegro.insertion.fmb.obs_layouts import (
    KA_FMB_BC,
    KA_FMB_TEACHER,
)
from dextrah.envs.kuka_allegro.insertion.fmb.spec import KUKA_ALLEGRO_FMB_INSERTION
from dextrah.envs.program_env_cfg import assemble_runtime_cfg, validate_program_cfg
from dextrah.envs.rizon_sharpa.cspace_reposing.obs_layouts import (
    RS_REPOSING_TEACHER,
)
from dextrah.envs.rizon_sharpa.insertion.fmb.spec import RIZON_SHARPA_FMB_INSERTION
from dextrah.envs.rizon_sharpa.insertion.obs_layouts import RS_FMB_BC, RS_FMB_TEACHER
from dextrah.nodes.contact import (
    ContactForcePenaltyNode,
    ContactPenaltyNode,
    ContactSensorSourceNode,
)
from dextrah.nodes.fixture import FixtureSourceNode
from dextrah.nodes.goal import InsertionGoalNode
from dextrah.nodes.keypoint import GraspFrameNode
from dextrah.nodes.scene.adr_stepper import ADRStepperNode
from dextrah.nodes.scene.articulation import ArticulationSourceNode
from dextrah.nodes.scene.mesh_object import MeshObjectSourceNode
from dextrah.nodes.scene.table import TableSourceNode, nominal_table_transform
from dextrah.program.bases import Info
from dextrah.program.contract import check_contract
from dextrah.program.deploy import NO_DEPLOY
from dextrah.program.obs_layout import ACTION_DIM, ObsLayout, ObsPart, RoleObs
from dextrah.program.specs.insertion import (
    InsertionSpec,
    goal_offset_in_env_frame,
    scene_spawn_adr_table,
    seat_in_env_frame,
)
from dextrah.robots.base import create_action_layout
from dextrah.robots.cell import RobotCellCfg, active_hand
from dextrah.robots.kuka_allegro.cell import KUKA_ALLEGRO_CELL
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from dextrah.sensors.contact import resolve_rigid_body_filter_paths_from_usd
from dextrah.tasks import insertion as insertion_family
from dextrah.tasks.insertion import (
    InsertionSimIO,
    InsertionTask,
    build_insertion_distill_program,
    build_insertion_program,
)
from dextrah.tasks.nodes.adr import ADRValueProviderNode
from dextrah.tasks.nodes.success import OutOfBoundsNode
from tests.program.conftest import fake_env_for
from tests.program.cpu_boundary import apply_cpu_boundary
from tests.program.fakes import (
    RecordingADRSim,
    RecordingArticulationSim,
    RecordingContactSim,
    RecordingFixtureSim,
    RecordingMeshObjectSim,
    RecordingTableSim,
    insertion_cut_values,
)

REPO = Path(__file__).resolve().parents[2]
KA_ID = "Dextrah-KukaAllegro-Cspace-FMB-Program"
RS_ID = "Dextrah-RizonSharpa-Cspace-FMB-Program"

_KA_AGENTS = "src/dextrah/envs/kuka_allegro/insertion/fmb/agents"
_RS_AGENTS = "src/dextrah/envs/rizon_sharpa/insertion/agents"
AGENT_GROUPS = (  # (agent yaml, obs group, the program role); a BC stage trains no critic
    (f"{_KA_AGENTS}/dex_rl_insertion_ppo_cfg.yaml", "obs", KA_FMB_TEACHER.roles["policy"]),
    (f"{_KA_AGENTS}/dex_rl_insertion_ppo_cfg.yaml", "states", KA_FMB_TEACHER.roles["critic"]),
    (f"{_KA_AGENTS}/dex_rl_cspace_fmb_dagger_bc_cfg.yaml", "obs", KA_FMB_BC.roles["policy"]),
    (f"{_KA_AGENTS}/dex_rl_cspace_fmb_dagger_bc_cfg.yaml", "states", None),
    (f"{_KA_AGENTS}/dex_rl_cspace_fmb_dagger_bc_cfg.yaml", "teacher", KA_FMB_BC.roles["teacher"]),
    (f"{_RS_AGENTS}/dex_rl_cspace_fmb_ppo_cfg.yaml", "obs", RS_FMB_TEACHER.roles["policy"]),
    (f"{_RS_AGENTS}/dex_rl_cspace_fmb_ppo_cfg.yaml", "states", RS_FMB_TEACHER.roles["critic"]),
    (f"{_RS_AGENTS}/dex_rl_cspace_fmb_dagger_bc_cfg.yaml", "obs", RS_FMB_BC.roles["policy"]),
    (f"{_RS_AGENTS}/dex_rl_cspace_fmb_dagger_bc_cfg.yaml", "states", None),
    (f"{_RS_AGENTS}/dex_rl_cspace_fmb_dagger_bc_cfg.yaml", "teacher", RS_FMB_BC.roles["teacher"]),
)

LAYOUTS = {
    "KA_FMB_TEACHER": KA_FMB_TEACHER,
    "KA_FMB_BC": KA_FMB_BC,
    "RS_FMB_TEACHER": RS_FMB_TEACHER,
    "RS_FMB_BC": RS_FMB_BC,
}


# ── the cells ─────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Cell:
    """One robot's FMB insertion: its registered teacher id, spec, cell, fabric world and
    the names of its teacher and BC layouts in ``LAYOUTS``."""

    id: str
    spec: InsertionSpec
    cell: RobotCellCfg
    teacher_name: str
    bc_name: str
    world_yaml_name: str

    @property
    def teacher(self) -> RoleObs:
        return LAYOUTS[self.teacher_name]


CELLS = {
    "kuka_allegro": Cell(
        id=KA_ID,
        spec=KUKA_ALLEGRO_FMB_INSERTION,
        cell=KUKA_ALLEGRO_CELL,
        teacher_name="KA_FMB_TEACHER",
        bc_name="KA_FMB_BC",
        world_yaml_name="kuka_allegro_boxes",
    ),
    "rizon_sharpa": Cell(
        id=RS_ID,
        spec=RIZON_SHARPA_FMB_INSERTION,
        cell=RIZON_SHARPA_CELL,
        teacher_name="RS_FMB_TEACHER",
        bc_name="RS_FMB_BC",
        world_yaml_name="rizon4s_sharpa_boxes",
    ),
}
REGISTERED = {  # registered id → (its cell, the layout its cfg hands the builder)
    KA_ID: (CELLS["kuka_allegro"], "KA_FMB_TEACHER"),
    RS_ID: (CELLS["rizon_sharpa"], "RS_FMB_TEACHER"),
}
N = 4
# Each cell's (goal_path.anneal, scene_spawn.full_from_start) default.
PPO_GOAL_AND_SPAWN = {KA_ID: (False, False), RS_ID: (False, True)}

# ── helpers ───────────────────────────────────────────────────────────────────────


def _registered_env(task_id: str) -> SimpleNamespace:
    return fake_env_for(gym.spec(task_id).kwargs["env_cfg_entry_point"]())


def _build(task_id: str) -> tuple[SimpleNamespace, Program]:
    env = _registered_env(task_id)
    return env, env.cfg.build_program(env)


def _cut_values(env: SimpleNamespace, cell: Cell, layouts: RoleObs) -> dict[str, torch.Tensor]:
    return insertion_cut_values(env.cfg, cell.spec, layouts, cell.world_yaml_name, env.num_envs)


def _ready(
    env: SimpleNamespace,
    program: Program,
    cell: Cell,
    monkeypatch: pytest.MonkeyPatch,
    layouts: RoleObs | None = None,
    **overrides: torch.Tensor,
) -> Program:
    """Pin the simulator's outputs (``insertion_cut_values`` for ``layouts``, the cell's
    teacher when None, then ``overrides`` keyed ``node.attr``) and run the dry cycle at the
    cfg's decimation."""
    apply_cpu_boundary(program, monkeypatch)
    values = _cut_values(env, cell, cell.teacher if layouts is None else layouts)
    for key, value in {**values, **overrides}.items():
        program.graph.pin(program.graph.ref(key), value)
    actions = torch.zeros(env.num_envs, create_action_layout(env.profile).total_dim)
    program.setup(
        warmup_args={"pre_physics_step": (actions,)},
        warmup_repeats={"apply_action": env.cfg.decimation},
    )
    return program


def _widths(layout: ObsLayout, action_dim: int) -> dict[str, int]:
    """Each state channel's width in ``layout``, the action width sized by the profile."""
    sized = any(part.width == ACTION_DIM for part in layout.parts)
    spans = layout.offsets(**({"action_dim": action_dim} if sized else {}))
    return {channel: stop - start for channel, (start, stop) in spans.items()}


def _one(program: Program, kind: type):
    """The program's one node of ``kind`` (the task builds exactly one)."""
    nodes = [name for name, node in program.graph.nodes.items() if isinstance(node, kind)]
    assert len(nodes) == 1, f"{kind.__name__}: {nodes}"
    return program.graph.nodes[nodes[0]]


def _recording_scene(monkeypatch: pytest.MonkeyPatch) -> list[tuple[object, dict]]:
    """Record every ``InsertionScene`` the family builds, with its keyword arguments."""
    scenes: list[tuple[object, dict]] = []

    class RecordingScene(insertion_family.InsertionScene):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            scenes.append((self, kwargs))

    monkeypatch.setattr(insertion_family, "InsertionScene", RecordingScene)
    return scenes


def _with_part(
    obs: RoleObs, role: str, part: ObsPart, *, replace_name: str | None = None
) -> RoleObs:
    """``obs`` with ``part`` replacing channel ``replace_name`` of ``role`` (appended when
    None) — a layout the task must refuse."""
    roles = dict(obs.roles)
    layout = roles[role]
    if replace_name is None:
        parts = (*layout.parts, part)
    else:
        parts = tuple(part if p.name == replace_name else p for p in layout.parts)
    roles[role] = ObsLayout(f"{layout.name}_drift", parts)
    return RoleObs(**roles)


def _assembled(task_id: str) -> SimpleNamespace:
    """The registered env with the runtime cfg its ``build_program`` assembles, for the
    tests that build through the family directly."""
    env = _registered_env(task_id)
    assemble_runtime_cfg(env.cfg)
    return env


def _build_with(
    env: SimpleNamespace, fmb: Cell, builder=build_insertion_program, **kwargs
) -> Program:
    """``fmb``'s spec and teacher layout, ``kwargs`` over them, through ``builder``."""
    args = dict(spec=fmb.spec, obs=fmb.teacher) | kwargs
    return builder(env, **args)


@pytest.fixture(params=tuple(CELLS))
def cell(request: pytest.FixtureRequest) -> Cell:
    return CELLS[request.param]


# ── layouts: the agent obs groups, in order ──────────────────────────────────────


@pytest.mark.parametrize(
    ("path", "group", "layout"),
    AGENT_GROUPS,
    ids=[
        f"{Path(path).parent.parent.parent.name}:{Path(path).stem}:{group}"
        for path, group, _ in AGENT_GROUPS
    ],
)
def test_layouts_are_the_agent_obs_groups(path: str, group: str, layout: ObsLayout | None) -> None:
    groups = yaml.safe_load((REPO / path).read_text())["obs_groups"]
    assert tuple(groups[group]) == (() if layout is None else layout.names)


@pytest.mark.parametrize(
    ("bc", "teacher", "reposing_policy"),
    [
        (KA_FMB_BC, KA_FMB_TEACHER, KA_REPOSING_TEACHER.roles["policy"]),
        (RS_FMB_BC, RS_FMB_TEACHER, RS_REPOSING_TEACHER.roles["policy"]),
    ],
    ids=["kuka_allegro", "rizon_sharpa"],
)
def test_the_bc_base_trains_the_teacher_policy_against_the_reposing_teacher(
    bc: RoleObs, teacher: RoleObs, reposing_policy: ObsLayout
) -> None:
    """The BC base's ``policy`` is the trimmed teacher policy its PPO stage continues; its
    ``teacher`` is the reposing teacher's trimmed policy table."""
    assert bc.roles["policy"] is teacher.roles["policy"]
    assert bc.roles["teacher"] is reposing_policy


# ── the registered builds ─────────────────────────────────────────────────────────


def _assert_roles_at_widths(
    env: SimpleNamespace,
    program: Program,
    layout_name: str,
    cell: Cell,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The built program emits ``layout_name``'s roles, each channel at its layout width
    after a driven cycle, and declares no deployment plan."""
    layout = LAYOUTS[layout_name]
    action_dim = create_action_layout(env.profile).total_dim
    # last_actions is one action wide: the layout and the profile agree on the dim.
    assert _widths(layout.roles["policy"], action_dim)["last_actions"] == action_dim
    layout.check(program.observation_refs())
    _ready(env, program, cell, monkeypatch, layout)
    obs, _ = program.get_observations()
    assert tuple(obs) == tuple(layout.roles)
    for role, part in layout.roles.items():
        widths = _widths(part, action_dim)
        assert tuple(obs[role]) == part.names
        for channel, width in widths.items():
            assert obs[role][channel].shape == (N, width), (role, channel)
        assert torch.cat(list(obs[role].values()), dim=-1).shape == (N, sum(widths.values()))
    assert program.deployment_plan is NO_DEPLOY


@pytest.mark.parametrize("task_id", REGISTERED)
def test_registered_build_emits_each_role_at_its_widths(
    task_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cell, layout_name = REGISTERED[task_id]
    env, program = _build(task_id)
    _assert_roles_at_widths(env, program, layout_name, cell, monkeypatch)


def test_bc_base_builds_through_the_distill_builder(
    cell: Cell, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _assembled(cell.id)
    layout = LAYOUTS[cell.bc_name]
    program = _build_with(env, cell, build_insertion_distill_program, obs=layout)
    _assert_roles_at_widths(env, program, cell.bc_name, cell, monkeypatch)


# ── the registered cfgs carry the spec's task values ──────────────────────────────


def test_registered_cfg_carries_the_spec_task_values(cell: Cell) -> None:
    cfg = gym.spec(cell.id).kwargs["env_cfg_entry_point"]()
    assert cfg.truncate_episodes_on_success is cell.spec.goal.truncate_on_success
    # The post-training knobs default to the PPO stage's: KA's spec path and annealed spawn; RS's
    # seated goal and full spawn range, as every RS PPO recipe sets. No held step.
    assert (cfg.goal_path.anneal, cfg.scene_spawn.full_from_start) == PPO_GOAL_AND_SPAWN[cell.id]
    assert cfg.goal_path.step_override is None
    assert cfg.static_params_dict == {"reward_weights": asdict(cell.spec.reward)}
    adr = cfg.adr_custom_cfg_dict
    expected_spawn = scene_spawn_adr_table(cell.spec)
    if cfg.scene_spawn.full_from_start:
        expected_spawn = {param: (final, final) for param, (_, final) in expected_spawn.items()}
    assert {
        param: tuple(bounds) for param, bounds in adr["scene_spawn_offsets"].items()
    } == expected_spawn
    assert not {"x_width_spawn", "y_width_spawn"} & set(adr["object_spawn"])


def test_stated_patience_survives_validation(cell: Cell) -> None:
    cfg = resolve_presets(gym.spec(cell.id).kwargs["env_cfg_entry_point"]())
    stated = cfg.min_steps_for_dr_change
    cfg.episode_length_s = 2 * cfg.episode_length_s  # a derived patience would move
    validate_program_cfg(cfg)
    assert cfg.min_steps_for_dr_change == stated


# ── the spec values reach the nodes that read them ────────────────────────────────


def test_grasp_frame_takes_the_cell_offset(cell: Cell) -> None:
    _, program = _build(cell.id)
    grasp = _one(program, GraspFrameNode)
    assert grasp.cfg.z_offset == cell.spec.object.grasp_offset_m
    assert tuple(grasp.cfg.base_rotation) == cell.spec.object.spawn_quat_xyzw


def test_success_chain_reads_the_scene_workspace(
    cell: Cell, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenes = _recording_scene(monkeypatch)
    _, program = _build(cell.id)
    ((scene, _),) = scenes
    bounds = _one(program, OutOfBoundsNode).cfg
    expected = scene.workspace.out_of_bounds()
    assert {key: getattr(bounds, key) for key in expected} == expected


def _shifted_table_row(env: SimpleNamespace, cell: Cell) -> list[float]:
    """The cell's nominal table row moved 1 cm along x: a declared pose off the nominal."""
    robot_base_z = float(env.profile.cfg.robot_base_pos[2])
    (row,) = nominal_table_transform(cell.world_yaml_name, robot_base_z)
    return [row[0] + 0.01, *row[1:]]


def test_a_shifted_declared_table_is_refused_on_the_fixed_ka_cell() -> None:
    cell = CELLS["kuka_allegro"]
    env = _registered_env(cell.id)
    env.cfg.table_pose_override = [_shifted_table_row(env, cell)]
    with pytest.raises(ValueError, match="declared table pose shifts the table"):
        env.cfg.build_program(env)


def test_the_declared_table_pose_reaches_the_rs_scene(monkeypatch: pytest.MonkeyPatch) -> None:
    cell = CELLS["rizon_sharpa"]
    env = _registered_env(cell.id)
    row = _shifted_table_row(env, cell)
    env.cfg.table_pose_override = [row]
    scenes = _recording_scene(monkeypatch)
    env.cfg.build_program(env)
    ((_, kwargs),) = scenes
    assert kwargs["declared_table_pose"] == [row]


@pytest.mark.parametrize("anneal", [False, True])
@pytest.mark.parametrize("bound", ["initial", "final"])
def test_goal_at_the_adr_bounds(
    cell: Cell, bound: str, anneal: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _registered_env(cell.id)
    env.cfg.goal_path.anneal = anneal
    program = env.cfg.build_program(env)
    spec = cell.spec
    level = 0.0 if bound == "initial" else float(env.cfg.num_adr_increments)
    _ready(env, program, cell, monkeypatch, **{"adr_stepper.adr_level": torch.tensor(level)})
    goal = program.get_observations()[0]["policy"]["object_goal"]
    if bound == "initial" and anneal:
        spawn = _cut_values(env, cell, cell.teacher)["obj.object_reset_pos"]
        height = torch.full((N, 1), spec.goal.initial_goal_height)
        torch.testing.assert_close(goal, torch.cat([spawn[:, :2], height], dim=-1))
    else:  # the seat: the fixture plus goal_offset_in_env_frame, at board scale 1
        seat, _, _ = seat_in_env_frame(
            spec.relation, spec.fixture.position_m, spec.fixture.quat_xyzw
        )
        torch.testing.assert_close(goal, torch.tensor(seat).expand(N, 3))
    tolerance = spec.goal.tolerance_initial if bound == "initial" else spec.goal.tolerance_final
    torch.testing.assert_close(
        _one(program, InsertionGoalNode).goal_tolerance, torch.full((N,), tolerance)
    )


def _seat(spec: InsertionSpec) -> torch.Tensor:
    """The final goal at board scale 1: the fixture plus ``goal_offset_in_env_frame``."""
    seat, _, _ = seat_in_env_frame(spec.relation, spec.fixture.position_m, spec.fixture.quat_xyzw)
    return torch.tensor(seat).expand(N, 3)


def _goal_at(env: SimpleNamespace, cell: Cell, level: float, monkeypatch: pytest.MonkeyPatch):
    """The cfg's program, ready at ADR ``level``: its policy goal and its goal node."""
    program = env.cfg.build_program(env)
    _ready(env, program, cell, monkeypatch, **{"adr_stepper.adr_level": torch.tensor(level)})
    return program.get_observations()[0]["policy"]["object_goal"], _one(program, InsertionGoalNode)


@pytest.mark.parametrize("anneal", [False, True])
def test_the_goal_path_is_the_cfgs(
    cell: Cell, anneal: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``goal_path.anneal`` is read off the cfg, so a run's override reaches the goal: at
    ADR 0 an annealed path starts over the peg's spawn; an unannealed goal sits at the seat."""
    env = _registered_env(cell.id)
    env.cfg.goal_path.anneal = anneal
    goal, _ = _goal_at(env, cell, 0.0, monkeypatch)
    if anneal:
        spawn = _cut_values(env, cell, cell.teacher)["obj.object_reset_pos"]
        height = torch.full((N, 1), cell.spec.goal.initial_goal_height)
        torch.testing.assert_close(goal, torch.cat([spawn[:, :2], height], dim=-1))
    else:
        torch.testing.assert_close(goal, _seat(cell.spec))


@pytest.mark.parametrize("bound", ["initial", "final"])
def test_a_held_goal_path_step_holds_the_path_not_the_tolerance(
    cell: Cell, bound: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``goal_path.step_override = k`` holds the goal where the path is at level ``k`` — here
    the end of the approach leg, above the seat — at every live level, while the tolerance
    follows the live level."""
    spec = cell.spec
    env = _registered_env(cell.id)
    env.cfg.goal_path.anneal = True
    env.cfg.goal_path.step_override = spec.goal.midpoint_increment
    level = 0.0 if bound == "initial" else float(env.cfg.num_adr_increments)
    goal, node = _goal_at(env, cell, level, monkeypatch)
    torch.testing.assert_close(goal, _seat(spec) + torch.tensor([0.0, 0.0, spec.goal.above_height]))
    tolerance = spec.goal.tolerance_initial if bound == "initial" else spec.goal.tolerance_final
    torch.testing.assert_close(node.goal_tolerance, torch.full((N,), tolerance))


@pytest.mark.parametrize("past", [False, True])
def test_a_goal_path_step_off_the_path_is_refused(cell: Cell, past: bool) -> None:
    """A held step lies on the path, between zero and max_increment inclusive."""
    env = _registered_env(cell.id)
    env.cfg.goal_path.anneal = True
    env.cfg.goal_path.step_override = cell.spec.goal.max_increment + 1 if past else -1
    with pytest.raises(ValueError, match=r"goal_path\.step_override"):
        env.cfg.build_program(env)


def test_a_held_goal_path_step_on_an_unannealed_path_is_refused(cell: Cell) -> None:
    """Without the annealed path the goal is the seat at every level, so a held step would
    change nothing and is refused."""
    env = _registered_env(cell.id)
    env.cfg.goal_path.anneal = False
    env.cfg.goal_path.step_override = cell.spec.goal.midpoint_increment
    with pytest.raises(ValueError, match=r"goal_path\.step_override.*goal_path\.anneal"):
        env.cfg.build_program(env)


@pytest.mark.parametrize("full_from_start", [False, True])
def test_full_scene_randomization_holds_the_spawn_ranges_at_max(
    cell: Cell, full_from_start: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At ADR 0 every scene-spawn bound is the table's initial value, or its max from the
    first reset under ``scene_spawn.full_from_start``."""
    env = _registered_env(cell.id)
    env.cfg.scene_spawn.full_from_start = full_from_start
    env.cfg.adr_custom_cfg_dict["scene_spawn_offsets"] = {
        param: (final if full_from_start else initial, final)
        for param, (initial, final) in scene_spawn_adr_table(cell.spec).items()
    }
    program = env.cfg.build_program(env)
    _ready(env, program, cell, monkeypatch, **{"adr_stepper.adr_level": torch.tensor(0.0)})
    provider = _one(program, ADRValueProviderNode)
    for param, (initial, final) in scene_spawn_adr_table(cell.spec).items():
        expected = torch.tensor(final if full_from_start else initial)
        torch.testing.assert_close(getattr(provider, f"scene_spawn_offsets_{param}"), expected)


def test_a_lone_spawn_flag_flip_is_refused_naming_the_flag(cell: Cell) -> None:
    env = _registered_env(cell.id)
    env.cfg.scene_spawn.full_from_start = not env.cfg.scene_spawn.full_from_start
    with pytest.raises(ValueError, match=r"scene_spawn_offsets.*scene_spawn\.full_from_start"):
        env.cfg.build_program(env)


def test_full_spawn_refuses_a_contradictory_initial_bound(cell: Cell) -> None:
    env = _registered_env(cell.id)
    env.cfg.scene_spawn.full_from_start = True
    ranges = {
        param: (final, final) for param, (_, final) in scene_spawn_adr_table(cell.spec).items()
    }
    initial, final = ranges["peg_x_lo"]
    ranges["peg_x_lo"] = (initial + 0.01, final)
    env.cfg.adr_custom_cfg_dict["scene_spawn_offsets"] = ranges
    with pytest.raises(ValueError, match="scene_spawn_offsets.*peg_x_lo"):
        env.cfg.build_program(env)
    assert ranges["peg_x_lo"] == (initial + 0.01, final)


@pytest.mark.parametrize("anneal", [False, True])
def test_repeated_partial_resets_leave_no_stale_goal(
    cell: Cell, anneal: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two partial resets in a row (rows 0 and 2, then row 1), each moving the reset rows'
    spawn anchors as a spawn would — the peg's ``object_reset_pos`` and the board's
    ``board_reset_pos``, which the sources own and the CPU boundary pins: after each, every
    row's goal is its own anchors' goal at ADR 0 (the peg's reset XY at the initial height
    on an annealed path, else the board's seat), so no row keeps a goal from before its
    reset and no untouched row moves."""
    env = _registered_env(cell.id)
    env.cfg.goal_path.anneal = anneal
    program = env.cfg.build_program(env)
    spec = cell.spec
    _ready(env, program, cell, monkeypatch)
    values = _cut_values(env, cell, cell.teacher)
    peg, board = values["obj.object_reset_pos"].clone(), values["board.board_reset_pos"].clone()
    offset = torch.tensor(goal_offset_in_env_frame(spec.relation, spec.fixture.quat_xyzw))
    for ids, shift in ((torch.tensor([0, 2]), 0.01), (torch.tensor([1]), -0.02)):
        peg[ids, :2] += shift
        board[ids, :2] -= shift
        program.graph.pin(program.graph.ref("obj.object_reset_pos"), peg.clone())
        program.graph.pin(program.graph.ref("board.board_reset_pos"), board.clone())
        program.reset(ids)
        goal = program.get_observations()[0]["policy"]["object_goal"]
        if anneal:
            height = torch.full((N, 1), spec.goal.initial_goal_height)
            expected = torch.cat([peg[:, :2], height], dim=-1)
        else:
            expected = board + offset * spec.fixture.scale_min
        torch.testing.assert_close(goal, expected)


def test_zero_scale_penalties_are_not_built(cell: Cell, monkeypatch: pytest.MonkeyPatch) -> None:
    assert cell.spec.penalty.fingertip_force_penalty_scale == 0.0
    assert cell.spec.penalty.receptacle_contact_penalty_scale == 0.0
    env, program = _build(cell.id)
    assert not [n for n in program.graph.nodes.values() if isinstance(n, ContactForcePenaltyNode)]
    assert len([n for n in program.graph.nodes.values() if isinstance(n, ContactPenaltyNode)]) == 1
    assert _one(program, ContactSensorSourceNode).cfg.compute_receptacle_unwanted_contact is False
    _ready(env, program, cell, monkeypatch)
    _, extras = program.get_rewards()
    assert "receptacle_contact_penalty" not in extras
    assert not any(key.startswith("fingertip_") for key in extras)


@pytest.mark.parametrize("bc", [False, True])
def test_fingertip_force_penalty_refuses_a_contact_order_with_the_palm(bc: bool) -> None:
    """KA's contact order leads with the palm, so the penalty's max would take in the palm's
    force: a non-zero fingertip scale is refused at construction."""
    cell = CELLS["kuka_allegro"]
    env = _assembled(cell.id)
    assert "palm" in active_hand(env.profile.cfg).contacts.order
    spec = replace(cell.spec, penalty=replace(cell.spec.penalty, fingertip_force_penalty_scale=0.5))
    builder = build_insertion_distill_program if bc else build_insertion_program
    obs = LAYOUTS[cell.bc_name] if bc else cell.teacher
    with pytest.raises(ValueError, match=r"fingertip_force_penalty_scale=0\.5.*holds the palm"):
        _build_with(env, cell, builder, spec=spec, obs=obs)


@pytest.mark.parametrize("receptacle", [False, True])
@pytest.mark.parametrize(
    ("cell_name", "fingertip"),
    # KA refuses a fingertip penalty (the test above); its articulation USD is a published tree
    [
        pytest.param("kuka_allegro", False, marks=pytest.mark.asset_trees("kuka_allegro_usd")),
        ("rizon_sharpa", False),
        ("rizon_sharpa", True),
    ],
)
@pytest.mark.parametrize("noise", ["additive", "so3"])
@pytest.mark.parametrize("bc", [False, True])
def test_penalty_variants_build_only_the_declared_nodes(
    cell_name: str, receptacle: bool, fingertip: bool, noise: str, bc: bool
) -> None:
    cell = CELLS[cell_name]
    env = _assembled(cell.id)
    env.cfg.object_rot_noise_mode = noise
    spec = replace(
        cell.spec,
        penalty=replace(
            cell.spec.penalty,
            receptacle_contact_penalty_scale=0.25 if receptacle else 0.0,
            fingertip_force_penalty_scale=0.5 if fingertip else 0.0,
        ),
    )
    builder = build_insertion_distill_program if bc else build_insertion_program
    obs = LAYOUTS[cell.bc_name] if bc else cell.teacher
    program = _build_with(env, cell, builder, spec=spec, obs=obs)
    contact = [n for n in program.graph.nodes.values() if isinstance(n, ContactPenaltyNode)]
    force = [n for n in program.graph.nodes.values() if isinstance(n, ContactForcePenaltyNode)]
    assert len(contact) == 1 + int(receptacle)
    assert len(force) == int(fingertip)
    sensor = _one(program, ContactSensorSourceNode).cfg
    assert sensor.compute_receptacle_unwanted_contact is receptacle
    expected_name = "insertion_distill" if bc else "insertion"
    if receptacle:
        expected_name += "_receptacle_penalty"
        assert contact[1].cfg.use_shaped is False
        assert contact[1].cfg.scale == 0.25
        robot_paths = resolve_rigid_body_filter_paths_from_usd(
            local_path(env.cfg.robot_cfg.spawn.usd_path), env.cfg.robot_cfg.prim_path
        )
        assert sensor.receptacle_contact_filter_paths == (
            *robot_paths,
            "/World/envs/env_.*/object/grasp_object",
        )
        assert sensor.expected_receptacle_filter_count == len(robot_paths) + 1
        assert sensor.target_paths() == ("/World/envs/env_.*/board/board",)
    if fingertip:
        expected_name += "_force_penalty"
        assert force[0].cfg.final_scale == 0.5
    if noise == "so3":
        expected_name += "_so3"
    assert program.graph.name == expected_name
    check_contract(program.graph)


@pytest.mark.parametrize("level", [20.0, 35.0, 50.0])
@pytest.mark.parametrize("cap", [None, 0.8])
def test_rs_contact_penalties_reach_reward_with_live_adr(
    level: float, cap: float | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nonuniform forces expose wrong fingers, aggregation, threshold, ramp and cap wiring; the
    palm, outside the contact order, pushes far past the threshold and must not count. RS only:
    KA refuses the fingertip penalty, and the receptacle and aggregation code is cell-agnostic."""
    cell = CELLS["rizon_sharpa"]
    spec = replace(
        cell.spec,
        penalty=replace(
            cell.spec.penalty,
            receptacle_contact_penalty_scale=0.25,
            fingertip_force_penalty_scale=0.5,
            fingertip_force_penalty_threshold=2.0,
            fingertip_force_penalty_adr_start=20.0,
            fingertip_force_penalty_adr_end=50.0,
            fingertip_force_penalty_max=cap,
        ),
    )
    cell = replace(cell, spec=spec)
    env = _assembled(cell.id)
    program = _build_with(env, cell)
    hand = active_hand(env.profile.cfg)
    fingers = hand.contacts.order
    overrides = {
        "adr_stepper.adr_level": torch.tensor(level),
        "contact_sensors.receptacle_unwanted_contact_scalar": torch.tensor([0.0, 2.0, 4.0, 8.0]),
        "contact_sensors.num_fingers_in_contact": torch.tensor([0, 1, 2, 2]),
        f"contact_sensors.contact_force_{fingers[0]}": torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 3.0], [3.0, 4.0, 0.0]]
        ),
        f"contact_sensors.contact_force_{fingers[1]}": torch.tensor(
            [[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 4.0], [0.0, 0.0, 1.0]]
        ),
    }
    for body in hand.contacts.bodies:
        if body not in fingers:
            overrides[f"contact_sensors.contact_force_{body}"] = torch.full((N, 3), 1000.0)
    _ready(env, program, cell, monkeypatch, **overrides)
    reward, extras = program.get_rewards()
    force = _one(program, ContactForcePenaltyNode)
    scale = 0.5 * (level - 20.0) / 30.0
    raw = torch.tensor([0.0, 0.0, 4.0, 9.0])
    uncapped = raw * scale
    expected = uncapped if cap is None else uncapped.clamp_max(cap)
    torch.testing.assert_close(force.penalty, expected)
    torch.testing.assert_close(extras["fingertip_force_penalty"], expected.mean())
    torch.testing.assert_close(extras["fingertip_peak_force_sq"], raw.mean())
    torch.testing.assert_close(extras["fingertip_force_penalty_scale"], torch.tensor(scale))
    torch.testing.assert_close(extras["fingertip_force_penalty_uncapped"], uncapped.mean())
    cap_active = torch.zeros(N) if cap is None else (uncapped > cap).float()
    torch.testing.assert_close(extras["fingertip_force_penalty_cap_active"], cap_active.mean())
    torch.testing.assert_close(extras["num_fingers_in_contact"], torch.tensor(1.25))
    torch.testing.assert_close(extras["receptacle_contact_penalty"], torch.tensor(0.875))
    terms = sum(
        extras[key]
        for key in (
            "object_to_goal_reward",
            "lift_reward",
            "hand_to_object_reward",
            "finger_curl_penalty",
        )
    )
    torch.testing.assert_close(
        reward.mean(), terms - extras["contact_penalty"] - 0.875 - expected.mean()
    )


def test_rewards_and_top_level_objective_are_per_env(
    cell: Cell, monkeypatch: pytest.MonkeyPatch
) -> None:
    """get_rewards' extras are means, but the per-env top-level objective."""
    env, program = _build(cell.id)
    _ready(env, program, cell, monkeypatch)
    reward, extras = program.get_rewards()
    assert reward.shape == (N,)
    assert extras["true_objective"].shape == (N,)
    assert {key: value.shape for key, value in extras.items() if key != "true_objective"} == {
        key: () for key in set(extras) - {"true_objective"}
    }


# ── the rig and the stem's agent yaml ─────────────────────────────────────────────


@pytest.mark.parametrize("name", ["kuka_allegro", "rizon_sharpa"])
def test_insertion_uses_the_cells_world_and_table(name: str) -> None:
    """The table source reads the cell while retaining the recorded FMB world."""
    cell = CELLS[name]
    _, program = _build(cell.id)
    table = program.graph.nodes["table"]
    assert table.cfg.world_yaml_name == cell.world_yaml_name
    assert table.cfg.table_usd == cell.cell.world.table_usd


# ── what fails loud at construction ───────────────────────────────────────────────


@pytest.mark.parametrize(
    ("channel", "width"), [("board_pose", 8), ("pc_obs", 191), ("last_actions", 22)]
)
def test_a_width_mismatch_fails_at_construction(cell: Cell, channel: str, width: int) -> None:
    env = _assembled(cell.id)
    bad = _with_part(cell.teacher, "policy", ObsPart(channel, width), replace_name=channel)
    with pytest.raises(ValueError, match=channel) as failure:
        _build_with(env, cell, obs=bad)
    assert str(width) in str(failure.value)


def test_a_channel_outside_the_pool_fails_at_construction(cell: Cell) -> None:
    env = _assembled(cell.id)
    bad = _with_part(cell.teacher, "critic", ObsPart("hand2object", 5))
    with pytest.raises(KeyError, match="hand2object") as failure:
        _build_with(env, cell, obs=bad)
    assert bad.roles["critic"].name in str(failure.value)


@pytest.mark.parametrize("builder", ["teacher", "bc"])
def test_the_other_builders_roles_fail_at_construction(cell: Cell, builder: str) -> None:
    """The teacher emits ``policy``/``critic`` and the BC base ``policy``/``teacher``: each
    refuses the other's layout table."""
    env = _assembled(cell.id)
    if builder == "teacher":
        build_with, layout, roles = build_insertion_program, LAYOUTS[cell.bc_name], "critic"
    else:
        build_with, layout, roles = build_insertion_distill_program, cell.teacher, "teacher"
    with pytest.raises(ValueError, match=rf"emits the roles \('policy', '{roles}'\)"):
        _build_with(env, cell, build_with, obs=layout)


def test_a_deploy_build_fails_at_construction(cell: Cell) -> None:
    """The teachers declare no deployment plan: a host's ``cfg.deploy_build`` would select
    members of a plan that does not exist."""
    env = _assembled(cell.id)
    env.cfg.deploy_build = SimpleNamespace()
    with pytest.raises(ValueError, match="NO_DEPLOY"):
        env.cfg.build_program(env)


def test_a_raised_robot_base_fails_at_construction(cell: Cell) -> None:
    """The goal is env-frame and the object position base-frame; they agree only for a
    base at z = 0."""
    env = _assembled(cell.id)
    x, y, _ = env.profile.cfg.robot_base_pos
    env.profile.cfg.robot_base_pos = (x, y, 0.1)
    with pytest.raises(ValueError, match="robot_base_pos z=0.1"):
        _build_with(env, cell)


def test_sim_io_must_be_an_insertion_sim_io(cell: Cell) -> None:
    env = _assembled(cell.id)
    with pytest.raises(TypeError, match="InsertionSimIO"):
        with build("insertion", profile=env.profile, info=Info(N, "cpu")):
            InsertionTask(env, cell.teacher, spec=cell.spec, sim_io=SimpleNamespace(contact=None))


SIM_IO_SOURCES = {
    "articulation": (RecordingArticulationSim, ArticulationSourceNode),
    "table": (RecordingTableSim, TableSourceNode),
    "fixture": (RecordingFixtureSim, FixtureSourceNode),
    "mesh_object": (RecordingMeshObjectSim, MeshObjectSourceNode),
    "adr": (RecordingADRSim, ADRStepperNode),
    "contact": (RecordingContactSim, ContactSensorSourceNode),
}


@pytest.mark.parametrize("field", SIM_IO_SOURCES)
def test_each_sim_io_field_reaches_its_source(cell: Cell, field: str) -> None:
    recorder_type, source_type = SIM_IO_SOURCES[field]
    recorder = recorder_type()
    env = _assembled(cell.id)
    with build("insertion", profile=env.profile, info=Info(N, "cpu")) as graph:
        InsertionTask(env, cell.teacher, spec=cell.spec, sim_io=InsertionSimIO(**{field: recorder}))
    (source,) = [node for node in graph.nodes.values() if isinstance(node, source_type)]
    assert source._sim_io is recorder


def test_static_params_off_the_spec_fail_at_construction(cell: Cell) -> None:
    env = _registered_env(cell.id)
    env.cfg.static_params_dict["reward_weights"]["lift_sharpness"] += 1.0
    with pytest.raises(ValueError, match="static_params_dict"):
        env.cfg.build_program(env)


@pytest.mark.parametrize(
    ("group", "param"),
    [
        ("object_spawn", "x_width_spawn"),
        ("object_spawn", "y_width_spawn"),
        ("reward_weights", "unread"),
    ],
)
def test_a_dead_adr_entry_fails_at_construction(cell: Cell, group: str, param: str) -> None:
    env = _registered_env(cell.id)
    env.cfg.adr_custom_cfg_dict[group][param] = (0.0, 0.1)
    with pytest.raises(ValueError, match=rf"{group}\.{param}"):
        env.cfg.build_program(env)


@pytest.mark.parametrize("builder", ["teacher", "bc"])
def test_a_nonzero_observation_annealing_fails_at_construction(cell: Cell, builder: str) -> None:
    """Both teacher and BC tables omit the columns the coefficient scaled and refuse it."""
    env = _assembled(cell.id)
    env.cfg.adr_custom_cfg_dict["observation_annealing"]["coefficient"] = (0.0, 1.0)
    if builder == "teacher":
        build_with, layout = build_insertion_program, cell.teacher
    else:
        build_with, layout = build_insertion_distill_program, LAYOUTS[cell.bc_name]
    with pytest.raises(ValueError, match=r"observation_annealing\.coefficient is \(0\.0, 1\.0\)"):
        _build_with(env, cell, build_with, obs=layout)


def test_an_undeclared_spawn_entry_fails_at_construction(cell: Cell) -> None:
    env = _registered_env(cell.id)
    env.cfg.adr_custom_cfg_dict["scene_spawn_offsets"]["peg_z_lo"] = (0.0, 0.0)
    with pytest.raises(ValueError, match="peg_z_lo"):
        env.cfg.build_program(env)


def test_an_undeclared_adr_read_fails_at_construction(cell: Cell) -> None:
    env = _registered_env(cell.id)
    del env.cfg.adr_custom_cfg_dict["robot_spawn"]["joint_pos_noise"]
    # the engine refuses the read of the value provider's missing output, by its name
    with pytest.raises(AttributeError, match="robot_spawn_joint_pos_noise"):
        env.cfg.build_program(env)


# ── the gpu half: each registered id on the simulator, in a child ─────────────────

GPU_ENVS = 4
GPU_PROBE_OK = "INSERTION_TASK_GPU_OK"
# Kit first: this module imports the case discovery, which registers task modules that load
# pxr, and pxr loaded before Kit crashes its launch.
GPU_PROBE_BOOTSTRAP = (
    "import sys; task_id = sys.argv.pop(); "
    "from isaaclab.app import AppLauncher; app = AppLauncher(headless=True, device='cuda:0').app; "
    "from tests.program.test_task_insertion import run_gpu_probe; run_gpu_probe(app, task_id)"
)


@pytest.mark.gpu
@pytest.mark.parametrize("task_id", REGISTERED)
def test_registered_task_on_the_simulator(task_id: str) -> None:
    """``run_gpu_probe`` for ``task_id``; Kit stays in a child so the CPU suite keeps its
    runtime."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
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
    assert GPU_PROBE_OK in result.stdout, tail
    print(next(line for line in result.stdout.splitlines() if GPU_PROBE_OK in line))


def run_gpu_probe(app, task_id: str) -> None:
    """Child body (Kit launched by the caller): build ``task_id`` through ``gym.make`` on
    the simulator at the curriculum's end, where both cells' goal is the seat, and check:
    every role at its layout widths and no deployment plan; the goal is the board's live
    seat and the fixture's reset position plus the goal offset; a peg placed on the seat at rest is in the
    success region after one step; a partial reset re-spawns the reset rows' peg and goal
    and leaves the other rows' alone."""
    env = None
    try:
        from isaaclab_tasks.utils import parse_env_cfg

        from dextrah.physics.reads import isaaclab_array_to_torch
        from tests.program.asset_bindings import bind_probe_assets

        bind_probe_assets(task_id)
        cell, layout_name = REGISTERED[task_id]
        spec, device = cell.spec, "cuda:0"
        # the hosts' parse (dex_rl.utils.env.parse_isaac_env_cfg): presets resolved, sized
        cfg = parse_env_cfg(task_id, device=device, num_envs=GPU_ENVS)
        cfg.start_at_max_adr = True
        validate_program_cfg(cfg)
        env = gym.make(task_id, cfg=cfg)
        raw = env.unwrapped
        program = raw.program
        obs, _ = env.reset()

        layout = LAYOUTS[layout_name]
        action_dim = create_action_layout(raw.profile).total_dim
        assert tuple(obs) == tuple(layout.roles), tuple(obs)
        for role, part in layout.roles.items():
            assert tuple(obs[role]) == part.names, role
            for channel, width in _widths(part, action_dim).items():
                assert obs[role][channel].shape == (GPU_ENVS, width), (role, channel)
        assert program.deployment_plan is NO_DEPLOY

        board, obj = _one(program, FixtureSourceNode), _one(program, MeshObjectSourceNode)
        origins = raw.scene.env_origins
        offset = torch.tensor(
            goal_offset_in_env_frame(spec.relation, spec.fixture.quat_xyzw), device=device
        )
        rows = torch.arange(GPU_ENVS, device=device)

        def assert_goal_is_the_seat(goal: torch.Tensor, at: torch.Tensor) -> None:
            from_offset = board.board_reset_pos + offset * board.board_scale
            torch.testing.assert_close(goal[at], board.seated_object_pos[at], rtol=0, atol=1e-5)
            torch.testing.assert_close(goal[at], from_offset[at], rtol=0, atol=1e-5)

        assert_goal_is_the_seat(obs["policy"]["object_goal"], rows)

        seat = torch.cat([board.seated_object_pos + origins, board.seated_object_quat], dim=-1)
        raw.object.write_root_pose_to_sim_index(root_pose=seat, env_ids=rows)
        raw.object.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros(GPU_ENVS, 6, device=device), env_ids=rows
        )
        actions = torch.zeros(GPU_ENVS, create_action_layout(raw.profile).total_dim, device=device)
        obs, _, _, _, extras = env.step(actions)
        in_success = float(extras["in_success_region"])
        error = float(extras["object_to_goal_error"])
        assert in_success == 1.0, (in_success, error)

        # int32, as DirectRLEnv hands its done rows to _reset_idx (the event terms need it)
        reset = torch.tensor([1, 3], device=device, dtype=torch.int32)
        kept = torch.tensor([0, 2], device=device)
        seated = isaaclab_array_to_torch(raw.object.data.root_pos_w) - origins
        peg_anchor, board_anchor = obj.object_reset_pos.clone(), board.board_reset_pos.clone()
        goal = obs["policy"]["object_goal"].clone()
        raw._reset_idx(reset)
        obs = raw._get_observations()
        peg = isaaclab_array_to_torch(raw.object.data.root_pos_w) - origins
        torch.testing.assert_close(peg[reset], obj.object_reset_pos[reset], rtol=0, atol=1e-5)
        moved = (peg[reset] - seated[reset]).norm(dim=-1)
        assert (moved > 0.01).all(), moved
        assert_goal_is_the_seat(obs["policy"]["object_goal"], reset)
        assert torch.equal(obj.object_reset_pos[kept], peg_anchor[kept])
        assert torch.equal(board.board_reset_pos[kept], board_anchor[kept])
        assert torch.equal(obs["policy"]["object_goal"][kept], goal[kept])
        print(
            f"{GPU_PROBE_OK} {task_id}: roles {tuple(layout.roles)} at the layout widths; goal = seat "
            f"= board + offset; seated peg in_success_region={in_success:.3f} "
            f"object_to_goal_error={error:.3e}; reset rows re-spawned "
            f"{moved.min().item():.3f}-{moved.max().item():.3f} m from the seat",
            flush=True,
        )
    except BaseException:
        # Kit's close can exit successfully, masking a probe exception.
        traceback.print_exc()
        os._exit(1)
    else:
        env.close()
        app.close()
