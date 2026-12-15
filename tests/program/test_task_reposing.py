"""The reposing tasks on CPU: the four Kuka-Allegro ids (base, gravity anneal, contact gated,
both) and the three Rizon-Sharpa ids (base, gravity anneal, fingertip force penalty).

Every role is its reposing agent yaml's obs group, in that order, and the build emits each
channel at its layout width. The FMB BC teacher role is the trained reposing policy, whose
position channels every student reads directly while the joints move; each id is one
``ReposingSpec`` value set; the option blocks compose their effects (the contact gate zeroes
curl and lift, gravity follows the ADR fraction, the force penalty needs contact sensing);
and the task refuses invalid configurations at construction, a nonzero observation
annealing coefficient among them. The ``gpu`` half builds
every id on the simulator in a child process (one reset, twenty steps) and runs its action
chain on cuda with the real fabric, in lockstep, against its cell's registered cspace
program.
"""

from __future__ import annotations

import os
import subprocess
import sys
import traceback
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch
import yaml
from dex_tensors.engine import Program

import dextrah.envs.kuka_allegro.cspace_reposing.gym_setup  # noqa: F401  (gym registration)
import dextrah.envs.rizon_sharpa.cspace_reposing.gym_setup  # noqa: F401  (gym registration)
from dextrah.deployment.checkpoint_metadata import CheckpointMetadata, sidecar_path
from dextrah.envs.kuka_allegro.cspace_reposing.obs_layouts import (
    KA_REPOSING_TEACHER,
)
from dextrah.envs.kuka_allegro.cspace_reposing.spec import (
    KUKA_ALLEGRO_CONTACT_GATE,
    KUKA_ALLEGRO_REPOSING,
)
from dextrah.envs.kuka_allegro.insertion.fmb.obs_layouts import KA_FMB_BC
from dextrah.envs.program_env_cfg import assemble_runtime_cfg, validate_program_cfg
from dextrah.envs.rizon_sharpa.cspace_reposing.obs_layouts import (
    RS_REPOSING_TEACHER,
)
from dextrah.envs.rizon_sharpa.cspace_reposing.spec import RIZON_SHARPA_REPOSING
from dextrah.envs.rizon_sharpa.insertion.obs_layouts import RS_FMB_BC
from dextrah.nodes.contact import ContactForcePenaltyNode
from dextrah.nodes.reposing import (
    ContactGatedReposingRewardNode,
    GravityAnnealNode,
    ResamplingGoalNode,
)
from dextrah.nodes.scene import primitive_object
from dextrah.nodes.scene.primitive_object import PrimitiveObjectSourceNode
from dextrah.program.deploy import NO_DEPLOY
from dextrah.program.obs_layout import ObsLayout, ObsPart, RoleObs
from dextrah.program.specs.reposing import (
    GRAVITY_ANNEAL,
    FingertipForcePenaltySpec,
    ReposingSpec,
)
from dextrah.robots.base import create_action_layout
from dextrah.robots.cell import RobotCellCfg, active_hand
from dextrah.robots.kuka_allegro.cell import KUKA_ALLEGRO_CELL
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from dextrah.tasks.cspace_reposing import (
    PRIMITIVE_OBJECT_CONTACT_PATH,
    build_reposing_program,
)
from dextrah.tasks.nodes.actions import RelativeActionTargetsNode
from dextrah.training.teacher_adr import pin_student_adr
from tests.program.conftest import CASES, TaskCase, fake_env_for
from tests.program.cpu_boundary import apply_cpu_boundary
from tests.program.fakes import patch_robot_cell, reposing_cut_values
from tests.program.test_action_mapping_hand_absolute import (
    GPU_DEVICE,
    REPOSING_CELLS,
    _drive_on_cuda,
)
from tests.program.test_action_mapping_hand_absolute import N as CHAIN_ENVS

REPO = Path(__file__).resolve().parents[2]
N = 4

_KA_AGENTS = "src/dextrah/envs/kuka_allegro/cspace_reposing/agents"
_RS_AGENTS = "src/dextrah/envs/rizon_sharpa/cspace_reposing/agents"

# layout under test → (the layout, the Dims it is sized by); KA's ``last_actions`` is sized by
# ``action_dim`` as its FMB BC layout is, RS's literally.
LAYOUTS = {
    "KA_REPOSING_TEACHER": (KA_REPOSING_TEACHER, {"action_dim": 23}),
    "RS_REPOSING_TEACHER": (RS_REPOSING_TEACHER, {}),
}
AGENT_YAMLS = (  # (agent yaml, the layout it trains)
    (f"{_KA_AGENTS}/dex_rl_cspace_reposing_ppo_cfg.yaml", "KA_REPOSING_TEACHER"),
    (f"{_RS_AGENTS}/dex_rl_cspace_reposing_ppo_cfg.yaml", "RS_REPOSING_TEACHER"),
)
GROUP_ROLES = {"obs": "policy", "states": "critic"}  # agent obs group → program role


# ── the cells and the seven ids ───────────────────────────────────────────────────


@dataclass(frozen=True)
class Cell:
    """One robot's reposing: its base spec, cell, teacher layout name and fabric world."""

    name: str
    spec: ReposingSpec
    cell: RobotCellCfg
    layout_name: str
    world_yaml_name: str
    joints: int  # the action dim A: one cspace action per joint

    @property
    def layout(self) -> RoleObs:
        return LAYOUTS[self.layout_name][0]


CELLS = {
    "kuka_allegro": Cell(
        name="kuka_allegro",
        spec=KUKA_ALLEGRO_REPOSING,
        cell=KUKA_ALLEGRO_CELL,
        layout_name="KA_REPOSING_TEACHER",
        world_yaml_name="kuka_allegro_boxes",
        joints=23,
    ),
    "rizon_sharpa": Cell(
        name="rizon_sharpa",
        spec=RIZON_SHARPA_REPOSING,
        cell=RIZON_SHARPA_CELL,
        layout_name="RS_REPOSING_TEACHER",
        world_yaml_name="rizon4s_sharpa_boxes",
        joints=29,
    ),
}
# The RS force penalty's values: scale 1e-4 capped at 0.01 (the penalty the force-penalty
# recipe's header states), with the RS reposing cfg's threshold and ADR window.
RS_FORCE_PENALTY = FingertipForcePenaltySpec(
    scale=1e-4, threshold=0.0, adr_start=20.0, adr_end=50.0, max=0.01
)


def _variant(spec: ReposingSpec, suffix: str, **blocks: object) -> ReposingSpec:
    """``spec`` with the variant's blocks set and its name suffixed: the spec's only switch."""
    return replace(spec, name=f"{spec.name}_{suffix}", **blocks)


# registered id → (cell, the spec its cfg hands the family): one ReposingSpec value set per id
REGISTERED = {
    "Dextrah-KukaAllegro-Cspace-Reposing-Program": ("kuka_allegro", KUKA_ALLEGRO_REPOSING),
    "Dextrah-KukaAllegro-Cspace-Reposing-Gravity-Anneal-Program": (
        "kuka_allegro",
        _variant(KUKA_ALLEGRO_REPOSING, "gravity_anneal", gravity_anneal=GRAVITY_ANNEAL),
    ),
    "Dextrah-KukaAllegro-Cspace-Reposing-Contact-Gated-Program": (
        "kuka_allegro",
        _variant(KUKA_ALLEGRO_REPOSING, "contact_gated", contact_gate=KUKA_ALLEGRO_CONTACT_GATE),
    ),
    "Dextrah-KukaAllegro-Cspace-Reposing-Contact-Gated-Gravity-Anneal-Program": (
        "kuka_allegro",
        _variant(
            KUKA_ALLEGRO_REPOSING,
            "contact_gated_gravity_anneal",
            contact_gate=KUKA_ALLEGRO_CONTACT_GATE,
            gravity_anneal=GRAVITY_ANNEAL,
        ),
    ),
    "Dextrah-RizonSharpa-Cspace-Reposing-Program": ("rizon_sharpa", RIZON_SHARPA_REPOSING),
    "Dextrah-RizonSharpa-Cspace-Reposing-Gravity-Anneal-Program": (
        "rizon_sharpa",
        _variant(RIZON_SHARPA_REPOSING, "gravity_anneal", gravity_anneal=GRAVITY_ANNEAL),
    ),
    "Dextrah-RizonSharpa-Cspace-Reposing-Force-Penalty-Program": (
        "rizon_sharpa",
        _variant(
            RIZON_SHARPA_REPOSING,
            "force_penalty",
            gravity_anneal=GRAVITY_ANNEAL,
            fingertip_force_penalty=RS_FORCE_PENALTY,
        ),
    ),
}
GATED = tuple(task_id for task_id, (_, spec) in REGISTERED.items() if spec.contact_gate)
GRAVITY = tuple(task_id for task_id, (_, spec) in REGISTERED.items() if spec.gravity_anneal)
PENALIZED = tuple(
    task_id for task_id, (_, spec) in REGISTERED.items() if spec.fingertip_force_penalty
)


# ── helpers ───────────────────────────────────────────────────────────────────────


def _cell(task_id: str) -> Cell:
    return CELLS[REGISTERED[task_id][0]]


def _registered_env(task_id: str) -> SimpleNamespace:
    return fake_env_for(gym.spec(task_id).kwargs["env_cfg_entry_point"]())


def _build(task_id: str) -> tuple[SimpleNamespace, Program]:
    env = _registered_env(task_id)
    return env, env.cfg.build_program(env)


def _assembled(task_id: str) -> SimpleNamespace:
    """The registered env with the runtime cfg its ``build_program`` assembles, for the
    tests that build through the family directly."""
    env = _registered_env(task_id)
    assemble_runtime_cfg(env.cfg)
    return env


def _build_with(env: SimpleNamespace, task_id: str, **kwargs) -> Program:
    """``task_id``'s spec and layout, ``kwargs`` over them, through the family."""
    cell = _cell(task_id)
    args = dict(spec=REGISTERED[task_id][1], obs=cell.layout) | kwargs
    return build_reposing_program(env, **args)


def _cut_values(env: SimpleNamespace, task_id: str) -> dict[str, torch.Tensor]:
    cell = _cell(task_id)
    return reposing_cut_values(
        env.cfg, REGISTERED[task_id][1], cell.layout, cell.world_yaml_name, env.num_envs
    )


def _ready(
    env: SimpleNamespace,
    program: Program,
    task_id: str,
    monkeypatch: pytest.MonkeyPatch,
    **overrides: torch.Tensor,
) -> Program:
    """Pin the simulator's outputs (``reposing_cut_values``, then ``overrides`` keyed
    ``node.attr``) and run the dry cycle at the cfg's decimation."""
    apply_cpu_boundary(program, monkeypatch)
    for key, value in {**_cut_values(env, task_id), **overrides}.items():
        program.graph.pin(program.graph.ref(key), value)
    actions = torch.zeros(env.num_envs, create_action_layout(env.profile).total_dim)
    program.setup(
        warmup_args={"pre_physics_step": (actions,)},
        warmup_repeats={"apply_action": env.cfg.decimation},
    )
    return program


def _step(env: SimpleNamespace, program: Program, actions: torch.Tensor) -> tuple:
    """One env step in the host's order: the action, the decimated physics substeps, then
    dones, rewards and observations."""
    program.pre_physics_step(actions)
    for _ in range(env.cfg.decimation):
        program.apply_action()
    dones = program.get_dones()
    rewards = program.get_rewards()
    obs = program.get_observations()
    return dones, rewards, obs


def _nodes(program: Program, kind: type) -> list:
    return [node for node in program.graph.nodes.values() if isinstance(node, kind)]


def _one(program: Program, kind: type):
    """The program's one node of ``kind`` (the task builds exactly one)."""
    nodes = _nodes(program, kind)
    assert len(nodes) == 1, f"{kind.__name__}: {len(nodes)}"
    return nodes[0]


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


@pytest.fixture(params=tuple(REGISTERED))
def task_id(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture(
    params=(
        "Dextrah-KukaAllegro-Cspace-Reposing-Program",
        "Dextrah-RizonSharpa-Cspace-Reposing-Program",
    )
)
def base_id(request: pytest.FixtureRequest) -> str:
    """Each cell's base id, for the checks every variant of a cell shares."""
    return request.param


# ── layouts: the agent obs groups, in order ───────────────────────────────────────


@pytest.mark.parametrize("group", GROUP_ROLES)
@pytest.mark.parametrize(
    ("path", "layout_name"),
    AGENT_YAMLS,
    ids=[f"{Path(path).parent.parent.parent.name}:{Path(path).stem}" for path, _ in AGENT_YAMLS],
)
def test_layouts_are_the_agent_obs_groups(path: str, layout_name: str, group: str) -> None:
    node = yaml.safe_load((REPO / path).read_text())
    layout, _ = LAYOUTS[layout_name]
    assert tuple(node["obs_groups"][group]) == layout.roles[GROUP_ROLES[group]].names


@pytest.mark.parametrize(
    ("trained", "bc"),
    [
        (KA_REPOSING_TEACHER.roles["policy"], KA_FMB_BC),
        (RS_REPOSING_TEACHER.roles["policy"], RS_FMB_BC),
    ],
    ids=["kuka_allegro", "rizon_sharpa"],
)
def test_the_fmb_bc_teacher_is_the_trained_reposing_policy_object(
    trained: ObsLayout, bc: RoleObs
) -> None:
    """The teacher role shares the trained policy table so its channel order cannot drift."""
    assert bc.roles["teacher"] is trained


REPOSING_TEACHER_CASES = tuple(
    case
    for case in CASES
    if "teacher" in case.layouts.roles
    and case.layouts.roles["teacher"]
    in (KA_REPOSING_TEACHER.roles["policy"], RS_REPOSING_TEACHER.roles["policy"])
)


def test_reposing_teacher_cases_cover_every_registered_consumer() -> None:
    assert {case.id for case in REPOSING_TEACHER_CASES} == {
        "Dextrah-KukaAllegro-Cspace-FMB-BC-Program",
        "Dextrah-RizonSharpa-Cspace-FMB-BC-Program",
        "Dextrah-RizonSharpa-Cspace-FMB-Contact-Penalties-BC-Program",
        "Dextrah-RizonSharpa-Cspace-BookshelfShoe-BC-Program",
        "Dextrah-RizonSharpa-Cspace-LWTestTube-BC-Program",
        "Dextrah-RizonSharpa-Cspace-MotorRotorInsertion-BC-Program",
        "Dextrah-RizonSharpa-Cspace-PlugSocket-BC-Program",
    }


@pytest.mark.parametrize("case", REPOSING_TEACHER_CASES, ids=lambda case: case.id)
def test_rejoined_teacher_adr_pin(case: TaskCase, tmp_path: Path) -> None:
    """The student starts at the teacher checkpoint's ADR level with advancement off; which
    teacher checkpoints it accepts is the structural observation contract's (its ``teacher``
    role is the trained teacher's policy table, the next test)."""
    cfg = case.cfg_factory()
    checkpoint = str(tmp_path / "teacher.pth")
    CheckpointMetadata(adr_level=cfg.num_adr_increments).save(sidecar_path(checkpoint))
    pin_student_adr(cfg, checkpoint, [])
    assert cfg.starting_adr_increments == cfg.num_adr_increments
    assert cfg.enable_adr_advancement is False


@pytest.mark.parametrize("case", REPOSING_TEACHER_CASES, ids=lambda case: case.id)
def test_student_teacher_role_is_the_trained_reposing_policy(case: TaskCase) -> None:
    teacher = case.layouts.roles["teacher"]
    if teacher.name.startswith("ka_"):
        expected = KA_REPOSING_TEACHER.roles["policy"]
    elif teacher.name.startswith("rs_"):
        expected = RS_REPOSING_TEACHER.roles["policy"]
    else:
        raise AssertionError(f"Unexpected teacher layout {teacher.name!r}")
    assert teacher is expected


@pytest.mark.parametrize("case", REPOSING_TEACHER_CASES, ids=lambda case: case.id)
def test_students_emit_trimmed_teacher_channels_while_the_joints_move(
    case: TaskCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The teacher reads current positions directly while all joints move."""
    env = fake_env_for(case.cfg_factory(), N)
    program = env.cfg.build_program(env)
    generator = torch.Generator().manual_seed(0)
    values = case.cut_values(N)
    joints = values["articulation.joint_vel"].shape[-1]
    values["articulation.joint_vel"] = torch.rand(N, joints, generator=generator) + 0.5
    apply_cpu_boundary(program, monkeypatch)
    for key, value in values.items():
        program.graph.pin(program.graph.ref(key), value)
    action_dim = create_action_layout(env.profile).total_dim
    program.setup(
        warmup_args={"pre_physics_step": (torch.zeros(N, action_dim),)},
        warmup_repeats={"apply_action": env.cfg.decimation},
    )
    program.reset(None)
    for _ in range(20):
        *_, (obs, _) = _step(env, program, torch.rand(N, action_dim, generator=generator) * 2 - 1)
    nodes = program.graph.nodes
    assert not {"proprio_noisy", "fabric_split"} & nodes.keys()
    assert nodes["noise_qd"].out.abs().min() > 0
    assert nodes["fk_noisy"].arm_0_vel.abs().max() > 0
    teacher = obs["teacher"]
    assert tuple(teacher) == case.layouts.roles["teacher"].names
    torch.testing.assert_close(teacher["joint_pos_noisy"], nodes["noise_q"].out)
    torch.testing.assert_close(teacher["arm_0_fk_pos_noisy"], nodes["fk_noisy"].arm_0_pos)
    torch.testing.assert_close(teacher["fabric_q"], nodes["fabric"].fabric_q)


# ── the registered builds ─────────────────────────────────────────────────────────


def test_registered_cfg_hands_the_family_its_spec(task_id: str) -> None:
    """Each id is one ``ReposingSpec`` value set, the variant's blocks and nothing else:
    never a cfg flag beside the spec."""
    cfg = gym.spec(task_id).kwargs["env_cfg_entry_point"]()
    assert cfg.reposing_spec() == REGISTERED[task_id][1]


def test_registered_build_emits_each_role_at_its_widths(
    task_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout, dims = LAYOUTS[_cell(task_id).layout_name]
    offsets = {role: part.offsets(**dims) for role, part in layout.roles.items()}
    env, program = _build(task_id)
    start, stop = offsets["policy"]["last_actions"]
    assert create_action_layout(env.profile).total_dim == stop - start
    layout.check(program.observation_refs())
    _ready(env, program, task_id, monkeypatch)
    obs, _ = program.get_observations()
    assert tuple(obs) == tuple(offsets)
    for role, spans in offsets.items():
        assert tuple(obs[role]) == tuple(spans)
        for channel, (start, stop) in spans.items():
            assert obs[role][channel].shape == (N, stop - start), (role, channel)
        width = layout.roles[role].width(**dims)
        assert torch.cat(list(obs[role].values()), dim=-1).shape == (N, width)
    assert program.deployment_plan is NO_DEPLOY


def test_option_blocks_are_built_exactly_when_the_spec_asks(task_id: str) -> None:
    spec = REGISTERED[task_id][1]
    _, program = _build(task_id)
    assert len(_nodes(program, ContactGatedReposingRewardNode)) == (spec.contact_gate is not None)
    assert len(_nodes(program, GravityAnnealNode)) == (spec.gravity_anneal is not None)
    assert len(_nodes(program, ContactForcePenaltyNode)) == (
        spec.fingertip_force_penalty is not None
    )
    assert len(_nodes(program, ResamplingGoalNode)) == 1


# ── the option blocks ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("task_id", GATED)
def test_the_gated_table_holds_curl_and_the_vertical_term_at_zero(task_id: str) -> None:
    """Contact-gated rewards disable curl and vertical shaping throughout ADR."""
    weights = gym.spec(task_id).kwargs["env_cfg_entry_point"]().adr_custom_cfg_dict
    assert tuple(weights["reward_weights"]["finger_curl_reg"]) == (0.0, 0.0)
    assert tuple(weights["reward_weights"]["lift_weight"]) == (0.0, 0.0)


@pytest.mark.parametrize("task_id", GATED)
@pytest.mark.parametrize("param", ["finger_curl_reg", "lift_weight"], ids=["curl", "vertical"])
def test_a_gated_table_with_a_live_curl_or_vertical_weight_fails_at_construction(
    task_id: str, param: str
) -> None:
    env = _registered_env(task_id)
    env.cfg.adr_custom_cfg_dict["reward_weights"][param] = (0.0, 0.1)
    with pytest.raises(ValueError, match=rf"contact gate zeroes curl and lift.*{param}"):
        env.cfg.build_program(env)


def _pin_forces(program: Program, cell: Cell, forces: dict[str, float]) -> None:
    """Every contact body's force pinned along +z: ``forces[body]`` newtons, else zero."""
    for body in active_hand(cell.cell.profile_cfg).contacts.bodies:
        value = torch.zeros(N, 3)
        value[:, 2] = forces.get(body, 0.0)
        program.graph.pin(program.graph.ref(f"contact_sensors.contact_force_{body}"), value)


@pytest.mark.parametrize("task_id", GATED)
@pytest.mark.parametrize(
    ("forces", "gate"),
    [
        ({"thumb": 2.0, "index": 2.0}, 1.0),
        ({"thumb": 2.0, "ring": 2.0}, 1.0),
        ({"thumb": 2.0}, 0.0),
        ({"index": 2.0, "middle": 2.0}, 0.0),
        ({"thumb": 1.0, "index": 2.0}, 0.0),  # strict: a force at the 1.0 N threshold is off
        ({"thumb": 2.0, "palm": 2.0}, 0.0),  # the palm is no gate finger
    ],
    ids=["thumb-index", "thumb-ring", "thumb-alone", "no-thumb", "at-threshold", "thumb-palm"],
)
def test_the_contact_gate_opens_on_the_thumb_and_another_finger(
    task_id: str, forces: dict[str, float], gate: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gate passes the object-to-goal term and adds the 0.01 good-contact reward:
    the reward with these forces less the reward with none is exactly
    ``gate · (object_to_goal_reward + 0.01)``, every other term force-independent."""
    cell = _cell(task_id)
    env, program = _build(task_id)
    _ready(env, program, task_id, monkeypatch)
    program.reset(None)
    _pin_forces(program, cell, {})
    closed = program.get_rewards()[0].clone()  # the aggregator's buffer is rewritten in place
    _pin_forces(program, cell, forces)
    opened, _ = program.get_rewards()
    node = _one(program, ContactGatedReposingRewardNode)
    assert torch.equal(node.contact_gate, torch.full((N,), gate))
    raw = node.object_to_goal_reward_gated if gate else torch.zeros(N)
    assert not gate or (raw > 0).all()  # the gated term is live, so the difference can tell
    torch.testing.assert_close(opened - closed, gate * (raw + 0.01), rtol=0, atol=1e-6)


@pytest.mark.parametrize("task_id", GRAVITY)
@pytest.mark.parametrize("fraction", [0.0, 0.25, 1.0])
def test_gravity_follows_the_adr_fraction(
    task_id: str, fraction: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gravity Z runs linearly from zero to -9.81 m/s² over the ADR range; it is
    seeded at reset and pushed to the simulator once per env step, before the physics."""
    env, program = _build(task_id)
    level = fraction * env.cfg.num_adr_increments
    _ready(env, program, task_id, monkeypatch, **{"adr_stepper.adr_level": torch.tensor(level)})
    gravity = _one(program, GravityAnnealNode)
    pushed: list[float] = []
    monkeypatch.setattr(gravity, "set_gravity", lambda: pushed.append(float(gravity.gravity_z)))
    program.reset(None)
    torch.testing.assert_close(gravity.gravity_z, torch.tensor(-9.81 * fraction))
    actions = torch.zeros(N, _cell(task_id).joints)
    for _ in range(3):
        _step(env, program, actions)
    assert pushed == pytest.approx([-9.81 * fraction] * 3)


@pytest.mark.parametrize("task_id", PENALIZED)
@pytest.mark.parametrize(
    ("level", "forces", "penalty"),
    [
        (0.0, {"thumb": 50.0}, 0.0),  # below adr_start 20: no scale
        (35.0, {"thumb": 10.0}, 0.5e-4 * 100.0),  # half way to adr_end 50: half the scale
        (35.0, {"thumb": 10.0, "pinky": 5.0}, 0.5e-4 * 100.0),  # max over the fingers
        (50.0, {"index": 20.0}, 0.01),  # 1e-4 · 400 = 0.04, capped at max 0.01
        (50.0, {"palm": 20.0}, 0.0),  # the palm is not a fingertip
    ],
    ids=["before-ramp", "mid-ramp", "max-finger", "capped", "palm"],
)
def test_the_fingertip_force_penalty_ramps_with_adr_and_caps(
    task_id: str,
    level: float,
    forces: dict[str, float],
    penalty: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """max over the five fingertips of (|f| − 0)², times 1e-4 ramped over ADR levels 20 → 50,
    capped at 0.01 (the recipe's scale and cap), subtracted from the
    reward."""
    cell = _cell(task_id)
    env, program = _build(task_id)
    _ready(env, program, task_id, monkeypatch, **{"adr_stepper.adr_level": torch.tensor(level)})
    program.reset(None)
    _pin_forces(program, cell, {})
    free = program.get_rewards()[0].clone()  # the aggregator's buffer is rewritten in place
    _pin_forces(program, cell, forces)
    pressed, extras = program.get_rewards()
    node = _one(program, ContactForcePenaltyNode)
    torch.testing.assert_close(node.penalty, torch.full((N,), penalty), rtol=0, atol=1e-9)
    torch.testing.assert_close(free - pressed, torch.full((N,), penalty), rtol=0, atol=1e-6)
    assert float(extras["fingertip_force_penalty"]) == pytest.approx(penalty)


def test_a_force_penalty_without_contact_sensing_fails_at_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The penalty reads the fingertip contact forces: the spec refuses it
    without contact sensing, and the family refuses a cell without contact bodies."""
    with pytest.raises(ValueError, match="contact_sensing"):
        replace(
            RIZON_SHARPA_REPOSING, contact_sensing=False, fingertip_force_penalty=RS_FORCE_PENALTY
        )
    task_id = PENALIZED[0]
    env = _assembled(task_id)
    cell = deepcopy(_cell(task_id).cell)
    patch_robot_cell(monkeypatch, cell)
    active_hand(env.profile.cfg).contacts = None
    with pytest.raises(ValueError, match="hand.contacts"):
        _build_with(env, task_id)


# ── rewards, objective and resets ─────────────────────────────────────────────────

# Reward extras include the routing components and per-env objective; enabled options
# add their own diagnostic terms.
REWARD_EXTRAS = {
    "adr_num_increments",
    "in_success_region",
    "object_to_goal_error",
    "time_in_success",
    "object_to_goal_reward",
    "lift_reward",
    "hand_to_object_reward",
    "finger_curl_penalty",
    "true_objective_mean",
    "true_objective",
}
GRAVITY_EXTRAS = {"gravity_z"}
GATE_EXTRAS = {"contact_gate", "good_contact_reward", "object_to_goal_reward_gated"}
PENALTY_EXTRAS = {
    "fingertip_force_penalty",
    "fingertip_peak_force_sq",
    "fingertip_force_penalty_scale",
    "fingertip_force_penalty_uncapped",
    "fingertip_force_penalty_cap_active",
    "num_fingers_in_contact",
}


def _extras(spec: ReposingSpec) -> set[str]:
    """The reward extras ``spec``'s program reports: the shared set and each option's keys."""
    return (
        REWARD_EXTRAS
        | (GRAVITY_EXTRAS if spec.gravity_anneal else set())
        | (GATE_EXTRAS if spec.contact_gate else set())
        | (PENALTY_EXTRAS if spec.fingertip_force_penalty else set())
    )


def test_rewards_and_top_level_objective_are_per_env(
    task_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = _extras(REGISTERED[task_id][1])
    env, program = _build(task_id)
    _ready(env, program, task_id, monkeypatch)
    reward, extras = program.get_rewards()
    assert reward.shape == (N,)
    assert set(extras) == expected
    assert extras["true_objective"].shape == (N,)
    assert {key: value.shape for key, value in extras.items() if key != "true_objective"} == {
        key: () for key in expected - {"true_objective"}
    }


def test_repeated_partial_resets_redraw_only_the_reset_rows_goal(
    task_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two partial resets in a row (rows 0 and 2, then row 1): each redraws the reset rows'
    goal position and orientation inside the spec's box and leaves every other row's goal
    as it was; the observed goal is the owner's, so no row keeps a goal from before its
    reset and no untouched row moves."""
    env, program = _build(task_id)
    _ready(env, program, task_id, monkeypatch)
    torch.manual_seed(0)
    program.reset(None)
    goal = _one(program, ResamplingGoalNode)
    for ids in (torch.tensor([0, 2]), torch.tensor([1])):
        kept = torch.ones(N, dtype=torch.bool)
        kept[ids] = False
        before_pos, before_quat = goal.object_goal.clone(), goal.goal_quat.clone()
        program.reset(ids)
        obs = program.get_observations()[0]["policy"]
        assert torch.equal(goal.object_goal[kept], before_pos[kept])
        assert torch.equal(goal.goal_quat[kept], before_quat[kept])
        assert (goal.object_goal[ids] != before_pos[ids]).any(dim=-1).all()
        assert torch.equal(obs["object_goal"], goal.object_goal)
        assert torch.equal(obs["object_goal_quat"], goal.goal_quat)


def test_the_goal_holds_through_steps_at_zero_resample_threshold(
    base_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Training's threshold is 0: a step never
    moves the goal, even with the object on it (any positive threshold would resample)."""
    env, program = _build(base_id)
    _ready(env, program, base_id, monkeypatch)
    program.reset(None)
    goal = _one(program, ResamplingGoalNode)
    assert REGISTERED[base_id][1].goal.resample_threshold_m == 0.0
    before = goal.object_goal.clone()
    # the env origins are pinned at zero, so the root pose is the goal's frame
    program.graph.pin(program.graph.ref("obj.object_root_pos"), before.clone())
    program.graph.pin(program.graph.ref("obj.object_root_quat"), goal.goal_quat.clone())
    for _ in range(3):
        _, (_, extras), _ = _step(env, program, torch.zeros(N, _cell(base_id).joints))
        assert extras["object_to_goal_error"] < 1e-6
        assert torch.equal(goal.object_goal, before)


CUBE_SIGNS = {(x, y, z) for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)}


class _SetupOnlyPrimitiveSource(PrimitiveObjectSourceNode):
    """The primitive source whose reset is its own first-reset setup alone (the rest of
    its reset writes the simulator); a subclass, so the engine wraps the stage."""

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self._ensure_setup()


def test_the_keypoints_are_the_fixed_cube_whatever_the_object(
    task_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The error's keypoints are the cube corners at the spec's 0.15 m half extent on every
    env, whatever the primitive's shape or scale. The source's
    own first-reset setup runs, as its reset's only step, on the per-env scales its scene
    spawn would draw (set apart here); the USD point-cloud sampler is stood in for and the
    offsets are read unpinned."""
    spec = REGISTERED[task_id][1]
    assert spec.error.measure == "keypoint"
    assert spec.error.keypoint_half_extent_m == 0.15
    env, program = _build(task_id)
    _ready(env, program, task_id, monkeypatch)
    obj = _one(program, PrimitiveObjectSourceNode)
    assert obj.cfg.keypoint_half_extent == spec.error.keypoint_half_extent_m
    program.graph.unpin(program.graph.ref("obj.object_keypoint_offsets_local"))
    monkeypatch.setattr(
        primitive_object, "object_point_cloud", lambda cfg, n, regex, device: torch.zeros(n, 64, 3)
    )
    obj._object_scale = torch.linspace(0.5, 1.5, N).unsqueeze(1)
    obj._multi_object_idx_onehot = torch.ones(N, 1)
    obj._object_regex_path = PRIMITIVE_OBJECT_CONTACT_PATH
    monkeypatch.delattr(obj, "reset")  # the CPU boundary's stand-in
    monkeypatch.setattr(obj, "__class__", _SetupOnlyPrimitiveSource)
    program.reset(None)
    offsets = obj.object_keypoint_offsets_local
    assert offsets.shape == (N, 8, 3)
    assert torch.equal(offsets.abs(), torch.full((N, 8, 3), 0.15))
    for row in offsets.sign().tolist():
        assert {tuple(corner) for corner in row} == CUBE_SIGNS


# ── what fails loud at construction ───────────────────────────────────────────────


@pytest.mark.parametrize(
    ("channel", "width"), [("object_goal_quat", 3), ("pc_obs", 191), ("last_actions", 22)]
)
def test_a_width_mismatch_fails_at_construction(base_id: str, channel: str, width: int) -> None:
    env = _assembled(base_id)
    layout = _cell(base_id).layout
    bad = _with_part(layout, "policy", ObsPart(channel, width), replace_name=channel)
    with pytest.raises(ValueError, match=channel) as failure:
        _build_with(env, base_id, obs=bad)
    assert str(width) in str(failure.value)


def test_a_channel_outside_the_pool_fails_at_construction(base_id: str) -> None:
    env = _assembled(base_id)
    bad = _with_part(_cell(base_id).layout, "critic", ObsPart("board_pose", 7))
    with pytest.raises(KeyError, match="board_pose") as failure:
        _build_with(env, base_id, obs=bad)
    assert bad.roles["critic"].name in str(failure.value)


def test_a_deploy_build_fails_at_construction(base_id: str) -> None:
    """The teachers declare no deployment plan (the policy reads the simulator's contacts,
    point cloud and object pose)."""
    env = _assembled(base_id)
    env.cfg.deploy_build = SimpleNamespace()
    with pytest.raises(ValueError, match="NO_DEPLOY"):
        env.cfg.build_program(env)


def test_a_raised_robot_base_fails_at_construction(base_id: str) -> None:
    env = _assembled(base_id)
    x, y, _ = env.profile.cfg.robot_base_pos
    env.profile.cfg.robot_base_pos = (x, y, 0.1)
    with pytest.raises(ValueError, match="robot_base_pos z=0.1"):
        _build_with(env, base_id)


def test_a_start_band_off_the_profile_fails_at_construction(base_id: str) -> None:
    env = _assembled(base_id)
    spec = REGISTERED[base_id][1]
    lower, upper = spec.start.joint_pos_lower[:-1], spec.start.joint_pos_upper[:-1]
    start = replace(spec.start, joint_pos_lower=lower, joint_pos_upper=upper)
    joints = _cell(base_id).joints
    with pytest.raises(
        ValueError,
        match=rf"spec.start joint band has {joints - 1} entries; the profile has {joints}",
    ):
        _build_with(env, base_id, spec=replace(spec, start=start))


def test_static_params_off_the_curricula_fail_at_construction(base_id: str) -> None:
    env = _registered_env(base_id)
    env.cfg.static_params_dict["reward_weights"]["hand_to_object_sharpness"] += 1.0
    with pytest.raises(ValueError, match="static_params_dict"):
        env.cfg.build_program(env)


def test_contact_sensing_without_cell_contacts_fails_at_construction(
    base_id: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _assembled(base_id)
    cell = deepcopy(_cell(base_id).cell)
    patch_robot_cell(monkeypatch, cell)
    active_hand(env.profile.cfg).contacts = None
    with pytest.raises(ValueError, match="hand.contacts"):
        _build_with(env, base_id)


@pytest.mark.parametrize("task_id", GATED)
def test_a_gate_finger_off_the_cell_fails_at_construction(task_id: str) -> None:
    env = _assembled(task_id)
    spec = REGISTERED[task_id][1]
    gate = replace(spec.contact_gate, other_fingers=("index", "pinky"))
    with pytest.raises(ValueError, match="pinky"):
        _build_with(env, task_id, spec=replace(spec, contact_gate=gate))


@pytest.mark.parametrize("task_id", GRAVITY)
def test_a_gravity_spec_off_the_adr_table_fails_at_construction(task_id: str) -> None:
    env = _registered_env(task_id)
    env.cfg.adr_custom_cfg_dict["gravity"]["z_component"] = (0.0, -4.9)
    with pytest.raises(ValueError, match="z_component"):
        env.cfg.build_program(env)


@pytest.mark.parametrize("task_id", [t for t in REGISTERED if t not in GRAVITY])
def test_a_gravity_table_without_a_gravity_spec_fails_at_construction(task_id: str) -> None:
    """Gravity is a spec value set, never a table entry alone: an id without the gravity
    block refuses a ``gravity`` group as a dead entry."""
    env = _registered_env(task_id)
    assert "gravity" not in env.cfg.adr_custom_cfg_dict
    env.cfg.adr_custom_cfg_dict["gravity"] = {"z_component": (0.0, -9.81)}
    with pytest.raises(ValueError, match=r"gravity\.z_component"):
        env.cfg.build_program(env)


def test_a_dead_adr_entry_fails_at_construction(base_id: str) -> None:
    env = _registered_env(base_id)
    env.cfg.adr_custom_cfg_dict["reward_weights"]["unread"] = (0.0, 0.1)
    with pytest.raises(ValueError, match=r"reward_weights\.unread"):
        env.cfg.build_program(env)


def test_a_nonzero_observation_annealing_fails_at_construction(base_id: str) -> None:
    """Every teacher and student table omits the columns the coefficient scaled."""
    env = _registered_env(base_id)
    env.cfg.adr_custom_cfg_dict["observation_annealing"]["coefficient"] = (0.0, 1.0)
    with pytest.raises(ValueError, match=r"observation_annealing\.coefficient is \(0\.0, 1\.0\)"):
        env.cfg.build_program(env)


# ── the gpu half: each id on the simulator in a child, its chain on cuda in lockstep ──

GPU_ENVS = 4
GPU_STEPS = 20
GPU_PROBE_OK = "REPOSING_TASK_GPU_OK"
# Kit first: this module imports the case discovery, which registers task modules that load
# pxr, and pxr loaded before Kit crashes its launch.
GPU_PROBE_BOOTSTRAP = (
    "import sys; task_id = sys.argv.pop(); "
    "from isaaclab.app import AppLauncher; app = AppLauncher(headless=True, device='cuda:0').app; "
    "from tests.program.test_task_reposing import run_gpu_probe; run_gpu_probe(app, task_id)"
)


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")


@pytest.mark.gpu
def test_each_id_steps_on_the_simulator(task_id: str) -> None:
    """``run_gpu_probe`` for ``task_id``; Kit stays in a child so the CPU suite keeps its
    runtime."""
    _require_cuda()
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
    the simulator and check: the object spawns under the contact sensors' filter regex
    and no deployment plan is built; one reset and twenty steps of random
    actions give finite ``(N,)`` rewards, ``(N,)`` boolean dones and finite values for
    every reward extra the spec's options add; every role and channel at the layout's
    widths; under gravity anneal the simulator's
    gravity is the node's ``gravity_z``; the keypoints are the fixed ±0.15 m cube at
    whatever scale each env's object spawned."""
    env = None
    try:
        from isaaclab_tasks.utils import parse_env_cfg

        from tests.program.asset_bindings import bind_probe_assets

        bind_probe_assets(task_id)
        cell, spec, device = _cell(task_id), REGISTERED[task_id][1], "cuda:0"
        # the hosts' parse (dex_rl.utils.env.parse_isaac_env_cfg): presets resolved, sized
        cfg = parse_env_cfg(task_id, device=device, num_envs=GPU_ENVS)
        validate_program_cfg(cfg)
        env = gym.make(task_id, cfg=cfg)
        raw = env.unwrapped
        program = raw.program
        assert program.deployment_plan is NO_DEPLOY
        obj = _one(program, PrimitiveObjectSourceNode)
        assert obj._object_regex_path == PRIMITIVE_OBJECT_CONTACT_PATH, obj._object_regex_path

        width = create_action_layout(raw.profile).total_dim
        assert width == cell.joints
        keys = _extras(spec)
        generator = torch.Generator(device=device).manual_seed(0)
        obs, _ = env.reset()
        for _ in range(GPU_STEPS):
            actions = torch.rand(GPU_ENVS, width, generator=generator, device=device) * 2 - 1
            obs, reward, terminated, truncated, extras = env.step(actions)
            assert reward.shape == (GPU_ENVS,) and torch.isfinite(reward).all(), reward
            for done in (terminated, truncated):
                assert done.shape == (GPU_ENVS,) and done.dtype == torch.bool
            for key in keys:
                assert torch.isfinite(torch.as_tensor(extras[key])).all(), (key, extras[key])

        layout, dims = LAYOUTS[cell.layout_name]
        totals = {role: part.width(**dims) for role, part in layout.roles.items()}
        assert tuple(obs) == tuple(layout.roles), tuple(obs)
        for role, part in layout.roles.items():
            spans = part.offsets(**dims)
            assert tuple(obs[role]) == tuple(spans), role
            for channel, (start, stop) in spans.items():
                assert obs[role][channel].shape == (GPU_ENVS, stop - start), (role, channel)
            packed = torch.cat(list(obs[role].values()), dim=-1)
            assert packed.shape == (GPU_ENVS, totals[role]), role
        # Keypoint offsets use the fixed cube regardless of the spawned object's scale.
        offsets = obj.object_keypoint_offsets_local
        assert torch.equal(offsets.abs(), torch.full((GPU_ENVS, 8, 3), 0.15, device=device))
        scales = sorted({round(s, 4) for s in obj.object_scale.flatten().tolist()})
        gravity = "-"
        if spec.gravity_anneal is not None:
            node = _one(program, GravityAnnealNode)
            gravity = tuple(node._sim_view.get_gravity())
            assert gravity == (0.0, 0.0, float(node.gravity_z.item())), gravity
        options = {
            key: round(float(torch.as_tensor(extras[key]).float().mean()), 6)
            for key in sorted(keys - REWARD_EXTRAS)
        }
        print(
            f"{GPU_PROBE_OK} {task_id}: {GPU_STEPS} steps; roles "
            f"{totals} at the layout widths; reward mean {reward.mean().item():.4f}; option extras "
            f"{options}; sim gravity {gravity}; object regex {obj._object_regex_path}; "
            f"keypoints the ±0.15 cube at object scales {scales}",
            flush=True,
        )
    except BaseException:
        # Kit's close can exit successfully, masking a probe exception.
        traceback.print_exc()
        os._exit(1)
    else:
        env.close()
        app.close()


CASES_BY_ID = {case.id: case for case in CASES}


def _chain_actions(width: int) -> torch.Tensor:
    """Twenty steps of uniform actions in [-1, 1], the first step's rows 0-4 saturating
    and zero, so the clamp to the joint limits is exercised."""
    generator = torch.Generator().manual_seed(29)
    actions = 2.0 * torch.rand(GPU_STEPS, CHAIN_ENVS, width, generator=generator) - 1.0
    actions[0, :5] = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0]).unsqueeze(1)
    return actions.to(GPU_DEVICE)


@pytest.mark.gpu
def test_the_chain_is_the_cell_cspace_programs_in_lockstep(
    task_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each id's action chain on cuda with the real fabric against its cell's registered
    cspace program (KA: the cspace lift; RS: the cspace FMB teacher, the RS lift being
    pose_pca), in lockstep with a free run of the id's pre-step fabric states: the targets
    fed to the fabric are bitwise the other program's at every step. A second run of the
    id in the same lockstep has its graph and is fed its targets bitwise, so the lockstep
    leaves no fabric noise in the comparison; the two programs' graphs differ."""
    _require_cuda()
    cell = _cell(task_id)
    case, other_case = CASES_BY_ID[task_id], REPOSING_CELLS[cell.name][0]
    actions = _chain_actions(cell.joints)
    free = _drive_on_cuda(monkeypatch, case, actions)
    lockstep = free.pre_step_state
    calibration = _drive_on_cuda(monkeypatch, case, actions, lockstep)
    other = _drive_on_cuda(monkeypatch, other_case, actions, lockstep)

    assert free.mapping_type is other.mapping_type is RelativeActionTargetsNode
    assert torch.isfinite(free.mapping_targets).all()
    assert calibration.graph == free.graph
    assert torch.equal(calibration.mapping_targets, free.mapping_targets)
    assert other.graph != free.graph
    assert torch.equal(free.mapping_targets, other.mapping_targets)
    moved = (free.mapping_targets[1:] - free.mapping_targets[:-1]).abs().max().item()
    print(
        f"\n{task_id} vs {other_case.id}: {GPU_STEPS} steps × {CHAIN_ENVS} envs fed targets "
        f"bitwise in lockstep; largest step-to-step target move {moved:.3e}"
    )
