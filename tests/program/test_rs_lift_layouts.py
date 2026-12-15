"""The Rizon-Sharpa lift observation layouts, Kit-free: the checkpoint identity, the tables and
the builds and deployment ports they produce.

Each RS lift cfg returns one fixed table (``obs_layouts``). A checkpoint's sidecar records the
structural observation contract every host compares before weights load; a sidecar that
records no contract is refused.

Each table's channels and widths are spelled literally here. The built graph reads each
channel from its producer, and the student deployment ports carry the same tensors.
"""

from __future__ import annotations

import ast
import pickle
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from dex_rl.utils.dex_rl_cfg import apply_overrides
from dex_tensors.engine import Program

from dextrah.compat.isaaclab_presets import resolve_presets
from dextrah.deployment.checkpoint_metadata import (
    CheckpointMetadata,
    load_alongside,
    sidecar_path,
)
from dextrah.envs.dex_program_env import DexProgramEnv
from dextrah.envs.program_env_cfg import ProgramEnvCfg, validate_program_cfg
from dextrah.envs.rizon_sharpa.cspace_reposing import obs_layouts as reposing_layouts
from dextrah.envs.rizon_sharpa.insertion import obs_layouts as insertion_layouts
from dextrah.envs.rizon_sharpa.insertion.fmb import obs_layouts as fmb_layouts
from dextrah.envs.rizon_sharpa.lift import obs_layouts as lift_layouts
from dextrah.envs.rizon_sharpa.lift.obs_layouts import RS_LIFT_TEACHER, rs_lift_student
from dextrah.envs.rizon_sharpa.lift.program_env_cfg import (
    DextrahRizonSharpaLiftDistillLeftWristProgramEnvCfg,
    DextrahRizonSharpaLiftDistillProgramEnvCfg,
    DextrahRizonSharpaLiftProgramEnvCfg,
)
from dextrah.program import contract
from dextrah.program.contract import PORT, PlanHandle, arm_port, check_contract
from dextrah.program.deploy import (
    NO_DEPLOY,
    export_deployment_plan,
    validate_deployment,
)
from dextrah.program.obs_layout import (
    ObsLayout,
    ObsPart,
    RoleObs,
    observation_catalog,
    validate_observation_catalog,
)
from dextrah.training.asset_inputs import INIT_POLICY, TEACHER, ConsumedInputs
from dextrah.training.dex_rl_artifacts import (
    check_checkpoint_obs_layouts,
    checkpoint_metadata_for_env,
)
from dextrah.training.launch import REPO_ROOT
from dextrah.training.stage_source import env_cfg_finalizer
from tests.program import test_rs_lift_students as students_test
from tests.program import test_task_rizon_sharpa_lift as teacher_test
from tests.program.conftest import fake_env_for

# What each host compares: a resume loads every role the checkpoint trained; a DAgger
# student's teacher role is the teacher checkpoint's policy; play runs the policy.
RESUME_TEACHER = {"policy": "policy", "critic": "critic"}
PLAY = {"policy": "policy"}

CKPT = "/runs/rs_lift/nn/last_rs_lift_ep_3000.pth"

# A checkpoint trained before the observation break records the pre-break tables' names.
PRE_BREAK_TEACHER = {"policy": "rs_lift_teacher_policy", "critic": "rs_lift_critic"}
PRE_BREAK_STEREO = {
    "policy": "rs_lift_student_policy",
    "critic": "rs_lift_student_critic",
    "teacher": "rs_lift_teacher_policy",
}

# cfg, its table
RS_LIFT = [
    (DextrahRizonSharpaLiftProgramEnvCfg, RS_LIFT_TEACHER),
    (DextrahRizonSharpaLiftDistillProgramEnvCfg, rs_lift_student(("left", "right"))),
    (DextrahRizonSharpaLiftDistillLeftWristProgramEnvCfg, rs_lift_student(("left", "wrist"))),
]
RS_LIFT_IDS = ["teacher", "stereo", "left_wrist"]
RS_LIFT_CFG_IDS = RS_LIFT_IDS


# ── the identity: one fixed table per cfg, no selector ───────────────────────────────────────


@pytest.mark.parametrize(("cfg_class", "table"), RS_LIFT, ids=RS_LIFT_CFG_IDS)
def test_each_rs_lift_cfg_declares_its_one_table(cfg_class, table: RoleObs) -> None:
    assert cfg_class().obs_layouts() is table


@pytest.mark.parametrize(("cfg_class", "table"), RS_LIFT, ids=RS_LIFT_CFG_IDS)
def test_the_removed_layout_selector_fails_loud_as_an_old_key(cfg_class, table) -> None:
    """``env.obs_layout`` selected between the tables; with one table there is nothing to
    select, so a recorded token or a stale recipe line fails naming the key."""
    cfg = resolve_presets(cfg_class())
    with pytest.raises(AttributeError, match="obs_layout"):
        cfg.obs_layout = "v2"
    with pytest.raises(ValueError, match=r"env\.obs_layout"):
        apply_overrides(cfg, ["env.obs_layout=v2"], "env")


# ── the carrier: the sidecar's structural contract ─────────────────────────────────────────


def test_a_sidecar_pickled_before_the_contract_is_refused(tmp_path) -> None:
    """A sidecar written before the field existed unpickles without it: it records nothing."""
    checkpoint = str(tmp_path / "rs_lift.pth")
    old = CheckpointMetadata(adr_level=12.0)
    del vars(old)["obs_contract"]
    with open(sidecar_path(checkpoint), "wb") as f:
        pickle.dump(old, f)
    loaded = load_alongside(checkpoint)
    assert loaded.obs_contract is None
    with pytest.raises(ValueError, match="records no structural observation contract"):
        validate_observation_catalog(loaded.obs_contract, source=checkpoint)


def _program_env(cfg_class: type[ProgramEnvCfg]) -> DexProgramEnv:
    rig = next(rig for kind, _table, _graph, rig in RS_LIFT_BUILDS if kind is cfg_class)
    source, program = _seeded(cfg_class, rig)
    env = object.__new__(DexProgramEnv)
    env.program = program
    env.cfg = source.cfg
    observations, _ = env.program.get_observations()
    env.observation_contract = env.cfg.observation_contract(
        env.program, source.profile, observations=observations
    )
    return env


@pytest.mark.parametrize("cfg_class", [kind for kind, _table in RS_LIFT], ids=RS_LIFT_CFG_IDS)
def test_the_save_records_the_built_contract(cfg_class: type[ProgramEnvCfg]) -> None:
    env = _program_env(cfg_class)
    meta = checkpoint_metadata_for_env(env, task="RS lift")
    assert meta.obs_contract == observation_catalog(env.observation_contract)


# ── the hosts: metadata preflight precedes construction; compatibility follows the build ───


def _checkpoint(tmp_path, name: str, stamp: dict[str, str] | None) -> str:
    """A legacy name-only sidecar; ``None`` writes no sidecar."""
    checkpoint = str(tmp_path / f"{name}.pth")
    if stamp is not None:
        old = CheckpointMetadata(adr_level=3.0)
        vars(old)["obs_layouts"] = stamp
        old.save(sidecar_path(checkpoint))
    return checkpoint


# load, the cfg loading it, the pre-contract stamp it is handed
HOST_LOADS = [
    (
        "teacher",
        DextrahRizonSharpaLiftDistillProgramEnvCfg,
        PRE_BREAK_TEACHER,
    ),
    (
        "resume",
        DextrahRizonSharpaLiftDistillProgramEnvCfg,
        PRE_BREAK_STEREO,
    ),
    (
        "policy",
        DextrahRizonSharpaLiftProgramEnvCfg,
        PRE_BREAK_TEACHER,
    ),
]


@pytest.mark.parametrize(("load", "cfg_class", "stamp"), HOST_LOADS)
def test_the_host_refuses_a_pre_break_checkpoint(tmp_path, load, cfg_class, stamp) -> None:
    """``teacher`` is a DAgger student's teacher, ``resume`` a resumed run, ``policy`` a
    warm-started or played policy."""
    loads = {"teacher": None, "resume": None, "policy": None}
    loads[load] = _checkpoint(tmp_path, load, stamp)
    with pytest.raises(ValueError) as refusal:
        check_checkpoint_obs_layouts(cfg_class(), **loads)
    message = str(refusal.value)
    assert loads[load] in message
    assert "records no structural observation contract" in message


@pytest.mark.parametrize(("load", "cfg_class", "stamp"), HOST_LOADS)
def test_the_train_host_refuses_a_reduced_checkpoint_in_its_finalizer(
    tmp_path, load, cfg_class, stamp
) -> None:
    """train.py's path: the consumed inputs, then the finalizer it runs before ``gym.make``."""
    checkpoint = _checkpoint(tmp_path, load, stamp)
    files = {}
    if load == "teacher":
        files[TEACHER] = checkpoint
    elif load == "policy":
        files[INIT_POLICY] = checkpoint
    consumed = ConsumedInputs(files=files, lineage={})
    with pytest.raises(ValueError) as refusal:
        env_cfg_finalizer(
            consumed=consumed,
            checkpoint=checkpoint if load == "resume" else None,
            env_tokens=[],
            fleet_synchronised=True,
        )(cfg_class())
    message = str(refusal.value)
    assert checkpoint in message
    assert "records no structural observation contract" in message


@pytest.mark.parametrize(("load", "cfg_class", "stamp"), HOST_LOADS)
def test_the_host_refuses_a_checkpoint_without_a_sidecar(tmp_path, load, cfg_class, stamp) -> None:
    loads = {"teacher": None, "resume": None, "policy": None}
    loads[load] = _checkpoint(tmp_path, load, None)
    with pytest.raises(ValueError, match=f"checkpoint {loads[load]} records no structural"):
        check_checkpoint_obs_layouts(cfg_class(), **loads)


def test_the_host_preflights_structural_catalogs(tmp_path) -> None:
    teacher = str(tmp_path / "teacher.pth")
    student = str(tmp_path / "student.pth")
    for checkpoint, cfg_class in (
        (teacher, DextrahRizonSharpaLiftProgramEnvCfg),
        (student, DextrahRizonSharpaLiftDistillProgramEnvCfg),
    ):
        checkpoint_metadata_for_env(_program_env(cfg_class), task="RS lift").save(
            sidecar_path(checkpoint)
        )
    check_checkpoint_obs_layouts(
        DextrahRizonSharpaLiftDistillProgramEnvCfg(),
        teacher=teacher,
        resume=student,
        policy=None,
    )
    check_checkpoint_obs_layouts(
        DextrahRizonSharpaLiftProgramEnvCfg(),
        teacher=None,
        resume=None,
        policy=teacher,
    )


def test_the_host_checks_nothing_for_an_external_cfg(tmp_path) -> None:
    """An external task's cfg is no program cfg: it declares no layouts to check against."""
    loads = {
        load: _checkpoint(tmp_path, load, PRE_BREAK_TEACHER)
        for load in ("teacher", "resume", "policy")
    }
    check_checkpoint_obs_layouts(SimpleNamespace(), **loads)


def _main_calls(script: str, callee: str) -> list[ast.Call]:
    tree = ast.parse((REPO_ROOT / script).read_text())
    main = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    return [
        node
        for node in ast.walk(main)
        if isinstance(node, ast.Call) and ast.unparse(node.func).split(".")[-1] == callee
    ]


def _gym_make(script: str) -> ast.Call:
    (make,) = [call for call in _main_calls(script, "make") if ast.unparse(call.func) == "gym.make"]
    return make


def test_play_runs_the_refusal_once_before_the_env_is_made() -> None:
    """play.py's own call, read from its source: one check, before ``gym.make``, stating each
    of its three loads."""
    (check,) = _main_calls("scripts/rl/play.py", "check_checkpoint_obs_layouts")
    assert check.lineno < _gym_make("scripts/rl/play.py").lineno
    assert {keyword.arg for keyword in check.keywords} == {"teacher", "resume", "policy"}


def test_train_runs_the_refusal_once_before_the_env_is_made() -> None:
    """train.py's own calls, read from its source: its consumed inputs state each of the three
    loads, and the finalizer that checks them runs once, before ``gym.make``."""
    script = "scripts/rl/train.py"
    (consumed,) = _main_calls(script, "consume_inputs")
    (finalizer,) = _main_calls(script, "env_cfg_finalizer")
    assert consumed.lineno < finalizer.lineno < _gym_make(script).lineno
    (refs,) = _main_calls(script, "consumed_refs")
    assert {"teacher_ckpt", "init_policy_ckpt"} <= {keyword.arg for keyword in refs.keywords}
    assert {"consumed", "checkpoint"} <= {keyword.arg for keyword in finalizer.keywords}


def test_play_refuses_on_the_played_checkpoint_as_the_policy() -> None:
    (check,) = _main_calls("scripts/rl/play.py", "check_checkpoint_obs_layouts")
    loads = {keyword.arg: ast.unparse(keyword.value) for keyword in check.keywords}
    assert loads == {"teacher": "None", "resume": "None", "policy": "args_cli.checkpoint"}


# each trimmed channel and the producer output it reads
CHANNEL_REFS = {
    "joint_pos_noisy": "noise_q.out",
    "arm_0_fk_pos_noisy": "fk_noisy.arm_0_pos",
    "fabric_q": "fabric.fabric_q",
    "proprio": "proprio_clean.out",
}
# cfg, table, the graph name, the student rig (None: the teacher)
RS_LIFT_BUILDS = [
    (DextrahRizonSharpaLiftProgramEnvCfg, RS_LIFT_TEACHER, "lift", None),
    (
        DextrahRizonSharpaLiftDistillProgramEnvCfg,
        rs_lift_student(("left", "right")),
        "lift_distill",
        students_test.STEREO,
    ),
    (
        DextrahRizonSharpaLiftDistillLeftWristProgramEnvCfg,
        rs_lift_student(("left", "wrist")),
        "lift_distill_left_wrist",
        students_test.LEFT_WRIST,
    ),
]
BUILD_PARAMS = ("cfg_class", "table", "graph", "rig")
N = teacher_test.N


def _spell(layout: ObsLayout) -> str:
    def part(p: ObsPart) -> str:
        words = [p.name]
        if p.width is not None:
            words.append(str(p.width))
        if p.kind != "state":
            words.append(p.kind)
        return " ".join(words)

    return ", ".join(part(p) for p in layout.parts)


@pytest.mark.parametrize(BUILD_PARAMS, RS_LIFT_BUILDS, ids=RS_LIFT_IDS)
def test_student_roles_share_the_teacher_policy(cfg_class, table, graph, rig) -> None:
    roles = ("policy", "critic") if rig is None else ("policy", "critic", "teacher")
    assert tuple(table.roles) == roles
    if rig is not None:
        assert table.roles["teacher"] is RS_LIFT_TEACHER.roles["policy"]


# ── builds (Kit-free) ────────────────────────────────────────────────────────────────────────


def _build(cfg_class: type) -> tuple[SimpleNamespace, Program]:
    cfg = cfg_class()
    env = fake_env_for(cfg, N)
    return env, cfg.build_program(env)


def _seeded(cfg_class: type, rig) -> tuple[SimpleNamespace, Program]:
    """A build on the RS lift tests' simulator stand-ins: moving joints and fabric, so equal
    columns are the same tensor, not the same zeros."""
    env, program = _build(cfg_class)
    if rig is None:
        teacher_test._seed_task_inputs(env, program)
    else:
        students_test._seed_task_inputs(env, program, rig)
    return env, program


@pytest.mark.parametrize(BUILD_PARAMS, RS_LIFT_BUILDS, ids=RS_LIFT_IDS)
def test_a_build_reads_each_channel_from_its_producer(cfg_class, table, graph, rig) -> None:
    """Every observation role reads its declared producers; the lift builds no packer of the
    noisy proprioception or the fabric readback and no zero hand forces."""
    _, program = _build(cfg_class)
    assert program.graph.name == graph
    check_contract(program.graph)
    assert not {"proprio_noisy", "fabric_split", "hand_forces"} & set(program.graph.nodes)
    obs = program.observation_refs()
    table.check(obs)
    for role, layout in table.roles.items():
        assert tuple(obs[role]) == layout.names, role
        for name, ref in obs[role].items():
            if name in CHANNEL_REFS:
                assert program.graph.ref_key(ref) == CHANNEL_REFS[name], (role, name)


@pytest.mark.parametrize(BUILD_PARAMS, RS_LIFT_BUILDS, ids=RS_LIFT_IDS)
def test_the_so3_mode_builds_the_graph_plus_the_so3_axis(cfg_class, table, graph, rig) -> None:
    """The opt-in ``env.object_rot_noise_mode=so3``, applied as the dex_rl host applies it, builds
    ``<graph>_so3``: the additive node set plus the SO(3) axis node, on the contract's ``_so3``
    key, with every channel (the mode moves no column)."""
    _, additive = _build(cfg_class)
    cfg = resolve_presets(cfg_class())
    apply_overrides(cfg, ["env.object_rot_noise_mode=so3"], "env")
    validate_program_cfg(cfg)
    program = cfg.build_program(fake_env_for(cfg, N))
    assert program.graph.name == f"{graph}_so3"
    assert set(program.graph.nodes) == set(additive.graph.nodes) | {"noise_orot_axis"}
    check_contract(program.graph)
    obs = program.observation_refs()
    table.check(obs)
    for role, layout in table.roles.items():
        assert tuple(obs[role]) == layout.names, role


@pytest.mark.parametrize(BUILD_PARAMS, RS_LIFT_BUILDS, ids=RS_LIFT_IDS)
def test_the_observations_are_their_producers_columns(cfg_class, table, graph, rig) -> None:
    """Moving-joint stand-ins: every role reading a trimmed channel sees its producer's buffer."""
    _, program = _seeded(cfg_class, rig)
    obs, _ = program.get_observations()
    for name, ref in CHANNEL_REFS.items():
        columns = program.graph.buffer(ref)
        roles = [role for role in table.roles if name in obs[role]]
        assert roles, name
        for role in roles:
            assert torch.equal(obs[role][name], columns), (role, name)


# ── deployment ───────────────────────────────────────────────────────────────────────────────

# cfg, rig, table, the contract's port sets for the policy process (RS's arm 0)
STUDENTS = [
    (
        DextrahRizonSharpaLiftDistillProgramEnvCfg,
        students_test.STEREO,
        rs_lift_student(("left", "right")),
        contract.policy_inputs(("left", "right")),
        contract.policy_outputs(0, ("left", "right")),
    ),
    (
        DextrahRizonSharpaLiftDistillLeftWristProgramEnvCfg,
        students_test.LEFT_WRIST,
        rs_lift_student(("left", "wrist")),
        contract.policy_inputs(("left", "wrist")),
        contract.policy_outputs(0, ("left", "wrist")),
    ),
]
STUDENT_PARAMS = ("cfg_class", "rig", "table", "inputs", "outputs")
STUDENT_IDS = ["stereo", "left_wrist"]


def test_rs_lift_teacher_has_no_deployment_ports() -> None:
    _, program = _build(DextrahRizonSharpaLiftProgramEnvCfg)
    assert program.deployment_plan is NO_DEPLOY
    assert PlanHandle.find(program) is None


@pytest.mark.parametrize(
    ("cfg_class", "second_camera", "second_height"),
    [
        (DextrahRizonSharpaLiftDistillProgramEnvCfg, "right", 120),
        (DextrahRizonSharpaLiftDistillLeftWristProgramEnvCfg, "wrist", 100),
    ],
    ids=STUDENT_IDS,
)
def test_rs_lift_export_port_shapes_and_dtypes(
    cfg_class: type[ProgramEnvCfg],
    second_camera: str,
    second_height: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every process boundary, including unread outputs, has the trained tensor ABI.

    Expected widths follow the RS task: 29 joints, six xyz FK points, seven arm
    home joints, and 6 pose + 23 hand actions. Camera ports retain native HWC
    bytes until the policy's CHW float preprocessing. The sim ports use ref names.
    """
    from tests.program.conftest import CASES
    from tests.program.test_generic_suite import _setup_case

    case = next(case for case in CASES if case.cfg_factory is cfg_class)
    env, program = _build(cfg_class)
    _setup_case(replace(case, layouts=env.cfg.obs_layouts()), env, program, monkeypatch)
    plan = export_deployment_plan(
        program.graph, program, program.deployment_plan, program.deployment_regions
    )
    # (ref, per-env shape, dtype): independently stated, never copied from the export.
    f32, u8, boolean = "torch.float32", "torch.uint8", "torch.bool"
    policy_inputs = {
        "q": ("noise_q.out", [29], f32),
        "qd": ("noise_qd.out", [29], f32),
        "img_left_raw": ("left_camera.img_left_raw", [120, 160, 3], u8),
        f"img_{second_camera}_raw": (
            f"{second_camera}_camera.img_{second_camera}_raw",
            [second_height, 160, 3],
            u8,
        ),
        "nominal_q": ("constants.arm_0_nominal_joint_pos", [29], f32),
        "nominal_fk": ("fk_nominal.arm_0_nominal_pos", [18], f32),
        "object_goal": ("constants.object_goal", [3], f32),
        "fabric_q": ("fabric.fabric_q", [29], f32),
        "policy_actions": ("policy_actions", [29], f32),
    }
    policy_outputs = {
        "img_left": ("left_image_preproc.out", [3, 120, 160], f32),
        f"img_{second_camera}": (
            f"{second_camera}_image_preproc.out",
            [3, second_height, 160],
            f32,
        ),
        "arm_0_fk_pos_noisy": ("fk_noisy.arm_0_pos", [18], f32),
        "nominal_delta_noisy": ("nominal_delta_noisy.out", [29 + 18], f32),
        "last_actions": ("last_actions.last_actions", [29], f32),
        "arm_target": ("action_mapping.arm_target", [6], f32),
        "hand_target": ("action_mapping.hand_target", [23], f32),
    }
    fabric_inputs = {
        "arm_target": ("action_mapping.arm_target", [6], f32),
        "hand_target": ("action_mapping.hand_target", [23], f32),
        "damping": ("adr.fabric_params_damping_gain", [], f32),
        "arm_speed_scale": ("adr.fabric_params_arm_speed_scale", [], f32),
        "hand_speed_scale": ("adr.fabric_params_hand_speed_scale", [], f32),
        "vel_factor": ("adr.pd_targets_velocity_target_factor", [], f32),
        "q_seed": ("noise_q.out", [29], f32),
        "home_target": ("home_target", [7], f32),
        "table_transforms": ("table.table_transforms", [7], f32),
        "env_origins": ("articulation.env_origins", [3], f32),
    }
    fabric_outputs = {
        "joint_pos_target": ("fabric_targets.joint_pos_target", [29], f32),
        "joint_vel_target": ("fabric_targets.joint_vel_target", [29], f32),
        "fabric_q": ("fabric.fabric_q", [29], f32),
        "fabric_qd": ("fabric.fabric_qd", [29], f32),
        "fabric_qdd": ("fabric.fabric_qdd", [29], f32),
        "palm_pose": ("palm_pose.palm_pose", [6], f32),
    }
    sim_inputs = {}
    for ref, shape, dtype in (*policy_outputs.values(), *fabric_outputs.values()):
        sim_inputs[ref] = (ref, shape, dtype)
    sim_outputs = {
        "terminated": ("terminations.terminated", [], boolean),
        "truncated": ("terminations.truncated", [], boolean),
        "success": ("success_trunc.success_truncated", [], boolean),
    }
    for ref, shape, dtype in (*policy_inputs.values(), *fabric_inputs.values()):
        if "." in ref and ref not in sim_inputs:
            sim_outputs[ref] = (ref, shape, dtype)
    expected = {
        "policy": (policy_inputs, policy_outputs),
        "fabric": (fabric_inputs, fabric_outputs),
        "sim": (sim_inputs, sim_outputs),
    }
    assert set(plan["processes"]) == set(expected)
    for process, directions in expected.items():
        exported = plan["processes"][process]
        for direction, ports in zip(("input", "output"), directions, strict=True):
            assert set(exported[f"{direction}s"]) == set(ports), (process, direction)
            assert exported[f"{direction}_shapes"] == {
                port: shape for port, (_, shape, _) in ports.items()
            }, (
                process,
                direction,
            )
            assert exported[f"{direction}_dtypes"] == {
                port: dtype for port, (_, _, dtype) in ports.items()
            }, (
                process,
                direction,
            )
        # Scalar ADR values are shared; scalar-shaped done flags remain batched.
        assert set(exported["unbatched_ports"]) == {
            port
            for ports in directions
            for port, (_, shape, dtype) in ports.items()
            if shape == [] and dtype == f32
        }, process


@pytest.mark.parametrize(STUDENT_PARAMS, STUDENTS, ids=STUDENT_IDS)
def test_every_policy_channel_of_a_students_plan_is_a_port(
    cfg_class, rig, table, inputs, outputs
) -> None:
    """The noisy FK position is an output; the joint position and the fabric position are the
    ``q`` and ``fabric_q`` inputs, the latter read by the network alone (``observed``)."""
    _, program = _build(cfg_class)
    handle = PlanHandle.find(program)
    assert handle is not None
    policy, fabric = handle.robot_processes()
    assert [proc.name for proc in handle.processes] == ["policy", "fabric", "sim"]
    assert validate_deployment(program.graph, program.deployment_plan) == program.deployment_regions
    assert (set(policy.inputs), set(policy.outputs)) == (inputs, outputs)
    key = program.graph.ref_key
    assert key(policy.outputs[arm_port(0, "fk_pos_noisy")]) == CHANNEL_REFS["arm_0_fk_pos_noisy"]
    assert key(policy.inputs[PORT.Q]) == CHANNEL_REFS["joint_pos_noisy"]
    assert key(policy.inputs[PORT.FABRIC_Q]) == CHANNEL_REFS["fabric_q"]
    assert policy.observed == (PORT.FABRIC_Q,)
    ports = {key(ref) for ref in (*policy.inputs.values(), *policy.outputs.values())}
    for name, ref in program.observation_refs()["policy"].items():
        assert key(ref) in ports, name


# Every Rizon-Sharpa table: channel, width and kind spelled literally.

ROLES = {
    "RS_LIFT_TEACHER": {"policy": "rs_lift_teacher_policy", "critic": "rs_lift_critic"},
    "rs_lift_student(left, right)": {
        "policy": "rs_lift_student_policy",
        "critic": "rs_lift_student_critic",
        "teacher": "rs_lift_teacher_policy",
    },
    "rs_lift_student(left, wrist)": {
        "policy": "rs_lift_student_left_wrist_policy",
        "critic": "rs_lift_student_critic",
        "teacher": "rs_lift_teacher_policy",
    },
    "RS_FMB_TEACHER": {
        "policy": "rs_fmb_teacher_policy",
        "critic": "rs_fmb_teacher_critic",
    },
    "RS_REPOSING_TEACHER": {
        "policy": "rs_reposing_teacher_policy",
        "critic": "rs_reposing_teacher_critic",
    },
    "RS_FMB_BC": {"policy": "rs_fmb_teacher_policy", "teacher": "rs_reposing_teacher_policy"},
    "RS_FMB_VISION_STUDENT": {
        "policy": "rs_fmb_vision_student_policy",
        "teacher": "rs_fmb_teacher_policy",
    },
    "RS_FMB_VISUOTACTILE_STUDENT": {
        "policy": "rs_fmb_visuotactile_student_policy",
        "teacher": "rs_fmb_teacher_policy",
    },
}

_LIFT_STUDENT_STATE = "joint_pos_noisy 29, arm_0_fk_pos_noisy 18, object_goal 3, last_actions 29, fabric_q 29, nominal_delta_noisy 47"
LAYOUTS = {
    "rs_lift_teacher_policy": (
        "joint_pos_noisy 29, arm_0_fk_pos_noisy 18, object_state_noisy 7, object_goal 3, "
        "hand2object 6, last_actions 29, fabric_q 29, nominal_delta_noisy 47"
    ),
    "rs_lift_critic": (
        "proprio 94, measured_joint_torque 29, object_state 13, object_goal 3, "
        "hand2object 6, last_actions 29, fabric_q 29, nominal_delta 47"
    ),
    "rs_lift_student_policy": (f"img_left vision, img_right vision, {_LIFT_STUDENT_STATE}"),
    "rs_lift_student_left_wrist_policy": (
        f"img_left vision, img_wrist vision, {_LIFT_STUDENT_STATE}"
    ),
    "rs_lift_student_critic": (
        "proprio 94, measured_joint_torque 29, object_state 13, object_goal 3, "
        "6pt_hand2object 6, last_actions 29, fabric_q 29, proprio_nominal_delta 47"
    ),
    "rs_fmb_teacher_policy": (
        "joint_pos_noisy 29, arm_0_fk_pos_noisy 18, object_goal 3, last_actions 29, "
        "fabric_q 29, object_goal_quat 4, pc_obs 192, board_pose 7, "
        "object_target_contact_force 3, contact_forces_obs 15, contact_force_palm 3"
    ),
    "rs_fmb_teacher_critic": (
        "proprio 94, measured_joint_torque 29, object_state 13, object_goal 3, "
        "multi_object_idx_onehot 1, object_scale 1, last_actions 29, fabric_q 29, "
        "object_goal_quat 4, pc_obs 192, board_pose 7, object_target_contact_force 3, "
        "contact_forces_obs 15, contact_force_palm 3"
    ),
    "rs_reposing_teacher_policy": (
        "joint_pos_noisy 29, arm_0_fk_pos_noisy 18, object_pos_noisy 3, object_rot_noisy 4, "
        "object_goal 3, multi_object_idx_onehot 1, object_scale 1, last_actions 29, "
        "fabric_q 29, contact_forces_obs 15, contact_force_palm 3, object_goal_quat 4, pc_obs 192"
    ),
    "rs_reposing_teacher_critic": (
        "proprio 94, object_state 13, object_goal 3, multi_object_idx_onehot 1, object_scale 1, "
        "last_actions 29, fabric_q 29, measured_joint_torque 29, contact_forces_obs 15, "
        "contact_force_palm 3, object_goal_quat 4, pc_obs 192"
    ),
    "rs_fmb_vision_student_policy": (
        "img_left vision, img_right vision, joint_pos_noisy 29, arm_0_fk_pos_noisy 18, fabric_q 29"
    ),
    "rs_fmb_visuotactile_student_policy": (
        "img_left vision, img_right vision, sharpa_tactile_deform tactile, "
        "sharpa_tactile_anchor_xyz tactile, joint_pos_noisy 29, arm_0_fk_pos_noisy 18, "
        "fabric_q 29"
    ),
}


def test_every_table_matches_literal_channels() -> None:
    """The task-owned tables and each declared camera rig's derived student table."""
    tables = {
        name: value
        for module in (lift_layouts, insertion_layouts, fmb_layouts, reposing_layouts)
        for name, value in vars(module).items()
        if name.startswith("RS_") and isinstance(value, RoleObs)
    }
    tables |= {
        f"rs_lift_student({', '.join(streams)})": rs_lift_student(streams)
        for streams in contract.LIFT_DISTILL_RIGS
    }
    roles = {
        name: {role: layout.name for role, layout in table.roles.items()}
        for name, table in tables.items()
    }
    assert roles == ROLES
    spelled = {
        layout.name: _spell(layout) for table in tables.values() for layout in table.roles.values()
    }
    assert spelled == LAYOUTS
