"""dex_rl-side artifacts, Isaac-free: the sidecar dispatch and the ``--resume`` ADR restore.

``checkpoint_metadata_for_env`` snapshots a ``DexProgramEnv``; duck-typed fakes are
refused. ``restore_adr_state_from_checkpoint`` forwards the sidecar's level to
the env, which validates it: a missing level on an ADR task needs the
``--allow_missing_adr_state`` opt-in.
"""

import ast
import io
import json
import os
import pickle
import tempfile
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from dextrah.deployment.artifacts import ENV_HYDRA_ARGS_FILE
from dextrah.deployment.checkpoint_metadata import CheckpointMetadata, sidecar_path
from dextrah.deployment.manifest import DeploymentManifest
from dextrah.envs.dex_program_env import DexProgramEnv
from dextrah.envs.program_env_cfg import ProgramEnvCfg
from dextrah.program.deploy import (
    NO_DEPLOY,
    Frozen,
    Process,
    export_deployment_plan,
    validate_deployment,
)
from dextrah.program.obs_layout import (
    ObsLayout,
    ObsPart,
    RoleObs,
    observation_catalog,
    observation_contract_digest,
)
from dextrah.training.dex_rl_artifacts import (
    check_built_checkpoint_contracts,
    check_checkpoint_obs_layouts,
    checkpoint_metadata_for_env,
    deployment_files,
    restore_adr_state_from_checkpoint,
)
from tests.program.adr_env_fake import CPUProgramEnv
from tests.program.mini_program import mini_program

TABLE = RoleObs(policy=ObsLayout("test_policy", (ObsPart("x", 1),)))


def test_name_only_checkpoint_is_refused_before_environment_build(tmp_path: Path) -> None:
    checkpoint = str(tmp_path / "model.pth")
    old = CheckpointMetadata()
    vars(old)["obs_layouts"] = {"policy": "test_policy"}
    old.save(sidecar_path(checkpoint))
    with pytest.raises(ValueError, match="structural observation contract"):
        check_checkpoint_obs_layouts(_TableCfg(), teacher=None, resume=None, policy=checkpoint)


class _TableCfg(ProgramEnvCfg):
    def obs_layouts(self) -> RoleObs:
        return TABLE


def _env(program) -> DexProgramEnv:
    env = object.__new__(DexProgramEnv)
    env.program = program
    env.cfg = _TableCfg()
    env.observation_contract = TABLE.contract(
        {"policy": {"x": torch.zeros(2, 1)}}, action_dim=1, basis={}
    )
    return env


@pytest.mark.parametrize("components", [("policy",), ("critic",), ("policy", "critic")])
@pytest.mark.parametrize("changed_role", ["policy", "critic"])
def test_warm_start_checks_exactly_consumed_roles(
    tmp_path: Path, components: tuple[str, ...], changed_role: str
) -> None:
    table = RoleObs(
        policy=ObsLayout("policy", (ObsPart("x", 1),)),
        critic=ObsLayout("critic", (ObsPart("state", 2),)),
    )
    record = table.contract(
        {"policy": {"x": torch.zeros(2, 1)}, "critic": {"state": torch.zeros(2, 2)}},
        action_dim=1,
        basis={},
    )
    env = _env(mini_program())
    env.observation_contract = record
    donor = deepcopy(record)
    donor[changed_role]["tensors"][0]["dtype"] = "float64"
    checkpoint = str(tmp_path / "model.pth")
    CheckpointMetadata(obs_contract=observation_catalog(donor)).save(sidecar_path(checkpoint))

    def check() -> None:
        check_built_checkpoint_contracts(
            env, teacher=None, resume=None, policy=checkpoint, init_components=components
        )

    if changed_role in components:
        with pytest.raises(ValueError, match="dtype"):
            check()
    else:
        check()


@pytest.mark.parametrize("metadata", ["missing", "name_only", "different_layout"])
def test_value_statistics_only_need_no_observation_metadata(tmp_path: Path, metadata: str) -> None:
    env = _env(mini_program())
    checkpoint = str(tmp_path / "model.pth")
    if metadata == "name_only":
        old = CheckpointMetadata()
        vars(old)["obs_layouts"] = {"policy": "test_policy"}
        old.save(sidecar_path(checkpoint))
    elif metadata == "different_layout":
        donor = deepcopy(env.observation_contract)
        donor["policy"]["tensors"][0]["dtype"] = "float64"
        CheckpointMetadata(obs_contract=observation_catalog(donor)).save(sidecar_path(checkpoint))
    check_built_checkpoint_contracts(
        env, teacher=None, resume=None, policy=checkpoint, init_components=("value_normalizer",)
    )


@pytest.mark.parametrize("component,group", [("policy", "obs"), ("critic", "states")])
def test_supplemental_consumed_role_is_checked(tmp_path: Path, component: str, group: str) -> None:
    table = RoleObs(
        policy=ObsLayout("actor", (ObsPart("x", 1),)),
        critic=ObsLayout("value", (ObsPart("x", 1),)),
        context=ObsLayout("context", (ObsPart("context", 2),)),
    )
    env = _env(mini_program())
    env.observation_contract = table.contract(
        {
            "policy": {"x": torch.zeros(2, 1)},
            "critic": {"x": torch.zeros(2, 1)},
            "context": torch.zeros(2, 2),
        },
        action_dim=1,
        basis={},
    )
    checkpoint = str(tmp_path / "model.pth")
    donor = deepcopy(env.observation_contract)
    donor["context"]["tensors"][0]["parts"][0]["basis"] = {"slots": ["b", "a"]}
    CheckpointMetadata(obs_contract=observation_catalog(donor)).save(sidecar_path(checkpoint))
    with pytest.raises(ValueError, match="context.*basis"):
        check_built_checkpoint_contracts(
            env,
            teacher=None,
            resume=None,
            policy=checkpoint,
            init_components=(component,),
            obs_groups={group: ["x", "context"]},
        )
    check_built_checkpoint_contracts(
        env,
        teacher=None,
        resume=None,
        policy=checkpoint,
        init_components=(component,),
        obs_groups={group: ["x"]},
    )


def test_native_subset_ignores_unconsumed_named_tensor(tmp_path: Path) -> None:
    table = RoleObs(policy=ObsLayout("actor", (ObsPart("x", 1), ObsPart("unused", 2))))
    env = _env(mini_program())
    env.observation_contract = table.contract(
        {"policy": {"x": torch.zeros(2, 1), "unused": torch.zeros(2, 2)}},
        action_dim=1,
        basis={},
    )
    checkpoint = str(tmp_path / "model.pth")
    donor = deepcopy(env.observation_contract)
    donor["policy"]["tensors"][1]["dtype"] = "float64"
    CheckpointMetadata(obs_contract=observation_catalog(donor)).save(sidecar_path(checkpoint))
    check_built_checkpoint_contracts(
        env,
        teacher=None,
        resume=None,
        policy=checkpoint,
        init_components=None,
        obs_groups={"obs": ["x"]},
    )
    donor["policy"]["tensors"][0]["dtype"] = "float64"
    CheckpointMetadata(obs_contract=observation_catalog(donor)).save(sidecar_path(checkpoint))
    with pytest.raises(ValueError, match="dtype"):
        check_built_checkpoint_contracts(
            env,
            teacher=None,
            resume=None,
            policy=checkpoint,
            init_components=None,
            obs_groups={"obs": ["x"]},
        )


def test_native_projection_requires_one_candidate_for_all_consumed_roles(tmp_path: Path) -> None:
    table = RoleObs(
        policy=ObsLayout("actor", (ObsPart("x", 1), ObsPart("unused", 2))),
        critic=ObsLayout("critic", (ObsPart("state", 1),)),
    )
    env = _env(mini_program())
    env.observation_contract = table.contract(
        {
            "policy": {"x": torch.zeros(2, 1), "unused": torch.zeros(2, 2)},
            "critic": {"state": torch.zeros(2, 1)},
        },
        action_dim=1,
        basis={},
    )
    checkpoint = str(tmp_path / "model.pth")
    policy_match = deepcopy(env.observation_contract)
    policy_match["critic"]["tensors"][0]["dtype"] = "float64"
    critic_match = deepcopy(env.observation_contract)
    critic_match["policy"]["tensors"][0]["dtype"] = "float64"
    catalog = observation_catalog(policy_match)
    catalog["records"].update(observation_catalog(critic_match)["records"])
    CheckpointMetadata(obs_contract=catalog).save(sidecar_path(checkpoint))

    def check() -> None:
        check_built_checkpoint_contracts(
            env,
            teacher=None,
            resume=None,
            policy=checkpoint,
            init_components=("policy", "critic"),
            obs_groups={"obs": ["x"], "states": ["state"]},
        )

    with pytest.raises(ValueError, match="dtype"):
        check()
    compatible = deepcopy(env.observation_contract)
    compatible["policy"]["tensors"][1]["dtype"] = "float64"
    catalog["records"][observation_contract_digest(compatible)] = compatible
    CheckpointMetadata(obs_contract=catalog).save(sidecar_path(checkpoint))
    check()
    # An unconsumed tensor is excluded from comparison, never from validation.
    compatible["policy"]["tensors"][1]["dtype"] = "invalid"
    CheckpointMetadata(obs_contract=catalog).save(sidecar_path(checkpoint))
    with pytest.raises(ValueError):
        check()


@pytest.mark.parametrize("packed", [False, True])
def test_teacher_and_supplemental_input_must_match_one_donor_record(
    tmp_path: Path, packed: bool
) -> None:
    table = RoleObs(
        policy=ObsLayout("teacher_policy", (ObsPart("x", 1),)),
        context=ObsLayout("context", (ObsPart("context", 2),)),
    )
    policy = torch.zeros(2, 1) if packed else {"x": torch.zeros(2, 1)}
    donor = table.contract({"policy": policy, "context": torch.zeros(2, 2)}, action_dim=1, basis={})
    env = _env(mini_program())
    student_table = RoleObs(teacher=table.roles["policy"], context=table.roles["context"])
    env.observation_contract = student_table.contract(
        {"teacher": policy, "context": torch.zeros(2, 2)}, action_dim=1, basis={}
    )
    checkpoint = str(tmp_path / "teacher.pth")
    primary_match = deepcopy(donor)
    primary_match["context"]["tensors"][0]["dtype"] = "float64"
    supplemental_match = deepcopy(donor)
    supplemental_match["policy"]["tensors"][0]["dtype"] = "float64"
    catalog = observation_catalog(primary_match)
    catalog["records"].update(observation_catalog(supplemental_match)["records"])
    CheckpointMetadata(obs_contract=catalog).save(sidecar_path(checkpoint))

    def check() -> None:
        check_built_checkpoint_contracts(
            env,
            teacher=checkpoint,
            resume=None,
            policy=None,
            init_components=None,
            obs_groups={"teacher": ["teacher" if packed else "x", "context"]},
        )

    with pytest.raises(ValueError, match="dtype"):
        check()
    catalog["records"].update(observation_catalog(donor)["records"])
    CheckpointMetadata(obs_contract=catalog).save(sidecar_path(checkpoint))
    check()


@pytest.mark.parametrize("missing", ["role", "group"])
def test_missing_consumer_role_or_group_names_the_error(tmp_path: Path, missing: str) -> None:
    env = _env(mini_program())
    groups = {} if missing == "group" else None
    if missing == "role":
        env.observation_contract = {}
    with pytest.raises(ValueError, match=f"missing observation {missing}"):
        check_built_checkpoint_contracts(
            env,
            teacher=None,
            resume=None,
            policy=str(tmp_path / "not_loaded.pth"),
            init_components=None,
            obs_groups=groups,
        )


def test_label_rename_and_teacher_mapping_use_completed_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _env(mini_program())
    checkpoint = str(tmp_path / "model.pth")
    CheckpointMetadata(
        obs_contract=observation_catalog(env.observation_contract),
    ).save(sidecar_path(checkpoint))
    relabelled = RoleObs(policy=ObsLayout("unrelated_display_name", TABLE.roles["policy"].parts))
    monkeypatch.setattr(_TableCfg, "obs_layouts", lambda self: relabelled)
    check_checkpoint_obs_layouts(env.cfg, teacher=None, resume=None, policy=checkpoint)
    check_built_checkpoint_contracts(
        env, teacher=None, resume=None, policy=checkpoint, init_components=None
    )
    env.observation_contract = {"teacher": env.observation_contract["policy"]}
    check_built_checkpoint_contracts(
        env, teacher=checkpoint, resume=None, policy=None, init_components=None
    )
    check_built_checkpoint_contracts(
        env,
        teacher=None,
        resume=None,
        policy=checkpoint,
        init_components=None,
        obs_groups={"obs": ["x"]},
        policy_role="teacher",
    )


@pytest.mark.parametrize("embedded", [False, True])
def test_resume_compares_completed_contract_before_loading(tmp_path: Path, embedded: bool) -> None:
    env = _env(mini_program())
    checkpoint = str(tmp_path / "model.pth")
    donor = deepcopy(env.observation_contract)
    donor["policy"]["tensors"][0]["parts"][0]["basis"] = {"joints": ["other_joint"]}
    catalog = observation_catalog(donor)
    if embedded:
        torch.save({"extra_state": {"obs_contract": catalog}}, checkpoint)
    else:
        CheckpointMetadata(obs_contract=catalog).save(sidecar_path(checkpoint))
    check_checkpoint_obs_layouts(
        env.cfg, teacher=None, resume=checkpoint, policy=None, pbt_resume=embedded
    )
    with pytest.raises(ValueError, match="basis"):
        check_built_checkpoint_contracts(
            env,
            teacher=None,
            resume=checkpoint,
            policy=None,
            init_components=None,
            pbt_resume=embedded,
        )


def test_pbt_pin_without_embedded_catalog_is_refused(tmp_path: Path) -> None:
    checkpoint = str(tmp_path / "pin.pth")
    torch.save({"extra_state": {"pbt": {"config_fingerprint": "old"}}}, checkpoint)
    with pytest.raises(ValueError, match="structural observation contract"):
        check_checkpoint_obs_layouts(
            _TableCfg(), teacher=None, resume=checkpoint, policy=None, pbt_resume=True
        )


@pytest.mark.parametrize("script,teacher", [("train", False), ("train", True), ("play", False)])
@pytest.mark.parametrize("mismatch", [False, True])
def test_entrypoint_checks_before_model_construction(
    tmp_path: Path, script: str, teacher: bool, mismatch: bool
) -> None:
    """Execute the real construction/check/load statements with CPU env buffers."""
    from dextrah.training.asset_inputs import INIT_POLICY, TEACHER, ConsumedInputs

    env = _env(mini_program())
    checkpoint = str(tmp_path / "model.pth")
    donor = deepcopy(env.observation_contract)
    if mismatch:
        donor["policy"]["tensors"][0]["dtype"] = "float64"
    CheckpointMetadata(obs_contract=observation_catalog(donor)).save(sidecar_path(checkpoint))
    if teacher:
        env.observation_contract = {"teacher": env.observation_contract["policy"]}
    events: list[str] = []

    def make(task: str, *, cfg: ProgramEnvCfg) -> SimpleNamespace:
        assert task == "test" and cfg is env.cfg
        events.append("env")
        return SimpleNamespace(unwrapped=env, close=lambda: None)

    def load(*args: object, **kwargs: object) -> None:
        events.append("load")

    exp = SimpleNamespace(task="test", algorithm="ppo", init_components=None, embedding=None)
    path = Path(__file__).resolve().parents[1] / "scripts" / "rl" / f"{script}.py"
    main = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    made = next(
        i
        for i, node in enumerate(main.body)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "env"
    )
    checked = next(
        i
        for i, node in enumerate(main.body)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "check_built_checkpoint_contracts"
    )
    model_name = "algo" if script == "train" else "player"
    loaded = next(
        i
        for i, node in enumerate(main.body)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == model_name
    )
    assert made < checked < loaded
    code = compile(
        ast.Module(body=[*main.body[made : checked + 1], main.body[loaded]], type_ignores=[]),
        str(path),
        "exec",
    )
    namespace = {
        "gym": SimpleNamespace(make=make),
        "env_cfg": env.cfg,
        "exp": exp,
        "task_id": "test",
        "args_cli": SimpleNamespace(checkpoint=checkpoint),
        "simulation_runtime": SimpleNamespace(callback=lambda close: None),
        "training_obs_groups": lambda env, exp: None,
        "obs_groups": None,
        "policy_role": "policy",
        "check_built_checkpoint_contracts": check_built_checkpoint_contracts,
        "consumed": ConsumedInputs(
            files={TEACHER if teacher else INIT_POLICY: checkpoint}, lineage={}
        ),
        "TEACHER": TEACHER,
        "INIT_POLICY": INIT_POLICY,
        "resumed_checkpoint": None,
        "pbt_enabled": False,
        "assemble_algorithm": load,
        "PolicyPlayer": load,
        "dist_ctx": SimpleNamespace(),
        "run_cfg": {},
        "device": "cpu",
        "num_envs": 2,
    }
    if mismatch:
        with pytest.raises(ValueError, match="dtype"):
            exec(code, namespace)
        assert events == ["env"]
    else:
        exec(code, namespace)
        assert events == ["env", "load"]


# ── the per-save checkpoint sidecar dispatch ─────────────────────────────


class TestCheckpointSidecarDispatch:
    def test_native_samples_are_snapshotted_at_each_checkpoint(self) -> None:
        program = mini_program()
        original = program.deployment_plan[0]
        program.deployment_plan = [
            Process(
                original.name,
                inputs={name: Frozen(ref) for name, ref in original.inputs.items()},
                outputs=original.outputs,
            )
        ]
        env = _env(program)
        program.pre_physics_step(torch.tensor([1.0, 2.0]))
        native = checkpoint_metadata_for_env(env, task="test")
        assert native.frozen_ports_sample
        program.pre_physics_step(torch.tensor([3.0, 4.0]))
        updated = checkpoint_metadata_for_env(env, task="test")
        assert any(
            (updated.frozen_ports_sample[key] != value).any()
            for key, value in native.frozen_ports_sample.items()
        )

    def test_serialized_snapshot_matches_pickle_writer(self, tmp_path: Path) -> None:
        meta = CheckpointMetadata(adr_level=3.0, task="task")
        expected = io.BytesIO()
        pickle.dump(meta, expected)
        path = tmp_path / "meta.pkl"
        meta.save(str(path))
        assert path.read_bytes() == expected.getvalue()
        assert CheckpointMetadata.load(str(path)) == meta

    def test_env_writes_from_program_sidecar(self):
        from dex_rl.utils.checkpoint import checkpoint_attachment_path

        program = mini_program()
        program.pre_physics_step(torch.ones(2))

        meta = checkpoint_metadata_for_env(_env(program), task="DexRl-Test")
        with tempfile.TemporaryDirectory() as run_dir:
            ckpt = os.path.join(run_dir, "latest_test.pth")
            metadata_path = checkpoint_attachment_path(ckpt, "_meta.pkl")
            meta.save(metadata_path)
            # dex_rl's attachment path IS the shared sidecar convention —
            # the resolver pairs it back by stripping the suffix
            assert metadata_path == sidecar_path(ckpt)
            loaded = CheckpointMetadata.load(metadata_path)
        assert loaded.task == "DexRl-Test"
        assert loaded.plan_digest.startswith("v2:")
        # the plan's frozen set is empty here, but from_program ran (a
        # digest exists)
        assert loaded.frozen_ports is None
        assert loaded.obs_contract == observation_catalog(_env(program).observation_contract)

    def test_no_deploy_program_writes_planless_sidecar(self):
        program = mini_program(deployment_plan=NO_DEPLOY)
        meta = checkpoint_metadata_for_env(_env(program), task="DexRl-Test")
        assert meta.task == "DexRl-Test"
        assert meta.plan_digest is None
        assert meta.frozen_ports is None

    @pytest.mark.parametrize(
        "fake",
        [SimpleNamespace(), SimpleNamespace(program=None), SimpleNamespace(graph=None)],
    )
    def test_duck_typed_env_raises_naming_required_type(self, fake):
        with pytest.raises(TypeError, match="expected a DexProgramEnv"):
            checkpoint_metadata_for_env(fake, task="t")


# ── --resume: the sidecar's level seeds the env's curriculum ─────────────


@pytest.mark.parametrize("deploy", [True, False])
@pytest.mark.parametrize("args", [[], ["physics=physx", 'env.label="µ"', "env.decimation=4"]])
def test_deployment_files_preserve_native_formats(
    tmp_path: Path,
    deploy: bool,
    args: list[str],
) -> None:
    program = mini_program(deployment_plan="declared" if deploy else NO_DEPLOY)
    env = _env(program)
    env.cfg.sim_dt = 0.005
    env.cfg.decimation = 4
    files = deployment_files(env, task="test", env_hydra_args=args)
    assert files[ENV_HYDRA_ARGS_FILE] == "".join(arg + "\n" for arg in args).encode("utf-8")
    manifest = DeploymentManifest(1, "dex_rl", "configs/dex_rl_exp.yaml", 0.005, 4)
    expected_yaml = io.StringIO()
    yaml.safe_dump(asdict(manifest), expected_yaml, sort_keys=False)
    assert files["deployment_manifest.yaml"] == expected_yaml.getvalue().encode("utf-8")
    manifest_path = tmp_path / "deployment_manifest.yaml"
    manifest.save(str(manifest_path))
    assert manifest_path.read_bytes() == files["deployment_manifest.yaml"]
    assert DeploymentManifest.load(str(manifest_path)) == manifest
    if deploy:
        regions = validate_deployment(program.graph, program.deployment_plan)
        plan = export_deployment_plan(program.graph, program, program.deployment_plan, regions)
        expected_json = io.StringIO()
        json.dump(plan, expected_json, indent=1)
        assert files["deployment_plan.json"] == expected_json.getvalue().encode("utf-8")
        assert set(files) == {
            "deployment_plan.json",
            ENV_HYDRA_ARGS_FILE,
            "deployment_manifest.yaml",
        }
    else:
        assert set(files) == {ENV_HYDRA_ARGS_FILE, "deployment_manifest.yaml"}


def test_deployment_files_refuse_an_undeclared_plan() -> None:
    with pytest.raises(ValueError, match="test"):
        deployment_files(_env(mini_program(deployment_plan=None)), task="test", env_hydra_args=[])


@pytest.mark.parametrize("deploy", [True, False])
def test_plan_writer_exports_the_validated_plan(tmp_path: Path, deploy: bool) -> None:
    from dextrah.training.dex_rl_artifacts import export_program_deployment_plan

    program = mini_program() if deploy else mini_program(deployment_plan=NO_DEPLOY)
    path = export_program_deployment_plan(program, "test", str(tmp_path))
    if deploy:
        assert path == str(tmp_path / "deployment_plan.json")
        regions = validate_deployment(program.graph, program.deployment_plan)
        expected = export_deployment_plan(program.graph, program, program.deployment_plan, regions)
        assert Path(path).read_bytes() == json.dumps(expected, indent=1).encode("utf-8")
    else:
        assert path is None
        assert list(tmp_path.iterdir()) == []


def test_plan_writer_refuses_an_undeclared_plan(tmp_path: Path) -> None:
    from dextrah.training.dex_rl_artifacts import export_program_deployment_plan

    with pytest.raises(ValueError, match="test"):
        export_program_deployment_plan(mini_program(deployment_plan=None), "test", str(tmp_path))
    assert list(tmp_path.iterdir()) == []


def _checkpoint(tmp_path: Path, adr_level: float | None, *, sidecar: bool = True) -> str:
    checkpoint = tmp_path / "nn" / "last_exp_ep_3_rew_1.0000.pth"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"not read")
    if sidecar:
        CheckpointMetadata(adr_level=adr_level).save(sidecar_path(str(checkpoint)))
    return str(checkpoint)


class TestRestoreAdrStateFromCheckpoint:
    def test_sidecar_level_restores_the_real_stepper(self, tmp_path: Path) -> None:
        env = CPUProgramEnv(level=3)

        # A level within 1e-6 of an integer is that integer (the float mean of the per-env counts).
        assert restore_adr_state_from_checkpoint(env, _checkpoint(tmp_path, 7.0000001)) == 7

        assert env.stepper.num_increments() == 7
        assert float(env.program.buffer("adr_stepper.adr_level")) == 7.0

    @pytest.mark.parametrize("level", [6.6, float("nan"), float("inf")])
    def test_a_level_that_is_no_increment_count_raises(self, tmp_path: Path, level: float) -> None:
        env = CPUProgramEnv(level=3)
        with pytest.raises(ValueError, match="is not an ADR increment count: a resumed run"):
            restore_adr_state_from_checkpoint(env, _checkpoint(tmp_path, level))
        assert env.stepper.num_increments() == 3

    def test_missing_sidecar_raises(self, tmp_path: Path) -> None:
        env = CPUProgramEnv(level=3)
        with pytest.raises(FileNotFoundError, match="no checkpoint-metadata sidecar"):
            restore_adr_state_from_checkpoint(env, _checkpoint(tmp_path, 3.0, sidecar=False))
        assert env.stepper.num_increments() == 3

    def test_level_above_the_maximum_raises(self, tmp_path: Path) -> None:
        env = CPUProgramEnv(level=3)
        with pytest.raises(ValueError, match="exceeds the task's num_adr_increments"):
            restore_adr_state_from_checkpoint(env, _checkpoint(tmp_path, 99.0))
        assert env.stepper.num_increments() == 3

    def test_missing_level_on_an_adr_task_refuses_without_the_opt_in(self, tmp_path: Path) -> None:
        env = CPUProgramEnv(level=3)
        with pytest.raises(ValueError, match="--allow_missing_adr_state"):
            restore_adr_state_from_checkpoint(env, _checkpoint(tmp_path, None))
        assert env.stepper.num_increments() == 3

    def test_missing_level_opt_in_warns_and_keeps_the_level(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env = CPUProgramEnv(level=3)

        restored = restore_adr_state_from_checkpoint(
            env, _checkpoint(tmp_path, None), allow_missing_adr_state=True
        )

        assert restored is None
        assert "no ADR env_state" in capsys.readouterr().out
        assert env.stepper.num_increments() == 3

    def test_missing_level_on_a_task_without_adr_restores_nothing(self, tmp_path: Path) -> None:
        env = CPUProgramEnv(with_stepper=False)
        assert restore_adr_state_from_checkpoint(env, _checkpoint(tmp_path, None)) is None
        assert env.get_adr_state() == {"adr_increment": 0}

    @pytest.mark.parametrize(
        "fake",
        [SimpleNamespace(), SimpleNamespace(program=None), SimpleNamespace(graph=None)],
    )
    def test_duck_typed_env_refused_before_loading_checkpoint(self, fake) -> None:
        with pytest.raises(TypeError, match="expected a DexProgramEnv"):
            restore_adr_state_from_checkpoint(fake, "/nonexistent/checkpoint.pth")
