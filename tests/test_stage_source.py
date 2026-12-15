"""The stage-source seam (``dextrah.training.stage_source``): a recipe stage resolved for a
training host, and the pre-``gym.make`` steps every host runs (consumed checkpoints, layout
checks, the ADR pin, the record) — the steps ``scripts/rl/train.py`` takes through it too."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dextrah.assets.trees import AssetPinError
from dextrah.compat.isaaclab_cfg import resolve_presets
from dextrah.deployment.checkpoint_metadata import CheckpointMetadata, sidecar_path
from dextrah.envs import register_task
from dextrah.program.obs_layout import ObsLayout, ObsPart, RoleObs, observation_catalog
from dextrah.training import stage_source
from dextrah.training.asset_inputs import (
    INIT_POLICY,
    TEACHER,
    ConsumedInputs,
    consume_inputs,
    consumed_refs,
)
from dextrah.training.dex_rl_simulation import record_program_env_cfg
from dextrah.training.errors import RecipeError
from dextrah.training.launch import RECIPE_DIR, REPO_ROOT, load_recipe
from dextrah.training.stage_source import (
    HOST_OWNED_FLAGS,
    env_cfg_finalizer,
    prepare_task,
    progress_dependent,
    resolve_stage,
)
from tests.conftest import stand_in_recipe_roots
from tests.program.test_program_env_cfg import MinimalProgramCfg
from tests.recipe_paths import recipe_path

LIFT_TEACHER = recipe_path("kuka_allegro_lift_teacher.yaml")
LIFT_STUDENT = recipe_path("kuka_allegro_lift_distill_stereo.yaml")
# bc (DAgger on the BC task, explicit ADR start) → ppo (PPO on the insertion task, handed
# the bc checkpoint on --init_policy_ckpt)
POSTTRAIN = recipe_path("kuka_allegro_insertion_posttrain_fmb.yaml")
PBT = recipe_path("kuka_allegro_reposing_pretrain_pbt.yaml")
LIFT_TASK = "Dextrah-KukaAllegro-Cspace-Lift-Program"
LIFT_AGENT_CFG = REPO_ROOT / "src/dextrah/envs/kuka_allegro/lift/agents/dex_rl_ppo_cfg.yaml"


def _stages() -> list[tuple[Path, str | None]]:
    return [
        (path, name)
        for path in sorted(RECIPE_DIR.rglob("*.yaml"))
        for name in [stage.name for stage in load_recipe(str(path)).stages]
    ]


def _required_inputs(path: Path, name: str | None) -> dict[str, str]:
    """A ref for each input the stage leaves at ``???``."""
    recipe = load_recipe(str(path))
    stage = recipe.single_stage if name is None else recipe.stage(name)
    return {
        flag: f"/runs/{flag}.pth"
        for flag in stage_source.INPUT_FLAGS
        if stage.cli_args.get(flag) == "???"
    }


# ── resolve_stage ─────────────────────────────────────────────────────────


def _local_recipe(text: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(text)
    monkeypatch.setattr(stage_source, "RECIPE_DIR", tmp_path)
    return recipe


def test_external_resolution_ignores_native_run_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = (
        LIFT_TEACHER.read_text()
        .replace("seed: -1", "seed: ???")
        .replace("experiment_name: ka_lift_program_teacher", "experiment_name: ???")
    )
    recipe = _local_recipe(text + "\nwandb_tags: ???\n", tmp_path, monkeypatch)
    source = resolve_stage(recipe, None, inputs={})
    assert source.algorithm == "ppo"
    assert source.inputs == {}
    assert source.tokens == ()


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("task", "Some-Other-Task"),
        ("config_path", str(LIFT_AGENT_CFG.relative_to(REPO_ROOT))),
        ("num_envs", "7"),
        (
            "asset_tree",
            "robot=hf://datasets/test/assets@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/robots/ka/v1",
        ),
    ],
)
@pytest.mark.parametrize(
    "form",
    [
        "--{flag}={value}",
        "--{flag} {value}",
        "{flag}={value}",
        "+{flag}={value}",
        "++{flag}={value}",
        "~{flag}",
    ],
)
def test_construction_overrides_are_refused(flag: str, value: str, form: str) -> None:
    tokens = form.format(flag=flag, value=value).split()
    with pytest.raises(RecipeError, match=f"{flag}.*construction"):
        resolve_stage(LIFT_TEACHER, None, inputs={}, tokens=tokens)


@pytest.mark.parametrize("flag", ["seed", "experiment_name", "wandb_project", "wandb_tags"])
@pytest.mark.parametrize(
    "form",
    [
        "--{flag}={value}",
        "--{flag} {value}",
        "{flag}={value}",
        "+{flag}={value}",
        "++{flag}={value}",
        "~{flag}",
    ],
)
def test_external_run_identity_passthrough_is_refused(flag: str, form: str) -> None:
    value = "11" if flag == "seed" else "run-identity"
    tokens = form.format(flag=flag, value=value).split()
    with pytest.raises(RecipeError, match=f"{flag}.*host-owned"):
        resolve_stage(LIFT_TEACHER, None, inputs={}, tokens=tokens)


def test_native_parser_retains_run_identity() -> None:
    args = stage_source.train_parser().parse_args(
        ["--seed=11", "--experiment_name=run", "--wandb_project=project", "--wandb_tags=tag"]
    )
    assert (args.seed, args.experiment_name, args.wandb_project, args.wandb_tags) == (
        11,
        "run",
        "project",
        "tag",
    )


@pytest.mark.parametrize(("path", "name"), _stages(), ids=[f"{p.stem}:{n}" for p, n in _stages()])
def test_every_program_stage_resolves_algorithm_inputs_and_hydra_tokens(
    path: Path,
    name: str | None,
) -> None:
    recipe = load_recipe(str(path))
    stage = recipe.single_stage if name is None else recipe.stage(name)
    inputs = _required_inputs(path, name)
    if stage.handoff is not None:
        inputs[stage.handoff] = "/runs/previous.pth"
    source = resolve_stage(
        path,
        name,
        inputs=inputs,
        tokens=[],
    )
    assert source.algorithm == stage.cli_args["algorithm"]
    assert not [token for token in source.tokens if token.startswith("-")]
    assert source.inputs == inputs


def test_trailing_passthrough_wins_over_the_stage() -> None:
    source = resolve_stage(
        LIFT_TEACHER,
        None,
        inputs={},
        tokens=[
            "--algorithm=dagger",
            "--teacher_ckpt=/runs/teacher.pth",
            "env.episode_length_s=3.5",
        ],
    )
    assert source.algorithm == "dagger"
    assert source.inputs == {"teacher_ckpt": "/runs/teacher.pth"}
    assert source.tokens[-1] == "env.episode_length_s=3.5"


@pytest.mark.parametrize(
    ("handoff", "tokens"), [("", []), ("/runs/previous.pth", ["--init_policy_ckpt="])]
)
def test_stage_refuses_an_empty_required_handoff(handoff: str, tokens: list[str]) -> None:
    with pytest.raises(RecipeError, match="non-empty --init_policy_ckpt"):
        resolve_stage(
            POSTTRAIN,
            "ppo",
            inputs={"teacher_ckpt": "/runs/teacher.pth", "init_policy_ckpt": handoff},
            tokens=tokens,
        )


@pytest.mark.parametrize("flag", stage_source.INPUT_FLAGS)
@pytest.mark.parametrize("source", ["recipe", "inputs", "joined", "split"])
def test_flat_stage_refuses_empty_checkpoint_inputs(
    flag: str,
    source: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authored_ref = '""' if source == "recipe" else "???"
    recipe = _local_recipe(
        LIFT_TEACHER.read_text() + f"\n{flag}: {authored_ref}\n", tmp_path, monkeypatch
    )
    inputs = {}
    tokens = []
    if source == "inputs":
        inputs[flag] = ""
    elif source == "joined":
        inputs[flag] = "/runs/original.pth"
        tokens = [f"--{flag}="]
    elif source == "split":
        inputs[flag] = "/runs/original.pth"
        tokens = [f"--{flag}", ""]
    with pytest.raises(RecipeError, match=f"non-empty --{flag}"):
        resolve_stage(recipe, None, inputs=inputs, tokens=tokens)


@pytest.mark.parametrize("flag", stage_source.INPUT_FLAGS)
def test_trailing_checkpoint_ref_replaces_an_empty_input(flag: str) -> None:
    source = resolve_stage(
        LIFT_TEACHER,
        None,
        inputs={flag: ""},
        tokens=[f"--{flag}=/runs/final.pth"],
    )
    assert source.inputs == {flag: "/runs/final.pth"}


@pytest.mark.parametrize("ref", ["task=teacher.pth", "seed=teacher.pth"])
def test_checkpoint_values_are_not_treated_as_override_keys(ref: str) -> None:
    source = resolve_stage(LIFT_STUDENT, None, inputs={}, tokens=["--teacher_ckpt", ref])
    assert source.inputs == {"teacher_ckpt": ref}


def test_stage_requires_its_handoff_input() -> None:
    with pytest.raises(
        RecipeError, match="--stage ppo: pass one of .*--init_policy_ckpt.*after --"
    ):
        resolve_stage(POSTTRAIN, "ppo", inputs={"teacher_ckpt": "/runs/teacher.pth"}, tokens=[])


def test_a_stage_run_alone_takes_its_handoff_from_the_inputs() -> None:
    inputs = {"teacher_ckpt": "/runs/teacher.pth", "init_policy_ckpt": "/runs/bc.pth"}
    ppo = resolve_stage(POSTTRAIN, "ppo", inputs=inputs, tokens=[])
    assert ppo.inputs == inputs


@pytest.mark.parametrize(
    "root", ["hf://datasets/test/assets/robots/ka", "hf://datasets/test/assets/robots/ka/latest"]
)
def test_asset_roots_must_pin_a_commit(
    root: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recipe = _local_recipe(
        LIFT_TEACHER.read_text() + f"\nassets:\n  robot: {root}\n", tmp_path, monkeypatch
    )
    with pytest.raises(RecipeError, match=r"assets\.robot: an asset pin must be hf://datasets/"):
        resolve_stage(recipe, None, inputs={})


def test_authored_assets_refuse_a_mounted_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recipe = _local_recipe(
        LIFT_STUDENT.read_text()
        + "\nmounts:\n  - swift://host/AUTH_team/assets/backdrops/:dex/backdrops\n"
        + "assets:\n  backdrops: hf://datasets/test/assets@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/objects/textures/v1\n",
        tmp_path,
        monkeypatch,
    )
    with pytest.raises(RecipeError, match="backdrops.*also mounted"):
        resolve_stage(recipe, None, inputs={"teacher_ckpt": "/runs/teacher.pth"})


def test_stage_source_refuses_an_asset_tree_declaration_override() -> None:
    with pytest.raises(AssetPinError, match="asset_trees is the agent yaml's declaration"):
        resolve_stage(
            LIFT_TEACHER,
            None,
            inputs={},
            tokens=["asset_trees=[]"],
        )


@pytest.mark.parametrize("flag", HOST_OWNED_FLAGS)
def test_host_owned_flags_are_refused_in_the_passthrough(flag: str) -> None:
    with pytest.raises(RecipeError, match="host-owned"):
        resolve_stage(
            LIFT_TEACHER,
            None,
            inputs={},
            tokens=[f"--{flag}=x"],
        )


@pytest.mark.parametrize(
    ("tokens", "match"),
    [
        # an abbreviation of --num_envs: exact matching refuses it
        (["--num_env=3"], "unknown train.py flags"),
        (["--no_such_flag=3"], "unknown train.py flags"),
        (["--resume=/runs/r.pth"], "does not carry"),
    ],
)
def test_passthrough_refusals(tokens: list[str], match: str) -> None:
    with pytest.raises(RecipeError, match=match):
        resolve_stage(
            LIFT_TEACHER,
            None,
            inputs={},
            tokens=tokens,
        )


@pytest.mark.parametrize("agent_path", ["/abs/agent.yaml", "../outside/agent.yaml"])
def test_authored_agent_path_must_stay_inside_the_repo(
    agent_path: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recipe = _local_recipe(
        LIFT_TEACHER.read_text().replace(str(LIFT_AGENT_CFG.relative_to(REPO_ROOT)), agent_path),
        tmp_path,
        monkeypatch,
    )
    with pytest.raises(RecipeError, match="repo-relative agent yaml"):
        resolve_stage(recipe, None, inputs={})


def test_effective_task_must_not_be_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recipe = _local_recipe(
        LIFT_TEACHER.read_text().replace("task: Dextrah-KukaAllegro-Pose-Lift-Program", 'task: ""'),
        tmp_path,
        monkeypatch,
    )
    with pytest.raises(RecipeError, match="--task.*non-empty"):
        resolve_stage(recipe, None, inputs={})


def test_recipe_outside_the_program_dir_is_refused(tmp_path: Path) -> None:
    copy = tmp_path / LIFT_TEACHER.name
    copy.write_bytes(LIFT_TEACHER.read_bytes())
    with pytest.raises(RecipeError, match="committed program recipe"):
        resolve_stage(copy, None, inputs={}, tokens=[])


def test_a_recipe_outside_the_program_dir_is_refused_before_it_is_parsed(tmp_path: Path) -> None:
    unparseable = tmp_path / "recipe.yaml"
    unparseable.write_text("hydra_args: [unclosed\n")
    with pytest.raises(RecipeError, match="committed program recipe"):
        resolve_stage(unparseable, None, inputs={}, tokens=[])


def test_inputs_name_only_the_checkpoint_flags() -> None:
    with pytest.raises(RecipeError, match="inputs"):
        resolve_stage(
            LIFT_TEACHER,
            None,
            inputs={"resume": "/r.pth"},
            tokens=[],
        )


def test_required_markers_are_refused_after_the_merge() -> None:
    with pytest.raises(ValueError, match="--teacher_ckpt is required"):
        resolve_stage(LIFT_STUDENT, None, inputs={}, tokens=[])
    with pytest.raises(ValueError, match="env.episode_length_s is required"):
        resolve_stage(LIFT_TEACHER, None, inputs={}, tokens=["env.episode_length_s=???"])


def test_native_training_still_requires_the_wandb_project() -> None:
    args = stage_source.train_parser().parse_args(["--wandb_project=???"])
    with pytest.raises(ValueError, match="--wandb_project is required"):
        stage_source.refuse_required_markers(args, [])


def test_dagger_without_a_teacher_is_refused() -> None:
    with pytest.raises(ValueError, match="--teacher_ckpt is required for --algorithm dagger"):
        resolve_stage(
            LIFT_TEACHER,
            None,
            inputs={},
            tokens=["--algorithm=dagger"],
        )


@pytest.mark.parametrize("pbt", ["{}", "{enabld: true}"])
def test_pbt_block_requires_enabled(
    pbt: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = tmp_path / "agent.yaml"
    agent.write_text(LIFT_AGENT_CFG.read_text() + f"\npbt: {pbt}\n")
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        LIFT_TEACHER.read_text().replace(str(LIFT_AGENT_CFG.relative_to(REPO_ROOT)), "agent.yaml")
    )
    monkeypatch.setattr(stage_source, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(stage_source, "RECIPE_DIR", tmp_path)
    with pytest.raises(RecipeError, match="pbt.enabled"):
        resolve_stage(
            recipe,
            None,
            inputs={},
            tokens=[],
        )


def test_pbt_recipe_resolves_until_its_agent_config_enables_pbt() -> None:
    source = resolve_stage(PBT, None, inputs={}, tokens=[])
    assert source.algorithm == "ppo"
    with pytest.raises(RecipeError, match="pbt.enabled"):
        resolve_stage(
            PBT,
            None,
            inputs={},
            tokens=["pbt.enabled=true"],
        )


# ── env_cfg_finalizer, progress_dependent ──────────────


class StageProgramCfg(MinimalProgramCfg):
    def obs_layouts(self) -> RoleObs:
        policy = super().obs_layouts().roles["policy"]
        return RoleObs(policy=policy, teacher=policy)


def _program_cfg(**fields: object) -> MinimalProgramCfg:
    cfg = StageProgramCfg()
    resolve_presets(cfg)
    for name, value in fields.items():
        setattr(cfg, name, value)
    return cfg


def _teacher(tmp_path: Path, **meta: object) -> str:
    checkpoint = tmp_path / "teacher.pth"
    checkpoint.write_bytes(b"teacher")
    record = RoleObs(policy=ObsLayout("minimal", (ObsPart("x", 1),))).contract(
        {"policy": {"x": torch.zeros(2, 1)}}, action_dim=1, basis={}
    )
    CheckpointMetadata(obs_contract=observation_catalog(record), **meta).save(
        sidecar_path(str(checkpoint))
    )
    return str(checkpoint)


NOTHING_CONSUMED = ConsumedInputs(files={}, lineage={})


@pytest.mark.parametrize("components", [None, ("policy",), ("critic",), ("value_normalizer",)])
@pytest.mark.parametrize("name_only", [False, True])
def test_native_finalizer_requires_observation_metadata_only_for_weights(
    tmp_path: Path, components: tuple[str, ...] | None, name_only: bool
) -> None:
    checkpoint = str(tmp_path / "model.pth")
    cfg = _program_cfg()
    if name_only:
        old = CheckpointMetadata()
        vars(old)["obs_layouts"] = {
            role: layout.name for role, layout in cfg.obs_layouts().roles.items()
        }
        old.save(sidecar_path(checkpoint))
    path = REPO_ROOT / "scripts" / "rl" / "train.py"
    main = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    statement = next(
        node
        for node in main.body
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "finalized_env_cfg"
    )
    code = compile(ast.Module(body=[statement], type_ignores=[]), str(path), "exec")
    namespace = {
        "env_cfg_finalizer": env_cfg_finalizer,
        "consumed": ConsumedInputs(files={INIT_POLICY: checkpoint}, lineage={}),
        "resumed_checkpoint": None,
        "_env_hydra_args": [],
        "pbt_enabled": False,
        "exp": SimpleNamespace(init_components=components),
        "env_cfg": cfg,
    }
    if components == ("value_normalizer",):
        exec(code, namespace)
        assert namespace["finalized_env_cfg"] == record_program_env_cfg(_program_cfg())
    else:
        with pytest.raises(ValueError, match="structural observation contract"):
            exec(code, namespace)


def test_a_ppo_stage_does_not_resolve_its_passthrough_teacher(tmp_path: Path) -> None:
    def refuse_resolution(ref: str) -> str:
        raise AssertionError(f"PPO must not consume {ref}")

    consumed = consume_inputs(
        consumed_refs(
            teacher_ckpt="wandb:<entity>/project/teacher",
            init_policy_ckpt=None,
            consumes_teacher=False,
        ),
        run_pins={},
        resume=None,
        resolve=refuse_resolution,
        agree=lambda identify: identify(),
        snapshot_dir=tmp_path / "inputs",
    )
    cfg = _program_cfg()
    record = env_cfg_finalizer(
        consumed=consumed, checkpoint=None, env_tokens=[], fleet_synchronised=True
    )(cfg)
    assert record["enable_adr_advancement"] is True
    assert consumed.files == {}


def test_explicit_start_freezes_below_the_teacher_level(tmp_path: Path) -> None:
    teacher = _teacher(tmp_path, adr_level=7.0)
    consumed = ConsumedInputs(files={TEACHER: teacher}, lineage={})
    record = env_cfg_finalizer(
        consumed=consumed,
        checkpoint=None,
        env_tokens=["env.starting_adr_increments=3"],
        fleet_synchronised=True,
    )(_program_cfg(starting_adr_increments=3))
    assert record["starting_adr_increments"] == 3
    assert record["enable_adr_advancement"] is False


def test_finalizer_records_what_the_native_capture_recorded() -> None:
    record = env_cfg_finalizer(
        consumed=NOTHING_CONSUMED,
        checkpoint=None,
        env_tokens=[],
        fleet_synchronised=True,
    )(_program_cfg())
    assert record == record_program_env_cfg(_program_cfg())


def test_finalizer_pins_at_the_teacher_level(tmp_path: Path) -> None:
    teacher = _teacher(tmp_path, adr_level=7.0)
    torch.save({"update": 1}, teacher)
    consumed = consume_inputs(
        {TEACHER: teacher},
        run_pins={},
        resume=None,
        resolve=str,
        agree=lambda identify: identify(),
        snapshot_dir=tmp_path / "inputs",
    )
    # A mutable source must not change the pin taken from the consumed private copy.
    CheckpointMetadata(adr_level=11.0).save(sidecar_path(teacher))
    cfg = _program_cfg()
    record = env_cfg_finalizer(
        consumed=consumed, checkpoint=None, env_tokens=[], fleet_synchronised=False
    )(cfg)
    assert (record["starting_adr_increments"], record["enable_adr_advancement"]) == (7, False)


def test_finalizer_freezes_a_students_explicit_start(tmp_path: Path) -> None:
    # An explicit start needs the structural contract, but no recorded teacher ADR level.
    teacher = _teacher(tmp_path)
    cfg = _program_cfg(starting_adr_increments=3, enable_adr_advancement=True)
    record = env_cfg_finalizer(
        consumed=ConsumedInputs(files={TEACHER: teacher}, lineage={}),
        checkpoint=None,
        env_tokens=["env.starting_adr_increments=3"],
        fleet_synchronised=False,
    )(cfg)
    assert (record["starting_adr_increments"], record["enable_adr_advancement"]) == (3, False)


@pytest.mark.parametrize("advancement", ["True", "False"])
def test_finalizer_refuses_a_students_advancement_override(
    advancement: str, tmp_path: Path
) -> None:
    teacher = _teacher(tmp_path)
    with pytest.raises(ValueError, match="remove env.enable_adr_advancement"):
        env_cfg_finalizer(
            consumed=ConsumedInputs(files={TEACHER: teacher}, lineage={}),
            checkpoint=None,
            env_tokens=[
                "env.starting_adr_increments=3",
                f"env.enable_adr_advancement={advancement}",
            ],
            fleet_synchronised=True,
        )(_program_cfg(starting_adr_increments=3))


def test_an_advancing_build_needs_a_synchronised_fleet() -> None:
    finalize = env_cfg_finalizer(
        consumed=NOTHING_CONSUMED,
        checkpoint=None,
        env_tokens=[],
        fleet_synchronised=False,
    )
    with pytest.raises(ValueError, match="ADR advancement"):
        finalize(_program_cfg())
    assert finalize(_program_cfg(enable_adr_advancement=False))["enable_adr_advancement"] is False


class _ExternalCfg:
    def to_dict(self) -> dict[str, object]:
        return {"external": True}


def test_an_external_cfg_is_recorded_only_on_a_synchronised_fleet() -> None:
    assert env_cfg_finalizer(
        consumed=NOTHING_CONSUMED,
        checkpoint=None,
        env_tokens=[],
        fleet_synchronised=True,
    )(_ExternalCfg()) == {"external": True}
    with pytest.raises(TypeError, match="not a ProgramEnvCfg"):
        env_cfg_finalizer(
            consumed=NOTHING_CONSUMED,
            checkpoint=None,
            env_tokens=[],
            fleet_synchronised=False,
        )(_ExternalCfg())


@pytest.mark.parametrize(
    ("fields", "advancing"),
    [
        ({}, ["ADR advancement"]),
        ({"enable_adr_advancement": False}, []),
        ({"enable_adr": False}, []),
    ],
)
def test_progress_dependent_lists_adr_advancement(fields: dict, advancing: list[str]) -> None:
    listed = progress_dependent(_program_cfg(**fields))
    assert [entry.split(" (")[0] for entry in listed] == advancing


def test_progress_dependent_lists_a_track_below_its_last_increment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _program_cfg(enable_adr_advancement=False)
    tracks = {"difficulty_track": {"num_increments": 50, "starting_increments": 49}}
    monkeypatch.setattr(type(cfg), "curriculum_tracks", lambda self: tracks)
    assert [entry.split(" (")[0] for entry in progress_dependent(cfg)] == [
        "curriculum track difficulty_track"
    ]
    tracks["difficulty_track"]["starting_increments"] = 50
    assert progress_dependent(cfg) == []


# ── prepare_task ──────────────────────────────────────────────────────────


def _lift_roots(agent_cfg: dict[str, object]) -> dict[str, str]:
    """Stand-in roots for the lift task's declared trees, so the binding passes."""
    register_task(LIFT_TASK)
    return stand_in_recipe_roots(LIFT_TASK, agent_cfg)


def test_prepare_task_refuses_an_unknown_task_id() -> None:
    with pytest.raises(ValueError, match="Unknown task: NotATask"):
        prepare_task(
            "NotATask",
            agent_cfg={},
            asset_roots={},
            resume_checkpoint=None,
            env_tokens=(),
        )


def test_prepare_task_refuses_an_authored_env_block(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="episode_length_s.*ProgramEnvCfg"):
        prepare_task(
            LIFT_TASK,
            agent_cfg={"env": {"episode_length_s": 10.0}},
            asset_roots=_lift_roots({"env": {"episode_length_s": 10.0}}),
            resume_checkpoint=None,
            env_tokens=[],
        )


def test_prepare_task_checks_the_env_tokens() -> None:
    roots = _lift_roots({})
    prepare_task(
        LIFT_TASK,
        agent_cfg={},
        asset_roots=roots,
        resume_checkpoint=None,
        env_tokens=["env.episode_length_s=3.5"],
    )
    with pytest.raises(ValueError, match="no_such_key"):
        prepare_task(
            LIFT_TASK,
            agent_cfg={},
            asset_roots=roots,
            resume_checkpoint=None,
            env_tokens=["env.no_such_key=1"],
        )


@pytest.mark.parametrize("resolve", [False, True])
def test_host_resolution_is_simulator_free(resolve: bool) -> None:
    probe = "import sys; from dextrah.training.stage_source import resolve_stage; "
    if resolve:
        probe += f"source = resolve_stage({str(LIFT_TEACHER)!r}, None, inputs={{}}); assert source.algorithm == 'ppo'; "
    probe += (
        "loaded = sorted({m.split('.')[0] for m in sys.modules} "
        "& {'isaaclab', 'omni', 'pxr', 'isaacsim', 'warp'}); assert not loaded, loaded"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)
