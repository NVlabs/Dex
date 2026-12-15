"""Program reposing recipes: resolved knobs, PBT configuration, objective and checkpoint gates."""

import math
import re
import shlex
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import dex_rl  # noqa: F401 — registers the dexrl: include scheme
import pytest
import torch
import yaml
from dex_rl.config import TrainingRunConfig
from dex_rl.utils.checkpoint import EXTRA_STATE_KEY
from dex_rl.utils.dex_rl_cfg import apply_overrides, load_dex_rl_cfg
from dex_rl.utils.training_control import RolloutInfo, StopAction
from dex_tensors.engine import Program, build, external
from neural_blocks.utils.yaml_load import load_yaml

from dextrah.compat.isaaclab_cfg import resolve_presets
from dextrah.deployment.artifacts import is_env_hydra_arg
from dextrah.deployment.checkpoint_metadata import load_alongside
from dextrah.envs.program_env_cfg import ProgramEnvCfg, validate_program_cfg
from dextrah.nodes.scene.adr_stepper import ADRStepperNodeCfg, adr_boundary
from dextrah.nodes.scene.table import TableSourceNodeCfg
from dextrah.program.contract import NODE
from dextrah.robots.base import create_action_layout
from dextrah.tasks.nodes.adr import ADRValueProviderNodeCfg
from dextrah.training.asset_pins import AssetPinState
from dextrah.training.dex_rl_artifacts import checkpoint_metadata_for_env
from dextrah.training.launch import (
    PBT_RESTART_FILE_ENV,
    RECIPE_DIR,
    REPO_ROOT,
    Recipe,
    SubmitError,
    _reject_pbt_structural_passthrough,
    load_recipe,
    pbt_num_policies,
    render_hydra_args,
)
from dextrah.training.pbt.population import PbtObserver, make_pbt_observer
from tests.checkout_env import checkout_env
from tests.program.adr_env_fake import NUM_ADR_INCREMENTS, CPUProgramEnv
from tests.program.conftest import CASES, NUM_ENVS, fake_env_for
from tests.program.cpu_boundary import apply_cpu_boundary
from tests.program.test_insertion_chains import GPU_PROBE_OK, _declared, _moves
from tests.recipe_paths import recipe_path

KA_AGENTS = "src/dextrah/envs/kuka_allegro/cspace_reposing/agents"
RS_AGENTS = "src/dextrah/envs/rizon_sharpa/cspace_reposing/agents"
KA_PBT_YAML = f"{KA_AGENTS}/dex_rl_reposing_pbt_cfg.yaml"
RS_PBT_YAML = f"{RS_AGENTS}/dex_rl_reposing_pbt_cfg.yaml"


# Program recipe stem → the agent yaml it trains with.
RECIPES = {
    "kuka_allegro_reposing_pretrain_pbt": KA_PBT_YAML,
    "rizon_sharpa_reposing_pretrain_pbt": RS_PBT_YAML,
}
# Each PBT yaml's source: the dex-rl yaml it extends with the RS PBT yaml's ``pbt:`` block.
PBT_YAML_SOURCES = {
    KA_PBT_YAML: f"{KA_AGENTS}/dex_rl_cspace_reposing_ppo_cfg.yaml",
    RS_PBT_YAML: f"{RS_AGENTS}/dex_rl_cspace_reposing_ppo_cfg.yaml",
}
PBT_RECIPES = tuple(
    stem for stem, config_path in RECIPES.items() if config_path in PBT_YAML_SOURCES
)
# The PBT recipes' jobs: task, env count, seed, W&B tags, and every override (the
# population size; the KA population also holds the arm speed curriculum at full speed, which the
# RS id takes as its default, as both ids take the 4 s episode; both populations switch the
# evaluation viewport video off).
PBT_RECIPE_PINS = {
    "kuka_allegro_reposing_pretrain_pbt": {
        "task": "Dextrah-KukaAllegro-Cspace-Reposing-Gravity-Anneal-Program",
        "num_envs": 4096,
        "seed": -1,
        "wandb_tags": ["adept2-ka-reposing-primitives-pbt"],
        "hydra_args": {
            "pbt.num_policies": 8,
            "evaluation.video.enabled": False,
            "env.adr_custom_cfg_dict.fabric_params.arm_speed_scale": [1.0, 1.0],
        },
    },
    "rizon_sharpa_reposing_pretrain_pbt": {
        "task": "Dextrah-RizonSharpa-Cspace-Reposing-Gravity-Anneal-Program",
        "num_envs": 4096,
        "seed": -1,
        "wandb_tags": ["adept-rs-reposing-primitives-pbt"],
        "hydra_args": {
            "pbt.num_policies": 16,
            "evaluation.video.enabled": False,
        },
    },
}

FIXED_TABLE = (0.0, 0.0)


def _raw(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


@lru_cache(maxsize=None)
def _recipe(stem: str) -> Recipe:
    return load_recipe(str(recipe_path(f"{stem}.yaml")))


def _task(stem: str) -> str:
    return _recipe(stem).single_stage.cli_args["task"]


def _env_overrides(recipe: Recipe) -> dict:
    return {key: value for key, value in recipe.hydra_args.items() if key.startswith("env.")}


def _expected_pbt_yaml(yaml_path: str) -> dict:
    source = load_yaml(str(REPO_ROOT / PBT_YAML_SOURCES[yaml_path]))
    return {**source, "pbt": load_yaml(str(REPO_ROOT / RS_PBT_YAML))["pbt"]}


# ── the PBT observer, built as scripts/rl/train.py builds it ────────────────


class _FakeDistributedContext:
    """One rank (tests/test_pbt_population.py's fake, which pins its object contract)."""

    world_size = 1
    is_rank0 = True

    def all_gather_object(self, value: object) -> list[object]:
        return [value]

    def broadcast_bool(self, value: bool, src: int = 0) -> bool:
        assert src == 0
        return value

    def broadcast_object(self, value: object, src: int = 0) -> object:
        assert src == 0
        return value

    def barrier(self) -> None:
        return None


def _launcher_identity(recipe: Recipe, workspace: Path) -> list[str]:
    """The overrides the launcher's dex-rl ``--pbt`` fan-out appends to its first job (launch.py)."""
    return [
        "pbt.enabled=true",
        "pbt.backend=filesystem",
        f"pbt.num_policies={pbt_num_policies(recipe)}",
        "pbt.policy_idx=0",
        "pbt.population_id=reposing-population",
        f"pbt.workspace={workspace}/pbt_shared",
    ]


def _recipe_observer(
    stem: str,
    env: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    algo: object | None = None,
    mutate: Callable[[dict], None] | None = None,
) -> PbtObserver:
    """The real observer of recipe ``stem`` as one ``--pbt`` job builds it: its yaml with its
    recipe's overrides and the launcher's identity, the resolved run config the host hands it;
    ``mutate(cfg)`` edits the loaded yaml first."""
    recipe = _recipe(stem)
    stage = recipe.single_stage
    tokens = render_hydra_args(stage.hydra_args) + _launcher_identity(recipe, tmp_path)
    cfg = load_dex_rl_cfg(
        config_path=str(REPO_ROOT / stage.cli_args["config_path"]),
        algorithm="ppo",
        extra_args=tokens,
    )
    if mutate is not None:
        mutate(cfg)
    run = TrainingRunConfig.from_dex_rl_cfg(
        cfg,
        task_id=stage.cli_args["task"],
        algorithm="ppo",
        num_envs=NUM_ENVS,
        device="cpu",
        experiment_name="reposing-population-policy_0",
    )
    resolved = run.to_dict()
    resolved["env_hydra_args"] = [token for token in tokens if is_env_hydra_arg(token)]
    resolved["distributed_world_size"] = 1
    resolved["workspace_snapshot_sha256"] = None
    monkeypatch.setenv(PBT_RESTART_FILE_ENV, str(tmp_path / "restart.yaml"))
    return make_pbt_observer(
        pbt_config=run.pbt,
        env=env,
        algo=SimpleNamespace() if algo is None else algo,
        collector=SimpleNamespace(rollout_horizon=run.rollout_horizon, num_envs=NUM_ENVS),
        dist_ctx=_FakeDistributedContext(),
        experiment_name=run.experiment_name,
        asset_state=AssetPinState(pins={}, lineage={}),
        resolved_config=resolved,
    )


# ── a recipe's task on the CPU, with its env overrides ───────────────────────────

CASE_BY_ID = {case.id: case for case in CASES}


def _ready_recipe_task(
    stem: str, monkeypatch: pytest.MonkeyPatch
) -> tuple[SimpleNamespace, Program]:
    """The recipe's task cfg with its env overrides applied as the host applies them
    (``dex_rl_simulation.resolve_env_cfg``), built on the CPU with its case's simulator values
    pinned, after the dry cycle."""
    recipe = _recipe(stem)
    case = CASE_BY_ID[recipe.cli_args["task"]]
    cfg = case.cfg_factory()
    apply_overrides(cfg, render_hydra_args(_env_overrides(recipe)), "env")
    env = fake_env_for(cfg)
    program = cfg.build_program(env)
    apply_cpu_boundary(program, monkeypatch)
    for key, value in case.cut_values(env.num_envs).items():
        program.graph.pin(program.graph.ref(key), value)
    program.setup(
        warmup_args={"pre_physics_step": (_zero_actions(env),)},
        warmup_repeats={"apply_action": cfg.decimation},
    )
    return env, program


def _zero_actions(env: SimpleNamespace) -> torch.Tensor:
    return torch.zeros(env.num_envs, create_action_layout(env.profile).total_dim)


def _step_extras(env: SimpleNamespace, program: Program) -> dict:
    """One env step in the host's order; the reward extras it reports."""
    program.pre_physics_step(_zero_actions(env))
    for _ in range(env.cfg.decimation):
        program.apply_action()
    program.get_dones()
    _, extras = program.get_rewards()
    return extras


# ── the recipe set ───────────────────────────────────────────────────────────────


def test_the_recipe_set_is_the_program_reposing_recipes() -> None:
    """Every program reposing recipe trains its ``RECIPES`` yaml under its own stem; a Newton
    variant (``_newton``) is its PhysX recipe on Newton, held to it by ``tests/program/test_recipes.py``."""
    stems = [
        path.stem
        for path in RECIPE_DIR.rglob("*_reposing_*.yaml")
        if not path.stem.endswith("_newton")
    ]
    assert sorted(stems) == sorted(RECIPES)
    for stem, config_path in RECIPES.items():
        raw = _raw(recipe_path(f"{stem}.yaml"))
        assert (raw["algorithm"], raw["config_path"], raw["experiment_name"]) == (
            "ppo",
            config_path,
            stem,
        )


def _validated_cfg(task: str, env_overrides: list[str]) -> ProgramEnvCfg:
    """``task``'s cfg after CLI override tokens and the hosts' pre-record step."""
    cfg = CASE_BY_ID[task].cfg_factory()
    apply_overrides(cfg, env_overrides, "env")
    resolve_presets(cfg)
    validate_program_cfg(cfg)
    return cfg


@pytest.mark.parametrize("stem", sorted(RECIPES))
def test_recipe_adr_patience(stem: str) -> None:
    """Each program recipe resolves to a 1000-step ADR patience."""
    recipe = _recipe(stem)
    cfg = _validated_cfg(_task(stem), render_hydra_args(_env_overrides(recipe)))
    assert cfg.min_steps_for_dr_change == 1000


@pytest.mark.parametrize("task", sorted(case.id for case in CASES if "-Cspace-Reposing" in case.id))
def test_reposing_task_states_its_adr_patience(task: str) -> None:
    """Every registered reposing task keeps 1000-step ADR patience after a timing override."""
    cfg = _validated_cfg(task, ["env.episode_length_s=7.0"])
    assert cfg.min_steps_for_dr_change == 1000


@pytest.mark.parametrize("stem", sorted(PBT_RECIPE_PINS))
def test_pbt_recipe_states_its_pinned_job(stem: str) -> None:
    pins = PBT_RECIPE_PINS[stem]
    raw = _raw(recipe_path(f"{stem}.yaml"))
    # test_recipes.py holds the assets: section to exactly the trees the run declares.
    raw.pop("assets")
    assert raw == {
        "algorithm": "ppo",
        "config_path": RECIPES[stem],
        "experiment_name": stem,
        "wandb_project": "???",
        **pins,
    }
    assert pbt_num_policies(_recipe(stem)) == pins["hydra_args"]["pbt.num_policies"]


def test_every_pbt_recipe_has_a_pinned_job() -> None:
    assert sorted(PBT_RECIPE_PINS) == sorted(PBT_RECIPES)


@pytest.mark.parametrize("stem", sorted(RECIPES))
def test_recipe_switches_the_evaluation_video_off(stem: str) -> None:
    """At 4096 envs the evaluation viewport video exhausts rank 0's GPU memory at the first
    evaluation, so every reposing recipe trains without it."""
    assert _raw(recipe_path(f"{stem}.yaml"))["hydra_args"]["evaluation.video.enabled"] is False


@pytest.mark.parametrize("yaml_path", sorted(PBT_YAML_SOURCES))
def test_pbt_yaml_derives_from_its_sources(yaml_path: str) -> None:
    assert load_yaml(str(REPO_ROOT / yaml_path)) == _expected_pbt_yaml(yaml_path)


@pytest.mark.parametrize("stem", sorted(RECIPES))
def test_recipe_task_derives_a_cpu_build_with_its_overrides(
    stem: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, program = _ready_recipe_task(stem, monkeypatch)
    _step_extras(env, program)
    for key, value in _env_overrides(_recipe(stem)).items():
        assert not _moves(_declared(env.cfg, key), value), f"{key} did not reach the task cfg"
    (table,) = [
        node.cfg
        for node in program.graph.nodes.values()
        if type(getattr(node, "cfg", None)) is TableSourceNodeCfg
    ]
    assert (table.max_trans, table.max_z_rotation) == FIXED_TABLE


# ── a recipe that breaks the population contract fails loud ──────────────────────


def _early_stop(cfg: dict) -> None:
    cfg["evaluation"]["early_stop"] = {
        "metric": "Eval/success",
        "patience_evals": 2,
        "min_gain": 0.01,
    }


def _off_whitelist(cfg: dict) -> None:
    cfg["pbt"]["mutation"]["algo_cfg.seq_length"] = "mutate_float"


def _exploration_lr(cfg: dict) -> None:
    cfg["pbt"]["mutation"]["algo_cfg.exploration.optimizer.lr"] = "mutate_float"


@pytest.mark.parametrize("stem", PBT_RECIPES)
def test_an_unbroken_pbt_recipe_never_refuses(
    stem: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each refusal below breaks one line of an observer this builds."""
    observer = _recipe_observer(stem, CPUProgramEnv(), tmp_path, monkeypatch)
    assert sorted(observer.params) == sorted(
        load_yaml(str(REPO_ROOT / RECIPES[stem]))["pbt"]["mutation"]
    )


@pytest.mark.parametrize("stem", PBT_RECIPES)
def test_a_recipe_with_early_stop_refuses(
    stem: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="does not support evaluation.early_stop"):
        _recipe_observer(stem, CPUProgramEnv(), tmp_path, monkeypatch, mutate=_early_stop)


@pytest.mark.parametrize("stem", PBT_RECIPES)
def test_a_recipe_mutating_off_the_whitelist_refuses(
    stem: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match=re.escape("mutation paths: ['algo_cfg.seq_length']")):
        _recipe_observer(stem, CPUProgramEnv(), tmp_path, monkeypatch, mutate=_off_whitelist)


@pytest.mark.parametrize("stem", PBT_RECIPES)
def test_a_recipe_mutating_a_parameter_its_yaml_lacks_refuses(
    stem: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The exploration LR is on the whitelist, but no reposing yaml has an exploration."""
    with pytest.raises(ValueError, match="wrong parameter paths"):
        _recipe_observer(stem, CPUProgramEnv(), tmp_path, monkeypatch, mutate=_exploration_lr)


@pytest.mark.parametrize("stem", PBT_RECIPES)
def test_a_recipe_without_its_population_refuses(stem: str) -> None:
    recipe = _recipe(stem)
    (stage,) = recipe.stages
    hydra_args = {
        key: value for key, value in stage.hydra_args.items() if key != "pbt.num_policies"
    }
    with pytest.raises(SubmitError, match=re.escape("--pbt requires pbt.num_policies")):
        pbt_num_policies(replace(recipe, stages=[replace(stage, hydra_args=hydra_args)]))


def test_a_population_passthrough_refuses() -> None:
    with pytest.raises(SubmitError, match=re.escape("pbt.num_policies")):
        _reject_pbt_structural_passthrough(["pbt.num_policies=4"])


# ── the objective gate ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("stem", PBT_RECIPES)
def test_the_family_objective_passes_the_recipe_observer(
    stem: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The recipe's task reports its yaml's objective key as one value per env, the shape
    dex-rl's collector hands the observer at the done rows (a scalar extra cannot be traced to an
    episode; that hop is dex-rl's, pinned by its ``tests/test_collector_episode_extras.py``), and
    the recipe's observer ranks on a window where every env finished."""
    observer = _recipe_observer(stem, CPUProgramEnv(), tmp_path, monkeypatch)
    key = observer.config.objective_key
    env, program = _ready_recipe_task(stem, monkeypatch)
    extras = _step_extras(env, program)
    assert key in extras, f"the reposing family reports no {key!r}: {sorted(extras)}"
    assert extras[key].shape == (env.num_envs,)
    completed = {key: extras[key].tolist()}
    result = observer.after_rollout(
        RolloutInfo(
            update=0,
            training_env_steps=env.num_envs,
            completed_episode_count=env.num_envs,
            completed_episode_extras=completed,
        )
    )
    assert result.action is StopAction.CONTINUE
    assert result.metrics["PBT/objective_samples"] == env.num_envs
    assert list(observer.objectives) == completed[key]


@pytest.mark.parametrize(
    "values",
    [None, [0.5] * (NUM_ENVS - 1), [0.5] * (NUM_ENVS - 1) + [math.nan]],
    ids=["missing", "count_mismatch", "non_finite"],
)
@pytest.mark.parametrize("stem", PBT_RECIPES)
def test_a_bad_objective_window_raises_naming_the_key(
    stem: str, values: list[float] | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every env completed an episode; the window reports no value, one too few, or a NaN."""
    observer = _recipe_observer(stem, CPUProgramEnv(), tmp_path, monkeypatch)
    key = observer.config.objective_key
    with pytest.raises(ValueError, match=re.escape(repr(key))):
        observer.after_rollout(
            RolloutInfo(
                update=0,
                training_env_steps=NUM_ENVS,
                completed_episode_count=NUM_ENVS,
                completed_episode_extras={} if values is None else {key: values},
            )
        )


# ── the checkpoint gate ──────────────────────────────────────────────────────────

# A curriculum position no fixture starts at, so the sidecar's ADR level is the env's.
ADR_LEVEL = 7


class _Learner:
    """The learner state the host's ``algo.checkpoint_state()`` hands a published snapshot."""

    def checkpoint_state(self) -> dict[str, object]:
        return {"weights": torch.tensor([1.0])}


def _env_at_adr_level() -> CPUProgramEnv:
    """A CPU program env at ``ADR_LEVEL`` wired as the reposing family's curriculum block wires
    its ADR: the real stepper (the checkpoint's ``env_state``) feeding the real value provider
    (the buffer the host's writer records), through the env's dry cycle. A recipe's own task needs
    Isaac Lab's event manager for its stepper; its objective, not its ADR, is the recipe's."""
    env = CPUProgramEnv(level=ADR_LEVEL, with_stepper=False)
    with build("pbt_sidecar", info=SimpleNamespace(device="cpu")) as graph:
        success = external("success", shape=())
        stepper = ADRStepperNodeCfg(**adr_boundary(env.cfg)).make(
            env, mean_success=success, name=NODE.ADR_STEPPER
        )
        provider = ADRValueProviderNodeCfg(
            adr_custom_cfg_dict=env.cfg.adr_custom_cfg_dict,
            num_adr_increments=NUM_ADR_INCREMENTS,
        ).make(adr_level=stepper.adr_level, name=NODE.ADR)
    success.set(torch.tensor(0.0))

    def get_observations() -> dict[str, torch.Tensor]:
        return {"policy": provider.adr_num_increments.reshape(1, 1).expand(env.num_envs, 1)}

    env.program = graph.program(get_observations=get_observations)
    env._dry_cycle()
    env.observation_contract = env.cfg.obs_layouts().contract(
        env.program.get_observations(), action_dim=env.cfg.action_space, basis={}
    )
    return env


@contextmanager
def _first_boundary(
    stem: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[PbtObserver, CPUProgramEnv]]:
    """Recipe ``stem``'s observer over a program env at ``ADR_LEVEL``, started as the host starts
    it and through its first PBT boundary: the population's only member publishes its snapshot
    and archives it as the best."""
    env = _env_at_adr_level()
    observer = _recipe_observer(stem, env, tmp_path, monkeypatch, algo=_Learner())
    observer.start(str(tmp_path / "run"))
    try:
        # Due at the recipe's own gates: past start_after and one interval, 30 s after start.
        observer._pbt_clock_initialized = True
        observer.initial_population_steps = 0
        observer.population_steps = max(observer.config.start_after, observer.config.interval_steps)
        observer.experiment_start = 0.0
        result = observer.after_rollout(
            RolloutInfo(
                update=1,
                training_env_steps=NUM_ENVS,
                completed_episode_count=NUM_ENVS,
                completed_episode_extras={observer.config.objective_key: [0.5] * NUM_ENVS},
            )
        )
        assert result.action is StopAction.CONTINUE
        assert observer.generation == 1
        yield observer, env
    finally:
        observer.close()


@pytest.mark.parametrize("stem", PBT_RECIPES)
def test_a_recipe_snapshot_carries_the_host_sidecar(
    stem: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The published model's ``_meta.pkl`` is what the host's writer makes of the env, at the
    ADR position the model's own env state records."""
    with _first_boundary(stem, tmp_path, monkeypatch) as (observer, env):
        snapshot = observer.population.latest(0, observer.generation)
    assert snapshot is not None
    sidecar = load_alongside(str(snapshot.checkpoint))
    assert sidecar == checkpoint_metadata_for_env(env, _task(stem))
    extra_state = torch.load(snapshot.checkpoint, weights_only=False)[EXTRA_STATE_KEY]
    assert sidecar.obs_contract == extra_state["obs_contract"]
    env_state = extra_state["env_state"]
    assert sidecar.adr_level == env_state["adr_increment"] == ADR_LEVEL


@pytest.mark.parametrize("stem", PBT_RECIPES)
def test_a_recipe_best_archive_carries_the_snapshot_sidecar(
    stem: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The best archive's model carries the selected snapshot's sidecar beside it."""
    with _first_boundary(stem, tmp_path, monkeypatch) as (observer, env):
        snapshot = observer.population.latest(0, observer.generation)
    assert snapshot is not None
    archived = sorted((observer.config.workspace / "best0").glob("*.pth"))
    assert len(archived) == 1
    assert load_alongside(str(archived[0])) == load_alongside(str(snapshot.checkpoint))
    assert load_alongside(str(archived[0])) == checkpoint_metadata_for_env(env, _task(stem))


# ── each recipe on the simulator, in a child ─────────────────────────────────────

# The insertion recipes' probe is generic over a configs/train/ recipe stem: the recipe's task as
# the dex-rl host builds it with its env overrides, one reset and twenty zero-action steps, every
# role's channels equal to the yaml's obs_groups, true_objective finite (N,) on every step.
# Kit first: the probe's module registers task modules that load pxr, and pxr loaded before
# Kit crashes its launch.
GPU_PROBE_BOOTSTRAP = (
    "import sys; stem = sys.argv[1]; "
    "from isaaclab.app import AppLauncher; "
    "app = AppLauncher(headless=True, enable_cameras=False, device='cuda:0').app; "
    "from tests.program.test_insertion_chains import run_gpu_probe; run_gpu_probe(app, stem)"
)
SMOKE_RECIPE = "kuka_allegro_reposing_pretrain_pbt"
SMOKE_DONE = "Done. Total env steps:"  # dex-rl's trainer, after its last update


def _child(argv: list[str], timeout: int) -> str:
    """``argv`` run from the repository root; its output, asserted to have exited 0. A box
    without CUDA skips, and fails under ``DEXTRAH_REQUIRE_GPU_TESTS=1``."""
    from tests.program.test_rs_insertion_specs import _skip_or_fail

    if not torch.cuda.is_available():
        _skip_or_fail("CUDA is unavailable")
    result = subprocess.run(
        argv,
        cwd=REPO_ROOT,
        env={**checkout_env(), "PYTHONUNBUFFERED": "1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
        check=False,
    )
    assert result.returncode == 0, result.stdout[-20000:]
    return result.stdout


@pytest.mark.gpu
@pytest.mark.parametrize("stem", sorted(RECIPES))
def test_recipe_on_the_simulator(stem: str) -> None:
    """``run_gpu_probe`` for the recipe; Kit stays in a child so the CPU suite keeps its runtime."""
    output = _child([sys.executable, "-c", GPU_PROBE_BOOTSTRAP, stem], timeout=1800)
    assert GPU_PROBE_OK in output, output[-20000:]
    print(next(line for line in output.splitlines() if GPU_PROBE_OK in line))


def _smoke_command(stem: str) -> list[str]:
    """The command the recipe's ``# Smoke:`` header lines state, run with this interpreter."""
    lines = (recipe_path(f"{stem}.yaml")).read_text(encoding="utf-8").splitlines()
    command: list[str] = []
    for line in lines[lines.index("# Smoke:") + 1 :]:
        assert line.startswith("#   "), f"{stem}: # Smoke: ends at a continuation: {line!r}"
        command.append(line[1:].strip().removesuffix("\\"))
        if not line.endswith("\\"):
            break
    argv = shlex.split(" ".join(command))
    assert argv[:3] == ["python", "-m", "dextrah.training.launch"], argv
    return [sys.executable, *argv[1:]]


@pytest.mark.gpu
def test_the_ka_pbt_recipe_smoke_line_on_the_simulator() -> None:
    """The KA PBT recipe's ``# Smoke:`` line, as its header writes it, runs to its end (its pbt
    block inert: the yaml spells ``enabled: false`` and ``--smoke`` runs without ``--pbt``)."""
    output = _child(_smoke_command(SMOKE_RECIPE), timeout=3000)
    done = next((line for line in output.splitlines() if line.startswith(SMOKE_DONE)), None)
    assert done is not None, output[-20000:]
    print(f"{SMOKE_RECIPE}: {done}")
