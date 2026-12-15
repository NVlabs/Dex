"""Program insertion recipes, declared overrides, BC ADR starts and first-stage simulation."""

import os
import subprocess
import sys
import traceback
from collections import defaultdict
from pathlib import Path

import dex_rl  # noqa: F401 — registers the dexrl: include scheme
import gymnasium as gym
import pytest
import torch
import yaml
from dex_rl.utils.dex_rl_cfg import resolve_dex_rl_entry_point
from neural_blocks.utils.yaml_load import load_yaml

import dextrah.envs
from dextrah.assets.trees import task_trees
from dextrah.compat.isaaclab_cfg import resolve_presets
from dextrah.envs.program_env_cfg import (
    assemble_runtime_cfg,
    physics_dr_initial_ranges,
    validate_program_cfg,
)
from dextrah.envs.rizon_sharpa.common import RS_PHYSICS_DR
from dextrah.training.launch import (
    RECIPE_DIR,
    REPO_ROOT,
    Recipe,
    RecipeError,
    Stage,
    load_recipe,
    render_hydra_args,
)
from dextrah.training.teacher_adr import ADR_START_OVERRIDE
from tests.program.asset_bindings import bind_probe_assets
from tests.program.test_recipes import _check_agent_overrides, _check_env_overrides
from tests.recipe_paths import recipe_path

CHAINS = (
    "kuka_allegro_insertion_posttrain_fmb",
    "rizon_sharpa_insertion_posttrain_fmb",
    "rizon_sharpa_insertion_posttrain_bookshelf_shoe",
    "rizon_sharpa_insertion_posttrain_lw_test_tube",
    "rizon_sharpa_insertion_posttrain_motor_rotor_insertion",
    "rizon_sharpa_insertion_posttrain_plug_socket",
)
STUDENTS = (
    "rizon_sharpa_insertion_distill_posttrain_fmb_vision",
    "rizon_sharpa_insertion_distill_posttrain_fmb_visuotactile",
)
RECIPES = (*CHAINS, *STUDENTS)


def _recipe_agent_yamls() -> dict[tuple[str, str, tuple[str, ...]], set[Path]]:
    """Per (program id, algorithm, stated distill modality): the agent yamls every insertion
    recipe stage training it names."""
    yamls: dict[tuple[str, str, tuple[str, ...]], set[Path]] = defaultdict(set)
    for path in sorted(RECIPE_DIR.rglob("*insertion*.yaml")):
        for stage in load_recipe(str(path)).stages:
            args = stage.cli_args
            task, algorithm, config_path = args["task"], args["algorithm"], args["config_path"]
            modality = args["distill_modality"] if "distill_modality" in args else None
            assert isinstance(task, str) and isinstance(algorithm, str), path
            assert isinstance(config_path, str) and isinstance(modality, str | None), path
            key = (task, algorithm, () if modality is None else (modality,))
            yamls[key].add((REPO_ROOT / config_path).resolve())
    return yamls


RECIPE_AGENT_YAMLS = _recipe_agent_yamls()


@pytest.mark.parametrize(
    "key", sorted(RECIPE_AGENT_YAMLS), ids=lambda key: "-".join((*key[:2], *key[2]))
)
def test_program_id_registers_the_agent_yaml_its_recipes_train_with(
    key: tuple[str, str, tuple[str, ...]],
) -> None:
    """dex-rl run on the id without a ``config_path`` trains the yaml it resolves from the
    registry; that is the one yaml every recipe stage of the id names."""
    task, algorithm, modality = key
    trained = RECIPE_AGENT_YAMLS[key]
    assert len(trained) == 1, f"{key}: recipes train with {sorted(map(str, trained))}"
    dextrah.envs.register_task(task)
    registered = resolve_dex_rl_entry_point(task, algorithm, *modality)
    assert registered is not None, f"{key}: no registered dex-rl yaml"
    assert Path(registered).resolve() == next(iter(trained)), key


def test_every_chain_states_its_bc_start() -> None:
    """Every BC stage declares its starting ADR level instead of inheriting its teacher's."""
    for stem in CHAINS:
        assert ADR_START_OVERRIDE in _recipe(stem).stages[0].hydra_args, stem


def _raw(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def _declared(cfg: object, key: str) -> object:
    node = cfg
    for part in key.split(".")[1:]:
        node = node[part] if isinstance(node, dict) else getattr(node, part)
    return node


def _moves(declared: object, value: object) -> bool:
    """An override moves the declared value; an ADR range is a tuple the yaml spells as a list."""
    return (tuple(value) if isinstance(declared, tuple) else value) != declared


def test_contact_penalty_bc_holds_adr_and_trains_without_reward() -> None:
    bc = _recipe("rizon_sharpa_insertion_posttrain_fmb").stages[0]
    cfg = _fresh_cfg("Dextrah-RizonSharpa-Cspace-FMB-Contact-Penalties-BC-Program")
    cfg.starting_adr_increments = 20
    validate_program_cfg(cfg)
    assert cfg.starting_adr_increments == 20
    assert cfg.enable_adr_advancement is False
    agent = load_yaml(str(REPO_ROOT / bc.cli_args["config_path"]))
    assert agent["algo_cfg"]["actor_coef"] == 0.0
    assert agent["obs_groups"]["states"] == []
    assert cfg.program_inputs()["spec"].penalty == (
        _fresh_cfg("Dextrah-RizonSharpa-Cspace-FMB-Contact-Penalties-Program")
        .program_inputs()["spec"]
        .penalty
    )


# ── physics initial ranges ─────────────────────────────────────────────────────

INITIAL_RANGES = {
    "robot_physics_material.static_friction_range": [0.5, 1.2],
    "robot_physics_material.dynamic_friction_range": [0.3, 1.0],
    "robot_physics_material.restitution_range": [0.8, 1.0],
    "robot_joint_stiffness_and_damping.stiffness_distribution_params": [0.5, 2.0],
    "robot_joint_stiffness_and_damping.damping_distribution_params": [0.5, 2.0],
    "robot_joint_friction.friction_distribution_params": [0.0, 5.0],
    "robot_joint_armature.armature_distribution_params": [0.01, 1.0],
    "object_physics_material.static_friction_range": [0.5, 1.0],
    "object_physics_material.dynamic_friction_range": [0.5, 1.0],
    "object_physics_material.restitution_range": [0.0, 0.0],
    "object_scale_mass.mass_distribution_params": [0.2, 2.0],
}


def _fresh_cfg(task: str) -> object:
    dextrah.envs.register_task(task)
    return resolve_presets(gym.spec(task).kwargs["env_cfg_entry_point"]())


@pytest.mark.parametrize(
    "task", ["Dextrah-RizonSharpa-Cspace-FMB-BC-Program", "Dextrah-RizonSharpa-Cspace-FMB-Program"]
)
def test_physics_initial_ranges_start_the_event_terms(task: str) -> None:
    """Recipe overrides start each stage's event terms at its declared physics ranges."""
    program = _fresh_cfg(task)
    assert program.physics_adr_initial_ranges == physics_dr_initial_ranges(RS_PHYSICS_DR)
    written: dict[str, dict] = defaultdict(dict)
    for path, value in INITIAL_RANGES.items():
        term, param = path.split(".")
        written[term][param] = value
    program.from_dict({"physics_adr_initial_ranges": dict(written)})
    for name, params in written.items():
        for param, values in params.items():
            assert program.physics_adr_initial_ranges[name][param] == tuple(values)
    validate_program_cfg(program)
    assemble_runtime_cfg(program)
    events = vars(program.events)
    for name, term in RS_PHYSICS_DR.items():
        params = {key: value for key, value in events[name].params.items() if key != "asset_cfg"}
        assert params == {**term.params, **{p: tuple(v) for p, v in written[name].items()}}, name


# ── the guard can fail: a recipe that restates or names an undeclared field ────


def _recipe(stem: str) -> Recipe:
    return load_recipe(str(recipe_path(f"{stem}.yaml")))


def test_a_recipe_stage_restating_an_inherited_key_fails_to_load(tmp_path: Path) -> None:
    recipe = _raw(recipe_path("rizon_sharpa_insertion_posttrain_fmb.yaml"))
    recipe["stages"]["ppo"]["num_envs"] = recipe["num_envs"]
    restated = tmp_path / "restated.yaml"
    restated.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
    with pytest.raises(RecipeError, match="restates the job-level value"):
        load_recipe(str(restated))


def test_a_recipe_restating_its_agent_yaml_fails() -> None:
    """Recipe overrides must change the agent's declared value."""
    stage = _recipe("rizon_sharpa_insertion_posttrain_fmb").stages[-1]
    restated = type(stage)(
        name=stage.name,
        cli_args=stage.cli_args,
        hydra_args={**stage.hydra_args, "algo_cfg.minibatch_size": 16384},
        assets=stage.assets,
    )
    with pytest.raises(AssertionError, match="restates the config's value"):
        _check_agent_overrides(restated, "restated")


def test_a_recipe_naming_an_undeclared_env_field_fails() -> None:
    stage = _recipe("rizon_sharpa_insertion_posttrain_fmb").stages[-1]
    named = type(stage)(
        name=stage.name,
        cli_args=stage.cli_args,
        hydra_args={**stage.hydra_args, "env.not_a_task_field": 1},
        assets=stage.assets,
    )
    with pytest.raises(AssertionError, match="env override keys the task cfg does not declare"):
        _check_env_overrides(named, "named")


# ── each recipe's first stage on the simulator, in a child ──────────────────────

GPU_ENVS = 4
GPU_STEPS = 20
GPU_PROBE_OK = "INSERTION_FIRST_STAGE_OK"
# Kit first: this module registers task modules that load pxr, and pxr loaded before Kit
# crashes its launch.
GPU_PROBE_BOOTSTRAP = (
    "import sys; stem, cameras = sys.argv[1], sys.argv[2] == 'cameras'; "
    "from isaaclab.app import AppLauncher; "
    "app = AppLauncher(headless=True, enable_cameras=cameras, device='cuda:0').app; "
    "from tests.program.test_insertion_chains import run_gpu_probe; run_gpu_probe(app, stem)"
)


def _first_stage(stem: str) -> Stage:
    return load_recipe(str(recipe_path(f"{stem}.yaml"))).stages[0]


def _agent_yaml(stage: Stage) -> dict:
    return load_yaml(str(REPO_ROOT / stage.cli_args["config_path"]))


@pytest.mark.gpu
@pytest.mark.parametrize("stem", sorted(RECIPES))
def test_recipe_first_stage_on_the_simulator(stem: str) -> None:
    """``run_gpu_probe`` for the recipe's first stage (a chain's BC stage, a student). A box
    without CUDA or the task's mounted USDs skips naming what is missing and fails under
    ``DEXTRAH_REQUIRE_GPU_TESTS=1``. Declared trees must be cached and contain the required USDs.
    Kit stays in a child so the CPU suite keeps its runtime."""
    from tests.program.test_rs_insertion_specs import TASKS as POST_TRAINING
    from tests.program.test_rs_insertion_specs import _skip_or_fail

    if not torch.cuda.is_available():
        _skip_or_fail("CUDA is unavailable")
    task = _raw(recipe_path(f"{stem}.yaml"))["task"]
    bind_probe_assets(task)
    if task in POST_TRAINING:
        try:
            POST_TRAINING[task].factory()
        except FileNotFoundError as err:
            if task_trees(task):
                raise
            _skip_or_fail(f"the post-training USDs are not mounted: {err}")
    stage = _first_stage(stem)
    cameras = "cameras" if _agent_yaml(stage)["algo_cfg"].get("vision_obs_keys") else "state"
    result = subprocess.run(
        [sys.executable, "-c", GPU_PROBE_BOOTSTRAP, stem, cameras],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=1800,
        check=False,
    )
    tail = result.stdout[-20000:]
    assert result.returncode == 0, tail
    assert GPU_PROBE_OK in result.stdout, tail
    print(next(line for line in result.stdout.splitlines() if GPU_PROBE_OK in line))


def _width(channels: dict[str, torch.Tensor]) -> int:
    return sum(value[0].numel() for value in channels.values())


def run_gpu_probe(app, stem: str) -> None:
    """Child body (Kit launched by the caller): the recipe's first stage as the dex-rl host
    builds it — the task cfg parsed and sized, the stage's ``env.*`` overrides applied by
    dex-rl's own pass, the cfg validated and frozen (``record_program_env_cfg``), the env
    sized by ``EnvInfo.from_env`` with the agent yaml's ``obs_groups`` — then one reset and
    twenty zero-action steps. Every override lands on the cfg; each role publishes exactly
    the channels its group names (policy ``obs``, critic ``states``, ``teacher``) at the
    per-env shapes dex-rl sizes them by, so no group is sized by a channel the env lacks;
    every step's ``true_objective`` is finite."""
    env = None
    try:
        from dex_rl.utils.dex_rl_cfg import apply_overrides
        from dex_rl.utils.env import EnvInfo, parse_isaac_env_cfg

        from dextrah.robots.base import create_action_layout
        from dextrah.training.dex_rl_simulation import record_program_env_cfg

        stage = _first_stage(stem)
        task = stage.cli_args["task"]
        env_args = {key: value for key, value in stage.hydra_args.items() if key.startswith("env.")}
        dextrah.envs.register_task(task)
        # The fresh Kit child has its own process-local asset bindings.
        bind_probe_assets(task)
        cfg = parse_isaac_env_cfg(task, "cuda:0", GPU_ENVS)
        apply_overrides(cfg, render_hydra_args(env_args), "env")
        for key, value in env_args.items():
            assert not _moves(_declared(cfg, key), value), (key, _declared(cfg, key), value)
        record_program_env_cfg(cfg)
        env = gym.make(task, cfg=cfg)
        groups = _agent_yaml(stage)["obs_groups"]
        info = EnvInfo.from_env(env, groups)
        expected = {"policy": groups["obs"]}
        if groups["states"]:
            expected["critic"] = groups["states"]
        if "teacher" in groups:
            expected["teacher"] = groups["teacher"]
        obs, _ = env.reset()
        actions = torch.zeros(
            GPU_ENVS, create_action_layout(env.unwrapped.profile).total_dim, device="cuda:0"
        )
        objective = None
        for step in range(GPU_STEPS + 1):
            assert {role: list(channels) for role, channels in obs.items()} == expected, (
                step,
                list(obs),
            )
            for role, channels in obs.items():
                for name, value in channels.items():
                    assert tuple(value.shape[1:]) == tuple(info.obs_space_shapes[name]), (
                        step,
                        role,
                        name,
                    )
                    assert torch.isfinite(value.float()).all(), (step, role, name)
            if step < GPU_STEPS:
                obs, _, _, _, extras = env.step(actions)
                objective = extras["true_objective"]
                assert objective.shape == (GPU_ENVS,) and torch.isfinite(objective).all(), (
                    step,
                    objective,
                )
        widths = {role: _width(channels) for role, channels in obs.items()}
        assert (info.obs_dim, info.critic_obs_dim) == (widths["policy"], widths.get("critic", 0)), (
            info.obs_dim,
            info.critic_obs_dim,
            widths,
        )
        print(
            f"{GPU_PROBE_OK} {stem}: {task} with {sorted(env_args)}; {GPU_STEPS} steps after one "
            f"reset; roles {', '.join(f'{role} {len(obs[role])} channels / {width}' for role, width in widths.items())} "
            f"= the yaml's obs_groups (EnvInfo obs {info.obs_dim}, states {info.critic_obs_dim}); "
            f"true_objective finite, last mean {objective.mean().item():.4g}",
            flush=True,
        )
    except BaseException:
        # Kit's close can exit successfully, masking a probe exception.
        traceback.print_exc()
        os._exit(1)
    else:
        env.close()
        app.close()
