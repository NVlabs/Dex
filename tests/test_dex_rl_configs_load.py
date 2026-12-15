"""Every committed dex_rl agent config must load through dex-rl's run config.

dex-rl validates its config schema at load time (for example it raises on a
top-level ``num_updates``, which moved into ``algo_cfg``); a config that only
fails at run startup costs a cluster job. The glob catches new configs
without a hand-maintained list.
"""

from pathlib import Path

import pytest
from dex_rl.config import TrainingRunConfig
from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg
from neural_blocks.utils.yaml_load import load_yaml

from dextrah.training.launch import load_recipe, render_hydra_args

REPO_ROOT = Path(__file__).resolve().parents[1]
DEX_RL_CONFIGS = sorted(
    path.relative_to(REPO_ROOT)
    for path in (REPO_ROOT / "src" / "dextrah" / "envs").glob("**/agents/dex_rl_*_cfg.yaml")
)


def test_glob_finds_the_committed_configs() -> None:
    assert len(DEX_RL_CONFIGS) >= 10, DEX_RL_CONFIGS


@pytest.mark.parametrize("relative_path", DEX_RL_CONFIGS, ids=str)
def test_dex_rl_config_loads(relative_path: Path) -> None:
    cfg = load_yaml(REPO_ROOT / relative_path)
    run = TrainingRunConfig.from_dex_rl_cfg(
        cfg,
        task_id="test-task",
        algorithm=cfg["algorithm"],
        num_envs=2,
        device="cpu",
    )
    assert run.algorithm == cfg["algorithm"]


# Every yaml under an agents/ directory: included fragments and the
# ``dex_rl_ppo_cfg_*.yaml`` variants the glob above does not reach.
AGENT_YAMLS = sorted(
    path.relative_to(REPO_ROOT)
    for path in (REPO_ROOT / "src" / "dextrah" / "envs").glob("**/agents/**/*.yaml")
)


def _linear_lr_schedulers(node: object, path: str = "") -> list[tuple[str, dict]]:
    """Every ``LinearLRScheduler`` block in the config, with its dotted location."""
    blocks = []
    if isinstance(node, dict):
        for key, value in node.items():
            location = f"{path}.{key}" if path else key
            if (
                key == "lr_scheduler"
                and isinstance(value, dict)
                and value["type"].rsplit(".", 1)[-1] == "LinearLRScheduler"
            ):
                blocks.append((location, value))
            blocks.extend(_linear_lr_schedulers(value, location))
    return blocks


def test_agent_yamls_declare_linear_lr_schedules() -> None:
    declaring = [p for p in AGENT_YAMLS if _linear_lr_schedulers(load_yaml(REPO_ROOT / p))]
    assert len(declaring) >= 5, declaring


@pytest.mark.parametrize("relative_path", AGENT_YAMLS, ids=str)
def test_linear_lr_schedules_take_their_horizon_from_the_budget(relative_path: Path) -> None:
    """No ``LinearLRScheduler`` block restates ``num_updates``.

    dex-rl fills the horizon from ``algo_cfg.num_updates`` of the final, resolved
    config, so a bounded run (a nightly's ``algo_cfg.num_updates=2500``) anneals
    over its own budget, as the critic and the rl_games twins do. A horizon in
    the block would pin that run to the full training's ramp. A fragment shared
    by several includers resolves against each includer's own budget.
    """
    cfg = load_yaml(REPO_ROOT / relative_path)
    for location, block in _linear_lr_schedulers(cfg):
        assert "num_updates" not in block, location


@pytest.mark.parametrize(
    ("recipe_path", "task"),
    [
        (
            "configs/train/lift/kuka_allegro_lift_distill_stereo.yaml",
            "Dextrah-KukaAllegro-Pose-Lift-Distill-Program",
        ),
    ],
)
def test_action_chunk_overrides_load_on_the_stereo_recipe(recipe_path: str, task: str) -> None:
    recipe = load_recipe(str(REPO_ROOT / recipe_path))
    assert recipe.cli_args["task"] == task
    overrides = {
        **recipe.hydra_args,
        "policy.graph.action_head.action_chunk_size": 4,
        "rollout_horizon": 12,
        "algo_cfg.seq_length": 12,
    }
    cfg = load_dex_rl_cfg(
        config_path=str(REPO_ROOT / str(recipe.cli_args["config_path"])),
        algorithm=str(recipe.cli_args["algorithm"]),
        extra_args=render_hydra_args(overrides),
    )
    run = TrainingRunConfig.from_dex_rl_cfg(
        cfg,
        task_id=str(recipe.cli_args["task"]),
        algorithm=str(recipe.cli_args["algorithm"]),
        num_envs=int(recipe.cli_args["num_envs"]),
        device="cpu",
    )
    assert run.policy["graph"]["action_head"]["action_chunk_size"] == 4
    assert run.rollout_horizon == 12
    assert run.algo_cfg["seq_length"] == 12
