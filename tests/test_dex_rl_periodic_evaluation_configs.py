from pathlib import Path

import pytest
from dex_rl.config import (
    EvaluationConfig,
    EvaluationObservationVideoConfig,
    EvaluationVideoConfig,
    EvaluationViewportVideoConfig,
    TrainingRunConfig,
)
from dex_rl.utils.dex_rl_cfg import apply_dex_rl_overrides
from neural_blocks.utils.yaml_load import load_yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
ACTIVE_DEX_RL_CONFIGS = {
    "src/dextrah/envs/kuka_allegro/lift/agents/dex_rl_dagger_cfg.yaml": 30000,
    "src/dextrah/envs/kuka_allegro/lift/agents/dex_rl_dagger_state_cfg.yaml": 30000,
    "src/dextrah/envs/kuka_allegro/lift/agents/dex_rl_ppo_cfg.yaml": 30000,
    "src/dextrah/envs/rizon_sharpa/lift/agents/dex_rl_dagger_cfg.yaml": 30000,
    "src/dextrah/envs/rizon_sharpa/lift/agents/dex_rl_dagger_left_wrist_cfg.yaml": 30000,
    "src/dextrah/envs/rizon_sharpa/lift/agents/dex_rl_ppo_cfg.yaml": 30000,
}


@pytest.mark.parametrize("relative_path, expected_num_updates", ACTIVE_DEX_RL_CONFIGS.items())
def test_active_dex_rl_configs_inherit_periodic_evaluation_defaults(
    relative_path: str,
    expected_num_updates: int,
) -> None:
    cfg = load_yaml(REPO_ROOT / relative_path)
    assert "num_updates" not in cfg
    assert cfg["algo_cfg"]["num_updates"] == expected_num_updates
    run = TrainingRunConfig.from_dex_rl_cfg(
        cfg,
        task_id="test-task",
        algorithm=cfg["algorithm"],
        num_envs=2,
        device="cpu",
    )

    assert run.num_updates == expected_num_updates
    assert run.evaluation == EvaluationConfig()


def test_periodic_evaluation_schedule_accepts_recipe_style_overrides() -> None:
    path = REPO_ROOT / "src/dextrah/envs/kuka_allegro/lift/agents/dex_rl_ppo_cfg.yaml"
    cfg = load_yaml(path)

    apply_dex_rl_overrides(
        cfg,
        [
            "evaluation.enabled=true",
            "evaluation.frequency_episodes=4",
            "evaluation.duration_episodes=0.5",
            "evaluation.early_episodes=[0.1, 1]",
            "evaluation.video.enabled=true",
            "evaluation.video.type=viewport",
            "evaluation.video.num_timesteps_to_record=120",
            "evaluation.video.viewport.resolution=[640, 360]",
            "evaluation.video.viewport.origin_type=env",
            "evaluation.video.viewport.env_index=1",
        ],
    )
    run = TrainingRunConfig.from_dex_rl_cfg(
        cfg,
        task_id="test-task",
        algorithm="ppo",
        num_envs=2,
        device="cpu",
    )

    assert run.evaluation == EvaluationConfig(
        enabled=True,
        frequency_episodes=4,
        duration_episodes=0.5,
        early_episodes=[0.1, 1],
        video=EvaluationVideoConfig(
            enabled=True,
            type="viewport",
            num_timesteps_to_record=120,
            observations=EvaluationObservationVideoConfig(),
            viewport=EvaluationViewportVideoConfig(
                resolution=(640, 360),
                origin_type="env",
                env_index=1,
            ),
        ),
    )
