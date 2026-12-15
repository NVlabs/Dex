"""The lift agent yamls keep dex-rl's raw observation clip of 5 through train and saved-policy
boundaries."""

from pathlib import Path

import pytest
from dex_rl.config import TrainingRunConfig
from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg
from dex_rl.utils.policy_player import _clip_values


@pytest.mark.parametrize(
    "relative,algorithm",
    [
        ("src/dextrah/envs/kuka_allegro/lift/agents/dex_rl_ppo_cfg.yaml", "ppo"),
        ("src/dextrah/envs/rizon_sharpa/lift/agents/dex_rl_dagger_cfg.yaml", "dagger"),
    ],
)
def test_lift_agent_yaml_keeps_raw_five_clip(relative, algorithm):
    path = Path(__file__).resolve().parents[1] / relative
    cfg = load_dex_rl_cfg(config_path=str(path), algorithm=algorithm)
    assert "clip_observations" not in cfg
    exp = TrainingRunConfig.from_dex_rl_cfg(
        cfg, task_id="test", algorithm=algorithm, num_envs=4, device="cpu"
    )
    assert exp.clip_observations == 5.0
    assert _clip_values(cfg)[1] == _clip_values(exp.to_dict())[1] == 5.0
