"""Pin shared PPO / SAC / TD3 settings between lift teachers and their RND twins.

The standalone yamls duplicate their parents; a parent retune must update its twin.
PPO also declares an inactive bounds-loss mode difference, valid only while both
coefficients are zero. Every other leaf outside exploration must match.
"""

from pathlib import Path

import dex_rl  # noqa: F401 — registers the dexrl: include scheme
import pytest
from neural_blocks.utils.yaml_load import load_yaml

AGENTS = Path(__file__).resolve().parents[1] / "src/dextrah/envs/kuka_allegro/lift/agents"
TWINS = [
    ("dex_rl_ppo_cfg.yaml", "dex_rl_ppo_rnd_cfg.yaml"),
    ("dex_rl_sac_cfg.yaml", "dex_rl_sac_rnd_cfg.yaml"),
    ("dex_rl_td3_cfg.yaml", "dex_rl_td3_rnd_cfg.yaml"),
]


def _leaves(d: dict[str, object], prefix: str = "") -> dict[str, object]:
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_leaves(v, key))
        else:
            out[key] = v
    return out


@pytest.mark.parametrize("parent, twin", TWINS)
def test_an_rnd_twin_matches_its_parent_outside_declared_differences(
    parent: str, twin: str
) -> None:
    p = load_yaml(AGENTS / parent)
    t = load_yaml(AGENTS / twin)
    assert "env" not in p and "exploration" not in p["algo_cfg"], (
        f"{parent} is the shaped recipe without RND"
    )
    assert t["algo_cfg"].pop("exploration")["weight"] == 1.0, (
        f"{twin} ships the screened weight (its header)"
    )
    if parent == "dex_rl_ppo_cfg.yaml":
        assert p["algo_cfg"]["bounds_loss_coef"] == t["algo_cfg"]["bounds_loss_coef"] == 0.0
        assert p["algo_cfg"].pop("bound_loss_type") == "none"
        assert t["algo_cfg"].pop("bound_loss_type") == "regularisation"
    p_leaves, t_leaves = _leaves(p), _leaves(t)
    drift = sorted(
        k
        for k in set(p_leaves) | set(t_leaves)
        if p_leaves.get(k, "<absent>") != t_leaves.get(k, "<absent>")
    )
    assert not drift, (
        f"{twin} drifted from {parent} at {drift}: retune the twin with its parent, or amend its header"
    )
