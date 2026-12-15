"""No committed dex_rl critic declares a KL-adaptive learning-rate scheduler.

dex-rl's critic refuses ``AdaptiveLRScheduler`` at construction: its step takes
the policy KL, which the critic never has, so a declared adaptive schedule would
never run. A critic block names a per-update scheduler or ``null`` (constant lr).
The glob catches new configs without a hand-maintained list; critic blocks pulled
in through ``_include`` are checked through the resolved config.
"""

from pathlib import Path

import dex_rl  # noqa: F401 — registers the dexrl: include scheme
from neural_blocks.utils.yaml_load import load_yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEX_RL_CONFIGS = sorted(
    (REPO_ROOT / "src" / "dextrah" / "envs").glob("**/agents/dex_rl_*_cfg.yaml")
)


def _is_kl_adaptive(scheduler: dict) -> bool:
    return scheduler["type"].rsplit(".", 1)[-1] == "AdaptiveLRScheduler"


def test_no_critic_declares_a_kl_adaptive_lr_scheduler() -> None:
    critics = 0
    offenders = []
    for path in DEX_RL_CONFIGS:
        cfg = load_yaml(path)
        if "critic" not in cfg:
            continue
        critics += 1
        critic = cfg["critic"]
        if "lr_scheduler" not in critic or critic["lr_scheduler"] is None:
            continue  # constant lr
        if _is_kl_adaptive(critic["lr_scheduler"]):
            offenders.append(str(path.relative_to(REPO_ROOT)))
    assert critics >= 4, "the glob no longer reaches the critic configs"
    assert offenders == []
