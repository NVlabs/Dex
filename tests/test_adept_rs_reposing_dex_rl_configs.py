"""CPU-only contracts for the Rizon-Sharpa reposing dex-rl configs."""

import shutil
from pathlib import Path

import dex_rl  # noqa: F401 - registers the dexrl: include scheme
from dex_rl.utils.dex_rl_cfg import apply_dex_rl_overrides
from neural_blocks.utils.yaml_load import load_yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_CFG = (
    REPO_ROOT
    / "src/dextrah/envs/rizon_sharpa/cspace_reposing/agents/dex_rl_cspace_reposing_ppo_cfg.yaml"
)
PBT_CFG = (
    REPO_ROOT / "src/dextrah/envs/rizon_sharpa/cspace_reposing/agents/dex_rl_reposing_pbt_cfg.yaml"
)


def test_pbt_contract_uses_external_objective_and_ppo_only_mutations() -> None:
    pbt = load_yaml(PBT_CFG)["pbt"]

    assert pbt["enabled"] is False
    assert pbt["backend"] == "filesystem"
    assert pbt["policy_idx"] == "???"
    assert pbt["population_id"] == "???"
    assert pbt["workspace"] == "???"
    assert pbt["num_policies"] == "???"
    assert pbt["objective_key"] == "true_objective"
    assert "objective_window" not in pbt
    assert pbt["start_after"] == 200_000_000
    assert pbt["interval_steps"] == 200_000_000
    assert pbt["min_best_objective"] == 0.05
    assert pbt["replace_fraction"] == 0.4
    assert pbt["replace_threshold_frac_std"] == 1.0
    assert pbt["replace_threshold_frac_absolute"] == 0.1
    assert pbt["mutation_rate"] == 0.25
    assert pbt["change_min"] == 1.1
    assert pbt["change_max"] == 2.0
    assert pbt["mutation"] == {
        "algo_cfg.optimizer.lr": "mutate_float",
        "algo_cfg.max_grad_norm": "mutate_float",
        "algo_cfg.entropy_coef": "mutate_float",
        "algo_cfg.value_coef": "mutate_float",
        "algo_cfg.bounds_loss_coef": "mutate_float",
        "algo_cfg.lr_scheduler.kl_threshold": "mutate_float",
        "algo_cfg.clip_eps": "mutate_eps_clip",
        "algo_cfg.num_epochs": "mutate_mini_epochs",
        "algo_cfg.gamma": "mutate_discount",
        "algo_cfg.lam": "mutate_discount",
    }
    assert all(path.startswith("algo_cfg.") for path in pbt["mutation"])


def test_shared_ppo_edits_reach_base_and_pbt(tmp_path: Path) -> None:
    agents = shutil.copytree(BASE_CFG.parent, tmp_path / "agents")
    shared_path = agents / "dex_rl_cspace_reposing_ppo_defaults.yaml"
    shared_path.write_text(shared_path.read_text().replace("value_coef: 2.0", "value_coef: 3.0"))

    base = load_yaml(agents / BASE_CFG.name)
    variant = load_yaml(agents / PBT_CFG.name)
    assert base["algo_cfg"]["value_coef"] == 3.0
    assert variant["algo_cfg"] == base["algo_cfg"]


def test_dex_rl_override_parser_applies_the_restart_serial() -> None:
    cfg = load_yaml(PBT_CFG)

    apply_dex_rl_overrides(cfg, ["pbt.restart_serial=7"])

    assert cfg["pbt"]["restart_serial"] == 7
