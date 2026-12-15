"""Ordinary PBT submissions keep policy and rank RNG seeds disjoint."""

import shlex
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from dextrah.training import launch

RECIPE = "configs/train/cspace_reposing/rizon_sharpa_reposing_pretrain_pbt.yaml"


def invoke(
    tmp_path: Path,
    extra: list[str],
    passthrough: list[str] | None = None,
    *,
    population: int = 24,
    seed: int = 4001,
):
    recipe = yaml.safe_load(Path(RECIPE).read_text())
    recipe["seed"] = seed
    recipe["hydra_args"]["pbt.num_policies"] = population
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe))
    captured = []

    def submit(submission, *, dry_run):
        captured.extend(shlex.split(job.command) for job in submission.jobs)
        return 0

    with (
        patch("dextrah.training.launch.submit_to_osmo", side_effect=submit),
        # This test is about seeds, not the store's published versions.
    ):
        status = launch.main(
            [
                "--recipe_yaml",
                str(recipe_path),
                "--profile",
                "configs/osmo/dex.toml",
                "--pool",
                "my-other-pool",
                "--workflow_name",
                "rs-new-test",
                "--num_gpus",
                "4",
                "--pbt",
                "--pbt_root",
                "/shared/rs-new-test",
                *extra,
                "--",
                "--wandb_project=test",
                *(passthrough or []),
            ]
        )
    return status, captured


@pytest.mark.parametrize("population,base", [(16, 2001), (6, 3001), (8, 3501), (24, 4001)])
@pytest.mark.parametrize("gpus", [4, 8])
def test_pbt_policy_and_rank_seeds_do_not_overlap(tmp_path, population, base, gpus):
    status, calls = invoke(tmp_path, ["--num_gpus", str(gpus)], population=population, seed=base)
    assert status == 0
    assert len(calls) == population
    commands = [argv[argv.index("--") + 1 :] for argv in calls]
    seeds = [
        int([arg for arg in cmd if arg.startswith("--seed=")][-1].split("=")[1]) for cmd in commands
    ]
    assert seeds == [base + i * gpus for i in range(len(commands))]
    rank_seeds = [seed + rank for seed in seeds for rank in range(gpus)]
    assert len(set(rank_seeds)) == len(rank_seeds)


@pytest.mark.parametrize("seed_args", [["--seed=90"], ["--seed", "90"]])
def test_pbt_seed_override_is_population_base(tmp_path, seed_args):
    status, calls = invoke(tmp_path, [], seed_args)
    assert status == 0
    command = calls[7]
    assert "--seed=118" in command


def test_selected_policy_keeps_its_rank_seed_block(tmp_path):
    status, calls = invoke(tmp_path, ["--pbt_policy_idx", "7"])
    assert status == 0 and len(calls) == 1
    assert "--seed=4029" in calls[0]
    assert "pbt.policy_idx=7" in calls[0]
