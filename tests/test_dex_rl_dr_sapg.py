"""Launcher resume argument passthrough for single and distributed runs."""

import pytest

from dextrah.training.launch import build_command, load_recipe


@pytest.mark.parametrize("arguments", [["--resume=parent.pth"], ["--resume", "parent.pth"]])
def test_native_distributed_resume_is_allowed_by_recipe_topology(
    arguments: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    recipe = load_recipe("configs/train/lift/rizon_sharpa_lift_teacher.yaml")
    command = build_command(recipe, num_gpus=16, passthrough=arguments)
    assert all(argument in command for argument in arguments)


@pytest.mark.parametrize("ranks,overrides", [(1, []), (16, ["--algorithm=ppo"])])
def test_native_resume_gate_respects_single_rank_and_effective_algorithm(
    ranks: int,
    overrides: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    recipe = load_recipe("configs/train/lift/rizon_sharpa_lift_teacher.yaml")
    command = build_command(recipe, num_gpus=ranks, passthrough=["--resume=parent.pth", *overrides])
    assert "--resume=parent.pth" in command
