"""Recipe selector defaults must yield to explicit overrides before native parsing."""

from pathlib import Path

import pytest
from isaaclab_tasks.utils.hydra import resolve_task_config

from dextrah.deployment.artifacts import is_env_hydra_arg
from dextrah.envs import register_task
from dextrah.physics.backend import physics_backend
from dextrah.training.launch import Recipe, Stage, build_command

TASK = "Dextrah-KukaAllegro-Pose-Lift-Program"


def test_recipe_selectors_yield_to_trailing_cli_before_native_resolution() -> None:
    recipe = Recipe(
        path=Path("/tmp/selector-recipe.yaml"),
        mounts=[],
        stages=[
            Stage(
                name=None,
                cli_args={"task": TASK},
                hydra_args={
                    "physics": "physx",
                    "renderer": "isaacsim_rtx",
                    "env.scene.num_envs": 2,
                },
                assets={},
            )
        ],
    )
    command = build_command(
        recipe,
        num_gpus=1,
        passthrough=["physics=newton_mjwarp", "renderer=ovrtx", "env.scene.num_envs=6"],
    )
    register_task(TASK)
    cfg, _ = resolve_task_config(TASK, None, overrides=[t for t in command if is_env_hydra_arg(t)])
    assert physics_backend(cfg.sim.physics).value == "newton"
    assert cfg.renderer_cfg.renderer_type == "ovrtx"
    assert cfg.scene.num_envs == 6


def test_recipe_preserves_conflicting_cli_selectors_for_native_validation() -> None:
    recipe = Recipe(
        path=Path("/tmp/selector-recipe.yaml"),
        mounts=[],
        stages=[
            Stage(name=None, cli_args={"task": TASK}, hydra_args={"physics": "physx"}, assets={})
        ],
    )
    command = build_command(
        recipe, num_gpus=1, passthrough=["physics=physx", "physics=newton_mjwarp"]
    )
    register_task(TASK)
    with pytest.raises(ValueError, match="Conflicting global presets"):
        resolve_task_config(TASK, None, overrides=[t for t in command if is_env_hydra_arg(t)])
