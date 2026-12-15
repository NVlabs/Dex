"""Save effective dex-rl environment settings and replay the deployment artifact."""

from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from dex_rl.config import TrainingRunConfig
from dex_rl.utils.checkpoint import load_run_config_for_resume
from dex_rl.utils.dex_rl_cfg import merge_task_overrides, task_override_tokens
from neural_blocks.utils.yaml_load import load_yaml

from dextrah.deployment.artifacts import (
    ENV_HYDRA_ARGS_FILE,
    _read_hydra_args,
)
from dextrah.envs.program_env_cfg import ProgramEnvCfg
from dextrah.program import deploy as program_deploy
from dextrah.training.asset_pins import record_asset_pins_in_wandb
from dextrah.training.dex_rl_simulation import resolve_env_cfg


@pytest.mark.parametrize("source", ["resume", "experiment"])
@pytest.mark.parametrize("physics", ["physx", "newton_mjwarp"])
@pytest.mark.parametrize("cli_renderer", [None, "isaacsim_rtx"])
def test_metadata_callback_saves_effective_environment_for_deployment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    source: str,
    physics: str,
    cli_renderer: str | None,
) -> None:
    pytest.importorskip("isaaclab_tasks")
    from isaaclab_tasks.utils.hydra import resolve_task_config

    from dextrah.envs import register_task

    task = "Dextrah-KukaAllegro-Pose-Lift-Distill-Program"
    register_task(task)
    record = {
        "algorithm": "ppo",
        "task": task,
        "num_envs": 2,
        "device": "cpu",
        "task_overrides": [f"physics={physics}", "renderer=newton_renderer"],
        "env": {
            "episode_length_s": 12.5,
            "cameras.left.img_width": 256,
            "seed": 42,
            "cameras.left.depth_clip_far": float("inf"),
            "objects.dir": "object,set=variant",
        },
    }
    cli_tokens = ["env.episode_length_s=7.5"]
    if cli_renderer is not None:
        cli_tokens.append(f"renderer={cli_renderer}")
    cli_selectors = task_override_tokens({}, cli_tokens)
    if source == "resume":
        checkpoint = tmp_path / "original" / "nn" / "latest.pth"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.touch()
        config_dir = checkpoint.parent.parent / "configs"
        config_dir.mkdir()
        (config_dir / "dex_rl_exp.yaml").write_text(yaml.safe_dump(record))
        exp = TrainingRunConfig(
            algorithm="ppo", task=task, num_envs=2, device="cpu", task_overrides=cli_selectors
        )
        exp.adopt_recorded(load_run_config_for_resume(str(checkpoint)))
    else:
        experiment = tmp_path / "experiment.yaml"
        experiment.write_text(yaml.safe_dump(record))
        exp = TrainingRunConfig.from_yaml_dict(load_yaml(str(experiment)))
        exp.task_overrides = merge_task_overrides(exp.task_overrides, cli_selectors)

    # These are recorded launch overrides; the selected agent authors no env keys.
    effective = resolve_env_cfg(exp, cli_tokens, authored_env_keys=[])
    expected_physics = effective.sim.physics.to_dict()
    expected_renderer = effective.renderer_cfg.to_dict()
    assert effective.cameras["left"].img_width == 256
    assert effective.episode_length_s == 7.5

    # Execute the real metadata callback; only topology/snapshot exports are
    # stubbed, since they require a constructed environment rather than its cfg.
    entrypoint = Path(__file__).resolve().parents[1] / "scripts/rl/train.py"
    tree = ast.parse(entrypoint.read_text())
    factory = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_make_save_deployment_artifacts"
    )
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, factory], type_ignores=[]))
    namespace = {
        "os": os,
        "_env_hydra_args": cli_tokens,
        "save_config_sections": lambda *_args: [],
        "record_asset_pins_in_wandb": record_asset_pins_in_wandb,
        "ENV_HYDRA_ARGS_FILE": ENV_HYDRA_ARGS_FILE,
    }
    exec(compile(module, str(entrypoint), "exec"), namespace)
    monkeypatch.setattr(program_deploy, "declared_plan", lambda *_args: None)
    # The host dispatches on the cfg's type, so the stand-in is a ProgramEnvCfg.
    env = SimpleNamespace(
        unwrapped=SimpleNamespace(
            program=object(),
            cfg=Mock(spec=ProgramEnvCfg, sim_dt=effective.sim.dt, decimation=effective.decimation),
        )
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    uploads = []
    logger = Mock()
    logger.save_file.side_effect = lambda path: uploads.append((path, sorted(os.listdir(run_dir))))
    callback = namespace["_make_save_deployment_artifacts"](env, exp, {}, None, None, {})
    callback(str(run_dir), logger)

    saved_path = run_dir / ENV_HYDRA_ARGS_FILE
    saved = _read_hydra_args(str(saved_path))
    rebuilt, _ = resolve_task_config(task, None, overrides=saved)
    assert rebuilt.sim.physics.to_dict() == expected_physics
    assert rebuilt.renderer_cfg.to_dict() == expected_renderer
    assert rebuilt.cameras["left"].img_width == 256
    assert rebuilt.seed == 42
    assert rebuilt.episode_length_s == 7.5
    assert rebuilt.cameras["left"].depth_clip_far == float("inf")
    assert rebuilt.objects.dir == "object,set=variant"
    manifest_path = run_dir / "deployment_manifest.yaml"
    assert manifest_path.is_file()
    # NO_DEPLOY: the two files, both written before either uploads
    written = sorted([ENV_HYDRA_ARGS_FILE, "deployment_manifest.yaml"])
    assert uploads == [(str(saved_path), written), (str(manifest_path), written)]
    assert f"[deploy] Saved: {saved_path} ({len(saved)} args)" in capsys.readouterr().out
