"""Exercise the entrypoint's native and supervised PBT resume paths without Isaac."""

import ast
import copy
import os
from argparse import Namespace
from pathlib import Path
from types import CodeType, SimpleNamespace

import pytest
import torch
import yaml
from dex_rl.config import TrainingRunConfig
from dex_rl.utils.checkpoint import build_checkpoint_state, resolve_checkpoint

from dextrah.deployment.checkpoint_metadata import CheckpointMetadata, sidecar_path
from dextrah.training import dex_rl_simulation
from dextrah.training.pbt.population import _config_fingerprint
from tests.program.adr_env_fake import CPUProgramEnv
from tests.test_pbt_population import _observer


def _adr_resume_code() -> CodeType:
    path = Path(__file__).resolve().parents[1] / "scripts/rl/train.py"
    tree = ast.parse(path.read_text())
    main = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    statements = [
        next(
            node
            for node in main.body
            if isinstance(node, ast.If)
            and any(
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Name)
                and child.func.id == "restore_adr_state_from_checkpoint"
                for child in ast.walk(node)
            )
        )
    ]
    return compile(ast.Module(body=statements, type_ignores=[]), str(path), "exec")


def _prepare_config(
    exp: TrainingRunConfig, checkpoint: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("dex_rl.utils.launch.register_task", lambda *args: None)
    monkeypatch.setattr("dex_rl.utils.launch.configure_training_cameras", lambda *args: {})
    monkeypatch.setattr(TrainingRunConfig, "from_args", lambda *args: exp)
    cfg = SimpleNamespace(seed=0, robot=SimpleNamespace(joint_ordering="default", other=0))
    monkeypatch.setattr("dex_rl.utils.env.parse_isaac_env_cfg", lambda *args, **kwargs: cfg)
    monkeypatch.setattr(
        dex_rl_simulation, "finalize_training_env_cfg", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(dex_rl_simulation, "authored_agent_cfg", lambda args: {})
    # register_task is stubbed, so the external task declares no store tree.
    monkeypatch.setattr("dextrah.assets.trees.task_trees", lambda task_id: {})
    args = Namespace(
        task=exp.task, task_module="external", device=exp.device, resume=str(checkpoint)
    )
    runtime = SimpleNamespace(prepare=lambda *args: None, launch=lambda *args: None)
    dex_rl_simulation.prepare_training_environment(
        args, [], [], runtime, rank_offset=0, asset_roots={}
    )


def _namespace(exp: TrainingRunConfig, checkpoint: Path, env: object) -> dict[str, object]:
    dist_ctx = SimpleNamespace(world_size=1, global_rank=0, is_rank0=True)
    pbt_enabled = bool(exp.pbt and exp.pbt.get("enabled", False))
    resumed_checkpoint = (
        None if pbt_enabled else resolve_checkpoint(str(checkpoint), dist_ctx=dist_ctx)
    )
    return {
        "exp": exp,
        "args_cli": SimpleNamespace(resume=str(checkpoint), allow_missing_adr_state=False),
        "dist_ctx": dist_ctx,
        "env": SimpleNamespace(unwrapped=env),
        "resumed_checkpoint": resumed_checkpoint,
        "pbt_enabled": pbt_enabled,
        "os": os,
    }


def _exp(pbt: dict | None) -> TrainingRunConfig:
    return TrainingRunConfig(
        algorithm="ppo",
        task="Task",
        num_envs=1,
        algo_cfg={"gamma": 0.95},
        pbt=pbt,
        experiment_name="recipient",
        task_overrides=["renderer=newton_renderer"],
        env={"robot": {"other": 2}},
    )


@pytest.mark.parametrize("has_native_snapshot", [False, True])
def test_pbt_resume_preserves_launcher_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    has_native_snapshot: bool,
) -> None:
    exp = _exp({"enabled": True})
    before = copy.deepcopy(exp.to_dict())
    mutation = {"algo_cfg.gamma": "mutate_discount"}
    fingerprint = _config_fingerprint(before, mutation)
    pin = tmp_path / "policy_0" / "restart_checkpoints" / "restart_pin.pth"
    pin.parent.mkdir(parents=True)
    torch.save({"update": 5}, pin)
    if has_native_snapshot:
        config_dir = pin.parent.parent / "configs"
        config_dir.mkdir()
        (config_dir / "dex_rl_exp.yaml").write_text(
            yaml.safe_dump(
                {
                    "algo_cfg": {"gamma": 0.99},
                    "experiment_name": "donor",
                    "task_overrides": ["physics=physx"],
                    "env": {"robot": {"joint_ordering": "physx"}},
                }
            )
        )

    _prepare_config(exp, pin, monkeypatch)

    assert exp.to_dict() == before
    assert exp.algo_cfg["gamma"] == 0.95
    assert exp.experiment_name == "recipient"
    assert _config_fingerprint(exp.to_dict(), mutation) == fingerprint


def test_pbt_pin_restores_embedded_adr_without_sidecar(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    observer, env, algo, _ = _observer(monkeypatch, tmp_path)
    observer.start("unused")
    try:
        env.set_adr_state({"adr_level": 35})
        pin = observer.population.pin_state(
            build_checkpoint_state(
                algo,
                5,
                extra_state=observer.checkpoint_extra_state(),
            )
        )
        assert not Path(sidecar_path(str(pin))).exists()
        env.set_adr_state({"adr_level": 0})

        namespace = _namespace(_exp({"enabled": True}), pin, env)
        _prepare_config(namespace["exp"], pin, monkeypatch)
        exec(_adr_resume_code(), namespace)
        assert env.get_adr_state() == {"adr_level": 0}
        state = torch.load(pin, weights_only=True)
        observer.restore_checkpoint_extra_state(state["extra_state"])

        assert env.get_adr_state() == {"adr_level": 35}
        state["extra_state"]["pbt"]["config_fingerprint"] = "incompatible"
        with pytest.raises(ValueError, match="incompatible with this resolved run"):
            observer.restore_checkpoint_extra_state(state["extra_state"])
    finally:
        observer.close()


@pytest.mark.parametrize("pbt", [None, {"enabled": False}])
def test_native_resume_keeps_recorded_config_and_sidecar_restore(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    pbt: dict | None,
) -> None:
    checkpoint = tmp_path / "nn" / "last_run_ep_5_rew_1.0000.pth"
    checkpoint.parent.mkdir()
    torch.save({"update": 5}, checkpoint)
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    (config_dir / "dex_rl_exp.yaml").write_text(
        yaml.safe_dump(
            {
                "task_overrides": ["physics=physx", "renderer=isaacsim_rtx"],
                "env": {"robot": {"joint_ordering": "physx", "other": 1}},
            }
        )
    )
    CheckpointMetadata(adr_level=7.0).save(sidecar_path(str(checkpoint)))
    env = CPUProgramEnv()
    exp = _exp(pbt)
    namespace = _namespace(exp, checkpoint, env)

    _prepare_config(exp, checkpoint, monkeypatch)
    exec(_adr_resume_code(), namespace)

    assert exp.task_overrides == ["physics=physx", "renderer=newton_renderer"]
    assert exp.env == {"robot.joint_ordering": "physx", "robot.other": 2}
    assert exp.algo_cfg["gamma"] == 0.95
    assert env.stepper.num_increments() == 7


@pytest.mark.parametrize(
    "phase,expected,message",
    [
        ("config", RuntimeError, "no recorded run config"),
        ("adr", FileNotFoundError, "no checkpoint-metadata sidecar"),
    ],
)
def test_native_resume_still_rejects_missing_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    phase: str,
    expected: type[Exception],
    message: str,
) -> None:
    checkpoint = tmp_path / "nn" / "last_run_ep_5_rew_1.0000.pth"
    checkpoint.parent.mkdir()
    torch.save({"update": 5}, checkpoint)
    namespace = _namespace(_exp(None), checkpoint, CPUProgramEnv())
    with pytest.raises(expected, match=message):
        if phase == "config":
            _prepare_config(namespace["exp"], checkpoint, monkeypatch)
        else:
            exec(_adr_resume_code(), namespace)
