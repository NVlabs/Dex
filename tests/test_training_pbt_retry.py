"""A surviving launcher recovers shared PBT progress after a child crash."""

import argparse
import os
import signal
import subprocess
from pathlib import Path

import pytest
import torch
import yaml
from dex_rl.utils.dex_rl_cfg import apply_dex_rl_overrides
from dex_rl.utils.launch import add_logger_args
from dex_rl.utils.logger import WandbConfig
from pytest import MonkeyPatch

from dextrah.training import launch
from dextrah.training.errors import RecipeError
from dextrah.training.pbt.restart_supervisor import pbt_restart_progress


def test_restart_request_requires_its_lineage_serial() -> None:
    request = {"pbt_state": {"generation": 1, "population_steps": 80, "training_update": 8}}
    with pytest.raises(RecipeError, match="missing pbt_state.restart_serial"):
        pbt_restart_progress(request)


def _command(workspace: Path) -> list[str]:
    return [
        "train",
        "pbt.policy_idx=0",
        "pbt.population_id=retry-population",
        f"pbt.workspace={workspace}",
        "algo_cfg.gamma=0.99",
    ]


def _wandb_config(cmd: list[str]) -> WandbConfig:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    add_logger_args(parser)
    args, _ = parser.parse_known_args(cmd)
    return WandbConfig.from_args(args)


def _write_checkpoint(path: Path, marker: str, update: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"marker": marker, "update": update}, path)


def _write_local_checkpoint(
    path: Path,
    marker: str,
    update: int,
    workspace: Path,
    *,
    restart_serial: int | None = None,
    identity_overrides: dict[str, object] | None = None,
) -> None:
    _write_checkpoint(path, marker, update)
    config_dir = path.parent.parent / "configs"
    config_dir.mkdir(exist_ok=True)
    pbt = {
        "enabled": True,
        "population_id": "retry-population",
        "policy_idx": 0,
        "workspace": str(workspace),
        **({"restart_serial": restart_serial} if restart_serial is not None else {}),
        **(identity_overrides or {}),
    }
    (config_dir / "dex_rl_exp.yaml").write_text(yaml.safe_dump({"pbt": pbt}))


def _publish_shared(
    workspace: Path,
    *,
    kind: str,
    restart_serial: int,
    generation: int,
    population_steps: int,
    update: int,
    gamma: float,
    marker: str,
) -> Path:
    policy_dir = workspace / "000"
    if kind == "boundary":
        published_generation = generation + 1
        stem = f"{published_generation:06d}"
        checkpoint_name = f"{stem}.r{restart_serial:06d}.pth" if restart_serial else f"{stem}.pth"
        checkpoint = policy_dir / checkpoint_name
        metadata_path = policy_dir / f"{stem}.yaml"
    elif kind == "periodic":
        checkpoint = policy_dir / "recovery_checkpoints" / f"recovery_{update}.pth"
        metadata_path = policy_dir / "recovery.yaml"
    else:
        raise ValueError(f"Unexpected shared checkpoint kind: {kind}")
    _write_checkpoint(checkpoint, marker, update)
    metadata = {
        "version": 1,
        "policy_idx": 0,
        "population_id": "retry-population",
        "restart_serial": restart_serial,
        "generation": generation,
        "population_steps": population_steps,
        "update": update,
        "objective": 0.4,
        "params": {"algo_cfg.gamma": gamma},
        "checkpoint": str(checkpoint),
        "experiment_name": "recipient",
        "parent_policy_idx": 2 if restart_serial else None,
        "config_fingerprint": "compatible",
        "wandb_run_id": "recipient-run",
    }
    if kind == "boundary":
        metadata["generation"] = published_generation
        metadata["resume_generation"] = generation
    metadata_path.write_text(yaml.safe_dump(metadata))
    return checkpoint


def _request_exploit(workspace: Path, env: dict[str, str]) -> Path:
    checkpoint = workspace / "000" / "restart_checkpoints" / "restart_donor.pth"
    _write_checkpoint(checkpoint, "donor", 8)
    request = {
        "new_params": {"algo_cfg.gamma": 0.995},
        "checkpoint": str(checkpoint),
        "experiment_name": "recipient",
        "wandb_run_id": "recipient-run",
        "pbt_state": {
            "restart_serial": 1,
            "generation": 2,
            "population_steps": 80,
            "parent_policy_idx": 2,
            "exploit_token": "exploit-one",
            "training_update": 8,
        },
    }
    Path(env[launch.PBT_RESTART_FILE_ENV]).write_text(yaml.safe_dump(request))
    return checkpoint


def _assert_shared_resume(
    cmd: list[str],
    workspace: Path,
    *,
    marker: str,
    restart_serial: int,
    generation: int,
    population_steps: int,
    update: int,
    gamma: float,
) -> Path:
    values = dict(arg.split("=", 1) for arg in cmd if "=" in arg)
    assert "--resume" in values, "child retry ignored its shared checkpoint"
    checkpoint = Path(values["--resume"])
    assert checkpoint.parent == workspace / "000" / "restart_checkpoints"
    assert torch.load(checkpoint, weights_only=True) == {"marker": marker, "update": update}
    assert values["algo_cfg.gamma"] == str(gamma)
    assert values["pbt.restart_serial"] == str(restart_serial)
    assert values["pbt.generation"] == str(generation)
    assert values["pbt.population_steps"] == str(population_steps)
    assert values["pbt.training_update"] == str(update)
    assert _wandb_config(cmd).run_id == "recipient-run"
    state = yaml.safe_load((workspace / "000" / "supervisor.yaml").read_text())
    assert state["request"]["checkpoint"] == str(checkpoint)
    assert state["request"]["new_params"] == {"algo_cfg.gamma": gamma}
    return checkpoint


def _configure_launcher(monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(launch, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(launch.time, "time", lambda: 100.0)
    monkeypatch.setattr(launch.time, "sleep", lambda _: None)
    monkeypatch.delenv("DEX_RL_PBT_WANDB_RUN_ID", raising=False)


def _local_checkpoint(root: Path, update: int) -> Path:
    return (
        root / "logs" / "dex_rl" / "recipient" / "nn" / f"last_recipient_ep_{update}_rew_0.0000.pth"
    )


@pytest.mark.parametrize("returncode", [-signal.SIGINT, 128 + signal.SIGINT])
def test_interrupted_child_does_not_retry(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
    returncode: int,
) -> None:
    _configure_launcher(monkeypatch, tmp_path)
    calls = 0

    def run(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        assert calls == 1, "an intentional interrupt must not launch another child"
        return subprocess.CompletedProcess(cmd, returncode)

    monkeypatch.setattr(launch.subprocess, "run", run)
    assert launch.run_training(["train"], retries=2) == 130
    assert calls == 1


@pytest.mark.parametrize("returncode", [-signal.SIGINT, 128 + signal.SIGINT, None])
def test_interrupt_takes_precedence_over_pending_exploit(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
    returncode: int | None,
) -> None:
    workspace = tmp_path / "shared"
    _configure_launcher(monkeypatch, tmp_path)
    calls = 0
    requests: list[Path] = []
    checkpoints: list[Path] = []

    def run(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        assert calls == 1, "an intentional interrupt must not exploit or retry"
        checkpoints.append(_request_exploit(workspace, env))
        requests.append(Path(env[launch.PBT_RESTART_FILE_ENV]))
        if returncode is None:
            raise KeyboardInterrupt
        return subprocess.CompletedProcess(cmd, returncode)

    monkeypatch.setattr(launch.subprocess, "run", run)
    if returncode is None:
        with pytest.raises(KeyboardInterrupt):
            launch.run_training(_command(workspace), retries=2)
    else:
        assert launch.run_training(_command(workspace), retries=2) == 130
    assert calls == 1
    assert requests[0].is_file()
    assert checkpoints[0].is_file()
    assert not (workspace / "000" / "supervisor.yaml").exists()
    assert not (workspace / "000" / "completed.yaml").exists()


@pytest.mark.parametrize("recover_at_startup", [False, True])
@pytest.mark.parametrize(
    "identity_args",
    [
        [],
        ["--wandb_run_id=recipient-run"],
        ["--wandb_run_id", "recipient-run"],
        ["--wandb_run_id=stale", "--wandb_run_id", "recipient-run"],
    ],
)
def test_identity_survives_without_a_checkpoint(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
    recover_at_startup: bool,
    identity_args: list[str],
) -> None:
    workspace = tmp_path / "shared"
    _configure_launcher(monkeypatch, tmp_path)
    monkeypatch.setenv("OSMO_WORKFLOW_ID", "replacement-workflow")
    identity_file = workspace / "000" / "wandb_identity.yaml"

    def save_identity() -> None:
        identity_file.parent.mkdir(parents=True, exist_ok=True)
        identity_file.write_text(
            yaml.safe_dump(
                {
                    "population_id": "retry-population",
                    "policy_idx": 0,
                    "run_id": "recipient-run",
                }
            )
        )

    if recover_at_startup:
        save_identity()
    calls = 0

    def run(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        assert "DEX_RL_PBT_WANDB_RUN_ID" not in env
        if calls == 1 and not recover_at_startup:
            save_identity()
        else:
            assert _wandb_config(cmd).run_id == "recipient-run"
            assert sum(arg.split("=", 1)[0] == "--wandb_run_id" for arg in cmd) == 1
        assert not any(arg.startswith("--resume") for arg in cmd)
        return subprocess.CompletedProcess(cmd, 17)

    monkeypatch.setattr(launch.subprocess, "run", run)
    assert (
        launch.run_training(
            [*_command(workspace), *identity_args],
            retries=2,
        )
        == 17
    )
    assert calls == 3


@pytest.mark.parametrize("identity_args", [[], ["--wandb_run_id=old"], ["--wandb_run_id", "old"]])
def test_restart_passes_recipient_identity_through_logger_cli(
    tmp_path: Path,
    identity_args: list[str],
) -> None:
    workspace = tmp_path / "shared"
    restart_file = tmp_path / "restart.yaml"
    _request_exploit(workspace, {launch.PBT_RESTART_FILE_ENV: str(restart_file)})
    request = yaml.safe_load(restart_file.read_text())
    command = ["train", *identity_args]
    rebuilt = launch.pbt_restart_command(command, request)
    assert _wandb_config(rebuilt).run_id == "recipient-run"
    assert sum(arg.split("=", 1)[0] == "--wandb_run_id" for arg in rebuilt) == 1


@pytest.mark.parametrize("name_args", [["--wandb_run_name=custom"], ["--wandb_run_name", "custom"]])
def test_supervised_pbt_rejects_explicit_wandb_name_before_first_launch(
    monkeypatch: MonkeyPatch, tmp_path: Path, name_args: list[str]
) -> None:
    workspace = tmp_path / "shared"
    _configure_launcher(monkeypatch, tmp_path)

    def run(*args: object, **kwargs: object) -> None:
        raise AssertionError("invalid PBT identity must fail before starting a child")

    monkeypatch.setattr(launch.subprocess, "run", run)
    with pytest.raises(RecipeError, match="--wandb_run_name"):
        launch.run_training([*_command(workspace), *name_args], retries=2)
    assert not workspace.exists()


def test_unsupervised_run_preserves_explicit_wandb_name(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    workspace = tmp_path / "shared"
    _configure_launcher(monkeypatch, tmp_path)

    def run(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        assert _wandb_config(cmd).run_name == "custom"
        Path(f"{env[launch.COMPLETED_FILE_ENV]}.0").touch()
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(launch.subprocess, "run", run)
    command = [*_command(workspace), "pbt.enabled=false", "--wandb_run_name=custom"]
    assert launch.run_training(command, retries=0) == 0
    assert not workspace.exists()


def test_new_supervisor_restores_identity_from_exploit_request(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "shared"
    _configure_launcher(monkeypatch, tmp_path)
    calls = 0

    def run(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            _request_exploit(workspace, env)
            return subprocess.CompletedProcess(cmd, 0)
        assert _wandb_config(cmd).run_id == "recipient-run"
        assert sum(arg.split("=", 1)[0] == "--wandb_run_id" for arg in cmd) == 1
        assert "DEX_RL_PBT_WANDB_RUN_ID" not in env
        if calls == 2:
            return subprocess.CompletedProcess(cmd, 17)
        Path(f"{env[launch.COMPLETED_FILE_ENV]}.0").touch()
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(launch.subprocess, "run", run)
    assert launch.run_training(_command(workspace), retries=0) == 17
    assert not (workspace / "000" / "wandb_identity.yaml").exists()
    assert launch.run_training(_command(workspace), retries=0) == 0
    assert calls == 3


@pytest.mark.parametrize("local_update", [None, 10, 18])
def test_child_crash_recovers_new_shared_boundary(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
    local_update: int | None,
) -> None:
    workspace = tmp_path / "shared"
    _configure_launcher(monkeypatch, tmp_path)
    calls = 0
    checkpoints: list[Path] = []

    def run(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            if local_update is not None:
                local = _local_checkpoint(tmp_path, local_update)
                _write_local_checkpoint(local, "local", local_update, workspace)
                os.utime(local, (200.0, 200.0))
            checkpoints.append(
                _publish_shared(
                    workspace,
                    kind="boundary",
                    restart_serial=0,
                    generation=4,
                    population_steps=180,
                    update=18,
                    gamma=0.99,
                    marker="boundary",
                )
            )
            return subprocess.CompletedProcess(cmd, 17)
        checkpoints.append(
            _assert_shared_resume(
                cmd,
                workspace,
                marker="boundary",
                restart_serial=0,
                generation=4,
                population_steps=180,
                update=18,
                gamma=0.99,
            )
        )
        assert "DEX_RL_PBT_WANDB_RUN_ID" not in env
        Path(f"{env[launch.COMPLETED_FILE_ENV]}.0").touch()
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(launch.subprocess, "run", run)
    assert launch.run_training(_command(workspace), retries=1) == 0
    assert calls == 2
    assert checkpoints[0].is_file()
    assert not checkpoints[1].exists()


@pytest.mark.parametrize("foreign", [False, True])
def test_retry_validates_only_checkpoints_owned_by_current_policy(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
    foreign: bool,
) -> None:
    workspace = tmp_path / "shared"
    _configure_launcher(monkeypatch, tmp_path)
    checkpoint = _local_checkpoint(tmp_path, 99)
    calls = 0

    def run(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            _write_local_checkpoint(
                checkpoint,
                "checkpoint",
                99,
                workspace,
                identity_overrides={"policy_idx": 1 if foreign else 0},
            )
            checkpoint.write_text("corrupt checkpoint")
            os.utime(checkpoint, (200.0, 200.0))
            return subprocess.CompletedProcess(cmd, 17)
        assert not any(arg.startswith("--resume") for arg in cmd)
        Path(f"{env[launch.COMPLETED_FILE_ENV]}.0").touch()
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(launch.subprocess, "run", run)
    if foreign:
        assert launch.run_training(_command(workspace), retries=1) == 0
        assert calls == 2
    else:
        with pytest.raises(RuntimeError, match="training exited 17.*unsupported checkpoint format"):
            launch.run_training(_command(workspace), retries=1)
        assert calls == 1


def test_newer_local_checkpoint_wins_without_committing_older_shared_state(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "shared"
    local = _local_checkpoint(tmp_path, 20)
    _configure_launcher(monkeypatch, tmp_path)
    calls = 0

    def run(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            _publish_shared(
                workspace,
                kind="boundary",
                restart_serial=0,
                generation=4,
                population_steps=180,
                update=18,
                gamma=0.99,
                marker="older-shared",
            )
            _write_local_checkpoint(local, "newer-local", 20, workspace)
            os.utime(local, (200.0, 200.0))
            return subprocess.CompletedProcess(cmd, 17)
        values = dict(arg.split("=", 1) for arg in cmd if "=" in arg)
        assert Path(values["--resume"]) == local
        assert "pbt.training_update" not in values
        assert "pbt.exploit_token" not in values
        assert not (workspace / "000" / "supervisor.yaml").exists()
        assert torch.load(local, weights_only=True) == {"marker": "newer-local", "update": 20}
        Path(f"{env[launch.COMPLETED_FILE_ENV]}.0").touch()
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(launch.subprocess, "run", run)
    assert launch.run_training(_command(workspace), retries=1) == 0
    assert calls == 2
    assert local.is_file()


def test_child_crash_advances_from_active_donor_to_shared_periodic_checkpoint(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "shared"
    _configure_launcher(monkeypatch, tmp_path)
    calls = 0
    checkpoints: list[Path] = []

    def run(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            checkpoints.append(_request_exploit(workspace, env))
            return subprocess.CompletedProcess(cmd, 0)
        if calls == 2:
            _assert_shared_resume(
                cmd,
                workspace,
                marker="donor",
                restart_serial=1,
                generation=2,
                population_steps=80,
                update=8,
                gamma=0.995,
            )
            checkpoints.append(
                _publish_shared(
                    workspace,
                    kind="periodic",
                    restart_serial=1,
                    generation=3,
                    population_steps=180,
                    update=18,
                    gamma=0.995,
                    marker="periodic",
                )
            )
            return subprocess.CompletedProcess(cmd, 17)
        checkpoints.append(
            _assert_shared_resume(
                cmd,
                workspace,
                marker="periodic",
                restart_serial=1,
                generation=3,
                population_steps=180,
                update=18,
                gamma=0.995,
            )
        )
        assert not checkpoints[0].exists()
        assert checkpoints[1].is_file()
        Path(f"{env[launch.COMPLETED_FILE_ENV]}.0").touch()
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(launch.subprocess, "run", run)
    assert launch.run_training(_command(workspace), retries=1) == 0
    assert calls == 3
    assert checkpoints[1].is_file()
    assert not checkpoints[2].exists()


def test_newer_local_checkpoint_preserves_accepted_exploit_identity_and_pin(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "shared"
    local = _local_checkpoint(tmp_path, 20)
    state_file = workspace / "000" / "supervisor.yaml"
    _configure_launcher(monkeypatch, tmp_path)
    calls = 0
    checkpoints: list[Path] = []
    accepted_states: list[dict[str, object]] = []

    def run(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            checkpoints.append(_request_exploit(workspace, env))
            return subprocess.CompletedProcess(cmd, 0)
        if calls == 2:
            _assert_shared_resume(
                cmd,
                workspace,
                marker="donor",
                restart_serial=1,
                generation=2,
                population_steps=80,
                update=8,
                gamma=0.995,
            )
            accepted_states.append(yaml.safe_load(state_file.read_text()))
            checkpoints.append(
                _publish_shared(
                    workspace,
                    kind="periodic",
                    restart_serial=1,
                    generation=3,
                    population_steps=180,
                    update=18,
                    gamma=0.995,
                    marker="older-shared",
                )
            )
            _write_local_checkpoint(local, "newer-local", 20, workspace, restart_serial=1)
            os.utime(local, (200.0, 200.0))
            return subprocess.CompletedProcess(cmd, 17)
        values = dict(arg.split("=", 1) for arg in cmd if "=" in arg)
        assert Path(values["--resume"]) == local
        assert values["algo_cfg.gamma"] == "0.995"
        assert values["pbt.restart_serial"] == "1"
        assert values["pbt.exploit_token"] == "exploit-one"
        assert values["pbt.training_update"] == "8"
        assert _wandb_config(cmd).run_id == "recipient-run"
        assert "DEX_RL_PBT_WANDB_RUN_ID" not in env
        assert yaml.safe_load(state_file.read_text()) == accepted_states[0]
        assert torch.load(checkpoints[0], weights_only=True) == {"marker": "donor", "update": 8}
        assert torch.load(local, weights_only=True) == {"marker": "newer-local", "update": 20}
        Path(f"{env[launch.COMPLETED_FILE_ENV]}.0").touch()
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(launch.subprocess, "run", run)
    assert launch.run_training(_command(workspace), retries=1) == 0
    assert calls == 3
    assert not checkpoints[0].exists()
    assert checkpoints[1].is_file()
    assert local.is_file()
    assert not state_file.exists()


def test_pre_exploit_shared_state_cannot_replace_active_donor(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "shared"
    _configure_launcher(monkeypatch, tmp_path)
    calls = 0
    checkpoints: list[Path] = []

    def run(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            checkpoints.append(
                _publish_shared(
                    workspace,
                    kind="boundary",
                    restart_serial=0,
                    generation=20,
                    population_steps=2000,
                    update=200,
                    gamma=0.99,
                    marker="pre-exploit",
                )
            )
            checkpoints.append(_request_exploit(workspace, env))
            return subprocess.CompletedProcess(cmd, 0)
        _assert_shared_resume(
            cmd,
            workspace,
            marker="donor",
            restart_serial=1,
            generation=2,
            population_steps=80,
            update=8,
            gamma=0.995,
        )
        if calls == 2:
            return subprocess.CompletedProcess(cmd, 17)
        Path(f"{env[launch.COMPLETED_FILE_ENV]}.0").touch()
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(launch.subprocess, "run", run)
    assert launch.run_training(_command(workspace), retries=1) == 0
    assert calls == 3
    assert checkpoints[0].is_file()
    assert not checkpoints[1].exists()


@pytest.mark.parametrize(
    ("gamma", "generation", "error"),
    [(0.9, 3, "same-restart-serial"), (0.995, 1, "incomparable")],
)
def test_child_crash_rejects_conflicting_shared_recovery(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
    gamma: float,
    generation: int,
    error: str,
) -> None:
    workspace = tmp_path / "shared"
    _configure_launcher(monkeypatch, tmp_path)
    calls = 0
    checkpoints: list[Path] = []

    def run(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            checkpoints.append(_request_exploit(workspace, env))
            return subprocess.CompletedProcess(cmd, 0)
        if calls == 2:
            checkpoints.append(
                _publish_shared(
                    workspace,
                    kind="periodic",
                    restart_serial=1,
                    generation=generation,
                    population_steps=180,
                    update=18,
                    gamma=gamma,
                    marker="conflicting",
                )
            )
            return subprocess.CompletedProcess(cmd, 17)
        Path(f"{env[launch.COMPLETED_FILE_ENV]}.0").touch()
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(launch.subprocess, "run", run)
    with pytest.raises(RuntimeError, match=error) as failure:
        launch.run_training(_command(workspace), retries=1)
    assert isinstance(failure.value.__cause__, RecipeError)
    assert "training exited 17" in str(failure.value)
    assert calls == 2
    assert all(path.is_file() for path in checkpoints)
    state = yaml.safe_load((workspace / "000" / "supervisor.yaml").read_text())
    assert state["request"]["checkpoint"] == str(checkpoints[0])


def test_shared_recovery_does_not_reset_crash_retry_budget(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "shared"
    _configure_launcher(monkeypatch, tmp_path)
    calls = 0
    retained: list[Path] = []

    def run(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        assert calls <= 3, "shared recovery reset the ordinary crash retry budget"
        if calls > 1:
            previous = calls - 1
            retained.append(
                _assert_shared_resume(
                    cmd,
                    workspace,
                    marker=f"periodic-{previous}",
                    restart_serial=0,
                    generation=previous,
                    population_steps=previous * 100,
                    update=previous * 10,
                    gamma=0.99,
                )
            )
        _publish_shared(
            workspace,
            kind="periodic",
            restart_serial=0,
            generation=calls,
            population_steps=calls * 100,
            update=calls * 10,
            gamma=0.99,
            marker=f"periodic-{calls}",
        )
        return subprocess.CompletedProcess(cmd, 17)

    monkeypatch.setattr(launch.subprocess, "run", run)
    assert launch.run_training(_command(workspace), retries=2) == 17
    assert calls == 3
    state = yaml.safe_load((workspace / "000" / "supervisor.yaml").read_text())
    assert Path(state["request"]["checkpoint"]).is_file()
    assert not retained[0].exists()
    assert not (workspace / "000" / "completed.yaml").exists()


def test_child_crash_without_shared_recovery_uses_valid_local_checkpoint(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "shared"
    local = _local_checkpoint(tmp_path, 10)
    _configure_launcher(monkeypatch, tmp_path)
    calls = 0

    def run(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            _write_local_checkpoint(local, "local", 10, workspace)
            os.utime(local, (200.0, 200.0))
            return subprocess.CompletedProcess(cmd, 17)
        values = dict(arg.split("=", 1) for arg in cmd if "=" in arg)
        assert Path(values["--resume"]) == local
        assert values["algo_cfg.gamma"] == "0.99"
        assert torch.load(local, weights_only=True)["marker"] == "local"
        Path(f"{env[launch.COMPLETED_FILE_ENV]}.0").touch()
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(launch.subprocess, "run", run)
    assert launch.run_training(_command(workspace), retries=1) == 0
    assert calls == 2
    assert local.is_file()


@pytest.mark.parametrize("workspace_state", ["absent", "completed", "unfinished"])
@pytest.mark.parametrize("prefix", ["", "+", "++"])
@pytest.mark.parametrize("disabled", ["false", "0", "0.0", "0e3"])
def test_explicit_pbt_opt_out_leaves_population_untouched(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
    workspace_state: str,
    prefix: str,
    disabled: str,
) -> None:
    workspace = tmp_path / "shared"
    _configure_launcher(monkeypatch, tmp_path)
    if workspace_state == "completed":
        policy_dir = workspace / "000"
        policy_dir.mkdir(parents=True)
        (policy_dir / "completed.yaml").write_text(
            yaml.safe_dump({"version": 1, "population_id": "retry-population", "policy_idx": 0})
        )
    elif workspace_state == "unfinished":
        _publish_shared(
            workspace,
            kind="periodic",
            restart_serial=0,
            generation=4,
            population_steps=180,
            update=18,
            gamma=0.99,
            marker="pbt-state",
        )
    before = {path: path.read_bytes() for path in workspace.rglob("*") if path.is_file()}
    calls = []
    command = [*_command(workspace), "pbt.enabled=true", f"{prefix}pbt.enabled={disabled}"]

    def run(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        Path(f"{env[launch.COMPLETED_FILE_ENV]}.0").touch()
        assert not any(arg.startswith("--resume") for arg in cmd)
        assert Path(env[launch.PBT_RESTART_FILE_ENV]).parent != workspace / "000"
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(launch.subprocess, "run", run)
    launch.prepare_job_dirs(command)
    assert launch.run_training(command, retries=0) == 0
    assert len(calls) == 1
    after = {path: path.read_bytes() for path in workspace.rglob("*") if path.is_file()}
    assert before == after
    if workspace_state == "absent":
        assert not workspace.exists()


def test_pbt_opt_out_precedes_partial_identity_validation(tmp_path: Path) -> None:
    supervisor = launch.PbtSupervisor(["train", f"pbt.workspace={tmp_path}", "pbt.enabled=false"])
    with supervisor:
        assert not supervisor.enabled
    assert not list(tmp_path.iterdir())


def test_last_pbt_enabled_override_can_reenable_supervision(tmp_path: Path) -> None:
    supervisor = launch.PbtSupervisor(
        [*_command(tmp_path), "pbt.enabled=false", "+pbt.enabled=true"]
    )
    assert supervisor.enabled


@pytest.mark.parametrize(
    "value",
    [
        "false",
        "False",
        "no",
        "off",
        "0",
        "0.0",
        "-0.0",
        "0e3",
        "0x0",
        "1e-999",
        "true",
        "yes",
        "on",
        "1",
        "-1",
        "0.5",
        "1e-3",
    ],
)
def test_pbt_enabled_scalar_matches_dex_rl_override_parser(tmp_path: Path, value: str) -> None:
    token = f"pbt.enabled={value}"
    config = {"pbt": {"enabled": True}}
    apply_dex_rl_overrides(config, [token])
    supervisor = launch.PbtSupervisor([*_command(tmp_path), token])
    assert supervisor.enabled is bool(config["pbt"]["enabled"])


@pytest.mark.parametrize(
    "value",
    ["", "null", "~", "[]", "{}", "'false'", "'0'", "typo", "[", "nan", "inf", "1e999", ".nan"],
)
@pytest.mark.parametrize("entrypoint", ["directories", "supervisor"])
def test_invalid_pbt_enabled_override_fails_before_workspace_access(
    tmp_path: Path, value: str, entrypoint: str
) -> None:
    workspace = tmp_path / "population"
    token = f"++pbt.enabled={value}"
    command = [*_command(workspace), token]
    with pytest.raises(RecipeError) as error:
        if entrypoint == "directories":
            launch.prepare_job_dirs(command)
        else:
            launch.PbtSupervisor(command)
    assert repr(token) in str(error.value)
    assert not workspace.exists()


def test_final_valid_pbt_override_supersedes_invalid_value(tmp_path: Path) -> None:
    command = [*_command(tmp_path), "pbt.enabled=typo", "+pbt.enabled=0"]
    supervisor = launch.PbtSupervisor(command)
    assert not supervisor.enabled


@pytest.mark.parametrize(
    "foreign_identity",
    [
        {"policy_idx": 1},
        {"population_id": "another-population"},
        {"workspace": "/another/workspace"},
        {"restart_serial": 1},
        {"enabled": False},
        None,
    ],
    ids=["policy", "population", "workspace", "lineage", "disabled", "unidentified"],
)
@pytest.mark.parametrize("local_update", [None, 20])
def test_retry_ignores_foreign_checkpoint_before_comparing_progress(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
    foreign_identity: dict[str, object] | None,
    local_update: int | None,
) -> None:
    workspace = tmp_path / "shared"
    _configure_launcher(monkeypatch, tmp_path)
    local = _local_checkpoint(tmp_path, 20)
    foreign = (
        tmp_path / "logs/dex_rl/recipient_other_timestamp/nn/last_recipient_ep_99_rew_0.0000.pth"
    )
    calls = 0

    def run(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            _publish_shared(
                workspace,
                kind="periodic",
                restart_serial=0,
                generation=4,
                population_steps=180,
                update=18,
                gamma=0.99,
                marker="own-shared",
            )
            if local_update is not None:
                _write_local_checkpoint(local, "own-local", local_update, workspace)
                os.utime(local, (200.0, 200.0))
            if foreign_identity is None:
                _write_checkpoint(foreign, "unidentified", 99)
            else:
                _write_local_checkpoint(
                    foreign, "foreign", 99, workspace, identity_overrides=foreign_identity
                )
            os.utime(foreign, (300.0, 300.0))
            return subprocess.CompletedProcess(cmd, 17)
        if local_update is None:
            _assert_shared_resume(
                cmd,
                workspace,
                marker="own-shared",
                restart_serial=0,
                generation=4,
                population_steps=180,
                update=18,
                gamma=0.99,
            )
        else:
            values = dict(arg.split("=", 1) for arg in cmd if "=" in arg)
            assert values["--resume"] == str(local)
            assert not (workspace / "000" / "supervisor.yaml").exists()
        Path(f"{env[launch.COMPLETED_FILE_ENV]}.0").touch()
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(launch.subprocess, "run", run)
    assert launch.run_training(_command(workspace), retries=1) == 0
    assert calls == 2


@pytest.mark.parametrize("root_kind", ["default", "custom-equals", "custom-paired", "stage"])
@pytest.mark.parametrize("own_checkpoint", [False, True])
def test_retry_without_shared_state_uses_only_current_policy_in_log_root(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
    root_kind: str,
    own_checkpoint: bool,
) -> None:
    workspace = tmp_path / "shared"
    _configure_launcher(monkeypatch, tmp_path)
    command = _command(workspace)
    checkpoint_root = None
    if root_kind == "default":
        log_root = tmp_path / "logs/dex_rl"
    elif root_kind == "stage":
        log_root = tmp_path / "logs/dex_rl/chain/ppo"
        checkpoint_root = log_root
        command.append(f"--log_dir_root={log_root}")
    else:
        log_root = tmp_path / "custom"
        command.append("--log_dir_root=old-root")
        if root_kind == "custom-equals":
            command.append(f"--log_dir_root={log_root}")
        else:
            command.extend(["--log_dir_root", "custom"])
    local = log_root / "recipient_timestamp/nn/last_recipient_ep_20_rew_0.0000.pth"
    foreign = log_root / "recipient_other_timestamp/nn/last_recipient_ep_99_rew_0.0000.pth"
    outside = tmp_path / "logs/another-root/nn/last_recipient_ep_100_rew_0.0000.pth"
    calls = 0

    def run(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            if own_checkpoint:
                _write_local_checkpoint(local, "own-local", 20, workspace)
                os.utime(local, (200.0, 200.0))
            _write_local_checkpoint(
                foreign, "foreign", 99, workspace, identity_overrides={"policy_idx": 1}
            )
            os.utime(foreign, (300.0, 300.0))
            _write_local_checkpoint(outside, "outside-root", 100, workspace)
            os.utime(outside, (400.0, 400.0))
            return subprocess.CompletedProcess(cmd, 17)
        values = dict(arg.split("=", 1) for arg in cmd if "=" in arg)
        if own_checkpoint:
            assert values["--resume"] == str(local)
        else:
            assert "--resume" not in values
        Path(f"{env[launch.COMPLETED_FILE_ENV]}.0").touch()
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(launch.subprocess, "run", run)
    assert launch.run_training(command, retries=1, checkpoint_root=checkpoint_root) == 0
    assert calls == 2
