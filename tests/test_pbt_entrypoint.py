"""Exercise PBT entrypoint wiring without starting Isaac Sim."""

import ast
import builtins
import hashlib
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import CodeType, ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from dextrah.training import launch
from dextrah.training.asset_pins import AssetPinController, AssetPinState

# The script every launched stage trains on (build_command); its completion is pinned below.
_ENTRYPOINT = Path(__file__).resolve().parents[1] / launch.TRAINING_ENTRYPOINT


def _controller_setup_code() -> CodeType:
    tree = ast.parse(_ENTRYPOINT.read_text())
    argv_index = next(
        index
        for index, node in enumerate(tree.body)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "sys.argv"
    )
    # Execute the real training imports too: an eager adapter import bypasses
    # even a correctly guarded controller-construction block.
    imports = [
        node
        for node in tree.body[argv_index + 1 :]
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    main = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    enabled = next(
        node
        for node in main.body
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "pbt_enabled"
    )
    collector_index = next(
        index
        for index, node in enumerate(main.body)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "collector"
    )
    evaluation_index = next(
        index
        for index, node in enumerate(main.body)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "evaluation_observer"
    )
    statements = [*imports, enabled, *main.body[collector_index + 1 : evaluation_index]]
    return compile(ast.Module(body=statements, type_ignores=[]), str(_ENTRYPOINT), "exec")


@pytest.mark.parametrize("pbt_config", [None, {}, {"enabled": False}])
def test_non_pbt_training_does_not_load_adapter_or_build_compatibility_config(
    monkeypatch: pytest.MonkeyPatch, pbt_config: dict[str, bool] | None
) -> None:
    original_import = builtins.__import__

    def reject_pbt_import(name: str, *args: Any, **kwargs: Any) -> ModuleType:
        if name.startswith("dextrah.training.pbt"):
            raise AssertionError(f"Non-PBT training imported {name}")
        return original_import(name, *args, **kwargs)

    asset_state = AssetPinState(pins={}, lineage={})
    namespace = {
        "exp": SimpleNamespace(
            pbt=pbt_config,
            to_dict=Mock(side_effect=AssertionError("Non-PBT compatibility config construction")),
        ),
        "asset_state": asset_state,
    }
    monkeypatch.setattr(builtins, "__import__", reject_pbt_import)
    exec(_controller_setup_code(), namespace)
    # Every non-PBT run writes its asset state through a controller; it selects no checkpoints.
    assert isinstance(namespace["training_controller"], AssetPinController)
    assert namespace["training_controller"].state is asset_state
    assert namespace["checkpoint_selection_store"] is None


@pytest.mark.parametrize("has_snapshot", [False, True])
def test_pbt_training_builds_controller_with_compatibility_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, has_snapshot: bool
) -> None:
    snapshot = tmp_path / "workspace-snapshot.yaml"
    snapshot.write_text("dex: reviewed-revision\n")
    observer = SimpleNamespace()
    factory = Mock(return_value=observer)
    adapter = ModuleType("dextrah.training.pbt.population")
    adapter.make_pbt_observer = factory
    monkeypatch.setitem(sys.modules, adapter.__name__, adapter)
    config = {"algorithm": "ppo"}
    import torch

    from tests.test_dex_rl_artifacts import TABLE

    contract = TABLE.contract({"policy": {"x": torch.zeros(2, 1)}}, action_dim=1, basis={})
    pbt_config = {"enabled": True}
    asset_state = AssetPinState(pins={}, lineage={})
    namespace = {
        "exp": SimpleNamespace(
            pbt=pbt_config, to_dict=lambda: config.copy(), experiment_name="recipient"
        ),
        "asset_state": asset_state,
        "args_cli": SimpleNamespace(snapshot_yaml=str(snapshot) if has_snapshot else None),
        "_env_hydra_args": ["env.seed=123"],
        "dist_ctx": SimpleNamespace(world_size=8),
        "env": SimpleNamespace(unwrapped=SimpleNamespace(observation_contract=contract)),
        "algo": SimpleNamespace(),
        "collector": SimpleNamespace(),
        "hashlib": hashlib,
        "os": os,
    }
    exec(_controller_setup_code(), namespace)
    assert namespace["training_controller"] is observer
    assert namespace["checkpoint_selection_store"] is observer
    assert factory.call_args.kwargs["asset_state"] is asset_state
    assert factory.call_args.kwargs["resolved_config"] == {
        "algorithm": "ppo",
        "env_hydra_args": ["env.seed=123"],
        "distributed_world_size": 8,
        "obs_contract": contract,
        "workspace_snapshot_sha256": (
            hashlib.sha256(snapshot.read_bytes()).hexdigest() if has_snapshot else None
        ),
    }
    assert config == {"algorithm": "ppo"}


@pytest.mark.parametrize("pbt", [False, True])
def test_training_explicitly_connects_controller_and_checkpoint_store(pbt: bool) -> None:
    controller = SimpleNamespace()
    store = controller if pbt else None
    tree = ast.parse(_ENTRYPOINT.read_text())
    main = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    training_call = next(
        node
        for node in main.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "run_sync_training"
    )
    train = Mock()
    namespace = {
        "run_sync_training": train,
        "own_run": None,
        "env": object(),
        "algo": object(),
        "collector": object(),
        "exp": SimpleNamespace(task="test-task"),
        "dist_ctx": object(),
        "args_cli": SimpleNamespace(log_dir_root="logs", recipe_yaml=None, snapshot_yaml=None),
        "wandb_config_sections": {},
        "_make_save_deployment_artifacts": Mock(),
        "_make_checkpoint_attachment_writer": Mock(),
        "evaluation_observer": object(),
        "training_controller": controller,
        "checkpoint_selection_store": store,
        "run_assets": SimpleNamespace(pins={}),
    }
    exec(
        compile(ast.Module(body=[training_call], type_ignores=[]), str(_ENTRYPOINT), "exec"),
        namespace,
    )
    assert train.call_args.kwargs["training_controller"] is controller
    assert train.call_args.kwargs["checkpoint_selection_store"] is store


def _completion_writer(*, multi_gpu: bool) -> Callable[[], None]:
    tree = ast.parse(_ENTRYPOINT.read_text())
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_mark_run_completed"
    )
    namespace = {"os": os, "Path": Path, "_is_multi_gpu": multi_gpu}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(_ENTRYPOINT), "exec"), namespace)
    return namespace["_mark_run_completed"]


def test_completion_writer_uses_launcher_completion_environment_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(launch.COMPLETED_FILE_ENV, raising=False)
    monkeypatch.setattr(launch, "COMPLETED_FILE_ENV", "RENAMED_COMPLETED_FILE")
    monkeypatch.setenv(launch.COMPLETED_FILE_ENV, str(tmp_path / "completed"))
    _completion_writer(multi_gpu=False)()
    assert [path.name for path in tmp_path.iterdir()] == ["completed.0"]


def test_completion_writer_uses_global_ranks_across_nodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    completed = tmp_path / "completed"
    monkeypatch.setenv(launch.COMPLETED_FILE_ENV, str(completed))
    mark_completed = _completion_writer(multi_gpu=True)
    for rank in range(4):
        monkeypatch.setenv("RANK", str(rank))
        monkeypatch.setenv("LOCAL_RANK", str(rank % 2))
        mark_completed()

    assert {path.name for path in tmp_path.iterdir()} == {
        "completed.0",
        "completed.1",
        "completed.2",
        "completed.3",
    }
    assert all(path.read_bytes() == b"" for path in tmp_path.iterdir())


def test_single_gpu_completion_ignores_stray_distributed_rank_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(launch.COMPLETED_FILE_ENV, str(tmp_path / "completed"))
    monkeypatch.setenv("RANK", "5")
    monkeypatch.setenv("LOCAL_RANK", "1")
    _completion_writer(multi_gpu=False)()
    assert [path.name for path in tmp_path.iterdir()] == ["completed.0"]


@pytest.mark.parametrize("multi_gpu", [False, True])
@pytest.mark.parametrize("completed_file", [None, ""])
def test_completion_writer_without_sentinel_does_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    multi_gpu: bool,
    completed_file: str | None,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RANK", raising=False)
    if completed_file is None:
        monkeypatch.delenv(launch.COMPLETED_FILE_ENV, raising=False)
    else:
        monkeypatch.setenv(launch.COMPLETED_FILE_ENV, completed_file)
    _completion_writer(multi_gpu=multi_gpu)()
    assert not list(tmp_path.iterdir())


def test_multi_gpu_completion_requires_global_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(launch.COMPLETED_FILE_ENV, str(tmp_path / "completed"))
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.delenv("RANK", raising=False)
    with pytest.raises(KeyError, match="RANK"):
        _completion_writer(multi_gpu=True)()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("training_fails", "shutdown_code", "expected_code", "completed"),
    [(False, 0, 0, True), (True, 0, 0, False), (False, 1, 1, True)],
)
def test_completion_survives_process_exiting_runtime_teardown(
    tmp_path: Path,
    training_fails: bool,
    shutdown_code: int,
    expected_code: int,
    completed: bool,
) -> None:
    """Kit may terminate the process in __exit__, even while swallowing a crash."""
    tree = ast.parse(_ENTRYPOINT.read_text())
    entrypoint = tree.body[-1]
    assert isinstance(entrypoint, ast.If)
    marker = tmp_path / "completed.0"
    script = tmp_path / "entrypoint.py"
    script.write_text(
        "import os\nimport tempfile\nfrom pathlib import Path\n"
        "class Runtime:\n"
        "    def __enter__(self): return self\n"
        f"    def __exit__(self, *args): os._exit({shutdown_code})\n"
        "simulation_runtime = Runtime()\n"
        "def main(input_snapshot_dir):\n"
        + ("    raise RuntimeError('worker failed')\n" if training_fails else "    pass\n")
        + f"def _mark_run_completed(): Path({str(marker)!r}).touch()\n"
        + ast.unparse(entrypoint)
        + "\n"
    )
    result = subprocess.run([sys.executable, str(script)], timeout=10)
    assert result.returncode == expected_code
    assert marker.exists() is completed
