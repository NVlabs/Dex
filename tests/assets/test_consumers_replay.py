"""Replay validates every pin but reads only the task's trees."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dextrah.assets.trees import AssetPinError, pins_state, tree_root
from dextrah.deployment.artifacts import bind_checkpoint_trees

from .conftest import BC_TASK, PLAIN_TASK, ROBOT_TREE, SCENE_TREE, TEACHER_ONLY_TREE, Publish


def test_replay_binds_task_trees_without_fetching_agent_tree(
    published: Publish, tmp_path: Path
) -> None:
    pins = {
        "robot": published(ROBOT_TREE),
        "scene": published(SCENE_TREE),
        "backgrounds": published(TEACHER_ONLY_TREE, cached=False),
    }
    checkpoint = tmp_path / "policy.pth"
    torch.save({"extra_state": {"asset_pins": pins_state(pins), "asset_lineage": {}}}, checkpoint)
    bind_checkpoint_trees(BC_TASK, {"asset_trees": ["backgrounds"]}, str(checkpoint), robot=False)
    assert (tree_root("robot") / "data/readme.txt").read_text() == ROBOT_TREE
    assert (tree_root("scene") / "data/readme.txt").read_text() == SCENE_TREE
    with pytest.raises(AssetPinError, match="backgrounds is not bound"):
        tree_root("backgrounds")


def test_replay_refuses_extra_pin_before_fetching_it(published: Publish, tmp_path: Path) -> None:
    pin = published(TEACHER_ONLY_TREE, cached=False)
    checkpoint = tmp_path / "policy.pth"
    torch.save(
        {"extra_state": {"asset_pins": pins_state({"undeclared": pin}), "asset_lineage": {}}},
        checkpoint,
    )
    with pytest.raises(AssetPinError, match="undeclared.*does not declare"):
        bind_checkpoint_trees(PLAIN_TASK, {}, str(checkpoint), robot=False)


def test_old_checkpoint_refuses_newly_declared_trees(tmp_path: Path) -> None:
    checkpoint = tmp_path / "policy.pth"
    torch.save({"model": {}}, checkpoint)
    with pytest.raises(AssetPinError, match="robot, scene.*training commit"):
        bind_checkpoint_trees(BC_TASK, {}, str(checkpoint), robot=False)
    bind_checkpoint_trees(PLAIN_TASK, {}, str(checkpoint), robot=False)


def test_standalone_declared_task_requires_checkpoint() -> None:
    with pytest.raises(AssetPinError, match="robot, scene.*checkpoint"):
        bind_checkpoint_trees(BC_TASK, {}, None, robot=False)


def test_play_refuses_missing_pin_before_env_config(tmp_path: Path) -> None:
    checkpoint = tmp_path / "policy.pth"
    torch.save({"model": {}}, checkpoint)
    source = Path(__file__).parents[2] / "scripts/rl/play.py"
    module = ast.parse(source.read_text())
    main = next(
        node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    namespace = {
        "args_cli": SimpleNamespace(
            task=BC_TASK, num_envs=1, device="cpu", _run_cfg={}, checkpoint=str(checkpoint)
        ),
        "bind_checkpoint_trees": bind_checkpoint_trees,
    }
    exec(compile(ast.Module(body=[main], type_ignores=[]), str(source), "exec"), namespace)
    with pytest.raises(AssetPinError, match="robot, scene"):
        namespace["main"]()
