"""Deployment parents and children bind before constructing task or robot state."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dextrah.assets.tree_paths import tree_path
from dextrah.assets.trees import AssetPinError, pins_state
from dextrah.deployment.artifacts import bind_deployment_trees

from .conftest import ROBOT_TREE, SCENE_TREE, Publish


def test_deployment_requires_policy_declarations_with_checkpoint(registered_task: str) -> None:
    with pytest.raises(ValueError, match="both --checkpoint and --policy_config"):
        bind_deployment_trees(registered_task, "policy.pth", None, robot=False)


def test_recorded_task_cannot_turn_a_served_run_into_a_standalone_tool(tmp_path: Path) -> None:
    config = tmp_path / "dex_rl_exp.yaml"
    config.write_text("task: null\n")
    with pytest.raises(ValueError, match="task must be a nonempty"):
        bind_deployment_trees(None, "policy.pth", str(config), robot=True)


def test_sim_worker_refuses_missing_pins_before_reading_plan(registered_task: str) -> None:
    source = Path(__file__).parents[2] / "src/dextrah/deployment/program/sim_worker.py"
    module = ast.parse(source.read_text())
    setup = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "plant_setup"
    )
    namespace = {}
    code = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            setup,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(code), str(source), "exec"), namespace)
    with pytest.raises(AssetPinError, match="robot, scene"):
        namespace["plant_setup"](
            registered_task,
            "absent-plan",
            "absent-sidecar",
            [],
            "cpu",
            1,
            None,
            checkpoint=None,
            policy_config=None,
        )


def test_parent_refuses_missing_pins_before_launching(registered_task: str, tmp_path: Path) -> None:
    checkpoint = tmp_path / "policy.pth"
    config = tmp_path / "dex_rl_exp.yaml"
    config.write_text(f"task: {registered_task}\n")
    torch.save({"model": {}}, checkpoint)
    source = Path(__file__).parents[2] / "src/dextrah/deployment/launch.py"
    module = ast.parse(source.read_text())
    main = next(
        node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    namespace = {
        "parse_args": lambda: SimpleNamespace(config="unused", process=None),
        "load_deploy_config": lambda path: {"plant": "sim"},
        "resolve_run": lambda cfg: SimpleNamespace(
            task=registered_task,
            checkpoint=str(checkpoint),
            agent_cfg_path=str(config),
            deployment_plan="plan.json",
        ),
    }
    exec(compile(ast.Module(body=[main], type_ignores=[]), str(source), "exec"), namespace)
    with pytest.raises(AssetPinError, match="robot, scene"):
        namespace["main"]()


@pytest.mark.parametrize("process", ["robot", "viser", "sim", None])
def test_parent_binds_only_selected_process_trees(
    process: str | None,
    registered_task: str,
    published: Publish,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pins = {
        "robot": published(ROBOT_TREE),
        "scene": published(SCENE_TREE, cached=False),
    }
    checkpoint = tmp_path / "policy.pth"
    config = tmp_path / "dex_rl_exp.yaml"
    config.write_text(f"task: {registered_task}\n")
    torch.save({"extra_state": {"asset_pins": pins_state(pins), "asset_lineage": {}}}, checkpoint)
    args = SimpleNamespace(config="unused", process=process)
    resolved = SimpleNamespace(
        task=registered_task,
        checkpoint=str(checkpoint),
        agent_cfg_path=str(config),
        deployment_plan="plan.json",
    )
    dispatched = []

    def unavailable_snapshot(repo_id: str, **kwargs: object) -> None:
        raise AssertionError(f"unexpected snapshot download: {repo_id}/{kwargs['allow_patterns']}")

    monkeypatch.setattr("fabrics_sim.utils.robot_trees.snapshot_download", unavailable_snapshot)
    source = Path(__file__).parents[2] / "src/dextrah/deployment/launch.py"
    main = next(
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    namespace = {
        "parse_args": lambda: args,
        "load_deploy_config": lambda path: {"plant": "sim", "wandb": {"run": "fixture"}},
        "resolve_run": lambda cfg: resolved,
        "_launch_program": lambda cfg, run, args: dispatched.append(args.process),
    }
    exec(compile(ast.Module(body=[main], type_ignores=[]), str(source), "exec"), namespace)
    if process in ("sim", None):
        with pytest.raises(AssertionError, match="unexpected snapshot download.*fixture_scene"):
            namespace["main"]()
        assert not dispatched
        return
    namespace["main"]()
    assert dispatched == [process]
    assert tree_path("asset-tree://robot/data/readme.txt").read_bytes() == ROBOT_TREE.encode()
    with pytest.raises(AssetPinError, match="scene is not bound"):
        tree_path("asset-tree://scene/data/readme.txt")
