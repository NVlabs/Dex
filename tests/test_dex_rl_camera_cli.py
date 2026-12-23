"""Exercise entry-point camera arguments without starting Isaac Sim."""

import argparse
import ast
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest
from dex_rl.config import TrainingRunConfig
from dex_rl.utils import checkpoint
from dex_rl.utils.dex_rl_cfg import apply_overrides, merge_task_overrides, task_override_tokens
from dex_rl.utils.env import (
    apply_env_block,
    parse_isaac_env_cfg,
)
from dex_rl.utils.launch import add_camera_arg, build_play_parser

from dextrah.assets.trees import ASSET_TREE_FLAG
from dextrah.training.stage_source import train_parser


@pytest.mark.parametrize("entrypoint", ["train", "play"])
@pytest.mark.parametrize(
    "tokens,task_overrides,kit",
    [
        ([], [], False),
        (["--enable_cameras"], [], True),
        (["--enable_cameras", "renderer=isaacsim_rtx"], ["renderer=isaacsim_rtx"], True),
        (["renderer=newton_renderer"], ["renderer=newton_renderer"], False),
        (["physics=newton_mjwarp"], ["physics=newton_mjwarp"], False),
    ],
)
def test_entrypoint_keeps_camera_capability_separate_from_task_selection(
    monkeypatch: pytest.MonkeyPatch,
    entrypoint: str,
    tokens: list[str],
    task_overrides: list[str],
    kit: bool,
) -> None:
    path = Path(__file__).resolve().parents[1] / f"scripts/rl/{entrypoint}.py"
    tree = ast.parse(path.read_text())
    parser_nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "parser":
            parser_nodes.append(node)
        elif parser_nodes:
            parser_nodes.append(node)
            if (
                isinstance(node, ast.Assign)
                and ast.unparse(node.targets[0]) == "(args_cli, extra_args)"
            ):
                break

    def add_launcher_args(parser: argparse.ArgumentParser) -> None:
        # Native AppLauncher refuses this name if it is registered too early.
        assert "--enable_cameras" not in parser.format_usage()

    monkeypatch.setattr(sys, "argv", [str(path), "--task", "Task", *tokens])
    namespace = {
        "AppLauncher": SimpleNamespace(add_app_launcher_args=add_launcher_args),
        "add_launcher_args": add_launcher_args,
        "train_parser": train_parser,
        "build_play_parser": build_play_parser,
        "add_camera_arg": add_camera_arg,
        "list_tasks": lambda: ["Task"],
        "ASSET_TREE_FLAG": ASSET_TREE_FLAG,
    }
    exec(compile(ast.Module(body=parser_nodes, type_ignores=[]), str(path), "exec"), namespace)
    args = namespace["args_cli"]
    assert namespace["extra_args"] == task_overrides
    assert args.enable_cameras is kit


@pytest.mark.parametrize("entrypoint", ["train", "play"])
def test_entrypoint_imports_current_dex_rl_helpers(entrypoint: str) -> None:
    path = Path(__file__).resolve().parents[1] / f"scripts/rl/{entrypoint}.py"
    tree = ast.parse(path.read_text())
    imports = [
        node
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
        and node.module in {"dex_rl.utils.launch", "dex_rl.utils.env", "dex_rl.utils.dex_rl_cfg"}
    ]
    exec(compile(ast.Module(body=imports, type_ignores=[]), str(path), "exec"), {})


@pytest.mark.parametrize("saved", [False, True])
@pytest.mark.parametrize(
    "tokens,valid",
    [
        (["renderer=newton_renderer", "env.seed=42"], True),
        (["physics=newton_mjwarp"], True),
        (["policy.hidden_dims=[64]"], False),
        (["newton_renderer"], False),
        (["--physics", "physx"], False),
        (["rollout_horizon=1"], False),
        (["clip_actions=0.5"], False),
        (["cnn_out_dim=64"], False),
        (["policy=1"], False),
    ],
)
def test_play_checks_cli_and_saved_environment_overrides(
    saved: bool, tokens: list[str], valid: bool
) -> None:
    path = Path(__file__).resolve().parents[1] / "scripts/rl/play.py"
    tree = ast.parse(path.read_text())
    statements = [
        node
        for node in tree.body
        if (
            isinstance(node, ast.Assign)
            and ast.unparse(node.targets[0]) in {"task_tokens", "non_env_tokens"}
        )
        or (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "non_env_tokens"
        )
    ]
    if saved:
        combine = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "extra_args"
        )
        statements.insert(0, combine)
    namespace = {
        "extra_args": [] if saved else tokens,
        "resolved": SimpleNamespace(env_hydra_args=tokens),
        # the program-key rename is test_env_key_mapping's; these tokens are spelled as today
        "adr_pin": ["env.starting_adr_increments=3"],
        "args_cli": SimpleNamespace(task="T", _run_cfg={"cnn_out_dim": 32, "policy": {}}),
        "task_override_tokens": task_override_tokens,
        "parser": argparse.ArgumentParser(),
    }
    code = compile(ast.Module(body=statements, type_ignores=[]), str(path), "exec")
    if valid:
        exec(code, namespace)
    else:
        with pytest.raises(SystemExit):
            exec(code, namespace)


@pytest.mark.parametrize("cli_renderer", [None, "newton_renderer"])
def test_play_restores_task_selectors_and_cli_wins(cli_renderer: str | None) -> None:
    path = Path(__file__).resolve().parents[1] / "scripts/rl/play.py"
    tree = ast.parse(path.read_text())
    main = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    statements = [
        node
        for node in main.body
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) in {"task_tokens", "env_cfg"}
    ]
    parse = create_autospec(parse_isaac_env_cfg)
    tokens = ["env.seed=42", "rollout_horizon=1", "clip_actions=0.5", "cnn_out_dim=64"]
    if cli_renderer is not None:
        tokens.append(f"renderer={cli_renderer}")
    namespace = {
        "task_id": "Task",
        "args_cli": SimpleNamespace(device="cpu"),
        "num_envs": 2,
        "extra_args": tokens,
        "run_cfg": {
            "task_overrides": ["physics=newton_mjwarp", "renderer=isaacsim_rtx"],
            "cnn_out_dim": 32,
        },
        "task_override_tokens": task_override_tokens,
        "merge_task_overrides": merge_task_overrides,
        "parse_isaac_env_cfg": parse,
    }
    exec(compile(ast.Module(body=statements, type_ignores=[]), str(path), "exec"), namespace)
    renderer = cli_renderer or "isaacsim_rtx"
    parse.assert_called_once_with(
        "Task",
        device="cpu",
        num_envs=2,
        task_overrides=["physics=newton_mjwarp", f"renderer={renderer}"],
    )


def test_play_restores_env_block_before_cli_overrides() -> None:
    path = Path(__file__).resolve().parents[1] / "scripts/rl/play.py"
    tree = ast.parse(path.read_text())
    main = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    statements = [
        node
        for node in main.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id in {"apply_env_block", "apply_overrides"}
    ]
    env_cfg = SimpleNamespace(robot=SimpleNamespace(joint_ordering="default"), seed=0)
    namespace = {
        "env_cfg": env_cfg,
        "run_cfg": {"env": {"robot": {"joint_ordering": "physx"}, "seed": 7}},
        "extra_args": ["env.seed=42", "renderer=isaacsim_rtx"],
        "task_id": "Task",
        "apply_env_block": apply_env_block,
        "apply_overrides": apply_overrides,
    }
    exec(compile(ast.Module(body=statements, type_ignores=[]), str(path), "exec"), namespace)
    assert env_cfg.robot.joint_ordering == "physx"
    assert env_cfg.seed == 42


@pytest.mark.parametrize("resume", [None, "/run/nn/checkpoint.pth"])
@pytest.mark.parametrize("has_record", [False, True])
def test_training_restores_recorded_environment_before_build(
    monkeypatch: pytest.MonkeyPatch, resume: str | None, has_record: bool
) -> None:
    from dextrah.training import dex_rl_simulation

    load_config = create_autospec(
        checkpoint.load_run_config,
        return_value={
            "task_overrides": ["physics=physx", "renderer=isaacsim_rtx"],
            "env": {"robot": {"joint_ordering": "physx", "other": 1}},
        }
        if has_record
        else {},
    )
    monkeypatch.setattr(checkpoint, "load_run_config", load_config)
    load_resume = create_autospec(
        checkpoint.load_run_config_for_resume,
        side_effect=checkpoint.load_run_config_for_resume,
    )
    monkeypatch.setattr(checkpoint, "load_run_config_for_resume", load_resume)
    exp = TrainingRunConfig(
        algo_cfg={"gamma": 0.99},
        algorithm="ppo",
        task="Task",
        num_envs=1,
        pbt=None,
        task_overrides=["renderer=newton_renderer"],
        env={"robot": {"other": 2}},
    )
    monkeypatch.setattr("dex_rl.utils.launch.register_task", lambda *args: None)
    monkeypatch.setattr("dex_rl.utils.launch.configure_training_cameras", lambda *args: {})
    monkeypatch.setattr(TrainingRunConfig, "from_args", lambda *args: exp)
    cfg = SimpleNamespace(robot=SimpleNamespace(joint_ordering="default", other=0), seed=0)
    monkeypatch.setattr("dex_rl.utils.env.parse_isaac_env_cfg", lambda *args, **kwargs: cfg)
    monkeypatch.setattr(
        dex_rl_simulation, "finalize_training_env_cfg", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(dex_rl_simulation, "authored_agent_cfg", lambda args: {})
    # register_task is stubbed and the resumed checkpoint is not a file: the external task
    # declares no store tree and its checkpoint records no asset state.
    monkeypatch.setattr("dextrah.assets.trees.task_trees", lambda task_id: {})
    monkeypatch.setattr("dextrah.training.asset_pins.checkpoint_assets", lambda checkpoint: None)
    runtime = SimpleNamespace(prepare=lambda *args: None, launch=lambda *args: None)
    args = argparse.Namespace(task_module="external", task="Task", device="cpu", resume=resume)
    if resume and not has_record:
        with pytest.raises(RuntimeError, match="no recorded run config"):
            dex_rl_simulation.prepare_training_environment(
                args, [], [], runtime, rank_offset=0, asset_roots={}
            )
        load_resume.assert_called_once_with(resume)
        assert exp.task_overrides == ["renderer=newton_renderer"]
        assert exp.env == {"robot": {"other": 2}}
        return
    dex_rl_simulation.prepare_training_environment(
        args, [], [], runtime, rank_offset=0, asset_roots={}
    )
    if resume:
        load_resume.assert_called_once_with(resume)
        load_config.assert_called_once_with(resume)
        assert exp.task_overrides == ["physics=physx", "renderer=newton_renderer"]
        assert exp.env == {"robot.joint_ordering": "physx", "robot.other": 2}
        assert cfg.robot.joint_ordering == "physx" and cfg.robot.other == 2
    else:
        load_resume.assert_not_called()
        load_config.assert_not_called()
        assert exp.task_overrides == ["renderer=newton_renderer"]
        assert exp.env == {"robot": {"other": 2}}


@pytest.mark.parametrize("requested", [False, True])
def test_play_resolved_runtime_receives_camera_flag(requested: bool) -> None:
    path = Path(__file__).resolve().parents[1] / "scripts/rl/play.py"
    tree = ast.parse(path.read_text())
    main = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    launch = next(
        node
        for node in ast.walk(main)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "simulation_runtime.launch"
    )
    launched = []
    env_cfg = object()
    args_cli = SimpleNamespace(enable_cameras=requested)

    namespace = {
        "args_cli": args_cli,
        "env_cfg": env_cfg,
        "simulation_runtime": SimpleNamespace(
            launch=lambda cfg, args: launched.append((cfg, args))
        ),
    }
    exec(compile(ast.Module(body=[launch], type_ignores=[]), str(path), "exec"), namespace)

    assert launched == [(env_cfg, args_cli)]
    assert launched[0][1].enable_cameras is requested


def test_training_finalizes_before_creating_the_resolved_environment() -> None:
    path = Path(__file__).resolve().parents[1] / "scripts/rl/train.py"
    tree = ast.parse(path.read_text())
    main = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    events = []
    cfg = SimpleNamespace(finalized=False)

    def finalizer(
        *, consumed, checkpoint, env_tokens, fleet_synchronised, init_components, pbt_resume
    ):
        assert (consumed, fleet_synchronised) == ("consumed", True)
        assert pbt_resume is False
        assert checkpoint == "/runs/resume.pth"
        assert env_tokens == ["env.episode_length_s=3.5"]
        assert init_components == ("value_normalizer",)

        def finalize(env_cfg):
            assert env_cfg is cfg
            env_cfg.finalized = True
            events.append("capture")
            return {"record": True}

        return finalize

    def make(task, *, cfg):
        assert task == "Task" and cfg.finalized
        events.append("make")
        return object()

    statements = [
        node
        for node in main.body
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) in {"finalized_env_cfg", "env"}
    ][:2]
    namespace = {
        "exp": SimpleNamespace(task="Task", init_components=("value_normalizer",)),
        "env_cfg": cfg,
        "consumed": "consumed",
        "env_cfg_finalizer": finalizer,
        "pbt_enabled": False,
        "gym": SimpleNamespace(make=make),
        "resumed_checkpoint": "/runs/resume.pth",
        "_env_hydra_args": ["env.episode_length_s=3.5"],
    }
    exec(compile(ast.Module(body=statements, type_ignores=[]), str(path), "exec"), namespace)
    assert events == ["capture", "make"]
    assert namespace["finalized_env_cfg"] == {"record": True}


def test_training_resolves_saved_selectors_and_cli_before_runtime(monkeypatch) -> None:
    from dex_rl.utils import env as env_module

    from dextrah import envs
    from dextrah.training.dex_rl_simulation import finalize_training_env_cfg, resolve_env_cfg

    cfg = SimpleNamespace(robot=SimpleNamespace(joint_ordering="default", other=0), seed=0)
    parse = create_autospec(parse_isaac_env_cfg, return_value=cfg)
    monkeypatch.setattr(env_module, "parse_isaac_env_cfg", parse)
    finalized = []
    monkeypatch.setattr(envs, "finalize_env_cfg", lambda cfg: finalized.append(cfg))
    exp = SimpleNamespace(
        task="Task",
        device="cpu",
        num_envs=2,
        seed=7,
        task_overrides=["physics=newton_mjwarp", "renderer=ovrtx"],
        env={"robot.joint_ordering": "newton", "robot.other": 1},
        obs_groups={"obs": ["proprio"]},
    )
    result = resolve_env_cfg(exp, ["renderer=ovrtx", "env.robot.other=2"])
    finalize_training_env_cfg(result, exp, external_task=False)
    parse.assert_called_once_with("Task", "cpu", 2, task_overrides=exp.task_overrides)
    assert result is cfg and cfg.seed == 7
    assert cfg.robot.joint_ordering == "newton" and cfg.robot.other == 2
    assert finalized == [cfg]
