"""Replay must select its runtime from the restored environment config."""

import ast
import importlib
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
import torch

from tests.conftest import stand_in_run_tree_pins, write_pinned_run

if TYPE_CHECKING:
    from dextrah.envs.program_env_cfg import ProgramEnvCfg

PLAY_PATH = Path(__file__).resolve().parents[1] / "scripts/rl/play.py"


@pytest.mark.parametrize("clip", [None, 10.0])
@pytest.mark.parametrize("packed", [False, True])
def test_host_playback_uses_runtime_raw_clip_and_explicit_packing(
    clip: float | None, packed: bool
) -> None:
    from dex_rl.utils.env import TrainingEnv

    tree = ast.parse(PLAY_PATH.read_text())
    main = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    assignments: list[ast.stmt] = [
        node
        for node in main.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id in ("player", "wrapped")
            for target in node.targets
        )
    ]
    raw = {"left": torch.full((2, 2), 100.0), "right": torch.full((2, 2), -100.0)}
    env = SimpleNamespace(
        observation_space=None, action_space=None, reset=Mock(return_value=(raw, {}))
    )
    namespace = {
        "PolicyPlayer": Mock(
            return_value=SimpleNamespace(runtime=SimpleNamespace(clip_observations=clip))
        ),
        "TrainingEnv": TrainingEnv,
        "env": env,
        "obs_groups": {"obs": ["left", "right"]},
        "run_cfg": {"clip_actions": None, "pack_policy_obs": packed},
        "args_cli": SimpleNamespace(checkpoint="unused"),
        "device": "cpu",
        "num_envs": 2,
    }
    exec(compile(ast.Module(body=assignments, type_ignores=[]), str(PLAY_PATH), "exec"), namespace)
    wrapped = namespace["wrapped"]
    assert isinstance(wrapped, TrainingEnv)
    obs, _ = wrapped.reset()
    bound = 100.0 if clip is None else clip
    expected = {"left": torch.full((2, 2), bound), "right": torch.full((2, 2), -bound)}
    if packed:
        assert set(obs) == {"obs"}
        torch.testing.assert_close(obs["obs"], torch.cat(list(expected.values()), dim=-1))
    else:
        for key in expected:
            torch.testing.assert_close(obs[key], expected[key])


@pytest.mark.parametrize("renderer", ["ovrtx", "isaacsim_rtx"])
def test_replay_launches_resolved_run_config_before_creating_env(renderer: str) -> None:
    tree = ast.parse(PLAY_PATH.read_text())
    main = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    launch_index = next(
        index
        for index, node in enumerate(main.body)
        if isinstance(node, ast.Expr)
        and ast.unparse(node.value.func) == "simulation_runtime.launch"
    )
    assert all(
        index > launch_index
        for index, node in enumerate(main.body)
        if isinstance(node, (ast.Import, ast.ImportFrom))
    )
    cleanup_index = next(
        index
        for index, node in enumerate(main.body)
        if isinstance(node, ast.Expr)
        and ast.unparse(node.value.func) == "simulation_runtime.callback"
    )
    preparation = [
        node
        for node in main.body[: cleanup_index + 1]
        if not isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    prepare_replay = ast.FunctionDef(
        name="prepare_replay",
        args=main.args,
        body=preparation,
        decorator_list=[],
        returns=None,
        type_comment=None,
    )
    events = []
    env_cfg = SimpleNamespace(
        seed=None,
        renderer_cfg=SimpleNamespace(renderer_type=renderer),
        sim=SimpleNamespace(device="cpu"),
    )

    run_cfg = {
        "algorithm": "ppo",
        "algo_cfg": {},
        "obs_groups": {"obs": ["proprio"]},
        "task_overrides": [f"renderer={renderer}"],
        "env": {"seed": 7},
    }
    args_cli = SimpleNamespace(
        task="Task",
        num_envs=2,
        device="cpu",
        checkpoint="model.pth",
        _run_cfg=run_cfg,
        _algorithm="ppo",
    )

    def bind_checkpoint_trees(task, agent_cfg, checkpoint, *, robot):
        assert (task, agent_cfg, checkpoint, robot) == ("Task", run_cfg, "model.pth", False)
        events.append("bind trees")

    def parse(task, *, device, num_envs, task_overrides):
        assert (task, device, num_envs) == ("Task", "cpu", 2)
        assert task_overrides == [f"renderer={renderer}"]
        events.append("parse")
        return env_cfg

    def apply_env_block(cfg, block):
        assert cfg is env_cfg
        cfg.seed = block["seed"]
        events.append("saved env")

    def apply_overrides(cfg, tokens, prefix):
        assert (cfg, tokens, prefix) == (env_cfg, ["env.seed=42"], "env")
        cfg.seed = 42
        events.append("CLI env")

    class Runtime:
        def launch(self, cfg, args):
            assert cfg is env_cfg and args is args_cli
            assert cfg.seed == 42
            assert cfg.renderer_cfg.renderer_type == renderer
            events.append("launch")

        def callback(self, close):
            assert callable(close)
            events.append("register cleanup")
            raise ReplayPrepared

    class ReplayPrepared(Exception):
        pass

    def check_checkpoint_obs_layouts(cfg, *, teacher, resume, policy):
        assert cfg is env_cfg and (teacher, resume, policy) == (None, None, "model.pth")
        events.append("check layouts")

    def validate_program_cfg(cfg):
        assert cfg is env_cfg
        events.append("validate")

    def make(task, *, cfg):
        assert task == "Task" and cfg is env_cfg
        events.append("make")
        return SimpleNamespace(close=lambda: None)

    namespace = {
        "args_cli": args_cli,
        "extra_args": ["env.seed=42"],
        "bind_checkpoint_trees": bind_checkpoint_trees,
        "task_override_tokens": lambda _run_cfg, _tokens: [],
        "merge_task_overrides": lambda saved, _tokens: saved,
        "parse_isaac_env_cfg": parse,
        "apply_env_block": apply_env_block,
        "apply_overrides": apply_overrides,
        "simulation_runtime": Runtime(),
        "check_checkpoint_obs_layouts": check_checkpoint_obs_layouts,
        "validate_program_cfg": validate_program_cfg,
        "gym": SimpleNamespace(make=make),
    }
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[prepare_replay], type_ignores=[])),
            str(PLAY_PATH),
            "exec",
        ),
        namespace,
    )

    with pytest.raises(ReplayPrepared):
        namespace["prepare_replay"]()
    assert events == [
        "bind trees",
        "parse",
        "saved env",
        "CLI env",
        "launch",
        "check layouts",
        "validate",
        "make",
        "register cleanup",
    ]


@pytest.mark.parametrize("bounded", [False, True])
def test_playback_stops_when_last_window_closes(bounded: bool) -> None:
    namespace, prepare = _viewer_setup(bounded=bounded)
    viewer = SimpleNamespace(is_closed=False, is_running=lambda: True)
    live_viewers = [viewer]
    namespace["env"] = SimpleNamespace(
        unwrapped=SimpleNamespace(sim=SimpleNamespace(visualizers=live_viewers, has_gui=False))
    )
    exec(prepare, namespace)
    assert namespace["runner_continuation"]()
    live_viewers.clear()  # Isaac Lab removes a closed viewer during rendering.
    viewer.is_closed = True
    assert not namespace["runner_continuation"]()


@pytest.mark.parametrize("bounded", [False, True])
def test_playback_without_window_requires_a_limit(bounded: bool) -> None:
    namespace, prepare = _viewer_setup(bounded=bounded)
    namespace["env"] = SimpleNamespace(
        unwrapped=SimpleNamespace(sim=SimpleNamespace(visualizers=[], has_gui=False))
    )
    if bounded:
        exec(prepare, namespace)
        assert not namespace["visualizers"]
        assert namespace["runner_continuation"] is None
    else:
        with pytest.raises(ValueError, match="interactive viewer"):
            exec(prepare, namespace)


def _viewer_setup(*, bounded: bool):
    """Exercise the entrypoint's viewer setup without starting a simulator."""
    tree = ast.parse(PLAY_PATH.read_text())
    main = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    start = next(
        i
        for i, node in enumerate(main.body)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "visualizers"
    )
    end = next(
        i
        for i, node in enumerate(main.body)
        if isinstance(node, ast.FunctionDef) and node.name == "should_continue"
    )
    namespace = {
        "args_cli": SimpleNamespace(num_episodes=int(bounded), max_steps=0),
        "interactive_viewers": lambda viewers, **_: tuple(viewers),
    }
    call = next(
        node
        for node in ast.walk(main)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "run_evaluation"
    )
    continuation = next(kw.value for kw in call.keywords if kw.arg == "should_continue")
    # The evaluated argument must preserve the callback for a window, and None
    # for bounded headless evaluation.
    body = main.body[start : end + 1] + [
        ast.Assign(
            targets=[ast.Name(id="runner_continuation", ctx=ast.Store())], value=continuation
        )
    ]
    code = compile(
        ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), str(PLAY_PATH), "exec"
    )
    return namespace, code


@pytest.mark.parametrize("saved_block", [False, True])
@pytest.mark.parametrize("obsolete", [False, True])
@pytest.mark.parametrize(
    "task",
    [
        "Dextrah-KukaAllegro-Pose-Lift-Distill-Program",
        "Dextrah-RizonSharpa-Lift-Distill-LeftWrist-Program",
    ],
)
def test_play_validates_camera_paths_before_runtime(
    task: str,
    saved_block: bool,
    obsolete: bool,
    tmp_path: Path,
) -> None:
    import gymnasium as gym
    from dex_rl.utils.dex_rl_cfg import apply_overrides, merge_task_overrides, task_override_tokens
    from dex_rl.utils.env import apply_env_block

    from dextrah.compat.isaaclab_cfg import resolve_presets
    from dextrah.deployment import artifacts
    from dextrah.envs import register_task

    register_task(task)
    checkpoint, _ = write_pinned_run(task, tmp_path, stand_in_run_tree_pins)
    cfg = resolve_presets(gym.spec(task).kwargs["env_cfg_entry_point"]())
    camera_path = "camera_cfg" if obsolete else "cameras.left"
    env_block = {camera_path: {"img_width": 80, "data_types": ["rgb", "depth"]}}
    tokens = [f"env.{camera_path}.img_height=60", "env.cameras.left.img_width=96"]
    if not saved_block:
        env_block = {}
        tokens = [
            f"env.{camera_path}.img_width=80",
            f"env.{camera_path}.data_types=[rgb,depth]",
            *tokens,
        ]
    if "wrist" in cfg.cameras:
        tokens.append("env.cameras.wrist.img_width=72")
    tree = ast.parse(PLAY_PATH.read_text())
    main = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    stop = next(
        i
        for i, node in enumerate(main.body)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "simulation_runtime.launch"
    )
    namespace = {
        **vars(artifacts),
        "args_cli": SimpleNamespace(
            task=task,
            num_envs=2,
            device="cpu",
            checkpoint=str(checkpoint),
            _algorithm="dagger",
            _run_cfg={"env": env_block},
        ),
        "extra_args": tokens,
        "parse_isaac_env_cfg": lambda *args, **kwargs: cfg,
        "task_override_tokens": task_override_tokens,
        "merge_task_overrides": merge_task_overrides,
        "apply_env_block": apply_env_block,
        "apply_overrides": apply_overrides,
    }
    code = compile(ast.Module(body=main.body[:stop], type_ignores=[]), str(PLAY_PATH), "exec")
    if obsolete:
        with pytest.raises(AttributeError if saved_block else ValueError, match="camera_cfg"):
            exec(code, namespace)
        return
    exec(code, namespace)
    assert cfg.cameras["left"].img_width == 96
    assert cfg.cameras["left"].img_height == 60
    assert list(cfg.cameras["left"].data_types) == ["rgb", "depth"]
    if "right" in cfg.cameras:
        assert cfg.cameras["right"].img_width == 160
    if "wrist" in cfg.cameras:
        assert cfg.cameras["wrist"].img_width == 72


PLAYED_TASK = "Dextrah-KukaAllegro-Pose-Lift-Distill-Program"


def _overridden_program_cfg(tokens: list[str]) -> "ProgramEnvCfg":
    import gymnasium as gym
    from dex_rl.utils.dex_rl_cfg import apply_overrides

    from dextrah.compat.isaaclab_cfg import resolve_presets
    from dextrah.envs import register_task

    register_task(PLAYED_TASK)
    cfg = resolve_presets(gym.spec(PLAYED_TASK).kwargs["env_cfg_entry_point"]())
    apply_overrides(cfg, tokens, "env")
    return cfg


def _play_until_env(cfg: "ProgramEnvCfg") -> list["ProgramEnvCfg"]:
    """Run play's main from the started runtime through ``gym.make``; return the cfgs it built.

    ``validate_program_cfg`` is bound through main's own import of it.
    """
    tree = ast.parse(PLAY_PATH.read_text())
    main = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    (imported,) = (
        node
        for node in main.body
        if isinstance(node, ast.ImportFrom)
        and any(alias.name == "validate_program_cfg" for alias in node.names)
    )
    validate_program_cfg = importlib.import_module(imported.module).validate_program_cfg
    launched = next(
        index
        for index, node in enumerate(main.body)
        if isinstance(node, ast.Expr)
        and ast.unparse(node.value.func) == "simulation_runtime.launch"
    )
    made = next(
        index
        for index, node in enumerate(main.body)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "env"
    )
    body = [
        node
        for node in main.body[launched + 1 : made + 1]
        if not isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    built: list["ProgramEnvCfg"] = []
    namespace = {
        "env_cfg": cfg,
        "task_id": PLAYED_TASK,
        "args_cli": SimpleNamespace(checkpoint="model.pth"),
        "check_checkpoint_obs_layouts": lambda *_args, **_kwargs: None,
        "validate_program_cfg": validate_program_cfg,
        "gym": SimpleNamespace(make=lambda _task, *, cfg: built.append(cfg)),
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(PLAY_PATH), "exec"), namespace)
    return built


@pytest.mark.parametrize("refused", [False, True])
def test_play_validates_the_program_cfg_as_training_records_it(refused: bool) -> None:
    """Play's env cfg passes the validation training's record runs: the stated ADR patience
    survives an episode-length override, and a cfg training refuses is refused before the env."""
    from dextrah.training.dex_rl_simulation import record_program_env_cfg

    constructed = _overridden_program_cfg([])
    tokens = [f"env.episode_length_s={2 * constructed.episode_length_s}"]
    if refused:
        tokens.append("env.success_for_adr=1.5")
    trained, played = _overridden_program_cfg(tokens), _overridden_program_cfg(tokens)
    if refused:
        with pytest.raises(ValueError) as training_refusal:
            record_program_env_cfg(trained)
        with pytest.raises(ValueError) as play_refusal:
            _play_until_env(played)
        assert "success_for_adr=1.5: must lie in (0, 1]" in str(play_refusal.value)
        assert str(play_refusal.value) == str(training_refusal.value)
        return
    assert played.min_steps_for_dr_change == constructed.min_steps_for_dr_change
    record = record_program_env_cfg(trained)
    assert _play_until_env(played) == [played]
    assert played.min_steps_for_dr_change == record["min_steps_for_dr_change"]
    # Validation keeps the stated value: the record of the doubled episode carries the
    # patience of the cfg as constructed, never one re-derived from the new timing.
    assert record["episode_length_s"] == 2 * constructed.episode_length_s
    assert record["min_steps_for_dr_change"] == constructed.min_steps_for_dr_change
