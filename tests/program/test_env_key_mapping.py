"""Program recipe keys reach their named fields on training and deployment paths.

Nested overrides reach node cfgs, misspellings and historical flat keys fail loudly,
and current recorded tokens and blocks replay without any schema translation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import gymnasium as gym
import pytest

import dextrah.envs
from dextrah.assets.trees import CheckpointAssets
from dextrah.deployment.program.scaffold import ScaffoldError, program_scaffold
from dextrah.envs.program_env_cfg import ProgramEnvCfg
from dextrah.nodes.goal import InsertionGoalNodeCfg
from dextrah.nodes.scene.table import TableSourceNodeCfg
from dextrah.tasks.nodes.params import WrenchNodeCfg
from dextrah.training import dex_rl_simulation
from dextrah.training.env_overrides import validate_env_override_keys
from dextrah.training.launch import Stage, load_recipe, render_hydra_args
from tests.conftest import stand_in_run_tree_pins
from tests.program.conftest import fake_env_for
from tests.recipe_paths import recipe_path

REPO_ROOT = Path(__file__).resolve().parents[2]
ENTRY_POINT = "env_cfg_entry_point"


@dataclass(frozen=True)
class Case:
    """One robot's recipe stage, the nested overrides the test adds to it, and the node
    values its keys must reach."""

    recipe: str
    stage: str
    anneal_goal_path: bool  # the stage's env.goal_path.anneal, as the goal node holds it
    wrench_dist_threshold: float
    table_max_trans: float  # KA's fixture does not follow the table: its jitter stays 0


CASES = {
    "kuka_allegro": Case(
        "kuka_allegro_insertion_posttrain_fmb.yaml",
        "bc",
        anneal_goal_path=True,
        wrench_dist_threshold=0.25,
        table_max_trans=0.0,
    ),
    "rizon_sharpa": Case(
        "rizon_sharpa_insertion_posttrain_fmb.yaml",
        "ppo",
        anneal_goal_path=False,
        wrench_dist_threshold=0.25,
        table_max_trans=0.01,
    ),
}


def _nested_overrides(case: Case) -> dict[str, object]:
    return {
        "env.wrench.dist_threshold": case.wrench_dist_threshold,
        "env.table.max_trans": case.table_max_trans,
    }


def _stage(case: Case) -> Stage:
    (stage,) = [
        s for s in load_recipe(str(recipe_path(case.recipe))).stages if s.name == case.stage
    ]
    return stage


def _env_args(stage: Stage) -> dict[str, object]:
    return {key: value for key, value in stage.hydra_args.items() if key.startswith("env.")}


def _cfg(task: str) -> ProgramEnvCfg:
    dextrah.envs.register_task(task)
    return gym.spec(task).kwargs[ENTRY_POINT]()


def _resolved(task: str, tokens: list[str], monkeypatch: pytest.MonkeyPatch) -> ProgramEnvCfg:
    """The dex-rl host's env: the launch gate, then ``resolve_env_cfg`` on the task cfg."""
    from dex_rl.utils import env as env_utils

    validate_env_override_keys(task, ENTRY_POINT, tokens)
    cfg = _cfg(task)
    monkeypatch.setattr(env_utils, "parse_isaac_env_cfg", lambda *args, **kwargs: cfg)
    exp = SimpleNamespace(task=task, device="cpu", num_envs=4, seed=1, task_overrides=None, env={})
    return dex_rl_simulation.resolve_env_cfg(exp, tokens, authored_env_keys=[])


def _nested(env_args: dict[str, object]) -> dict[str, Any]:
    """``env.a.b: v`` entries as the nested dict ``from_dict`` reads."""
    tree: dict[str, Any] = {}
    for key, value in env_args.items():
        *parents, leaf = key.removeprefix("env.").split(".")
        node = tree
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value
    return tree


def _from_dict(task: str, env_args: dict[str, object]) -> ProgramEnvCfg:
    cfg = _cfg(task)
    cfg.from_dict(_nested(env_args))
    return cfg


def _node(program: Any, cfg_type: type) -> Any:
    (cfg,) = [
        cfg
        for node in program.graph.nodes.values()
        if type(cfg := getattr(node, "cfg", None)) is cfg_type
    ]
    return cfg


@pytest.fixture(params=tuple(CASES))
def case(request: pytest.FixtureRequest) -> Case:
    return CASES[request.param]


@pytest.mark.parametrize("path", ["resolve_env_cfg", "scaffold", "from_dict"])
def test_a_recipe_resolves_and_its_nested_keys_reach_their_nodes(
    case: Case, path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = _stage(case)
    task = str(stage.cli_args["task"])
    env_args = {**_env_args(stage), **_nested_overrides(case)}
    tokens = render_hydra_args(env_args)
    if path == "scaffold":
        # The robot builds its deploy program on this cfg, which holds neither training-only
        # node: the values it reads are the pin.
        cfg = program_scaffold(task, "cpu", tokens).cfg
        assert (cfg.wrench.dist_threshold, cfg.table.max_trans) == (
            case.wrench_dist_threshold,
            case.table_max_trans,
        )
        assert cfg.goal_path.anneal is case.anneal_goal_path
        return
    if path == "resolve_env_cfg":
        cfg = _resolved(task, tokens, monkeypatch)
    else:
        cfg = _from_dict(task, env_args)
    program = cfg.build_program(fake_env_for(cfg))
    assert _node(program, WrenchNodeCfg).dist_threshold == case.wrench_dist_threshold
    assert _node(program, TableSourceNodeCfg).max_trans == case.table_max_trans
    assert _node(program, InsertionGoalNodeCfg).anneal_goal_path is case.anneal_goal_path


MISSPELT = {
    "env.goal_path.anneal_typo": ("anneal_typo", True),
    "env.table.max_tran": ("max_tran", 0.1),
}


@pytest.mark.parametrize("key", tuple(MISSPELT))
def test_a_misspelt_nested_key_fails_loud_on_every_path(
    case: Case, key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = str(_stage(case).cli_args["task"])
    name, value = MISSPELT[key]
    tokens = render_hydra_args({key: value})
    with pytest.raises(ValueError, match=rf"declares no field '{name}'"):
        validate_env_override_keys(task, ENTRY_POINT, tokens)
    from dex_rl.utils import env as env_utils

    monkeypatch.setattr(env_utils, "parse_isaac_env_cfg", lambda *args, **kwargs: _cfg(task))
    exp = SimpleNamespace(task=task, device="cpu", num_envs=4, seed=1, task_overrides=None, env={})
    with pytest.raises(ValueError, match=name):
        dex_rl_simulation.resolve_env_cfg(exp, tokens, authored_env_keys=[])
    with pytest.raises(ScaffoldError, match=rf"declares no field '{name}'"):
        program_scaffold(task, "cpu", tokens)
    with pytest.raises(KeyError, match=name):
        _from_dict(task, {key: value})


def test_an_old_flat_key_fails_at_launch_without_translation(case: Case) -> None:
    task = str(_stage(case).cli_args["task"])
    with pytest.raises(ValueError, match=r"declares no field 'table_max_trans'$"):
        validate_env_override_keys(task, ENTRY_POINT, ["env.table_max_trans=0.01"])
    with pytest.raises(KeyError, match="table_max_trans"):
        _from_dict(task, {"env.table_max_trans": 0.01})


def test_the_scaffold_refuses_an_old_flat_key_in_recorded_tokens(case: Case) -> None:
    task = str(_stage(case).cli_args["task"])
    with pytest.raises(ScaffoldError, match=r"declares no field 'table_max_trans'$"):
        program_scaffold(task, "cpu", ["env.table_max_trans=0.01"])


def test_the_scaffold_refuses_a_deleted_key_in_recorded_tokens(case: Case) -> None:
    task = str(_stage(case).cli_args["task"])
    with pytest.raises(ScaffoldError, match="declares no field 'randomize_robot_joint_pos'"):
        program_scaffold(task, "cpu", ["env.randomize_robot_joint_pos=true"])


CURRENT = ["env.table.max_trans=0.01", "env.wrench.dist_threshold=0.25"]
CURRENT_BLOCK = {"table": {"max_trans": 0.01}, "wrench": {"dist_threshold": 0.25}}


def test_play_replays_current_keys_and_refuses_old_keys(case: Case) -> None:
    from dex_rl.utils.dex_rl_cfg import apply_overrides
    from dex_rl.utils.env import apply_env_block

    task = str(_stage(case).cli_args["task"])
    cfg = _cfg(task)
    apply_env_block(cfg, CURRENT_BLOCK)
    apply_overrides(cfg, [*CURRENT, "env.table.max_trans=0.02"], "env")
    assert (cfg.table.max_trans, cfg.wrench.dist_threshold) == (0.02, 0.25)
    with pytest.raises(ValueError, match="no attribute 'table_max_trans'"):
        apply_overrides(_cfg(task), ["env.table_max_trans=0.01"], "env")
    with pytest.raises(AttributeError, match="no attribute .table_max_trans."):
        apply_env_block(_cfg(task), {"table_max_trans": 0.01})


def test_scaffold_keeps_last_value_of_a_repeated_current_key(case: Case) -> None:
    task = str(_stage(case).cli_args["task"])
    cfg = program_scaffold(task, "cpu", [*CURRENT, "env.table.max_trans=0.02"]).cfg
    assert (cfg.table.max_trans, cfg.wrench.dist_threshold) == (0.02, 0.25)


@pytest.mark.parametrize("old_keys", [False, True])
def test_resume_replays_current_block_and_refuses_old_keys(
    monkeypatch: pytest.MonkeyPatch,
    old_keys: bool,
) -> None:
    from dex_rl.utils import env as env_utils
    from dex_rl.utils.launch import build_train_parser

    stage = _stage(CASES["rizon_sharpa"])
    task = str(stage.cli_args["task"])
    cfg = _cfg(task)
    monkeypatch.setattr(env_utils, "parse_isaac_env_cfg", lambda *args, **kwargs: cfg)
    block = {"table_max_trans": 0.01} if old_keys else CURRENT_BLOCK
    monkeypatch.setattr(
        "dex_rl.utils.checkpoint.load_run_config_for_resume", lambda checkpoint: {"env": block}
    )
    monkeypatch.setattr(
        dex_rl_simulation, "finalize_training_env_cfg", lambda *args, **kwargs: None
    )
    args = build_train_parser().parse_args(
        [
            "--task",
            task,
            "--algorithm",
            "ppo",
            "--num_envs",
            "4",
            "--resume",
            "/run/ckpt.pth",
            "--config_path",
            str(REPO_ROOT / str(stage.cli_args["config_path"])),
        ]
    )
    # The checkpoint file is not read: a checkpoint that pins its run's trees.
    pins = stand_in_run_tree_pins(task, dex_rl_simulation.authored_agent_cfg(args))
    monkeypatch.setattr(
        "dextrah.training.asset_pins.checkpoint_assets",
        lambda checkpoint: CheckpointAssets(pins=pins, lineage={}),
    )
    args.device = "cpu"
    args.enable_cameras = False
    args.visualizer = None
    launches = []
    runtime = SimpleNamespace(
        prepare=lambda *args: None, launch=lambda *args: launches.append(args)
    )
    launch = ["env.wrench.dist_threshold=0.5"]
    if old_keys:
        with pytest.raises(AttributeError, match="no attribute .table_max_trans."):
            dex_rl_simulation.prepare_training_environment(
                args, launch, launch, runtime, rank_offset=0, asset_roots={}
            )
        assert not launches
        return
    exp, actual, _, _, _ = dex_rl_simulation.prepare_training_environment(
        args, launch, launch, runtime, rank_offset=0, asset_roots={}
    )
    assert exp.env == {"table.max_trans": 0.01, "wrench.dist_threshold": 0.5}
    assert (actual.table.max_trans, actual.wrench.dist_threshold) == (0.01, 0.5)
    assert len(launches) == 1
