"""A training run's pins: bound before its env cfg exists, checked on resume and restore."""

from argparse import Namespace
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

import gymnasium as gym
import pytest
import torch
from dex_rl.config import TrainingRunConfig

from dextrah.assets import trees
from dextrah.assets.trees import AssetPinError, pins_state, run_trees, task_trees, tree_root
from dextrah.training import dex_rl_simulation
from dextrah.training.asset_inputs import ResumeAssets
from dextrah.training.asset_pins import (
    AssetPinController,
    AssetPinState,
    RunAssets,
    bind_run_trees,
    record_asset_pins_in_wandb,
)

from .conftest import BC_TASK, PLAIN_TASK, ROBOT_TREE, SCENE_TREE, TEACHER_ONLY_TREE, Publish

AGENT = {
    "algorithm": "ppo",
    "algo_cfg": {"gamma": 0.99},
    "policy": {},
    "obs_groups": {"obs": ["x"]},
    "rollout_horizon": 16,
}


def _exp(task: str, *, pbt: bool = False) -> TrainingRunConfig:
    exp = TrainingRunConfig.from_dex_rl_cfg(
        AGENT, task_id=task, algorithm="ppo", num_envs=1, device="cpu"
    )
    exp.pbt = {"enabled": True} if pbt else None
    return exp


def _prepare(
    exp: TrainingRunConfig,
    monkeypatch: pytest.MonkeyPatch,
    *,
    asset_roots: dict[str, str],
    resume: Path | None = None,
    env_hydra_args: tuple[str, ...] = (),
    authored_agent: Mapping[str, object] = MappingProxyType({}),
    extra_args: tuple[str, ...] = (),
) -> tuple[RunAssets, list[dict[str, Path]]]:
    """Run ``prepare_training_environment``; returns its trees and what was bound when the env
    cfg was parsed (empty when the run was refused before). With ``env_hydra_args`` the task is
    an in-tree one, whose ``env.*`` keys are checked against its env cfg factory.
    ``authored_agent`` stands in for the agent yaml as authored."""
    monkeypatch.setattr("dex_rl.utils.launch.register_task", lambda *args: None)
    monkeypatch.setattr("dextrah.envs.register_task", lambda task: None)
    monkeypatch.setattr("dex_rl.utils.launch.configure_training_cameras", lambda *args: {})
    monkeypatch.setattr(TrainingRunConfig, "from_args", lambda *args: exp)
    monkeypatch.setattr("dex_rl.utils.checkpoint.load_run_config_for_resume", lambda checkpoint: {})
    monkeypatch.setattr(dex_rl_simulation, "authored_agent_cfg", lambda args: authored_agent)
    monkeypatch.setattr(
        dex_rl_simulation, "finalize_training_env_cfg", lambda *args, **kwargs: None
    )
    env_cfg_parses = []

    def parse_env_cfg(*args: object, **kwargs: object) -> SimpleNamespace:
        declared = run_trees(exp.task, exp.yaml_constants())
        env_cfg_parses.append({tree: tree_root(tree) for tree in declared})
        return SimpleNamespace(seed=0)

    monkeypatch.setattr("dex_rl.utils.env.parse_isaac_env_cfg", parse_env_cfg)
    args = Namespace(
        task=exp.task,
        task_module=None if env_hydra_args else "test-registered",
        config_path=None,
        device="cpu",
        resume=None if resume is None else str(resume),
    )
    runtime = SimpleNamespace(prepare=lambda *args: None, launch=lambda *args: None)
    try:
        *_, run_assets = dex_rl_simulation.prepare_training_environment(
            args,
            list(extra_args),
            list(env_hydra_args),
            runtime,
            rank_offset=0,
            asset_roots=asset_roots,
        )
    finally:
        assert len(env_cfg_parses) <= 1
    return run_assets, env_cfg_parses


def _checkpoint(path: Path, pins: dict[str, str], lineage: dict[str, Any] | None = None) -> Path:
    """A checkpoint as ``train.py`` writes it: the controller's state under ``extra_state``."""
    state = AssetPinState(pins=pins, lineage=lineage or {})
    torch.save({"model": {}, "extra_state": state.extra_state()}, path)
    return path


@pytest.fixture
def bc_pins(published: Publish) -> dict[str, str]:
    return {"robot": published(ROBOT_TREE), "scene": published(SCENE_TREE)}


def test_a_fresh_run_binds_its_declared_trees_before_its_env_cfg(
    bc_pins: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    roots = {tree: pin for tree, pin in bc_pins.items()}
    run_assets, parses = _prepare(_exp(BC_TASK), monkeypatch, asset_roots=roots)
    assert run_assets == RunAssets(pins=bc_pins, resume=None)
    assert (parses[0]["robot"] / "data/readme.txt").read_bytes() == ROBOT_TREE.encode()


def test_an_agent_yaml_declaring_its_trees_as_a_mapping_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = {**AGENT, "asset_trees": {"scene": True}}
    exp = TrainingRunConfig.from_dex_rl_cfg(
        agent, task_id=PLAIN_TASK, algorithm="ppo", num_envs=1, device="cpu"
    )
    with pytest.raises(TypeError, match="asset_trees must be a list of distinct tree names"):
        _prepare(exp, monkeypatch, asset_roots={}, authored_agent=agent)


class _FactoryCalled(Exception):
    """Stops a launch at its env cfg factory, which has recorded what was bound."""


def _recording_factory(
    task: str, monkeypatch: pytest.MonkeyPatch, bound: list[dict[str, Path]]
) -> None:
    """Make ``task``'s env cfg factory record the trees bound when it is called."""

    def factory() -> None:
        bound.append({tree: tree_root(tree) for tree in task_trees(task)})
        raise _FactoryCalled

    monkeypatch.setitem(gym.spec(task).kwargs, "env_cfg_entry_point", factory)


def test_an_env_override_check_calls_the_env_cfg_factory_after_the_trees_are_bound(
    bc_pins: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    bound: list[dict[str, Path]] = []
    _recording_factory(BC_TASK, monkeypatch, bound)
    roots = {tree: pin for tree, pin in bc_pins.items()}
    with pytest.raises(_FactoryCalled):
        _prepare(_exp(BC_TASK), monkeypatch, asset_roots=roots, env_hydra_args=("env.seed=1",))
    assert bound == [{tree: tree_root(tree) for tree in bc_pins}]


def test_a_refused_resume_never_calls_the_env_cfg_factory(
    published: Publish,
    bc_pins: dict[str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bound: list[dict[str, Path]] = []
    _recording_factory(BC_TASK, monkeypatch, bound)
    checkpoint = _checkpoint(tmp_path / "last.pth", bc_pins)
    newer = published(ROBOT_TREE, {"data/readme.txt": b"robot v2"})
    with pytest.raises(AssetPinError, match="--asset_tree names"):
        _prepare(
            _exp(BC_TASK),
            monkeypatch,
            asset_roots={"robot": newer},
            resume=checkpoint,
            env_hydra_args=("env.seed=1",),
        )
    assert bound == []


@pytest.mark.parametrize(
    ("roots", "error"),
    [
        (
            {"robot"},
            r"--asset_tree names no scene \(declared\); the recipe's assets: section names each",
        ),
        ({"robot", "scene", "teacher_scene"}, r"--asset_tree names teacher_scene"),
    ],
)
def test_a_fresh_run_refuses_flags_that_are_not_its_declared_trees(
    published: Publish,
    bc_pins: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    roots: set[str],
    error: str,
) -> None:
    all_roots = {
        **{tree: pin for tree, pin in bc_pins.items()},
        "teacher_scene": published(TEACHER_ONLY_TREE),
    }
    with pytest.raises(AssetPinError, match=error):
        _prepare(
            _exp(BC_TASK),
            monkeypatch,
            asset_roots={tree: all_roots[tree] for tree in roots},
        )


def test_an_agent_declared_tree_needs_its_flag_too(
    published: Publish, bc_pins: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    roots = {tree: pin for tree, pin in bc_pins.items()}
    agent = {**AGENT, "asset_trees": ["teacher_scene"]}
    exp = TrainingRunConfig.from_dex_rl_cfg(
        agent, task_id=BC_TASK, algorithm="ppo", num_envs=1, device="cpu"
    )
    with pytest.raises(AssetPinError, match="names no teacher_scene"):
        _prepare(exp, monkeypatch, asset_roots=roots, authored_agent=agent)
    teacher_scene = published(TEACHER_ONLY_TREE)
    run_assets, _ = _prepare(
        exp,
        monkeypatch,
        asset_roots={**roots, "teacher_scene": teacher_scene},
        authored_agent=agent,
    )
    assert run_assets.pins == {**bc_pins, "teacher_scene": teacher_scene}


def test_a_launch_token_overriding_the_agent_trees_is_refused(
    bc_pins: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    roots = {tree: pin for tree, pin in bc_pins.items()}
    with pytest.raises(AssetPinError, match="asset_trees is the agent yaml's declaration"):
        _prepare(
            _exp(BC_TASK),
            monkeypatch,
            asset_roots=roots,
            extra_args=("asset_trees=[teacher_scene]",),
        )


@pytest.mark.parametrize("pbt", [False, True])
def test_a_resume_binds_the_checkpoints_pins(
    bc_pins: dict[str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pbt: bool,
) -> None:
    checkpoint = _checkpoint(tmp_path / "last.pth", bc_pins)
    # A PBT resume adopts no recorded run config; the pin check runs all the same.
    exp = _exp(BC_TASK, pbt=pbt)
    run_assets, parses = _prepare(exp, monkeypatch, asset_roots={}, resume=checkpoint)
    assert run_assets.pins == bc_pins
    assert run_assets.resume is not None and run_assets.resume.assets.pins == bc_pins
    assert parses[0]["scene"] == tree_root("scene")
    # A flag naming the pinned root is accepted.
    same, _ = _prepare(exp, monkeypatch, asset_roots={"robot": bc_pins["robot"]}, resume=checkpoint)
    assert same.pins == bc_pins


def test_a_resume_refuses_a_flag_naming_another_commit_naming_both_roots(
    published: Publish,
    bc_pins: dict[str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = _checkpoint(tmp_path / "last.pth", bc_pins)
    newer = published(ROBOT_TREE, {"data/readme.txt": b"robot v2"})
    assert newer != bc_pins["robot"]
    with pytest.raises(AssetPinError) as refused:
        _prepare(_exp(BC_TASK), monkeypatch, asset_roots={"robot": newer}, resume=checkpoint)
    message = str(refused.value)
    assert f"robot: --asset_tree names {newer}" in message
    assert f"the checkpoint pins {bc_pins['robot']}" in message


def test_a_resume_refuses_an_uncached_other_version_without_reaching_its_store(
    published: Publish,
    bc_pins: dict[str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = _checkpoint(tmp_path / "last.pth", bc_pins)
    newer = published(ROBOT_TREE, {"data/readme.txt": b"robot v2"}, cached=False)
    monkeypatch.setattr(trees, "tree_dir", lambda root: pytest.fail("download reached"))
    with pytest.raises(AssetPinError) as refused:
        _prepare(_exp(BC_TASK), monkeypatch, asset_roots={"robot": newer}, resume=checkpoint)
    assert str(refused.value) == (
        f"--resume {checkpoint} is pinned to other roots: robot: --asset_tree names "
        f"{newer}, the checkpoint pins {bc_pins['robot']}"
    )


def test_a_resume_refuses_a_checkpoint_missing_a_declared_pin(
    bc_pins: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = _checkpoint(tmp_path / "last.pth", {"robot": bc_pins["robot"]})
    with pytest.raises(
        AssetPinError, match=r"asset_pins names no scene \(declared\); it was trained before"
    ):
        _prepare(_exp(BC_TASK), monkeypatch, asset_roots={}, resume=checkpoint)


def test_a_checkpoint_written_before_pins_resumes_only_a_run_declaring_no_tree(
    bc_pins: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "pre_pins.pth"
    torch.save({"model": {}}, checkpoint)
    run_assets, parses = _prepare(_exp(PLAIN_TASK), monkeypatch, asset_roots={}, resume=checkpoint)
    assert run_assets == RunAssets(pins={}, resume=ResumeAssets(str(checkpoint), None))
    with pytest.raises(AssetPinError, match="names no robot, scene"):
        _prepare(_exp(BC_TASK), monkeypatch, asset_roots={}, resume=checkpoint)


def test_bind_run_trees_replaces_the_binding_with_exactly_the_run_trees(
    published: Publish, bc_pins: dict[str, str]
) -> None:
    roots = {tree: pin for tree, pin in bc_pins.items()}
    bind_run_trees(
        BC_TASK,
        {"asset_trees": ["teacher_scene"]},
        {**roots, "teacher_scene": published(TEACHER_ONLY_TREE)},
        resume_checkpoint=None,
        pinned_by="--asset_tree",
    )
    bind_run_trees(PLAIN_TASK, {}, {}, resume_checkpoint=None, pinned_by="--asset_tree")
    with pytest.raises(AssetPinError, match="tree robot is not bound"):
        tree_root("robot")


def test_a_fresh_run_takes_fabrics_sims_pin_for_a_declared_tree_its_table_names(
    bc_pins: dict[str, str], published: Publish, monkeypatch: pytest.MonkeyPatch
) -> None:
    # "robot" stands in for a robot tree fabrics-sim's table pins; a table tree the run does not
    # declare is not bound.
    table = {"robot": bc_pins["robot"], "unread": published(TEACHER_ONLY_TREE)}
    monkeypatch.setattr(trees, "robot_tree_pins", lambda: table)
    run_assets, parses = _prepare(
        _exp(BC_TASK), monkeypatch, asset_roots={"scene": bc_pins["scene"]}
    )
    assert run_assets == RunAssets(pins=bc_pins, resume=None)
    assert (parses[0]["robot"] / "data/readme.txt").read_bytes() == ROBOT_TREE.encode()
    with pytest.raises(AssetPinError, match="tree unread is not bound"):
        tree_root("unread")


def test_a_recipe_restating_a_tree_fabrics_sim_pins_is_refused(
    bc_pins: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trees, "robot_tree_pins", lambda: {"robot": bc_pins["robot"]})
    roots = {tree: pin for tree, pin in bc_pins.items()}
    restated = "--asset_tree names robot, which fabrics-sim's tree table pins"
    with pytest.raises(AssetPinError, match=restated):
        _prepare(_exp(BC_TASK), monkeypatch, asset_roots=roots)
    checkpoint = _checkpoint(tmp_path / "last.pth", bc_pins)
    with pytest.raises(AssetPinError, match=restated):
        _prepare(_exp(BC_TASK), monkeypatch, asset_roots=roots, resume=checkpoint)


def test_a_resume_refuses_a_fabrics_pin_that_differs_from_its_checkout(
    bc_pins: dict[str, str],
    published: Publish,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    moved = published(ROBOT_TREE, {"data/readme.txt": b"the next robot version"})
    trees.bind_trees(bc_pins, pinned_by="previous run")
    previous = tree_root("robot")
    monkeypatch.setattr(trees, "robot_tree_pins", lambda: {"robot": moved})
    checkpoint = _checkpoint(tmp_path / "last.pth", bc_pins)
    with monkeypatch.context() as refusing_fetch:
        refusing_fetch.setattr(
            trees, "tree_dir", lambda root: pytest.fail("fetch before comparison")
        )
        with pytest.raises(
            AssetPinError, match="resume on a checkout of its training commit"
        ) as refusal:
            _prepare(_exp(BC_TASK), monkeypatch, asset_roots={}, resume=checkpoint)
    assert bc_pins["robot"] in str(refusal.value)
    assert moved in str(refusal.value)
    assert tree_root("robot") == previous


LINEAGE = {
    "teacher": {
        "checkpoint": {"ref": "wandb:e/p/run", "file": "latest_7.pth", "sha256": "a" * 64},
        "asset_pins": {},
        "asset_lineage": {},
    }
}


def test_the_controller_writes_and_restores_the_run_state(
    bc_pins: dict[str, str],
) -> None:
    controller = AssetPinController(AssetPinState(pins=bc_pins, lineage=LINEAGE))
    state = controller.checkpoint_extra_state()
    assert state == {"asset_pins": pins_state(bc_pins), "asset_lineage": LINEAGE}
    controller.restore_checkpoint_extra_state(state)
    # A run that binds and consumes nothing restores a checkpoint written before pins.
    AssetPinController(AssetPinState(pins={}, lineage={})).restore_checkpoint_extra_state(None)


def test_the_controller_refuses_restored_state_that_is_not_the_runs(
    published: Publish, bc_pins: dict[str, str]
) -> None:
    controller = AssetPinController(AssetPinState(pins=bc_pins, lineage=LINEAGE))
    newer = published(SCENE_TREE, {"data/readme.txt": b"scene v2"})
    restored = {
        "asset_pins": pins_state({**bc_pins, "scene": newer}),
        "asset_lineage": {
            "teacher": {
                **LINEAGE["teacher"],
                "checkpoint": {**LINEAGE["teacher"]["checkpoint"], "sha256": "b" * 64},
            }
        },
    }
    with pytest.raises(AssetPinError) as refused:
        controller.restore_checkpoint_extra_state(restored)
    message = str(refused.value)
    assert f"restored {newer}" in message
    assert f"bound {bc_pins['scene']}" in message
    assert f"(sha256 {'b' * 64}), this run latest_7.pth (sha256 {'a' * 64})" in message
    assert "robot" not in message
    with pytest.raises(AssetPinError, match=r"asset_pins.robot: restored nothing"):
        controller.restore_checkpoint_extra_state(None)


def test_wandb_records_each_trees_root(
    bc_pins: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import wandb
    from wandb.sdk.wandb_config import Config

    config = Config()
    monkeypatch.setattr(wandb, "run", SimpleNamespace(config=config))
    record_asset_pins_in_wandb(bc_pins)
    assert dict(config["assets"]) == bc_pins
    monkeypatch.setattr(wandb, "run", None)
    record_asset_pins_in_wandb({tree: f"{root}-other" for tree, root in bc_pins.items()})
    assert dict(config["assets"]) == bc_pins


def test_wandb_replaces_a_resumed_runs_historical_records(
    bc_pins: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import wandb
    from wandb.sdk.wandb_config import Config

    config = Config()
    historical = {
        tree: {"root": root, "manifest_sha256": "b" * 64} for tree, root in bc_pins.items()
    }
    config.update({"assets": historical})
    monkeypatch.setattr(wandb, "run", SimpleNamespace(config=config))
    record_asset_pins_in_wandb(bc_pins)
    assert dict(config["assets"]) == bc_pins


def test_wandb_refuses_a_reused_run_bound_to_different_roots(
    published: Publish, bc_pins: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import wandb
    from wandb.sdk.lib.config_util import ConfigError
    from wandb.sdk.wandb_config import Config

    config = Config()
    config.update({"assets": bc_pins})
    monkeypatch.setattr(wandb, "run", SimpleNamespace(config=config))
    other = published(SCENE_TREE, {"data/readme.txt": b"scene v2"})
    with pytest.raises(ConfigError, match="assets"):
        record_asset_pins_in_wandb({**bc_pins, "scene": other})
    assert dict(config["assets"]) == bc_pins


def test_wandb_refuses_a_historical_record_of_different_roots(
    published: Publish, bc_pins: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import wandb
    from wandb.sdk.lib.config_util import ConfigError
    from wandb.sdk.wandb_config import Config

    config = Config()
    historical = {
        tree: {"root": root, "manifest_sha256": "b" * 64} for tree, root in bc_pins.items()
    }
    config.update({"assets": historical})
    monkeypatch.setattr(wandb, "run", SimpleNamespace(config=config))
    other = published(SCENE_TREE, {"data/readme.txt": b"scene v2"})
    with pytest.raises(ConfigError, match="assets"):
        record_asset_pins_in_wandb({**bc_pins, "scene": other})
    assert dict(config["assets"]) == historical
