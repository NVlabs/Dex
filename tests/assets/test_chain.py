"""A two-stage chain shaped like the plug-socket posttrain recipe, launched end to end.

The BC stage runs on its own ``*-BC`` task with a dagger cfg and a teacher trained on another
task; the PPO stage runs on the job-level task and is handed the BC stage's terminal checkpoint
as ``--init_policy_ckpt``. Each stage reads one tree the other never declares. Training is an
in-process stand-in for ``scripts/rl/train.py``: it binds through
``prepare_training_environment``, applies the input rules and writes the asset controller's
state into its checkpoint.
"""

import hashlib
import os
import time
from pathlib import Path

import gymnasium as gym
import pytest
import torch

from dextrah.assets.trees import (
    TASK_TREES_KWARG,
    AssetPinError,
    TreeUse,
    checkpoint_assets,
    parse_asset_tree_flags,
    pins_state,
    task_trees,
    tree_root,
)
from dextrah.training import launch
from dextrah.training.asset_inputs import consume_inputs, consumed_refs
from dextrah.training.asset_pins import AssetPinController, AssetPinState
from dextrah.training.launch import RecipeError, main

from .conftest import (
    ROBOT_TREE,
    ROBOT_V1,
    ROBOT_V2,
    TEACHER_ONLY_TREE,
    TEACHER_TASK,
    Publish,
    fixture_pin,
)
from .test_training_pins import _exp, _prepare

BC_SCENE_TREE = "hf://datasets/test/assets/objects/fixture_bc_scene"
PPO_SCENE_TREE = "hf://datasets/test/assets/objects/fixture_ppo_scene"
CHAIN_BC_TASK = "Assets-Test-Chain-BC-v0"
CHAIN_TASK = "Assets-Test-Chain-v0"
TREES = ("robot", "bc_scene", "ppo_scene", "teacher_scene")

for _task, _trees in {
    CHAIN_BC_TASK: {"robot": TreeUse(robot=True), "bc_scene": TreeUse(robot=False)},
    CHAIN_TASK: {"robot": TreeUse(robot=True), "ppo_scene": TreeUse(robot=False)},
}.items():
    if _task not in gym.registry:
        gym.register(id=_task, entry_point="unused:Env", kwargs={TASK_TREES_KWARG: _trees})

BC_SCENE_V1 = fixture_pin(BC_SCENE_TREE)
PPO_SCENE_V1 = fixture_pin(PPO_SCENE_TREE)
PPO_SCENE_V2 = fixture_pin(PPO_SCENE_TREE, 2)

RECIPE = f"""\
task: {CHAIN_TASK}
num_envs: 4
assets:
  robot: {ROBOT_V1}
stages:
  bc:
    algorithm: dagger
    distill_modality: state
    task: {CHAIN_BC_TASK}
    teacher_ckpt: ???
    experiment_name: chain_bc
    assets:
      bc_scene: {BC_SCENE_V1}
  ppo:
    handoff: init_policy_ckpt
    algorithm: ppo
    experiment_name: chain_ppo
    assets:
      ppo_scene: {PPO_SCENE_V1}
"""


def _identity(checkpoint: Path) -> str:
    """An input identity's sha256 for a checkpoint with no sidecar or run config beside it."""
    line = f"checkpoint\0{hashlib.sha256(checkpoint.read_bytes()).hexdigest()}\n"
    return hashlib.sha256(line.encode()).hexdigest()


def _bound(tree: str) -> bool:
    try:
        tree_root(tree)
    except AssetPinError:
        return False
    return True


class _Trainer:
    """Stands in for one ``train.py`` process per stage; returns its exit code."""

    def __init__(self, repo_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.repo_root = repo_root
        self.monkeypatch = monkeypatch
        self.bound: list[dict[str, bool]] = []
        self.refusals: list[str] = []
        self.checkpoints: list[Path] = []

    def __call__(self, cmd: list[str], **kwargs: object) -> int:
        flags = {}
        asset_trees = []
        for token in cmd:
            key, _, value = token.partition("=")
            if key == "--asset_tree":
                asset_trees.append(value)
            elif key.startswith("--"):
                flags[key[2:]] = value
        exp = _exp(flags["task"])
        resume = Path(flags["resume"]) if "resume" in flags else None
        run_assets, _ = _prepare(
            exp,
            self.monkeypatch,
            asset_roots=parse_asset_tree_flags(asset_trees),
            resume=resume,
        )
        self.bound.append({tree: _bound(tree) for tree in TREES})
        refs = consumed_refs(
            teacher_ckpt=flags.get("teacher_ckpt"),
            init_policy_ckpt=flags.get("init_policy_ckpt"),
            consumes_teacher=flags["algorithm"] == "dagger",
        )
        try:
            consumed = consume_inputs(
                refs,
                run_pins=run_assets.pins,
                resume=run_assets.resume,
                resolve=str,
                agree=lambda identify: identify(),
                snapshot_dir=self.repo_root / f"inputs_{len(self.bound)}",
            )
        except AssetPinError as error:
            self.refusals.append(str(error))
            return 1
        controller = AssetPinController(AssetPinState(run_assets.pins, consumed.lineage))
        experiment = flags["experiment_name"]
        run_dir = self.repo_root / flags["log_dir_root"] / f"{experiment}_run0" / "nn"
        run_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = run_dir / f"last_{experiment}_ep_{len(self.bound)}_rew_0.0000.pth"
        torch.save({"model": {}, "extra_state": controller.checkpoint_extra_state()}, checkpoint)
        marker = run_dir / launch._FINAL_CHECKPOINT_MARKER
        marker.write_text(checkpoint.name + "\n")
        # Newer than the launcher's stage start whatever the file clock's granularity.
        stamp = time.time() + 2
        os.utime(marker, (stamp, stamp))
        self.checkpoints.append(checkpoint)
        return 0


@pytest.fixture
def trees(published: Publish) -> dict[str, str]:
    """The recipe's trees published and not yet cached; the teacher's scene, which only its
    checkpoint pins."""
    return {
        "robot": published(ROBOT_TREE, cached=False),
        "bc_scene": published(BC_SCENE_TREE, cached=False),
        "ppo_scene": published(PPO_SCENE_TREE, cached=False),
        "teacher_scene": published(TEACHER_ONLY_TREE, cached=False),
    }


def _teacher(tmp_path: Path, pins: dict[str, str]) -> Path:
    """A teacher checkpoint trained on ``TEACHER_TASK`` (the robot tree and its own scene)."""
    assert set(pins) == set(task_trees(TEACHER_TASK))
    path = tmp_path / "teacher" / "latest_7.pth"
    path.parent.mkdir()
    state = AssetPinState(pins=pins, lineage={})
    torch.save({"model": {"w": torch.ones(1)}, "extra_state": state.extra_state()}, path)
    return path


def _launch(
    tmp_path: Path,
    teacher: Path,
    monkeypatch: pytest.MonkeyPatch,
    recipe: str = RECIPE,
    passthrough: tuple[str, ...] = (),
) -> tuple[int, _Trainer]:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    recipe_path = tmp_path / "rizon_sharpa_insertion_posttrain_chain.yaml"
    recipe_path.write_text(recipe)
    trainer = _Trainer(repo_root, monkeypatch)
    monkeypatch.setattr(launch, "REPO_ROOT", repo_root)
    monkeypatch.setattr(launch, "run_training", trainer)
    argv = ["--local", "--num_gpus", "1", "--recipe_yaml", str(recipe_path)]
    return main([*argv, "--", f"--teacher_ckpt={teacher}", *passthrough]), trainer


def test_each_stage_binds_its_own_trees_and_the_handoff_carries_the_lineage(
    tmp_path: Path,
    trees: dict[str, str],
    store_for_launch: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    teacher = _teacher(tmp_path, {"robot": trees["robot"], "teacher_scene": trees["teacher_scene"]})
    returncode, trainer = _launch(tmp_path, teacher, monkeypatch)
    assert returncode == 0
    assert trainer.refusals == []
    # A tree only one stage declares is bound in that stage alone; the teacher's own scene
    # is bound in neither.
    assert trainer.bound == [
        {"robot": True, "bc_scene": True, "ppo_scene": False, "teacher_scene": False},
        {"robot": True, "bc_scene": False, "ppo_scene": True, "teacher_scene": False},
    ]
    # The launcher fetched the recipe's trees; a tree only an input pins is never fetched.
    for tree in ("robot", "bc_scene", "ppo_scene"):
        assert store_for_launch.get(trees[tree]) is not None
    assert store_for_launch.get(trees["teacher_scene"]) is None

    bc_checkpoint, ppo_checkpoint = trainer.checkpoints
    recorded = checkpoint_assets(str(ppo_checkpoint))
    assert recorded is not None
    assert recorded.pins == {"robot": trees["robot"], "ppo_scene": trees["ppo_scene"]}
    # The BC stage's checkpoint is the PPO stage's input: its pins (the BC-only tree among
    # them) are lineage, and its own teacher lineage nests with file name and digest.
    assert recorded.lineage == {
        "init_policy": {
            "checkpoint": {
                "ref": str(bc_checkpoint),
                "file": bc_checkpoint.name,
                "sha256": _identity(bc_checkpoint),
            },
            "asset_pins": pins_state({"robot": trees["robot"], "bc_scene": trees["bc_scene"]}),
            "asset_lineage": {
                "teacher": {
                    "checkpoint": {
                        "ref": str(teacher),
                        "file": teacher.name,
                        "sha256": _identity(teacher),
                    },
                    "asset_pins": pins_state(
                        {"robot": trees["robot"], "teacher_scene": trees["teacher_scene"]}
                    ),
                    "asset_lineage": {},
                }
            },
        }
    }


def test_a_stage_started_from_a_handoff_resumes_alone_and_keeps_its_lineage(
    tmp_path: Path,
    trees: dict[str, str],
    store_for_launch: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    teacher = _teacher(tmp_path, {"robot": trees["robot"], "teacher_scene": trees["teacher_scene"]})
    returncode, trainer = _launch(tmp_path, teacher, monkeypatch)
    assert returncode == 0
    started = checkpoint_assets(str(trainer.checkpoints[1]))
    # The documented re-entry after a lost task: the stage alone, its own checkpoint resumed;
    # the hand-off that started it is not named again.
    recipe_path = tmp_path / "rizon_sharpa_insertion_posttrain_chain.yaml"
    argv = ["--local", "--num_gpus", "1", "--recipe_yaml", str(recipe_path), "--stage", "ppo"]
    assert main([*argv, "--", f"--resume={trainer.checkpoints[1]}"]) == 0
    assert trainer.refusals == []
    assert checkpoint_assets(str(trainer.checkpoints[2])) == started


def test_a_resume_naming_another_unpublished_version_is_refused_without_fetching_it(
    tmp_path: Path,
    trees: dict[str, str],
    store_for_launch: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    teacher = _teacher(tmp_path, {"robot": trees["robot"], "teacher_scene": trees["teacher_scene"]})
    returncode, trainer = _launch(tmp_path, teacher, monkeypatch)
    assert returncode == 0
    recipe_path = tmp_path / "rizon_sharpa_insertion_posttrain_chain.yaml"
    argv = ["--local", "--num_gpus", "1", "--recipe_yaml", str(recipe_path), "--stage", "ppo"]
    unpublished = PPO_SCENE_V2
    passthrough = [f"--resume={trainer.checkpoints[1]}", f"--asset_tree=ppo_scene={unpublished}"]
    # The refusal names both versions; the launcher never reached for the one the run cannot use.
    with pytest.raises(
        AssetPinError, match=r"pinned to other roots: ppo_scene: --asset_tree names"
    ):
        main([*argv, "--", *passthrough])
    assert len(trainer.bound) == 2


def test_a_recipe_resume_naming_another_unpublished_version_is_refused_without_fetching_it(
    tmp_path: Path,
    trees: dict[str, str],
    store_for_launch: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    teacher = _teacher(tmp_path, {"robot": trees["robot"], "teacher_scene": trees["teacher_scene"]})
    returncode, trainer = _launch(tmp_path, teacher, monkeypatch)
    assert returncode == 0
    # The resume is the recipe's own key, not a trailing flag.
    recipe_path = tmp_path / "ppo_resume.yaml"
    recipe_path.write_text(
        f"task: {CHAIN_TASK}\nnum_envs: 4\nalgorithm: ppo\nexperiment_name: chain_ppo\n"
        f"resume: {trainer.checkpoints[1]}\n"
        f"assets:\n  robot: {ROBOT_V1}\n  ppo_scene: {PPO_SCENE_V2}\nhydra_args: {{}}\n"
    )
    argv = ["--local", "--num_gpus", "1", "--recipe_yaml", str(recipe_path)]
    with pytest.raises(
        AssetPinError, match=r"pinned to other roots: ppo_scene: --asset_tree names"
    ):
        main(argv)
    assert len(trainer.bound) == 2


def test_a_chain_stage_resume_key_is_refused_before_any_tree_is_fetched(
    tmp_path: Path,
    trees: dict[str, str],
    store_for_launch: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    teacher = _teacher(tmp_path, {"robot": trees["robot"], "teacher_scene": trees["teacher_scene"]})
    returncode, trainer = _launch(tmp_path, teacher, monkeypatch)
    assert returncode == 0
    # A fetch of the unpublished root would raise the store's error instead of the refusal.
    recipe_path = tmp_path / "chain_resume.yaml"
    recipe_path.write_text(
        RECIPE.replace(
            "    algorithm: ppo\n", f"    algorithm: ppo\n    resume: {trainer.checkpoints[1]}\n"
        ).replace(PPO_SCENE_V1, PPO_SCENE_V2)
    )
    argv = ["--local", "--num_gpus", "1", "--recipe_yaml", str(recipe_path)]
    with pytest.raises(RecipeError, match="resume one stage with --stage"):
        main([*argv, "--", f"--teacher_ckpt={teacher}"])
    assert len(trainer.bound) == 2


def test_own_run_recovery_on_a_whole_chain_still_checks_a_later_stage_tree_before_the_first_trains(
    tmp_path: Path,
    published: Publish,
    store_for_launch: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    robot = published(ROBOT_TREE, cached=False)
    published(BC_SCENE_TREE, cached=False)
    ppo_scene = published(PPO_SCENE_TREE, cached=False)
    teacher_scene = published(TEACHER_ONLY_TREE, cached=False)
    from dextrah.assets import trees as asset_trees

    original = asset_trees.tree_dir

    def unavailable(root: str) -> Path:
        if root == ppo_scene:
            raise OSError("later stage download failed")
        return original(root)

    monkeypatch.setattr(asset_trees, "tree_dir", unavailable)
    teacher = _teacher(tmp_path, {"robot": robot, "teacher_scene": teacher_scene})
    recipe_path = tmp_path / "chain.yaml"
    recipe_path.write_text(RECIPE)
    monkeypatch.setattr(launch, "run_training", lambda *args, **kwargs: pytest.fail("trained"))
    argv = ["--local", "--num_gpus", "1", "--recipe_yaml", str(recipe_path)]
    # Each stage may recover its own run, but a whole chain is checked before its first stage
    # spends its budget: the PPO stage's unavailable tree stops the launch.
    with pytest.raises(OSError, match="later stage download failed"):
        main([*argv, "--", f"--teacher_ckpt={teacher}", "--resume_own_wandb_run"])


def test_a_teacher_on_another_robot_version_stops_the_chain_in_its_first_stage(
    tmp_path: Path,
    trees: dict[str, str],
    published: Publish,
    store_for_launch: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    robot_v2 = published(ROBOT_TREE, {"data/readme.txt": b"v2"}, cached=False)
    teacher = _teacher(tmp_path, {"robot": robot_v2, "teacher_scene": trees["teacher_scene"]})
    returncode, trainer = _launch(tmp_path, teacher, monkeypatch)
    assert returncode == 1
    assert len(trainer.bound) == 1
    [refusal] = trainer.refusals
    assert (f"robot: the run pins {trees['robot']}, the teacher pins {robot_v2}") in refusal


def test_a_later_stage_naming_another_robot_version_is_refused_before_the_first_trains(
    tmp_path: Path,
    trees: dict[str, str],
    store_for_launch: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recipe = RECIPE.replace(
        f"      ppo_scene: {PPO_SCENE_V1}\n",
        f"      ppo_scene: {PPO_SCENE_V1}\n      robot: {ROBOT_V2}\n",
    )
    teacher = _teacher(tmp_path, {"robot": trees["robot"], "teacher_scene": trees["teacher_scene"]})
    with pytest.raises(
        RecipeError,
        match=rf"assets.robot: stage 'bc' pins {ROBOT_V1}, stage 'ppo' pins {ROBOT_V2}",
    ):
        _launch(tmp_path, teacher, monkeypatch, recipe)
    # Nothing trained and nothing was fetched.
    assert store_for_launch.get(trees["robot"]) is None


def test_a_trailing_asset_tree_replaces_a_per_stage_tree_only_in_the_stage_pinning_it(
    tmp_path: Path,
    trees: dict[str, str],
    published: Publish,
    store_for_launch: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bc_scene_v2 = published(BC_SCENE_TREE, {"data/readme.txt": b"v2"}, cached=False)
    teacher = _teacher(tmp_path, {"robot": trees["robot"], "teacher_scene": trees["teacher_scene"]})
    returncode, trainer = _launch(
        tmp_path, teacher, monkeypatch, passthrough=(f"--asset_tree=bc_scene={bc_scene_v2}",)
    )
    # Both stages train: the PPO stage, whose task does not declare bc_scene, is not handed it.
    assert (returncode, trainer.refusals) == (0, [])
    assert [bound["bc_scene"] for bound in trainer.bound] == [True, False]
    recorded = checkpoint_assets(str(trainer.checkpoints[1]))
    assert recorded is not None
    assert (
        recorded.lineage["init_policy"]["asset_pins"]["bc_scene"]
        == pins_state({"bc_scene": bc_scene_v2})["bc_scene"]
    )
    # The launcher fetched the passthrough's version, never the recipe's.
    assert store_for_launch.get(bc_scene_v2) is not None
    assert store_for_launch.get(trees["bc_scene"]) is None


def test_a_trailing_asset_tree_no_stage_pins_is_refused_before_the_first_trains(
    tmp_path: Path,
    trees: dict[str, str],
    store_for_launch: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    teacher = _teacher(tmp_path, {"robot": trees["robot"], "teacher_scene": trees["teacher_scene"]})
    flag = f"--asset_tree=teacher_scene={trees['teacher_scene']}"
    with pytest.raises(RecipeError, match=r"no stage of .* pins \['teacher_scene'\]"):
        _launch(tmp_path, teacher, monkeypatch, passthrough=(flag,))
    # Nothing trained and nothing was fetched.
    for pin in trees.values():
        assert store_for_launch.get(pin) is None


def test_a_later_stage_naming_a_tree_the_training_flag_refuses_fails_before_any_stage_trains(
    tmp_path: Path,
    trees: dict[str, str],
    store_for_launch: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    teacher = _teacher(tmp_path, {"robot": trees["robot"], "teacher_scene": trees["teacher_scene"]})
    recipe = RECIPE.replace("      ppo_scene:", "      'ppo:scene':")
    monkeypatch.setattr(launch, "run_training", lambda *args, **kwargs: pytest.fail("trained"))
    recipe_path = tmp_path / "chain.yaml"
    recipe_path.write_text(recipe)
    with pytest.raises(RecipeError, match=r"stage 'ppo'.*assets keys are tree names"):
        main(
            [
                "--local",
                "--num_gpus",
                "1",
                "--recipe_yaml",
                str(recipe_path),
                "--",
                f"--teacher_ckpt={teacher}",
            ]
        )
    for pin in trees.values():
        assert store_for_launch.get(pin) is None


def test_a_trailing_asset_tree_only_another_stage_pins_is_refused_with_stage(
    tmp_path: Path,
    trees: dict[str, str],
    published: Publish,
    store_for_launch: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bc_scene_v2 = published(BC_SCENE_TREE, {"data/readme.txt": b"v2"}, cached=False)
    recipe_path = tmp_path / "chain.yaml"
    recipe_path.write_text(RECIPE)
    monkeypatch.setattr(launch, "run_training", lambda *args, **kwargs: pytest.fail("trained"))
    argv = ["--local", "--num_gpus", "1", "--recipe_yaml", str(recipe_path), "--stage", "ppo"]
    passthrough = [
        f"--init_policy_ckpt={tmp_path / 'bc.pth'}",
        f"--asset_tree=bc_scene={bc_scene_v2}",
    ]
    # Only the bc stage pins bc_scene, and it is not the stage being run.
    with pytest.raises(RecipeError, match=r"stage 'ppo' of .* does not pin \['bc_scene'\]"):
        main([*argv, "--", *passthrough])
    for pin in (*trees.values(), bc_scene_v2):
        assert store_for_launch.get(pin) is None
