"""The post-training input rules: one identity per consumed input, checked across ranks, on
resume and against the run's pins."""

import copy
import hashlib
import json
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.multiprocessing as mp
from dex_rl.config import TrainingRunConfig
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.image_augmentation import parse_image_augmentation_cfg

from dextrah.assets.trees import (
    AssetPinError,
    CheckpointAssets,
    bind_trees,
    checkpoint_assets,
    pins_state,
    tree_root,
)
from dextrah.deployment.checkpoint_metadata import sidecar_path
from dextrah.training.asset_inputs import (
    INIT_POLICY,
    TEACHER,
    ConsumedInputs,
    InputIdentity,
    ResumeAssets,
    consume_inputs,
    consumed_refs,
    rank_zero_agreement,
    runtime_embedding,
)
from dextrah.training.asset_pins import AssetPinState

from .conftest import ROBOT_TREE, SCENE_TREE, TEACHER_ONLY_TREE, Publish, fixture_pin

TEACHER_REF = "wandb:<entity>/proj/teacher"
INIT_REF = "wandb:<entity>/proj/bc"
TEACHER_BUNDLE_UNVERSIONED = "hf://datasets/test/assets/teachers/fixture_teacher"
TEACHER_BUNDLE = fixture_pin(TEACHER_BUNDLE_UNVERSIONED)


def _save(path: Path, weights: float, extra_state: dict[str, Any] | None = None) -> str:
    """A dex-rl checkpoint; ``extra_state`` as ``train.py`` writes it (absent before pins)."""
    state: dict[str, Any] = {"model": {"w": torch.tensor([weights])}}
    if extra_state is not None:
        state["extra_state"] = extra_state
    torch.save(state, path)
    return str(path)


def _sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _identity(
    checkpoint: str, *, sidecar: bytes | None = None, run_config: bytes | None = None
) -> str:
    """An input identity's sha256: one line ``<role>\\0<sha256>\\n`` per file loaded."""
    lines = f"checkpoint\0{_sha256(checkpoint)}\n"
    if sidecar is not None:
        lines += f"sidecar\0{hashlib.sha256(sidecar).hexdigest()}\n"
    if run_config is not None:
        lines += f"run_config\0{hashlib.sha256(run_config).hexdigest()}\n"
    return hashlib.sha256(lines.encode()).hexdigest()


def _alone(identify: Callable[[], dict[str, InputIdentity]]) -> dict[str, InputIdentity]:
    """A single process's agreement: its own identities."""
    return identify()


class _Resolver:
    """dex-rl's ``resolve_checkpoint`` for wandb refs, counting resolutions."""

    def __init__(self, files: dict[str, str]) -> None:
        self.files = files
        self.calls: list[str] = []

    def __call__(self, ref: str) -> str:
        self.calls.append(ref)
        return self.files[ref]


def _private_dir(tmp_path: Path) -> Path:
    """A fresh directory for one process's input copies."""
    return Path(tempfile.mkdtemp(prefix="inputs_", dir=tmp_path))


def _consume(
    tmp_path: Path,
    refs: dict[str, str],
    files: dict[str, str],
    *,
    run_pins: dict[str, str] | None = None,
    resume: ResumeAssets | None = None,
) -> ConsumedInputs:
    return consume_inputs(
        refs,
        run_pins=run_pins or {},
        resume=resume,
        resolve=_Resolver(files),
        agree=_alone,
        snapshot_dir=_private_dir(tmp_path),
    )


def test_only_a_consumed_teacher_is_an_input() -> None:
    both = {"teacher_ckpt": TEACHER_REF, "init_policy_ckpt": INIT_REF}
    assert consumed_refs(**both, consumes_teacher=True) == {
        TEACHER: TEACHER_REF,
        INIT_POLICY: INIT_REF,
    }
    # A chain's PPO stage is handed the BC stage's teacher and never reads it.
    assert consumed_refs(**both, consumes_teacher=False) == {INIT_POLICY: INIT_REF}
    assert consumed_refs(teacher_ckpt=None, init_policy_ckpt=None, consumes_teacher=True) == {}


def test_each_input_is_resolved_once_and_identified_by_its_bytes(tmp_path: Path) -> None:
    teacher = _save(tmp_path / "latest_7.pth", 1.0)
    init = _save(tmp_path / "latest_3.pth", 2.0)
    resolve = _Resolver({TEACHER_REF: teacher, INIT_REF: init})
    private = _private_dir(tmp_path)
    consumed = consume_inputs(
        {TEACHER: TEACHER_REF, INIT_POLICY: INIT_REF},
        run_pins={},
        resume=None,
        resolve=resolve,
        agree=_alone,
        snapshot_dir=private,
    )
    assert sorted(resolve.calls) == sorted([TEACHER_REF, INIT_REF])
    # The algorithm loads this process's copies, under their own names, of the files resolved.
    assert consumed.files == {
        TEACHER: str(private / TEACHER / "nn" / "latest_7.pth"),
        INIT_POLICY: str(private / INIT_POLICY / "nn" / "latest_3.pth"),
    }
    assert _sha256(consumed.files[TEACHER]) == _sha256(teacher)
    assert _sha256(consumed.files[INIT_POLICY]) == _sha256(init)
    assert consumed.lineage[TEACHER] == {
        "checkpoint": {"ref": TEACHER_REF, "file": "latest_7.pth", "sha256": _identity(teacher)},
        "asset_pins": {},
        "asset_lineage": {},
    }
    assert consumed.lineage[INIT_POLICY]["checkpoint"]["sha256"] == _identity(init)


def test_the_bytes_loaded_are_the_bytes_recorded_when_the_resolved_file_is_replaced(
    tmp_path: Path,
) -> None:
    # Another process on the node replaces the shared download after this one hashed it.
    teacher = Path(_save(tmp_path / "latest_7.pth", 1.0))

    def replace_while_agreeing(
        identify: Callable[[], dict[str, InputIdentity]],
    ) -> dict[str, InputIdentity]:
        local = identify()
        _save(tmp_path / "replacement.pth", 5.0)
        (tmp_path / "replacement.pth").replace(teacher)
        return local

    consumed = consume_inputs(
        {TEACHER: TEACHER_REF},
        run_pins={},
        resume=None,
        resolve=lambda ref: str(teacher),
        agree=replace_while_agreeing,
        snapshot_dir=_private_dir(tmp_path),
    )
    loaded = consumed.files[TEACHER]
    assert consumed.lineage[TEACHER]["checkpoint"]["sha256"] == _identity(loaded)
    assert torch.load(loaded, weights_only=True)["model"]["w"].item() == 1.0


def test_the_files_read_beside_a_checkpoint_are_copied_in_its_layout(tmp_path: Path) -> None:
    run = tmp_path / "teacher_run"
    (run / "nn").mkdir(parents=True)
    (run / "configs").mkdir()
    teacher = _save(run / "nn" / "latest_7.pth", 1.0)
    sidecar = Path(sidecar_path(teacher))
    sidecar.write_bytes(b"adr level")
    (run / "configs" / "dex_rl_exp.yaml").write_text("policy: teacher\n")
    loaded = _consume(tmp_path, {TEACHER: TEACHER_REF}, {TEACHER_REF: teacher}).files[TEACHER]
    assert Path(sidecar_path(loaded)).read_bytes() == b"adr level"
    # dex-rl reads a teacher's architecture from <run>/configs/dex_rl_exp.yaml beside nn/.
    run_config = Path(loaded).parent.parent / "configs" / "dex_rl_exp.yaml"
    assert run_config.read_text() == "policy: teacher\n"


def _teacher_run(root: Path, *, sidecar: bytes, run_config: bytes) -> str:
    """A teacher run directory: ``nn/latest_7.pth`` with its sidecar, and its run config."""
    (root / "nn").mkdir(parents=True)
    (root / "configs").mkdir()
    teacher = _save(root / "nn" / "latest_7.pth", 1.0)
    Path(sidecar_path(teacher)).write_bytes(sidecar)
    (root / "configs" / "dex_rl_exp.yaml").write_bytes(run_config)
    return teacher


def test_the_identity_covers_the_sidecar_and_run_config_loaded_beside_the_checkpoint(
    tmp_path: Path,
) -> None:
    teacher = _teacher_run(tmp_path / "run", sidecar=b"adr 3", run_config=b"policy: a\n")
    consumed = _consume(tmp_path, {TEACHER: TEACHER_REF}, {TEACHER_REF: teacher})
    assert consumed.lineage[TEACHER]["checkpoint"]["sha256"] == _identity(
        teacher, sidecar=b"adr 3", run_config=b"policy: a\n"
    )


@pytest.mark.parametrize(
    ("sidecar", "run_config"), [(b"adr 9", b"policy: a\n"), (b"adr 3", b"policy: b\n")]
)
def test_a_resume_refuses_a_teacher_whose_sidecar_or_run_config_changed(
    tmp_path: Path, sidecar: bytes, run_config: bytes
) -> None:
    started_teacher = _teacher_run(tmp_path / "start", sidecar=b"adr 3", run_config=b"policy: a\n")
    started = _consume(tmp_path, {TEACHER: TEACHER_REF}, {TEACHER_REF: started_teacher})
    resume = ResumeAssets("last.pth", CheckpointAssets(pins={}, lineage=started.lineage))
    # The same checkpoint bytes; only what the run reads beside them changed.
    teacher = _teacher_run(tmp_path / "now", sidecar=sidecar, run_config=run_config)
    assert _sha256(teacher) == _sha256(started_teacher)
    with pytest.raises(AssetPinError, match="now resolves to latest_7.pth"):
        _consume(tmp_path, {TEACHER: TEACHER_REF}, {TEACHER_REF: teacher}, resume=resume)


def test_a_sidecar_that_appears_changes_the_identity(tmp_path: Path) -> None:
    alone = _save(tmp_path / "latest_7.pth", 1.0)
    first = _consume(tmp_path, {TEACHER: TEACHER_REF}, {TEACHER_REF: alone})
    Path(sidecar_path(alone)).write_bytes(b"adr 3")
    second = _consume(tmp_path, {TEACHER: TEACHER_REF}, {TEACHER_REF: alone})
    assert first.lineage[TEACHER]["checkpoint"]["sha256"] == _identity(alone)
    assert second.lineage[TEACHER]["checkpoint"]["sha256"] == _identity(alone, sidecar=b"adr 3")


def test_a_checkpoint_without_companions_is_copied_alone(tmp_path: Path) -> None:
    teacher = _save(tmp_path / "latest_7.pth", 1.0)
    loaded = Path(_consume(tmp_path, {TEACHER: TEACHER_REF}, {TEACHER_REF: teacher}).files[TEACHER])
    assert sorted(p.relative_to(loaded.parent.parent) for p in loaded.parent.parent.rglob("*")) == [
        Path("nn"),
        Path("nn", "latest_7.pth"),
    ]


def test_the_algorithm_config_names_the_copies_and_keeps_the_resolved_run_config(
    tmp_path: Path,
) -> None:
    teacher = _save(tmp_path / "latest_7.pth", 1.0)
    init = _save(tmp_path / "latest_3.pth", 2.0)
    consumed = _consume(
        tmp_path,
        {TEACHER: TEACHER_REF, INIT_POLICY: INIT_REF},
        {TEACHER_REF: teacher, INIT_REF: init},
    )
    exp = SimpleNamespace(
        teacher_ckpt=TEACHER_REF, init_policy_ckpt=INIT_REF, env_info=None, embedding=None
    )
    # Env resolution rebinds the run config's attributes after the inputs are consumed.
    exp.env_info = "resolved"
    algorithm_exp = consumed.algorithm_config(exp)
    assert algorithm_exp.teacher_ckpt == consumed.files[TEACHER]
    assert algorithm_exp.init_policy_ckpt == consumed.files[INIT_POLICY]
    assert algorithm_exp.env_info == "resolved"
    # The recorded run config keeps the refs.
    assert (exp.teacher_ckpt, exp.init_policy_ckpt) == (TEACHER_REF, INIT_REF)
    unconsumed = ConsumedInputs(files={}, lineage={}).algorithm_config(exp)
    assert (unconsumed.teacher_ckpt, unconsumed.init_policy_ckpt) == (TEACHER_REF, INIT_REF)


def _background_exp(directory: str, *, enabled: bool = True) -> TrainingRunConfig:
    return TrainingRunConfig(
        device="cpu",
        embedding={
            "augmentation": {
                "color": {"enabled": False},
                "motion_blur": {"enabled": False},
                "background": {
                    "enabled": enabled,
                    "dir": directory,
                    "aug_prob": 0.5,
                    "max_pool": 1,
                },
            }
        },
    )


def test_algorithm_background_path_resolves_without_changing_the_saved_config(
    published: Publish,
) -> None:
    pin = published(SCENE_TREE, {"images/one.jpg": b"first image"})
    bind_trees({"backgrounds": pin}, pinned_by="run")
    exp = _background_exp("asset-tree://backgrounds/images")
    saved = exp.to_dict()
    consumed = ConsumedInputs(files={}, lineage={})
    runtime = consumed.algorithm_config(exp)
    directory = str(tree_root("backgrounds") / "images")
    assert runtime.embedding is not None
    assert runtime.embedding["augmentation"]["background"]["dir"] == directory
    assert parse_image_augmentation_cfg(runtime.embedding)["background"] == {
        "dir": directory,
        "aug_prob": 0.5,
        "max_pool": 1,
    }
    assert exp.to_dict() == saved

    # A reconstructed run resolves its portable reference against this process's binding.
    other = published(SCENE_TREE, {"images/one.jpg": b"second image"})
    bind_trees({"backgrounds": other}, pinned_by="reconstructed run")
    restored = TrainingRunConfig.from_yaml_dict(saved)
    restored_runtime = consumed.algorithm_config(restored)
    assert restored_runtime.embedding is not None
    restored_directory = restored_runtime.embedding["augmentation"]["background"]["dir"]
    assert restored_directory != directory
    assert (Path(restored_directory) / "one.jpg").read_bytes() == b"second image"
    assert restored.to_dict() == saved
    assert runtime.embedding["augmentation"]["background"]["dir"] == directory


def test_algorithm_background_path_requires_its_tree_binding() -> None:
    exp = _background_exp("asset-tree://unbound_backgrounds/images")
    saved = exp.to_dict()
    with pytest.raises(AssetPinError, match="unbound_backgrounds is not bound"):
        ConsumedInputs(files={}, lineage={}).algorithm_config(exp)
    assert exp.to_dict() == saved


def test_algorithm_background_path_refuses_an_escaping_reference() -> None:
    exp = _background_exp("asset-tree://backgrounds/../images")
    with pytest.raises(ValueError, match="invalid asset tree reference"):
        ConsumedInputs(files={}, lineage={}).algorithm_config(exp)


def test_algorithm_background_path_still_checks_the_directory(published: Publish) -> None:
    pin = published(SCENE_TREE, {"images/one.jpg": b"image"})
    bind_trees({"backgrounds": pin}, pinned_by="run")
    exp = _background_exp("asset-tree://backgrounds/missing")
    runtime = ConsumedInputs(files={}, lineage={}).algorithm_config(exp)
    with pytest.raises(FileNotFoundError, match="missing.*not a directory"):
        parse_image_augmentation_cfg(runtime.embedding)


def test_disabled_background_needs_no_binding() -> None:
    exp = _background_exp("asset-tree://unbound_backgrounds/images", enabled=False)
    saved = exp.to_dict()
    runtime = ConsumedInputs(files={}, lineage={}).algorithm_config(exp)
    assert runtime.to_dict() == saved
    assert parse_image_augmentation_cfg(runtime.embedding)["background"] is None


@pytest.mark.parametrize("embedding", [None, {}, {"features": ["state"]}])
def test_algorithm_without_augmentation_keeps_its_embedding(
    embedding: dict[str, Any] | None,
) -> None:
    exp = TrainingRunConfig(embedding=embedding)
    runtime = ConsumedInputs(files={}, lineage={}).algorithm_config(exp)
    assert runtime.embedding == embedding


@pytest.mark.parametrize("directory", ["/mounted/images", "pkg:example/backgrounds"])
def test_algorithm_background_keeps_non_tree_paths(directory: str) -> None:
    exp = _background_exp(directory)
    saved = exp.to_dict()
    runtime = ConsumedInputs(files={}, lineage={}).algorithm_config(exp)
    assert runtime.to_dict() == saved
    assert exp.to_dict() == saved


def test_runtime_embedding_copies_a_tree_background_and_leaves_the_rest_unchanged(
    published: Publish,
) -> None:
    pin = published(SCENE_TREE, {"images/one.jpg": b"image"})
    bind_trees({"backgrounds": pin}, pinned_by="run")
    embedding = _background_exp("asset-tree://backgrounds/images").embedding
    assert embedding is not None
    saved = copy.deepcopy(embedding)
    runtime = runtime_embedding(embedding)
    assert runtime is not None
    expected = copy.deepcopy(saved)
    expected["augmentation"]["background"]["dir"] = str(tree_root("backgrounds") / "images")
    assert runtime == expected
    assert embedding == saved


@pytest.mark.parametrize(
    "embedding",
    [
        None,
        {},
        _background_exp("asset-tree://unbound_backgrounds/images", enabled=False).embedding,
        _background_exp("/mounted/images").embedding,
    ],
)
def test_runtime_embedding_is_none_when_nothing_changes(embedding: dict[str, Any] | None) -> None:
    assert runtime_embedding(embedding) is None


def test_a_resume_keeps_the_identity_its_run_started_from(tmp_path: Path) -> None:
    teacher = _save(tmp_path / "latest_7.pth", 1.0)
    started = _consume(tmp_path, {TEACHER: TEACHER_REF}, {TEACHER_REF: teacher})
    resume = ResumeAssets("last.pth", CheckpointAssets(pins={}, lineage=started.lineage))
    # The same bytes under another file name: digests are compared, never names.
    copy = tmp_path / "copy" / "latest_7.pth"
    copy.parent.mkdir()
    copy.write_bytes(Path(teacher).read_bytes())
    resumed = _consume(tmp_path, {TEACHER: TEACHER_REF}, {TEACHER_REF: str(copy)}, resume=resume)
    assert resumed.lineage == started.lineage
    assert _sha256(resumed.files[TEACHER]) == _sha256(str(copy))


def test_a_resume_refuses_a_teacher_replaced_since_the_run_started(tmp_path: Path) -> None:
    teacher = tmp_path / "latest_7.pth"
    _save(teacher, 1.0)
    started = _consume(tmp_path, {TEACHER: TEACHER_REF}, {TEACHER_REF: str(teacher)})
    first = _identity(str(teacher))
    # wandb overwrites a training run's latest_*.pth; the bare ref now names other bytes.
    _save(teacher, 5.0)
    resume = ResumeAssets("last.pth", CheckpointAssets(pins={}, lineage=started.lineage))
    with pytest.raises(AssetPinError) as refused:
        _consume(tmp_path, {TEACHER: TEACHER_REF}, {TEACHER_REF: str(teacher)}, resume=resume)
    assert str(refused.value) == (
        f"--resume last.pth: the teacher {TEACHER_REF} now resolves to latest_7.pth "
        f"(sha256 {_identity(str(teacher))}), but the run started from latest_7.pth "
        f"(sha256 {first})"
    )


def test_a_resume_refuses_a_lineage_for_other_inputs(tmp_path: Path) -> None:
    teacher = _save(tmp_path / "latest_7.pth", 1.0)
    init = _save(tmp_path / "latest_3.pth", 2.0)
    started = _consume(tmp_path, {TEACHER: TEACHER_REF}, {TEACHER_REF: teacher})
    resume = ResumeAssets("last.pth", CheckpointAssets(pins={}, lineage=started.lineage))
    with pytest.raises(AssetPinError) as refused:
        _consume(tmp_path, {INIT_POLICY: INIT_REF}, {INIT_REF: init}, resume=resume)
    assert "it records no asset_lineage.init_policy for the init_policy" in str(refused.value)
    assert "it records asset_lineage.teacher, which this run does not consume" in str(refused.value)


def test_a_resume_need_not_name_the_init_policy_and_keeps_its_lineage(tmp_path: Path) -> None:
    teacher = _save(tmp_path / "latest_7.pth", 1.0)
    init = _save(tmp_path / "latest_3.pth", 2.0)
    started = _consume(
        tmp_path,
        {TEACHER: TEACHER_REF, INIT_POLICY: INIT_REF},
        {TEACHER_REF: teacher, INIT_REF: init},
    )
    resume = ResumeAssets("last.pth", CheckpointAssets(pins={}, lineage=started.lineage))
    # The resume restores the full state over the warm start: the init policy is not loaded
    # again, and the checkpoints the resume writes still record the run's start.
    resumed = _consume(tmp_path, {TEACHER: TEACHER_REF}, {TEACHER_REF: teacher}, resume=resume)
    assert set(resumed.files) == {TEACHER}
    assert resumed.lineage == started.lineage
    # A resume naming it again (a cluster retry) must find the bytes the run started from.
    _save(Path(init), 3.0)
    with pytest.raises(AssetPinError, match="the init_policy .* now resolves to latest_3.pth"):
        _consume(
            tmp_path,
            {TEACHER: TEACHER_REF, INIT_POLICY: INIT_REF},
            {TEACHER_REF: teacher, INIT_REF: init},
            resume=resume,
        )


def test_a_checkpoint_written_before_lineage_resumes_only_a_run_consuming_nothing(
    tmp_path: Path,
) -> None:
    teacher = _save(tmp_path / "latest_7.pth", 1.0)
    resume = ResumeAssets("last.pth", None)
    assert _consume(tmp_path, {}, {}, resume=resume) == ConsumedInputs(files={}, lineage={})
    with pytest.raises(AssetPinError, match=r"records no asset_lineage .* asset_lineage.teacher"):
        _consume(tmp_path, {TEACHER: TEACHER_REF}, {TEACHER_REF: teacher}, resume=resume)


def test_an_input_pinning_a_shared_tree_elsewhere_is_refused(
    published: Publish, tmp_path: Path
) -> None:
    run_robot = published(ROBOT_TREE)
    other_robot = published(ROBOT_TREE, {"data/readme.txt": b"robot v2"})
    state = AssetPinState(pins={"robot": other_robot}, lineage={}).extra_state()
    teacher = _save(tmp_path / "latest_7.pth", 1.0, state)
    with pytest.raises(AssetPinError) as refused:
        _consume(
            tmp_path, {TEACHER: TEACHER_REF}, {TEACHER_REF: teacher}, run_pins={"robot": run_robot}
        )
    assert str(refused.value) == (
        f"the teacher {TEACHER_REF} was trained on other versions of trees this run reads; move "
        "the recipe and the input together, or retrain the input: robot: the run pins "
        f"{run_robot}, the teacher pins {other_robot}"
    )


def test_an_inputs_other_trees_are_lineage_only(published: Publish, tmp_path: Path) -> None:
    robot = published(ROBOT_TREE)
    # Published, never fetched: the run must not need it.
    teacher_scene = published(TEACHER_ONLY_TREE, cached=False)
    pins = {"robot": robot, "teacher_scene": teacher_scene}
    teacher = _save(
        tmp_path / "latest_7.pth", 1.0, AssetPinState(pins=pins, lineage={}).extra_state()
    )
    consumed = _consume(
        tmp_path, {TEACHER: TEACHER_REF}, {TEACHER_REF: teacher}, run_pins={"robot": robot}
    )
    assert consumed.lineage[TEACHER]["asset_pins"] == pins_state(pins)
    with pytest.raises(AssetPinError, match="teacher_scene is not bound"):
        tree_root("teacher_scene")


def test_an_input_written_before_pins_is_consumed_with_no_pins(
    published: Publish, tmp_path: Path
) -> None:
    teacher = _save(tmp_path / "latest_7.pth", 1.0)
    consumed = _consume(
        tmp_path,
        {TEACHER: TEACHER_REF},
        {TEACHER_REF: teacher},
        run_pins={"robot": published(ROBOT_TREE)},
    )
    assert consumed.lineage[TEACHER]["asset_pins"] == {}
    assert consumed.lineage[TEACHER]["asset_lineage"] == {}


def test_lineage_nests_through_a_chain_and_every_entry_carries_file_and_sha256(
    published: Publish, tmp_path: Path
) -> None:
    scene = published(SCENE_TREE)
    # Stage 1 consumed a teacher; stage 2 starts from stage 1's checkpoint.
    teacher = _save(tmp_path / "teacher.pth", 1.0)
    stage_1 = _consume(
        tmp_path, {TEACHER: TEACHER_REF}, {TEACHER_REF: teacher}, run_pins={"scene": scene}
    )
    bc = _save(
        tmp_path / "bc.pth",
        2.0,
        AssetPinState(pins={"scene": scene}, lineage=stage_1.lineage).extra_state(),
    )
    stage_2 = _consume(tmp_path, {INIT_POLICY: INIT_REF}, {INIT_REF: bc}, run_pins={"scene": scene})
    entry = stage_2.lineage[INIT_POLICY]
    assert entry["checkpoint"] == {"ref": INIT_REF, "file": "bc.pth", "sha256": _identity(bc)}
    assert entry["asset_pins"] == pins_state({"scene": scene})
    assert entry["asset_lineage"][TEACHER]["checkpoint"] == {
        "ref": TEACHER_REF,
        "file": "teacher.pth",
        "sha256": _identity(teacher),
    }
    # A stage-2 checkpoint reads back with the chain intact.
    stage_2_ckpt = _save(
        tmp_path / "ppo.pth",
        3.0,
        AssetPinState(pins={"scene": scene}, lineage=stage_2.lineage).extra_state(),
    )
    assert checkpoint_assets(stage_2_ckpt).lineage == stage_2.lineage


@pytest.mark.parametrize(
    ("identity", "problem"),
    [
        ({"ref": TEACHER_REF, "file": "teacher.pth"}, "with a hex sha256"),
        ({"ref": TEACHER_REF, "file": "", "sha256": "a" * 64}, "with a hex sha256"),
        ({"ref": TEACHER_REF, "file": "teacher.pth", "sha256": "teacher"}, "with a hex sha256"),
        (
            {"ref": TEACHER_REF, "file": "teacher.pth", "sha256": "a" * 64, "bundles": {}},
            "with a hex sha256",
        ),
        (
            {
                "ref": TEACHER_BUNDLE,
                "file": "teacher.pth",
                "sha256": "a" * 64,
                "bundle": {"root": TEACHER_BUNDLE},
            },
            "teacher.checkpoint.bundle must be an HF root string or a historical pin record",
        ),
    ],
)
def test_a_lineage_entry_without_file_and_sha256_is_refused_at_any_depth(
    tmp_path: Path, identity: dict[str, str], problem: str
) -> None:
    nested = {
        TEACHER: {"checkpoint": identity, "asset_pins": {}, "asset_lineage": {}},
    }
    lineage = {
        INIT_POLICY: {
            "checkpoint": {"ref": INIT_REF, "file": "bc.pth", "sha256": "b" * 64},
            "asset_pins": {},
            "asset_lineage": nested,
        }
    }
    ckpt = _save(tmp_path / "ppo.pth", 1.0, {"asset_pins": {}, "asset_lineage": lineage})
    with pytest.raises(AssetPinError) as refused:
        checkpoint_assets(ckpt)
    assert "asset_lineage.init_policy.asset_lineage.teacher.checkpoint" in str(refused.value)
    assert problem in str(refused.value)


def _bundle_files(tmp_path: Path, checkpoints: dict[str, float]) -> dict[str, bytes]:
    """A checkpoint bundle's files: a run directory's ``nn/`` checkpoints, one sidecar and run
    config."""
    files = {}
    for name, weights in checkpoints.items():
        files[f"nn/{name}"] = Path(_save(tmp_path / name, weights)).read_bytes()
    files["nn/latest_7_meta.pkl"] = b"adr level"
    files["configs/dex_rl_exp.yaml"] = b"policy: teacher\n"
    return files


def test_a_store_hosted_teacher_is_a_verified_bundle_recorded_with_its_pin(
    published: Publish, tmp_path: Path
) -> None:
    files = _bundle_files(tmp_path, {"latest_7.pth": 1.0})
    bundle = published(TEACHER_BUNDLE_UNVERSIONED, files)
    # A store root never reaches dex-rl's resolver.
    consumed = _consume(tmp_path, {TEACHER: bundle}, {})
    loaded = Path(consumed.files[TEACHER])
    assert loaded.read_bytes() == files["nn/latest_7.pth"]
    assert Path(sidecar_path(str(loaded))).read_bytes() == b"adr level"
    assert (loaded.parent.parent / "configs" / "dex_rl_exp.yaml").read_bytes() == (
        b"policy: teacher\n"
    )
    assert consumed.lineage[TEACHER]["checkpoint"] == {
        "ref": bundle,
        "file": "latest_7.pth",
        "sha256": _identity(str(loaded), sidecar=b"adr level", run_config=b"policy: teacher\n"),
        "bundle": bundle,
    }
    # The bundle is not a pin of the run, and its lineage reads back.
    ppo = _save(
        tmp_path / "ppo.pth", 2.0, AssetPinState(pins={}, lineage=consumed.lineage).extra_state()
    )
    assert checkpoint_assets(ppo).lineage == consumed.lineage
    assert checkpoint_assets(ppo).pins == {}


def test_a_bundle_missing_from_the_cache_is_fetched_from_its_store(
    published: Publish, store_for_launch: dict[str, Path], tmp_path: Path
) -> None:
    bundle = published(
        TEACHER_BUNDLE_UNVERSIONED, _bundle_files(tmp_path, {"latest_7.pth": 1.0}), cached=False
    )
    consumed = _consume(tmp_path, {INIT_POLICY: bundle}, {})
    entry = consumed.lineage[INIT_POLICY]["checkpoint"]
    assert entry["bundle"] == bundle


def test_a_bundle_download_failure_is_propagated_before_it_is_copied(
    published: Publish, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = published(TEACHER_BUNDLE_UNVERSIONED, _bundle_files(tmp_path, {"latest_7.pth": 1.0}))

    def unavailable(root: str) -> Path:
        raise OSError("download failed")

    monkeypatch.setattr("dextrah.training.asset_inputs.tree_dir", unavailable)
    private = _private_dir(tmp_path)
    with pytest.raises(OSError, match="download failed"):
        consume_inputs(
            {TEACHER: bundle},
            run_pins={},
            resume=None,
            resolve=_Resolver({}),
            agree=_alone,
            snapshot_dir=private,
        )
    assert not any(private.iterdir())


@pytest.mark.parametrize(
    ("checkpoints", "found"),
    [({}, "found []"), ({"a.pth": 1.0, "b.pth": 2.0}, "found ['nn/a.pth', 'nn/b.pth']")],
)
def test_a_tree_without_exactly_one_checkpoint_is_not_a_bundle(
    published: Publish, tmp_path: Path, checkpoints: dict[str, float], found: str
) -> None:
    bundle = published(TEACHER_BUNDLE_UNVERSIONED, _bundle_files(tmp_path, checkpoints))
    with pytest.raises(AssetPinError) as refused:
        _consume(tmp_path, {TEACHER: bundle}, {})
    assert str(refused.value) == (
        f"{bundle} is not a checkpoint bundle: a bundle holds exactly one nn/<name>.pth "
        f"(with its sidecar and configs/dex_rl_exp.yaml), {found}"
    )


@pytest.mark.parametrize(
    "missing",
    [
        ["nn/latest_7_meta.pkl"],
        ["configs/dex_rl_exp.yaml"],
        ["nn/latest_7_meta.pkl", "configs/dex_rl_exp.yaml"],
    ],
)
def test_a_bundle_without_its_sidecar_or_run_config_is_refused(
    published: Publish, tmp_path: Path, missing: list[str]
) -> None:
    files = _bundle_files(tmp_path, {"latest_7.pth": 1.0})
    for relpath in missing:
        del files[relpath]
    bundle = published(TEACHER_BUNDLE_UNVERSIONED, files)
    with pytest.raises(AssetPinError) as refused:
        _consume(tmp_path, {TEACHER: bundle}, {})
    assert str(refused.value) == (
        f"{bundle} is not a checkpoint bundle: latest_7.pth comes without {missing}, "
        "which a bundle holds beside it"
    )


def test_an_unversioned_bundle_root_is_refused(tmp_path: Path) -> None:
    with pytest.raises(AssetPinError, match="an asset pin must be hf://datasets/"):
        _consume(tmp_path, {TEACHER: TEACHER_BUNDLE_UNVERSIONED}, {})


@dataclass(frozen=True)
class _RankPlay:
    """What one rank of a two-rank scenario does.

    Attributes:
        teacher_weight: The weight its teacher copy holds, or ``None`` when it has no copy.
        consumes_teacher: It consumes a teacher at all.
        interrupted: Its resolution is interrupted.
    """

    teacher_weight: float | None
    consumes_teacher: bool
    interrupted: bool


_CONSUMES_ONE = _RankPlay(teacher_weight=1.0, consumes_teacher=True, interrupted=False)
_CONSUMES_NONE = _RankPlay(teacher_weight=None, consumes_teacher=False, interrupted=False)

# Rank 0's play, then rank 1's.
_SCENARIOS: dict[str, tuple[_RankPlay, _RankPlay]] = {
    "same": (_CONSUMES_ONE, _CONSUMES_ONE),
    "other": (
        _CONSUMES_ONE,
        _RankPlay(teacher_weight=2.0, consumes_teacher=True, interrupted=False),
    ),
    "missing": (
        _CONSUMES_ONE,
        _RankPlay(teacher_weight=None, consumes_teacher=True, interrupted=False),
    ),
    "interrupted": (
        _CONSUMES_ONE,
        _RankPlay(teacher_weight=None, consumes_teacher=True, interrupted=True),
    ),
    "rank_1_consumes_none": (_CONSUMES_ONE, _CONSUMES_NONE),
    "rank_0_consumes_none": (_CONSUMES_NONE, _CONSUMES_ONE),
}


def _rank(rank: int, init_file: str, out_dir: str, scenario: str) -> None:
    """One ``train.py`` rank: resolve its own copy of the teacher as ``scenario`` plays it, then
    agree with rank 0."""
    import torch.distributed as dist

    play = _SCENARIOS[scenario][rank]
    # A rank left waiting in a collective fails the test within the timeout instead of hanging.
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        teacher = Path(out_dir) / f"rank{rank}" / "latest_7.pth"
        teacher.parent.mkdir()
        if play.teacher_weight is not None:
            _save(teacher, play.teacher_weight)
        ctx = DistributedContext(device="cpu", local_rank=rank, global_rank=rank, world_size=2)

        def resolve(ref: str) -> str:
            if play.interrupted:
                raise KeyboardInterrupt
            return str(teacher)

        try:
            consumed = consume_inputs(
                {TEACHER: TEACHER_REF} if play.consumes_teacher else {},
                run_pins={},
                resume=None,
                resolve=resolve,
                agree=rank_zero_agreement(ctx),
                snapshot_dir=Path(out_dir) / f"rank{rank}" / "private",
            )
            result = {"lineage": consumed.lineage}
        except (AssetPinError, OSError, RuntimeError, KeyboardInterrupt) as error:
            result = {"error": str(error), "error_type": type(error).__name__}
        if teacher.is_file():
            result["sha256"] = _identity(str(teacher))
        (Path(out_dir) / f"rank{rank}.json").write_text(json.dumps(result))
    finally:
        dist.destroy_process_group()


def _two_ranks(tmp_path: Path, *, scenario: str) -> list[dict[str, Any]]:
    mp.spawn(_rank, args=(str(tmp_path / "init"), str(tmp_path), scenario), nprocs=2, join=True)
    return [json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(2)]


def test_two_ranks_holding_other_teacher_bytes_refuse_naming_both_digests(
    tmp_path: Path,
) -> None:
    rank_0, rank_1 = _two_ranks(tmp_path, scenario="other")
    assert rank_1["error"] == (
        f"the teacher on rank 1 is latest_7.pth (sha256 {rank_1['sha256']}), rank 0's is "
        f"latest_7.pth (sha256 {rank_0['sha256']})"
    )
    assert rank_0["error"].startswith("rank 0: another rank consumes other inputs than rank 0")


@pytest.mark.parametrize(
    ("scenario", "rank_1_roles", "rank_0_roles"),
    [("rank_1_consumes_none", [], [TEACHER]), ("rank_0_consumes_none", [TEACHER], [])],
)
def test_two_ranks_consuming_other_roles_refuse_naming_both(
    tmp_path: Path, scenario: str, rank_1_roles: list[str], rank_0_roles: list[str]
) -> None:
    rank_0, rank_1 = _two_ranks(tmp_path, scenario=scenario)
    assert rank_1["error"] == f"rank 1 consumes {rank_1_roles}, rank 0 consumes {rank_0_roles}"
    assert rank_0["error"].startswith("rank 0: another rank consumes other inputs than rank 0")


def test_two_ranks_holding_the_same_bytes_record_rank_zeros_identity(tmp_path: Path) -> None:
    rank_0, rank_1 = _two_ranks(tmp_path, scenario="same")
    assert rank_0["lineage"] == rank_1["lineage"]
    assert rank_0["lineage"][TEACHER]["checkpoint"]["sha256"] == rank_0["sha256"]


@pytest.mark.parametrize(
    ("scenario", "rank_1_error"),
    [("missing", "FileNotFoundError"), ("interrupted", "KeyboardInterrupt")],
)
def test_a_rank_failing_to_resolve_its_input_stops_every_rank(
    tmp_path: Path, scenario: str, rank_1_error: str
) -> None:
    # Rank 1 fails before the identity broadcast rank 0 waits in; both must raise, not hang.
    rank_0, rank_1 = _two_ranks(tmp_path, scenario=scenario)
    assert rank_1["error_type"] == rank_1_error
    assert rank_0["error_type"] == "RuntimeError"
    assert rank_0["error"] == "distributed asset input resolution failed on another rank"
