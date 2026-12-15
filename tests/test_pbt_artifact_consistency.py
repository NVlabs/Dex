"""PBT archives and recipient-local checkpoint selection state."""

import math
import os
import pickle
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TextIO

import pytest
import torch
import yaml
from dex_rl.utils.checkpoint import CheckpointManager

from dextrah.deployment.checkpoint_metadata import (
    CheckpointMetadata,
    load_alongside,
    sidecar_path,
)
from dextrah.training.asset_pins import AssetPinState
from dextrah.training.launch import PBT_RESTART_FILE_ENV
from dextrah.training.pbt import population as pbt_population
from dextrah.training.pbt.population import (
    FilesystemPopulation,
    PbtConfig,
    PbtObserver,
    PopulationSnapshot,
    _PbtStep,
)


@pytest.fixture
def observer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[PbtObserver]:
    monkeypatch.setenv(PBT_RESTART_FILE_ENV, str(tmp_path / "restart.yaml"))
    config = PbtConfig(
        policy_idx=0,
        num_policies=3,
        population_id="artifact-test",
        workspace=tmp_path,
        objective_key="true_objective",
        start_after=0,
        interval_steps=4,
        min_best_objective=0.05,
        replace_fraction=0.5,
        replace_threshold_frac_std=1.0,
        replace_threshold_frac_absolute=0.1,
        mutation_rate=0.0,
        change_min=1.1,
        change_max=2.0,
        mutation={"algo_cfg.gamma": "mutate_discount"},
    )
    result = PbtObserver(
        config=config,
        env=SimpleNamespace(unwrapped=SimpleNamespace()),
        algo=SimpleNamespace(reapply_configured_optimizer_lrs=lambda roles: {}),
        collector=SimpleNamespace(num_envs=2),
        dist_ctx=SimpleNamespace(is_rank0=True),
        experiment_name="recipient",
        asset_state=AssetPinState(pins={}, lineage={}),
        resolved_config={"algorithm": "ppo", "task": "task", "algo_cfg": {"gamma": 0.99}},
    )
    result.population.start()
    try:
        yield result
    finally:
        result.close()


def _snapshot(population: FilesystemPopulation, objective: float) -> PopulationSnapshot:
    return PopulationSnapshot(
        policy_idx=population.policy_idx,
        population_id="artifact-test",
        generation=1,
        resume_generation=0,
        population_steps=4,
        update=1,
        objective=objective,
        params={"algo_cfg.gamma": 0.99},
        checkpoint=population.checkpoint_path(1),
        experiment_name=f"policy-{population.policy_idx}",
        parent_policy_idx=None,
        config_fingerprint="compatible",
    )


def _sidecar(adr_level: float) -> CheckpointMetadata:
    return CheckpointMetadata(adr_level=adr_level, task="task")


def _sidecar_file(checkpoint: Path) -> Path:
    return Path(sidecar_path(str(checkpoint)))


def _step_selecting_donor(
    observer: PbtObserver, donor: FilesystemPopulation
) -> tuple[_PbtStep, PopulationSnapshot]:
    """Publish the donor's snapshot and return a recipient step whose population holds it."""
    donor.publish(_snapshot(donor, objective=0.8), {"lineage": 0}, _sidecar(8.0))
    loaded = observer.population.latest(1, generation=1)
    assert loaded is not None
    current = _snapshot(observer.population, objective=0.1)
    step = _PbtStep(
        owner=observer,
        population={0: current, 1: loaded},
        current=current,
        live_objective=current.objective,
        metrics={},
    )
    return step, loaded


def _archived_objective(model: Path) -> str:
    return model.name.split("_obj_")[1][:15]


def test_publish_commits_the_sidecar_then_the_model_then_the_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    population = FilesystemPopulation(tmp_path, policy_idx=0)
    population.start()
    try:
        snapshot = _snapshot(population, objective=0.5)
        committed: list[str] = []
        original_replace = os.replace

        def record(source: str | Path, destination: str | Path) -> None:
            original_replace(source, destination)
            committed.append(Path(destination).name)

        monkeypatch.setattr(os, "replace", record)
        population.publish(snapshot, {"lineage": 0}, _sidecar(3.0))

        # A present model certifies its sidecar; the metadata commits both.
        assert committed == ["000001_meta.pkl", "000001.pth", "000001.yaml"]
        assert load_alongside(str(snapshot.checkpoint)) == _sidecar(3.0)
        assert list(population.publishing_dir.iterdir()) == []
    finally:
        population.close()


def test_new_lineage_retires_the_previous_sidecar_with_its_model(tmp_path: Path) -> None:
    population = FilesystemPopulation(tmp_path, policy_idx=0)
    population.start()
    try:
        original = _snapshot(population, objective=0.5)
        population.publish(original, {"lineage": 0}, _sidecar(3.0))
        replacement = replace(
            original,
            restart_serial=1,
            checkpoint=population.checkpoint_path(1, restart_serial=1),
        )
        population.publish(replacement, {"lineage": 1}, _sidecar(4.0))

        assert load_alongside(str(replacement.checkpoint)) == _sidecar(4.0)
        assert not original.checkpoint.exists()
        assert not _sidecar_file(original.checkpoint).exists()
    finally:
        population.close()


def test_republishing_the_committed_lineage_leaves_its_sidecar(tmp_path: Path) -> None:
    population = FilesystemPopulation(tmp_path, policy_idx=0)
    population.start()
    try:
        snapshot = _snapshot(population, objective=0.5)
        population.publish(snapshot, {"lineage": 0}, _sidecar(3.0))
        population.publish(snapshot, {"lineage": 0}, _sidecar(4.0))

        assert load_alongside(str(snapshot.checkpoint)) == _sidecar(3.0)
    finally:
        population.close()


def test_snapshot_removal_retires_the_sidecar_with_its_model(tmp_path: Path) -> None:
    population = FilesystemPopulation(tmp_path, policy_idx=0)
    population.start()
    try:
        snapshot = _snapshot(population, objective=0.5)
        population.publish(snapshot, {"lineage": 0}, _sidecar(3.0))

        population._remove_snapshot_pair(population.metadata_path(1))

        assert not snapshot.checkpoint.exists()
        assert not _sidecar_file(snapshot.checkpoint).exists()
    finally:
        population.close()


def test_start_reclaims_sidecars_no_metadata_references(tmp_path: Path) -> None:
    population = FilesystemPopulation(tmp_path, policy_idx=0)
    population.start()
    committed = _snapshot(population, objective=0.5)
    population.publish(committed, {"lineage": 0}, _sidecar(3.0))
    population.close()
    # A crash can leave a staged lineage's sidecar, or retention's, unreferenced.
    orphans = [
        _sidecar_file(population.checkpoint_path(1, restart_serial=1)),
        _sidecar_file(population.checkpoint_path(2)),
    ]
    for orphan in orphans:
        _sidecar(1.0).save(str(orphan))
    # Like a non-population .pth, a non-population sidecar is not the store's.
    foreign = population.policy_dir / "notes_meta.pkl"
    _sidecar(1.0).save(str(foreign))

    reopened = FilesystemPopulation(tmp_path, policy_idx=0)
    reopened.start()
    try:
        assert not any(orphan.exists() for orphan in orphans)
        assert load_alongside(str(committed.checkpoint)) == _sidecar(3.0)
        assert foreign.is_file()
    finally:
        reopened.close()


def test_best_archive_retains_three_archives_each_with_its_sidecar(
    observer: PbtObserver, tmp_path: Path
) -> None:
    donor = FilesystemPopulation(tmp_path, policy_idx=1)
    donor.start()
    try:
        step, _ = _step_selecting_donor(observer, donor)
        checkpoint = step._load_population_checkpoints()[1]
        for best_objective in (0.9, 1.0, 1.1, 1.2):
            step._maybe_save_best_policy(best_objective, 1, checkpoint)

        archive = tmp_path / "best0"
        models = sorted(archive.glob("*.pth"))
        assert [_archived_objective(model) for model in models] == [
            "000000001.00000",
            "000000001.10000",
            "000000001.20000",
        ]
        assert len(list(archive.iterdir())) == 9
        for model in models:
            assert load_alongside(str(model)) == _sidecar(8.0)
            assert model.with_suffix(".yaml").is_file()
    finally:
        donor.close()


def test_failed_best_archive_leaves_no_sidecar_without_its_model(
    observer: PbtObserver, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    donor = FilesystemPopulation(tmp_path, policy_idx=1)
    donor.start()
    try:
        step, _ = _step_selecting_donor(observer, donor)
        checkpoint = step._load_population_checkpoints()[1]
        original_link = os.link

        def link_all_but_the_model(source: str, destination: str) -> None:
            if destination.endswith(".pth"):
                raise OSError("model link failed")
            original_link(source, destination)

        monkeypatch.setattr(os, "link", link_all_but_the_model)
        step._maybe_save_best_policy(0.9, 1, checkpoint)

        assert list((tmp_path / "best0").iterdir()) == []
    finally:
        donor.close()


def test_failed_best_archive_metadata_write_leaves_no_archive(
    observer: PbtObserver, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A partial metadata file would sort first and be read as the archive's best on
    # every later boundary; a failed write leaves nothing, and the next best archives.
    donor = FilesystemPopulation(tmp_path, policy_idx=1)
    donor.start()
    try:
        step, _ = _step_selecting_donor(observer, donor)
        checkpoint = step._load_population_checkpoints()[1]
        original_dump = yaml.safe_dump

        def full_disk(data: dict[str, Any], stream: TextIO, **kwargs: Any) -> None:
            stream.write("partial: ")
            raise OSError("no space left on device")

        monkeypatch.setattr(pbt_population.yaml, "safe_dump", full_disk)
        step._maybe_save_best_policy(0.9, 1, checkpoint)
        assert list((tmp_path / "best0").iterdir()) == []

        monkeypatch.setattr(pbt_population.yaml, "safe_dump", original_dump)
        step._maybe_save_best_policy(1.0, 1, checkpoint)
        assert [_archived_objective(model) for model in (tmp_path / "best0").glob("*.pth")] == [
            "000000001.00000"
        ]
    finally:
        donor.close()


def test_best_archive_setup_failure_skips_the_archive_and_keeps_the_metrics(
    observer: PbtObserver, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A file where the archive directory belongs: every makedirs attempt fails.
    donor = FilesystemPopulation(tmp_path, policy_idx=1)
    donor.start()
    try:
        step, _ = _step_selecting_donor(observer, donor)
        checkpoint = step._load_population_checkpoints()[1]
        (tmp_path / "best0").write_text("not a directory")
        monkeypatch.setattr(pbt_population.time, "sleep", lambda seconds: None)

        step._maybe_save_best_policy(0.9, 1, checkpoint)

        assert (tmp_path / "best0").read_text() == "not a directory"
        assert step._metrics["PBT/best_objective"] == 0.9
    finally:
        donor.close()


def test_unreadable_best_archive_metadata_is_not_skipped(
    observer: PbtObserver, tmp_path: Path
) -> None:
    # Archive metadata that parses but names no objective is a defect, not a
    # filesystem failure: selection stops on it.
    donor = FilesystemPopulation(tmp_path, policy_idx=1)
    donor.start()
    try:
        step, _ = _step_selecting_donor(observer, donor)
        checkpoint = step._load_population_checkpoints()[1]
        (tmp_path / "best0").mkdir()
        (tmp_path / "best0" / "previous.yaml").write_text("objective: 1.0\n")

        with pytest.raises(KeyError, match="true_objective"):
            step._maybe_save_best_policy(0.9, 1, checkpoint)
    finally:
        donor.close()


def test_best_archive_of_a_snapshot_without_a_sidecar_keeps_its_model_and_metadata(
    observer: PbtObserver, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    donor = FilesystemPopulation(tmp_path, policy_idx=1)
    donor.start()
    try:
        step, loaded = _step_selecting_donor(observer, donor)
        # A snapshot published before population snapshots carried a sidecar.
        _sidecar_file(loaded.checkpoint).unlink()
        checkpoint = step._load_population_checkpoints()[1]
        step._maybe_save_best_policy(0.9, 1, checkpoint)

        archive = tmp_path / "best0"
        [model] = archive.glob("*.pth")
        metadata = model.with_suffix(".yaml")
        assert sorted(path.name for path in archive.iterdir()) == [model.name, metadata.name]
        assert PopulationSnapshot.from_dict(yaml.safe_load(metadata.read_text())) == loaded
        assert str(loaded.checkpoint) in capsys.readouterr().out
    finally:
        donor.close()


def test_best_archive_retention_keeps_archives_with_and_without_sidecars_whole(
    observer: PbtObserver, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    donor = FilesystemPopulation(tmp_path, policy_idx=1)
    donor.start()
    try:
        step, _ = _step_selecting_donor(observer, donor)
        checkpoint = step._load_population_checkpoints()[1]
        archive = tmp_path / "best0"
        archive.mkdir()
        # Retention removes archives only; a file named for none is not its own.
        foreign = archive / "notes.txt"
        foreign.touch()
        # A resumed population keeps the archives written before they carried a
        # sidecar: a model and its metadata alone.
        with monkeypatch.context() as before_sidecars:
            before_sidecars.setattr(step, "_best_policy_attachments", lambda *_: [])
            for best_objective in (0.9, 1.0, 1.1):
                step._maybe_save_best_policy(best_objective, 1, checkpoint)
        for best_objective in (1.2, 1.3):
            step._maybe_save_best_policy(best_objective, 1, checkpoint)

        models = sorted(archive.glob("*.pth"))
        assert [_archived_objective(model) for model in models] == [
            "000000001.10000",
            "000000001.20000",
            "000000001.30000",
        ]
        assert sorted(path.stem for path in archive.glob("*.yaml")) == [
            model.stem for model in models
        ]
        assert len(set(archive.iterdir()) - {foreign}) == 8
        assert foreign.is_file()
        assert not _sidecar_file(models[0]).exists()
        for model in models[1:]:
            assert load_alongside(str(model)) == _sidecar(8.0)
    finally:
        donor.close()


def test_best_archive_keeps_metadata_for_the_pinned_donor_lineage(
    observer: PbtObserver,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    donor = FilesystemPopulation(tmp_path, policy_idx=1)
    donor.start()
    try:
        original = _snapshot(donor, objective=0.8)
        donor.publish(original, {"weights": torch.tensor([1.0])}, _sidecar(8.0))
        loaded = observer.population.latest(1, generation=1)
        assert loaded is not None
        current = _snapshot(observer.population, objective=0.1)
        step = _PbtStep(
            owner=observer,
            population={0: current, 1: loaded},
            current=current,
            live_objective=current.objective,
            metrics={},
        )
        replacement = replace(
            original,
            restart_serial=1,
            checkpoint=donor.checkpoint_path(1, restart_serial=1),
            objective=0.9,
            params={"algo_cfg.gamma": 0.95},
            parent_policy_idx=2,
        )
        link = os.link

        def republish_after_pin(source: str | Path, destination: str | Path) -> None:
            link(source, destination)
            if (
                Path(source) == original.checkpoint
                and Path(destination).parent == tmp_path / "best0"
            ):
                donor.publish(replacement, {"weights": torch.tensor([2.0])}, _sidecar(9.0))

        monkeypatch.setattr(os, "link", republish_after_pin)
        assert step.run().donor is None

        [archived_model] = (tmp_path / "best0").glob("*.pth")
        archived_metadata = yaml.safe_load(archived_model.with_suffix(".yaml").read_text())
        assert torch.load(archived_model, weights_only=True)["weights"].item() == 1.0
        assert PopulationSnapshot.from_dict(archived_metadata) == loaded
        assert load_alongside(str(archived_model)) == _sidecar(8.0)
        assert donor.latest(1, generation=1) == replacement
        assert not original.checkpoint.exists()
        assert not _sidecar_file(original.checkpoint).exists()
    finally:
        donor.close()


@pytest.mark.parametrize("last_reward", [3.5, float("nan")])
def test_checkpoint_selection_state_roundtrips_builtin_bucket_keys(
    observer: PbtObserver, tmp_path: Path, last_reward: float
) -> None:
    manager = CheckpointManager(str(tmp_path / "nn"), "recipient")
    state = {
        "version": 1,
        "best_score": {None: 0.3, 20: 0.7, "task-a": 0.8, ("adr", 40): 0.9},
        "best_ema": {None: 0.2, 20: 0.6, "task-a": 0.7, ("adr", 40): 0.8},
        "last_reward": last_reward,
        "last_periodic_update": 42,
    }
    manager.restore_selection_state(state)
    observer.persist(manager.selection_state())
    restored = observer.load()
    assert restored is not None
    manager.restore_selection_state(restored)
    roundtrip = manager.selection_state()
    for key in ("version", "best_score", "best_ema", "last_periodic_update"):
        assert roundtrip[key] == state[key]
    if math.isnan(last_reward):
        assert math.isnan(roundtrip["last_reward"])
    else:
        assert roundtrip["last_reward"] == last_reward


class _PickleSideEffect:
    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self) -> tuple[Callable[[str], None], tuple[str]]:
        return os.mkdir, (str(self.marker),)


def test_checkpoint_selection_state_rejects_pickle_before_execution(
    observer: PbtObserver, tmp_path: Path
) -> None:
    marker = tmp_path / "unsafe-pickle-executed"
    observer.persist({"probe": _PickleSideEffect(marker)})

    with pytest.raises(pickle.UnpicklingError, match="Weights only load failed"):
        observer.load()

    assert not marker.exists()
