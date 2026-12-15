"""CPU contracts for filesystem population-based training."""

from __future__ import annotations

import errno
import math
import os
import random
import time
from collections.abc import Mapping
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.training_control import RolloutInfo, StopAction
from dex_tensors.engine import build, external

from dextrah.assets.trees import AssetPinError, pins_state
from dextrah.deployment.checkpoint_metadata import CheckpointMetadata
from dextrah.envs.dex_program_env import DexProgramEnv
from dextrah.envs.program_env_cfg import ProgramEnvCfg
from dextrah.program.contract import NODE
from dextrah.program.obs_layout import ObsLayout, ObsPart, RoleObs, observation_catalog
from dextrah.tasks.nodes.adr import ADRValueProviderNodeCfg
from dextrah.training.asset_pins import AssetPinState
from dextrah.training.launch import PBT_RESTART_FILE_ENV
from dextrah.training.pbt import population as pbt_population
from dextrah.training.pbt.mutation import mutate
from dextrah.training.pbt.population import (
    FilesystemPopulation,
    PbtConfig,
    PbtObserver,
    PopulationSnapshot,
    _config_fingerprint,
    _PbtStep,
    make_pbt_observer,
)

# The checkpoint-metadata sidecar every published snapshot carries.
_METADATA = CheckpointMetadata(adr_level=20.0, task="task")


def _pbt_config_dict(workspace: Path, *, policy_idx: int = 0) -> dict[str, object]:
    return {
        "enabled": True,
        "backend": "filesystem",
        "policy_idx": policy_idx,
        "num_policies": 3,
        "population_id": "test-population",
        "workspace": str(workspace),
        "objective_key": "true_objective",
        "start_after": 4,
        "interval_steps": 4,
        "min_best_objective": 0.05,
        "replace_fraction": 0.5,
        "replace_threshold_frac_std": 1.0,
        "replace_threshold_frac_absolute": 0.1,
        "mutation_rate": 0.0,
        "change_min": 1.1,
        "change_max": 2.0,
        "mutation": {"algo_cfg.gamma": "mutate_discount"},
    }


def _pbt_config(workspace: Path, *, policy_idx: int = 0) -> PbtConfig:
    return PbtConfig.from_dict(_pbt_config_dict(workspace, policy_idx=policy_idx))


def _snapshot(
    population: FilesystemPopulation,
    *,
    generation: int,
    objective: float,
    fingerprint: str = "compatible",
    population_steps: int = 4,
    update: int = 1,
    restart_serial: int = 0,
) -> PopulationSnapshot:
    return PopulationSnapshot(
        policy_idx=population.policy_idx,
        population_id="test-population",
        generation=generation,
        resume_generation=max(0, generation - 1),
        population_steps=population_steps,
        update=update,
        objective=objective,
        params={"algo_cfg.gamma": 0.99},
        checkpoint=population.checkpoint_path(generation, restart_serial),
        experiment_name=f"policy-{population.policy_idx}",
        parent_policy_idx=None,
        config_fingerprint=fingerprint,
        restart_serial=restart_serial,
    )


def test_config_rejects_missing_launcher_identity(tmp_path: Path) -> None:
    raw = _pbt_config_dict(tmp_path)
    del raw["policy_idx"]
    with pytest.raises(ValueError, match="pbt.policy_idx"):
        PbtConfig.from_dict(raw)


@pytest.mark.parametrize(
    "field", [key for key in _pbt_config_dict(Path("/tmp/pbt")) if key != "enabled"]
)
@pytest.mark.parametrize("placeholder", ["???", " ??? "])
def test_config_rejects_unfilled_required_values(
    tmp_path: Path, field: str, placeholder: str
) -> None:
    raw = _pbt_config_dict(tmp_path)
    raw[field] = placeholder
    with pytest.raises(ValueError, match=rf"requires pbt\.{field}.*unresolved"):
        PbtConfig.from_dict(raw)


@pytest.mark.parametrize("num_policies", [0, 1, 2])
def test_config_rejects_population_too_small_for_selection(
    tmp_path: Path, num_policies: int
) -> None:
    raw = _pbt_config_dict(tmp_path)
    raw["num_policies"] = num_policies
    with pytest.raises(ValueError, match=f"pbt.num_policies must be >= 3, got {num_policies}"):
        PbtConfig.from_dict(raw)


def test_config_accepts_three_policy_population(tmp_path: Path) -> None:
    raw = _pbt_config_dict(tmp_path, policy_idx=2)
    raw["num_policies"] = 3
    config = PbtConfig.from_dict(raw)
    assert config.num_policies == 3
    assert config.policy_idx == 2


@pytest.mark.parametrize(
    "field",
    ["replace_threshold_frac_std", "replace_threshold_frac_absolute"],
)
def test_config_rejects_nonfinite_replacement_thresholds(field: str, tmp_path: Path) -> None:
    raw = _pbt_config_dict(tmp_path)
    raw[field] = math.nan
    with pytest.raises(ValueError, match=f"pbt.{field} must be finite"):
        PbtConfig.from_dict(raw)


def test_config_rejects_nonfinite_mutation_change_bound(tmp_path: Path) -> None:
    raw = _pbt_config_dict(tmp_path)
    raw["change_max"] = math.inf
    with pytest.raises(ValueError, match="change_min and pbt.change_max must be finite"):
        PbtConfig.from_dict(raw)


def test_config_rejects_negative_restart_serial(tmp_path: Path) -> None:
    raw = _pbt_config_dict(tmp_path)
    raw["restart_serial"] = -1
    with pytest.raises(ValueError, match="pbt.restart_serial must be non-negative"):
        PbtConfig.from_dict(raw)


@pytest.mark.parametrize("value", [-0.1, math.inf, math.nan])
def test_config_rejects_invalid_min_best_objective(value: float, tmp_path: Path) -> None:
    raw = _pbt_config_dict(tmp_path)
    raw["min_best_objective"] = value
    with pytest.raises(ValueError, match="min_best_objective"):
        PbtConfig.from_dict(raw)


@pytest.mark.parametrize(
    "path",
    ["pbt.policy_idx", "algo_cfg.optimizer.weight_decay"],
)
def test_config_rejects_unsupported_or_structural_mutation_path(path: str, tmp_path: Path) -> None:
    raw = _pbt_config_dict(tmp_path)
    raw["mutation"] = {path: "mutate_float"}
    with pytest.raises(ValueError, match="does not support"):
        PbtConfig.from_dict(raw)


def test_publication_requires_metadata_commit_marker(tmp_path: Path) -> None:
    population = FilesystemPopulation(tmp_path, policy_idx=0)
    population.start()
    torch.save({"partial": True}, population.checkpoint_path(1))
    assert population.latest(0, 1) is None

    population.publish(
        _snapshot(population, generation=2, objective=0.25),
        {"weights": torch.tensor([1.0])},
        _METADATA,
    )
    committed = population.latest(0, 2)
    assert committed is not None
    assert committed.objective == pytest.approx(0.25)
    assert torch.load(committed.checkpoint, weights_only=False)["weights"].item() == 1.0
    population.close()


def test_new_restart_serial_republishes_the_same_generation_atomically(
    tmp_path: Path,
) -> None:
    population = FilesystemPopulation(tmp_path, policy_idx=0)
    population.start()
    population.publish(
        _snapshot(population, generation=4, objective=0.25, restart_serial=0),
        {"lineage": 0},
        _METADATA,
    )
    old_checkpoint = population.checkpoint_path(4, 0)
    old_reader_pin = population.pin(old_checkpoint)

    population.publish(
        _snapshot(population, generation=4, objective=0.75, restart_serial=1),
        {"lineage": 1},
        _METADATA,
    )

    committed = population.latest(0, 4)
    assert committed is not None
    assert committed.restart_serial == 1
    assert committed.objective == pytest.approx(0.75)
    assert committed.checkpoint == population.checkpoint_path(4, 1).resolve()
    assert committed.checkpoint.name == "000004.r000001.pth"
    assert torch.load(committed.checkpoint, weights_only=False) == {"lineage": 1}
    assert committed.to_dict()["pbt_checkpoint"] == str(population.metadata_path(4).resolve())
    assert not old_checkpoint.exists()
    assert torch.load(old_reader_pin, weights_only=False) == {"lineage": 0}
    population.release_pin(old_reader_pin)
    population.close()


def _crash_population_publication(workspace: Path, after_metadata: bool) -> None:
    population = FilesystemPopulation(workspace, policy_idx=0)
    population.start()
    snapshot = _snapshot(population, generation=3, objective=0.75, restart_serial=1)
    crash_target = population.metadata_path(3) if after_metadata else snapshot.checkpoint
    original_replace = os.replace

    def replace_then_exit(source: Path, destination: Path) -> None:
        original_replace(source, destination)
        if destination == crash_target:
            os._exit(23)

    os.replace = replace_then_exit
    population.publish(snapshot, {"lineage": 1}, _METADATA)


@pytest.mark.parametrize("after_metadata", [False, True])
def test_start_reclaims_population_orphans_after_publisher_crash(
    tmp_path: Path, after_metadata: bool
) -> None:
    population = FilesystemPopulation(tmp_path, policy_idx=0)
    population.start()
    for generation in (1, 3):
        population.publish(
            _snapshot(population, generation=generation, objective=0.25),
            {"lineage": 0},
            _METADATA,
        )
    old_checkpoint = population.checkpoint_path(3, 0)
    new_checkpoint = population.checkpoint_path(3, 1)
    pin = population.pin(old_checkpoint)
    recovery = population.publish_recovery(old_checkpoint, {"policy_idx": 0})
    manager_state = population.policy_dir / "checkpoint_manager_state.pth"
    torch.save({"best_reward": 0.5}, manager_state)
    peer_orphan = tmp_path / "001" / "000007.pth"
    peer_orphan.parent.mkdir()
    peer_orphan.write_bytes(b"another policy owns this")
    population.close()

    process = mp.get_context("spawn").Process(
        target=_crash_population_publication, args=(tmp_path, after_metadata)
    )
    process.start()
    try:
        process.join(30)
        assert process.exitcode == 23
    finally:
        if process.is_alive():
            process.terminate()
            process.join(10)
        process.close()

    assert old_checkpoint.is_file() and new_checkpoint.is_file()
    committed = new_checkpoint if after_metadata else old_checkpoint
    orphan = old_checkpoint if after_metadata else new_checkpoint
    reopened = FilesystemPopulation(tmp_path, policy_idx=0)
    reopened.start()
    try:
        assert not orphan.exists()
        assert reopened.latest(0, 3).checkpoint == committed
        assert torch.load(committed, weights_only=True) == {"lineage": int(after_metadata)}
        # Reconcile every metadata reference, including the older lineage;
        # ordinary retention makes its separate decision at publication.
        assert reopened.checkpoint_path(1).is_file()
        assert torch.load(pin, weights_only=True) == {"lineage": 0}
        assert torch.load(recovery, weights_only=True) == {"lineage": 0}
        assert torch.load(manager_state, weights_only=True) == {"best_reward": 0.5}
        assert peer_orphan.read_bytes() == b"another policy owns this"
        reopened.publish(
            _snapshot(reopened, generation=4, objective=0.75, restart_serial=1),
            {"lineage": 1},
            _METADATA,
        )
        assert not orphan.exists()
    finally:
        reopened.close()


def test_start_reclaims_model_left_after_retention_removed_metadata(tmp_path: Path) -> None:
    population = FilesystemPopulation(tmp_path, policy_idx=0)
    population.start()
    population.publish(
        _snapshot(population, generation=1, objective=0.5), {"lineage": 0}, _METADATA
    )
    population.metadata_path(1).unlink()
    population.close()

    reopened = FilesystemPopulation(tmp_path, policy_idx=0)
    reopened.start()
    assert not reopened.checkpoint_path(1).exists()
    reopened.close()


def test_start_refuses_cleanup_while_population_has_live_owner(tmp_path: Path) -> None:
    owner = FilesystemPopulation(tmp_path, policy_idx=0)
    owner.start()
    pending_model = owner.checkpoint_path(3, 1)
    torch.save({"publication_in_progress": True}, pending_model)
    contender = FilesystemPopulation(tmp_path, policy_idx=0)
    try:
        with pytest.raises(RuntimeError, match="already has a live owner"):
            contender.start()
        assert pending_model.exists()
    finally:
        owner.close()
    contender.start()
    assert not pending_model.exists()
    contender.close()


@pytest.mark.parametrize("corruption", ["not_mapping", "policy", "generation", "checkpoint"])
def test_start_validates_all_metadata_before_reclaiming_population_models(
    tmp_path: Path, corruption: str
) -> None:
    population = FilesystemPopulation(tmp_path, policy_idx=0)
    population.start()
    snapshot = _snapshot(population, generation=3, objective=0.5)
    population.publish(snapshot, {"lineage": 0}, _METADATA)
    metadata = population.metadata_path(3)
    valid_metadata = metadata.read_text()
    orphan = population.checkpoint_path(2)
    orphan.write_bytes(b"unreferenced model")
    invalid = snapshot.to_dict()
    if corruption == "not_mapping":
        metadata.write_text("invalid metadata")
    else:
        if corruption == "policy":
            invalid["policy_idx"] = 1
        elif corruption == "generation":
            invalid["generation"] = 4
        elif corruption == "checkpoint":
            invalid["checkpoint"] = str(tmp_path / "outside.pth")
        metadata.write_text(yaml.safe_dump(invalid))
    population.close()

    reopened = FilesystemPopulation(tmp_path, policy_idx=0)
    with pytest.raises((TypeError, ValueError), match="PBT snapshot"):
        reopened.start()
    assert orphan.read_bytes() == b"unreferenced model"
    assert snapshot.checkpoint.is_file()

    # Failed reconciliation must release ownership for a repaired restart.
    metadata.write_text(valid_metadata)
    repaired = FilesystemPopulation(tmp_path, policy_idx=0)
    repaired.start()
    assert not orphan.exists()
    assert snapshot.checkpoint.is_file()
    repaired.close()


def test_latest_never_falls_back_to_a_superseded_restart_lineage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    population = FilesystemPopulation(tmp_path, policy_idx=0)
    population.start()
    # Retain both lineages to exercise reader selection independently from the
    # normal owner-side pruning of superseded snapshots.
    monkeypatch.setattr(population, "_prune_own_snapshots", lambda _snapshot: None)
    population.publish(
        _snapshot(population, generation=10, objective=0.9, restart_serial=0),
        {"lineage": 0},
        _METADATA,
    )
    population.publish(
        _snapshot(population, generation=4, objective=0.4, restart_serial=1),
        {"lineage": 1},
        _METADATA,
    )

    newest = population.latest(0, 10)
    assert newest is not None
    assert (newest.restart_serial, newest.generation) == (1, 4)
    assert population.latest(0, 3) is None
    population.close()


def test_snapshot_cleanup_removes_the_metadata_declared_serial_model(tmp_path: Path) -> None:
    population = FilesystemPopulation(tmp_path, policy_idx=0)
    population.start()
    population.publish(
        _snapshot(population, generation=3, objective=0.5, restart_serial=2),
        {"lineage": 2},
        _METADATA,
    )
    metadata = population.metadata_path(3)
    checkpoint = population.checkpoint_path(3, 2)

    population._remove_snapshot_pair(metadata)

    assert not metadata.exists()
    assert not checkpoint.exists()
    population.close()


def test_population_uses_newest_snapshot_not_newer_than_iteration(tmp_path: Path) -> None:
    reader = FilesystemPopulation(tmp_path, policy_idx=0)
    reader.start()
    peer = FilesystemPopulation(tmp_path, policy_idx=1)
    peer.start()
    peer.publish(
        _snapshot(peer, generation=1, objective=1.0),
        {"weights": torch.tensor([1.0])},
        _METADATA,
    )

    assert set(reader.load_population(2, generation=1)) == {1}
    at_generation_two = reader.load_population(2, generation=2)
    assert set(at_generation_two) == {1}
    assert at_generation_two[1].generation == 1

    reader.close()
    peer.close()


def test_policy_workspace_rejects_duplicate_live_owner(tmp_path: Path) -> None:
    first = FilesystemPopulation(tmp_path, policy_idx=0)
    second = FilesystemPopulation(tmp_path, policy_idx=0)
    first.start()
    with pytest.raises(RuntimeError, match="already has a live owner"):
        second.start()
    first.close()
    second.start()
    second.close()


def test_latest_tolerates_metadata_pruned_between_listing_and_open(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    population = FilesystemPopulation(tmp_path, policy_idx=0)
    population.start()
    for generation in (1, 2):
        population.publish(
            _snapshot(population, generation=generation, objective=float(generation)),
            {"generation": generation},
            _METADATA,
        )
    newest = population.policy_dir / "000002.yaml"
    original_open = open
    raced = False

    def pruning_open(path, *args, **kwargs):
        nonlocal raced
        if Path(path) == newest and not raced:
            raced = True
            newest.unlink()
            raise FileNotFoundError(newest)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", pruning_open)
    recovered = population.latest(0, 2)
    assert recovered is not None
    assert recovered.generation == 1
    population.close()


def test_recipient_pin_survives_donor_name_removal(tmp_path: Path) -> None:
    donor = FilesystemPopulation(tmp_path, policy_idx=1)
    donor.start()
    donor.publish(
        _snapshot(donor, generation=1, objective=1.0),
        {"weights": torch.tensor([7.0])},
        _METADATA,
    )
    donor_checkpoint = donor.checkpoint_path(1)

    recipient = FilesystemPopulation(tmp_path, policy_idx=0)
    recipient.start()
    pinned = recipient.pin(donor_checkpoint)
    donor_checkpoint.unlink()

    assert torch.load(pinned, weights_only=False)["weights"].item() == 7.0
    recipient.release_pin(pinned)
    assert not pinned.exists()
    recipient.close()
    donor.close()


def test_cross_device_pin_falls_back_to_an_immutable_copy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    donor = FilesystemPopulation(tmp_path, policy_idx=1)
    donor.start()
    donor.publish(
        _snapshot(donor, generation=1, objective=1.0),
        {"weights": torch.tensor([11.0])},
        _METADATA,
    )
    recipient = FilesystemPopulation(tmp_path, policy_idx=0)
    recipient.start()

    def cross_device_link(source: Path, destination: Path) -> None:
        del source, destination
        raise OSError(errno.EXDEV, "cross-device link")

    monkeypatch.setattr(os, "link", cross_device_link)
    pinned = recipient.pin(donor.checkpoint_path(1))
    assert torch.load(pinned, weights_only=False)["weights"].item() == 11.0
    assert pinned.name.startswith("restart_")
    recipient.release_pin(pinned)
    recipient.close()
    donor.close()


def test_failed_pin_does_not_leave_a_partial_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    donor = FilesystemPopulation(tmp_path, policy_idx=1)
    donor.start()
    donor.publish(
        _snapshot(donor, generation=1, objective=1.0),
        {"weights": torch.tensor([11.0])},
        _METADATA,
    )
    recipient = FilesystemPopulation(tmp_path, policy_idx=0)
    recipient.start()
    original_replace = os.replace

    def fail_pin_commit(source: Path, destination: Path) -> None:
        if Path(destination).parent == recipient.pin_dir:
            raise OSError("injected pin commit failure")
        original_replace(source, destination)

    monkeypatch.setattr(os, "replace", fail_pin_commit)
    with pytest.raises(OSError, match="injected"):
        recipient.pin(donor.checkpoint_path(1))
    assert not list(recipient.pin_dir.glob(".*.tmp"))
    recipient.close()
    donor.close()


def test_shared_retention_caps_history_while_preserving_old_laggard_samples(
    tmp_path: Path,
) -> None:
    fast = FilesystemPopulation(tmp_path, policy_idx=0, num_policies=2)
    slow = FilesystemPopulation(tmp_path, policy_idx=1, num_policies=2)
    fast.start()
    slow.start()
    # Supervisor/lifecycle YAML files share the policy directory but are not
    # generation metadata and must never enter low-watermark pruning.
    (fast.policy_dir / "supervisor.yaml").write_text("version: 1\n")
    (fast.policy_dir / "restart_request.yaml").write_text("request: pending\n")
    slow.publish(
        _snapshot(slow, generation=1, objective=1.0),
        {"generation": 1},
        _METADATA,
    )
    for generation in range(1, 61):
        fast.publish(
            _snapshot(fast, generation=generation, objective=float(generation)),
            {"generation": generation},
            _METADATA,
        )

    # Shared PBT keeps a hard 50-file cap even when a worker is stuck, while
    # retaining a sparse sample of old boundaries for that laggard.
    generation_metadata = sorted(
        path for path in fast.policy_dir.glob("*.yaml") if path.stem.isdigit()
    )
    assert len(generation_metadata) == 50
    assert (fast.policy_dir / "000001.yaml").is_file()
    assert fast.load_population(2, generation=1).keys() == {0, 1}

    for generation in range(2, 61):
        slow.publish(
            _snapshot(slow, generation=generation, objective=float(generation)),
            {"generation": generation},
            _METADATA,
        )
    # Pruning is owner-local. The fast worker observes the population-wide
    # watermark on its next publication and safely retires only older pairs.
    fast.publish(
        _snapshot(fast, generation=61, objective=61.0),
        {"generation": 61},
        _METADATA,
    )
    retained_fast_generations = {
        int(path.stem) for path in fast.policy_dir.glob("*.yaml") if path.stem.isdigit()
    }
    assert retained_fast_generations == set(range(41, 62))
    assert (fast.policy_dir / "supervisor.yaml").is_file()
    assert (fast.policy_dir / "restart_request.yaml").is_file()

    fast.close()
    slow.close()


def test_metadata_rejects_nonfinite_objective() -> None:
    raw = _snapshot(
        FilesystemPopulation(Path("/tmp/population"), policy_idx=0),
        generation=1,
        objective=0.5,
    ).to_dict()
    raw["objective"] = float("nan")
    with pytest.raises(ValueError, match="objective must be finite"):
        PopulationSnapshot.from_dict(raw)


def test_metadata_rejects_nonfinite_mutable_parameter() -> None:
    raw = _snapshot(
        FilesystemPopulation(Path("/tmp/population"), policy_idx=0),
        generation=1,
        objective=0.5,
    ).to_dict()
    raw["params"] = {"algo_cfg.gamma": float("inf")}
    with pytest.raises(ValueError, match="must be finite"):
        PopulationSnapshot.from_dict(raw)


def test_metadata_preserves_unclamped_shared_mutation_value() -> None:
    raw = _snapshot(
        FilesystemPopulation(Path("/tmp/population"), policy_idx=0),
        generation=1,
        objective=0.5,
    ).to_dict()
    raw["params"] = {"algo_cfg.gamma": 0.5}
    snapshot = PopulationSnapshot.from_dict(raw)
    assert snapshot.params["algo_cfg.gamma"] == 0.5


def test_metadata_requires_restart_serial() -> None:
    raw = _snapshot(
        FilesystemPopulation(Path("/tmp/population"), policy_idx=0),
        generation=1,
        objective=0.5,
        restart_serial=3,
    ).to_dict()
    del raw["restart_serial"]

    with pytest.raises(ValueError, match="missing.*restart_serial"):
        PopulationSnapshot.from_dict(raw)


def test_fingerprint_masks_mutations_but_rejects_shape_changes() -> None:
    base = {
        "algorithm": "ppo",
        "task": "task",
        "policy": {"hidden_dims": [64, 64]},
        "algo_cfg": {"gamma": 0.99},
        "critic": None,
        "obs_groups": {"obs": ["x"]},
    }
    mutation = {"algo_cfg.gamma": "mutate_discount"}
    changed_scalar = {**base, "algo_cfg": {"gamma": 0.95}}
    changed_shape = {**base, "policy": {"hidden_dims": [128, 128]}}

    assert _config_fingerprint(base, mutation) == _config_fingerprint(changed_scalar, mutation)
    assert _config_fingerprint(base, mutation) != _config_fingerprint(changed_shape, mutation)


def test_fingerprint_ignores_rank_local_devices() -> None:
    mutation = {"algo_cfg.gamma": "mutate_discount"}
    fingerprints = {
        _config_fingerprint(
            {
                "algorithm": "ppo",
                "device": f"cuda:{rank}",
                "algo_cfg": {"device": f"cuda:{rank}", "gamma": 0.99},
            },
            mutation,
        )
        for rank in range(8)
    }

    assert len(fingerprints) == 1


class _TableCfg(ProgramEnvCfg):
    def obs_layouts(self) -> RoleObs:
        return RoleObs(policy=ObsLayout("test_policy", (ObsPart("x", 1),)))


class _FakeEnv(DexProgramEnv):
    def __init__(self) -> None:
        self._is_closed = True
        self.cfg = _TableCfg()
        self.observation_contract = self.cfg.obs_layouts().contract(
            {"policy": {"x": torch.zeros(2, 1)}}, action_dim=1, basis={}
        )
        with build("pbt", info=SimpleNamespace(device="cpu")) as graph:
            level = external("level", shape=())
            ADRValueProviderNodeCfg(
                adr_custom_cfg_dict={"reward": {"weight": (0.0, 1.0)}},
                num_adr_increments=50,
                log_linear_paths=(),
            ).make(adr_level=level, name=NODE.ADR)
        level.set(torch.tensor(20.0))
        graph.reset()
        self.program = graph.program()
        self.adr_state = {"adr_level": 20}

    @property
    def unwrapped(self) -> _FakeEnv:
        return self

    def get_adr_state(self) -> dict[str, int]:
        return dict(self.adr_state)

    def set_adr_state(
        self, env_state: Mapping[str, int] | None, *, allow_missing: bool = False
    ) -> None:
        assert env_state is not None
        self.adr_state = dict(env_state)


class _FakeAlgo:
    def __init__(self) -> None:
        self.reapplied_lr_roles: list[set[str]] = []
        self.weight = 3.0

    def checkpoint_state(self) -> dict[str, object]:
        return {"weights": torch.tensor([self.weight]), "optimizer": {"lr": 0.001}}

    def reapply_configured_optimizer_lrs(self, roles: set[str]) -> dict[str, float]:
        self.reapplied_lr_roles.append(set(roles))
        return {role: 0.001 for role in roles}


class _FakeDistributedContext:
    world_size = 1
    is_rank0 = True

    def all_gather_object(self, value: object) -> list[object]:
        return [value]

    def broadcast_bool(self, value: bool, src: int = 0) -> bool:
        assert src == 0
        return value

    def broadcast_object(self, value: object, src: int = 0) -> object:
        assert src == 0
        return value

    def barrier(self) -> None:
        return None


class _MismatchedFingerprintContext(_FakeDistributedContext):
    world_size = 2

    def gather_object(self, value: object, dst: int = 0) -> list[object]:
        assert dst == 0
        return [value, "different-rank-fingerprint"]


class _TwoRankObjectiveContext(_FakeDistributedContext):
    world_size = 2

    def gather_object(self, value: object, dst: int = 0) -> list[object]:
        assert dst == 0
        return [value, value]

    def all_gather_object(self, value: object) -> list[object]:
        if isinstance(value, int):
            return [value, value]
        # Shared PBT reads true_objective only on rank 0.
        return [value, ()]


@pytest.mark.parametrize("context_type", [_FakeDistributedContext, _TwoRankObjectiveContext])
@pytest.mark.parametrize("value", [2, (2,), (1, 2.5), ()])
def test_fake_gathers_match_production_object_contract(
    context_type: type[_FakeDistributedContext], value: int | tuple[float, ...]
) -> None:
    gathered = context_type().all_gather_object(value)
    expected = DistributedContext(device="cpu").all_gather_object(value)

    assert gathered[0] == expected[0]
    assert len(gathered) == context_type.world_size
    assert type(gathered[0]) is type(value)
    if isinstance(value, tuple):
        assert [type(item) for item in gathered[0]] == [type(item) for item in value]


def _resolved_config(gamma: float = 0.99) -> dict[str, object]:
    return {
        "algorithm": "ppo",
        "task": "task",
        "policy": {"hidden_dims": [64]},
        "algo_cfg": {"gamma": gamma},
        "critic": None,
        "obs_groups": {"obs": ["x"]},
    }


def _observer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    config: PbtConfig | None = None,
    gamma: float = 0.99,
    clock_ready: bool = True,
) -> tuple[PbtObserver, _FakeEnv, _FakeAlgo, SimpleNamespace]:
    monkeypatch.setenv(PBT_RESTART_FILE_ENV, str(tmp_path / "restart.yaml"))
    env = _FakeEnv()
    algo = _FakeAlgo()
    collector = SimpleNamespace(rollout_horizon=2, num_envs=2, episode_count=2)
    observer = PbtObserver(
        config=config or _pbt_config(tmp_path),
        env=env,
        algo=algo,
        collector=collector,
        dist_ctx=_FakeDistributedContext(),
        experiment_name="policy-0",
        asset_state=AssetPinState(pins={}, lineage={}),
        resolved_config=_resolved_config(gamma),
    )
    if clock_ready:
        # Selection tests start at a due interval. Dedicated clock tests leave
        # this false to exercise first-callback initialization.
        observer._pbt_clock_initialized = True
        observer.initial_population_steps = 0
        observer.population_steps = max(
            observer.population_steps,
            observer.config.interval_steps,
        )
        observer.experiment_start = 0.0
    return observer, env, algo, collector


def test_observer_rejects_env_without_unwrapped_at_construction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(PBT_RESTART_FILE_ENV, str(tmp_path / "restart.yaml"))

    with pytest.raises(AttributeError, match="unwrapped"):
        PbtObserver(
            config=_pbt_config(tmp_path),
            env=SimpleNamespace(),
            algo=_FakeAlgo(),
            collector=SimpleNamespace(num_envs=2),
            dist_ctx=_FakeDistributedContext(),
            experiment_name="policy-0",
            asset_state=AssetPinState(pins={}, lineage={}),
            resolved_config=_resolved_config(),
        )

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("extra_state", "message"),
    [
        (None, "must contain extra_state$"),
        ([], "must contain extra_state$"),
        ({}, "must contain extra_state.env_state"),
        ({"env_state": {"adr_level": 30}}, "must contain extra_state.pbt"),
        ({"env_state": {"adr_level": 30}, "pbt": None}, "must contain extra_state.pbt"),
        ({"env_state": {"adr_level": 30}, "pbt": []}, "must contain extra_state.pbt"),
        ({"env_state": {"adr_level": 30}, "pbt": "invalid"}, "must contain extra_state.pbt"),
    ],
)
def test_observer_rejects_missing_or_malformed_checkpoint_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    extra_state: dict[str, object] | list[object] | None,
    message: str,
) -> None:
    observer, _, _, _ = _observer(monkeypatch, tmp_path)

    with pytest.raises(ValueError, match=message):
        observer.restore_checkpoint_extra_state(extra_state)

    assert not observer._checkpoint_state_restored


def test_observer_checkpoints_carry_the_run_asset_state_and_restore_checks_it_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    observer, env, _, _ = _observer(monkeypatch, tmp_path)
    pin = "hf://datasets/test/assets@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/robots/robot"
    observer.asset_state = AssetPinState(pins={"robot": pin}, lineage={})
    state = observer.checkpoint_extra_state()
    assert state["asset_pins"] == pins_state({"robot": pin})
    assert state["asset_lineage"] == {}
    assert state["obs_contract"] == observation_catalog(env.observation_contract)
    assert {"env_state", "pbt"} <= state.keys()

    other = "hf://datasets/test/assets@bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb/robots/robot"
    donor = {**state, "asset_pins": pins_state({"robot": other}), "env_state": {"adr_level": 30}}
    with pytest.raises(AssetPinError, match=f"restored {other}.*bound {pin}"):
        observer.restore_checkpoint_extra_state(donor)
    # Refused before the ADR state or the PBT clock was touched.
    assert env.adr_state == {"adr_level": 20}
    assert not observer._checkpoint_state_restored


@pytest.mark.parametrize("change", ["states", "obs", "packing"])
def test_pbt_restore_refuses_changed_consumer_wiring(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, change: str
) -> None:
    monkeypatch.setenv(PBT_RESTART_FILE_ENV, str(tmp_path / "restart.yaml"))
    resolved = {
        **_resolved_config(),
        "obs_groups": {"obs": ["a", "b"], "states": ["a", "b"]},
        "pack_policy_obs": True,
    }
    observer = PbtObserver(
        config=_pbt_config(tmp_path),
        env=_FakeEnv(),
        algo=_FakeAlgo(),
        collector=SimpleNamespace(rollout_horizon=2, num_envs=2, episode_count=2),
        dist_ctx=_FakeDistributedContext(),
        experiment_name="policy-0",
        asset_state=AssetPinState(pins={}, lineage={}),
        resolved_config=resolved,
    )
    state = observer.checkpoint_extra_state()
    observer.restore_checkpoint_extra_state(state)
    if change == "packing":
        resolved["pack_policy_obs"] = False
    else:
        resolved["obs_groups"][change].reverse()
    state["pbt"]["config_fingerprint"] = _config_fingerprint(resolved, observer.config.mutation)
    # This hook runs after learner restore; it refuses before training resumes.
    with pytest.raises(ValueError, match="incompatible with this resolved run"):
        observer.restore_checkpoint_extra_state(state)


def test_selector_receives_yaml_sorted_mutation_parameters(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    raw_config = _pbt_config_dict(tmp_path)
    raw_config["mutation"] = {
        "algo_cfg.gamma": "mutate_discount",
        "algo_cfg.entropy_coef": "mutate_float",
    }
    monkeypatch.setenv(PBT_RESTART_FILE_ENV, str(tmp_path / "restart.yaml"))
    observer = PbtObserver(
        config=PbtConfig.from_dict(raw_config),
        env=_FakeEnv(),
        algo=_FakeAlgo(),
        collector=SimpleNamespace(rollout_horizon=2, num_envs=2, episode_count=2),
        dist_ctx=_FakeDistributedContext(),
        experiment_name="policy-0",
        asset_state=AssetPinState(pins={}, lineage={}),
        resolved_config={
            "algorithm": "ppo",
            "task": "task",
            "algo_cfg": {"gamma": 0.99, "entropy_coef": 0.001},
        },
    )
    current = replace(
        _snapshot(
            observer.population,
            generation=1,
            objective=0.5,
            fingerprint=observer.config_fingerprint,
        ),
        params={"algo_cfg.gamma": 0.99, "algo_cfg.entropy_coef": 0.001},
    )
    step = _PbtStep(
        owner=observer,
        population={0: current},
        current=current,
        live_objective=0.5,
        metrics={},
    )

    loaded = step._load_population_checkpoints()

    bridge_params = loaded[0]["params"]
    native_params = yaml.load(
        yaml.dump({"params": current.params}),
        Loader=yaml.FullLoader,
    )["params"]
    assert (
        list(bridge_params)
        == list(native_params)
        == [
            "algo_cfg.entropy_coef",
            "algo_cfg.gamma",
        ]
    )
    random.seed(1234)
    native_mutation = mutate(native_params, raw_config["mutation"], 1.0, 1.1, 2.0)
    random.seed(1234)
    bridge_mutation = mutate(bridge_params, raw_config["mutation"], 1.0, 1.1, 2.0)
    assert bridge_mutation == native_mutation


def test_observer_rejects_nonfinite_initial_mutable_value(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="must be finite"):
        _observer(monkeypatch, tmp_path, gamma=math.nan)


def test_observer_preserves_unclamped_shared_mutation_value(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    observer, _, _, _ = _observer(monkeypatch, tmp_path, gamma=0.5)
    assert observer.params["algo_cfg.gamma"] == 0.5


def test_observer_rejects_rank_dependent_fingerprint_at_startup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(PBT_RESTART_FILE_ENV, str(tmp_path / "restart.yaml"))
    observer = PbtObserver(
        config=_pbt_config(tmp_path),
        env=_FakeEnv(),
        algo=_FakeAlgo(),
        collector=SimpleNamespace(rollout_horizon=2, num_envs=2),
        dist_ctx=_MismatchedFingerprintContext(),
        experiment_name="policy-0",
        asset_state=AssetPinState(pins={}, lineage={}),
        resolved_config=_resolved_config(),
    )

    with pytest.raises(RuntimeError, match="fingerprint differs across ranks"):
        observer.start("unused")


@pytest.mark.parametrize(
    ("completed_episode_count", "values", "message"),
    [
        (2, [], "completed 2 episodes"),
        (1, [math.nan], "non-finite"),
    ],
)
def test_observer_rejects_missing_or_nonfinite_terminal_objectives(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    completed_episode_count: int,
    values: list[float],
    message: str,
) -> None:
    observer, _, algo, collector = _observer(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match=message):
        observer.after_rollout(
            RolloutInfo(
                update=0,
                training_env_steps=4,
                completed_episode_count=completed_episode_count,
                completed_episode_extras={"true_objective": values},
            )
        )


def test_objective_uses_one_rank_zero_num_envs_window_like_shared_pbt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(PBT_RESTART_FILE_ENV, str(tmp_path / "restart.yaml"))
    env = _FakeEnv()
    algo = _FakeAlgo()
    collector = SimpleNamespace(rollout_horizon=2, num_envs=2, episode_count=2)
    observer = PbtObserver(
        config=replace(_pbt_config(tmp_path), num_policies=4),
        env=env,
        algo=algo,
        collector=collector,
        dist_ctx=_TwoRankObjectiveContext(),
        experiment_name="policy-0",
        asset_state=AssetPinState(pins={}, lineage={}),
        resolved_config=_resolved_config(),
    )
    observer._pbt_clock_initialized = True
    observer.population_steps = observer.config.interval_steps
    observer.initial_population_steps = 0
    observer.experiment_start = 0.0
    observer.start("unused")

    result = observer.after_rollout(
        RolloutInfo(
            update=0,
            training_env_steps=8,
            completed_episode_count=2,
            completed_episode_extras={"true_objective": [0.1, 0.2]},
        )
    )
    assert result.action is StopAction.CONTINUE

    assert result.metrics["PBT/objective_samples"] == 2.0
    assert result.metrics["PBT/objective"] == pytest.approx(0.15)
    observer.close()


def test_foreign_population_fails_before_selection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    observer, _, algo, collector = _observer(
        monkeypatch,
        tmp_path,
        config=replace(_pbt_config(tmp_path), num_policies=4),
    )
    observer.start("unused")
    foreign = FilesystemPopulation(tmp_path, policy_idx=1)
    foreign.start()
    foreign.publish(
        replace(
            _snapshot(
                foreign,
                generation=1,
                objective=1.0,
                fingerprint=observer.config_fingerprint,
            ),
            population_id="another-population",
        ),
        {"weights": torch.tensor([1.0])},
        _METADATA,
    )

    with pytest.raises(RuntimeError, match="another population"):
        observer.after_rollout(
            RolloutInfo(
                update=0,
                training_env_steps=4,
                completed_episode_count=2,
                completed_episode_extras={"true_objective": [0.1, 0.2]},
            )
        )

    observer.close()
    foreign.close()


@pytest.mark.parametrize("num_policies", [3, 4])
def test_three_ready_policies_can_select(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, num_policies: int
) -> None:
    observer, _, algo, collector = _observer(
        monkeypatch,
        tmp_path,
        config=replace(_pbt_config(tmp_path), num_policies=num_policies),
    )
    observer.start("unused")
    result = observer.after_rollout(
        RolloutInfo(
            update=0,
            training_env_steps=4,
            completed_episode_count=2,
            completed_episode_extras={"true_objective": [0.1, 0.2]},
        )
    )
    assert result.action is StopAction.CONTINUE
    assert observer.generation == 1

    peers = []
    for policy_idx, objective in ((1, 1.0), (2, 0.8)):
        peer = FilesystemPopulation(tmp_path, policy_idx=policy_idx)
        peer.start()
        peer.publish(
            _snapshot(
                peer,
                generation=1,
                objective=objective,
                fingerprint=observer.config_fingerprint,
            ),
            {"weights": torch.tensor([objective])},
            _METADATA,
        )
        peers.append(peer)

    result = observer.after_rollout(
        RolloutInfo(
            update=1,
            training_env_steps=8,
            completed_episode_count=2,
            completed_episode_extras={"true_objective": [0.1, 0.2]},
        )
    )
    assert result.action is StopAction.STOP_WITHOUT_SAVE
    assert observer.generation == 2
    request = yaml.safe_load((tmp_path / "restart.yaml").read_text())
    observer.population.release_pin(Path(request["checkpoint"]))
    observer.close()
    for peer in peers:
        peer.close()


def test_shared_nine_of_sixteen_is_enough_to_select(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    observer, _, algo, collector = _observer(
        monkeypatch,
        tmp_path,
        config=replace(
            _pbt_config(tmp_path),
            num_policies=16,
            replace_fraction=0.4,
        ),
    )
    observer.start("unused")
    peers = []
    try:
        for policy_idx, objective in enumerate(
            (0.30, 0.009, 0.008, 0.007, 0.006, 0.005, 0.004, 0.003),
            start=1,
        ):
            peer = FilesystemPopulation(tmp_path, policy_idx=policy_idx)
            peer.start()
            peer.publish(
                _snapshot(
                    peer,
                    generation=1,
                    objective=objective,
                    fingerprint=observer.config_fingerprint,
                ),
                {"weights": torch.tensor([objective])},
                _METADATA,
            )
            peers.append(peer)

        result = observer.after_rollout(
            RolloutInfo(
                update=0,
                training_env_steps=4,
                completed_episode_count=2,
                completed_episode_extras={"true_objective": [0.001, 0.001]},
            )
        )
        assert result.action is StopAction.STOP_WITHOUT_SAVE

        assert result.metrics["PBT/population_available"] == 9.0
        assert observer.generation == 1
        request = yaml.safe_load((tmp_path / "restart.yaml").read_text())
        assert request["pbt_state"]["parent_policy_idx"] == 1
        observer.population.release_pin(Path(request["checkpoint"]))
    finally:
        observer.close()
        for peer in peers:
            peer.close()


def test_shared_missing_members_occupy_the_worst_rank_slots(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    observer, _, algo, collector = _observer(
        monkeypatch,
        tmp_path,
        config=replace(
            _pbt_config(tmp_path),
            num_policies=16,
            replace_fraction=0.4,
        ),
    )
    observer.start("unused")
    peers = []
    try:
        for policy_idx, objective in enumerate(
            (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00),
            start=1,
        ):
            peer = FilesystemPopulation(tmp_path, policy_idx=policy_idx)
            peer.start()
            peer.publish(
                _snapshot(
                    peer,
                    generation=1,
                    objective=objective,
                    fingerprint=observer.config_fingerprint,
                ),
                {"weights": torch.tensor([objective])},
                _METADATA,
            )
            peers.append(peer)

        result = observer.after_rollout(
            RolloutInfo(
                update=0,
                training_env_steps=4,
                completed_episode_count=2,
                completed_episode_extras={"true_objective": [0.25, 0.25]},
            )
        )
        assert result.action is StopAction.CONTINUE

        assert result.metrics["PBT/population_available"] == 9.0
        assert observer.generation == 1
        assert not (tmp_path / "restart.yaml").exists()
    finally:
        observer.close()
        for peer in peers:
            peer.close()


def test_shared_underpopulated_iteration_is_skipped_instead_of_retried(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    observer, _, algo, collector = _observer(
        monkeypatch,
        tmp_path,
        config=replace(_pbt_config(tmp_path), num_policies=4),
    )
    observer.start("unused")
    result = observer.after_rollout(
        RolloutInfo(
            update=0,
            training_env_steps=4,
            completed_episode_count=2,
            completed_episode_extras={"true_objective": [0.1, 0.2]},
        )
    )
    assert result.action is StopAction.CONTINUE

    assert observer.population_steps == 8
    assert observer.generation == 1
    assert observer.population.checkpoint_path(1).is_file()
    assert not observer.population.checkpoint_path(2).exists()
    observer.close()


def test_no_restart_boundary_is_durably_marked_processed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    observer, _, algo, collector = _observer(monkeypatch, tmp_path)
    observer.start("unused")
    peer = FilesystemPopulation(tmp_path, policy_idx=1)
    peer.start()
    peer.publish(
        _snapshot(
            peer,
            generation=1,
            objective=0.1,
            fingerprint=observer.config_fingerprint,
        ),
        {"weights": torch.tensor([0.1])},
        _METADATA,
    )
    result = observer.after_rollout(
        RolloutInfo(
            update=0,
            training_env_steps=4,
            completed_episode_count=2,
            completed_episode_extras={"true_objective": [0.8, 0.9]},
        )
    )
    assert result.action is StopAction.CONTINUE
    assert observer.generation == 1
    committed = observer.population.latest(0, 1)
    assert committed is not None
    assert committed.resume_generation == 1
    assert not (tmp_path / "restart.yaml").exists()

    observer.close()
    peer.close()


def test_no_restart_boundary_promotes_newer_periodic_recovery_before_ack(
    tmp_path: Path,
) -> None:
    population = FilesystemPopulation(tmp_path, policy_idx=0)
    population.start()
    population.publish(
        _snapshot(population, generation=1, objective=0.8),
        {"update": 1},
        _METADATA,
    )
    local_checkpoint = tmp_path / "local-newer.pth"
    torch.save({"update": 50}, local_checkpoint)
    population.publish_recovery(
        local_checkpoint,
        {
            "policy_idx": 0,
            "population_id": "test-population",
            "generation": 0,
            "population_steps": 100,
            "update": 50,
            "restart_serial": 0,
            "params": {"algo_cfg.gamma": 0.99},
            "experiment_name": "policy-0",
            "parent_policy_idx": None,
            "exploit_token": None,
            "config_fingerprint": "compatible",
            "wandb_run_id": None,
        },
    )

    population.mark_generation_processed(1)

    recovery = yaml.safe_load(population.recovery_metadata.read_text())
    boundary = yaml.safe_load((population.policy_dir / "000001.yaml").read_text())
    assert recovery["generation"] == 1
    assert recovery["population_steps"] == 100
    assert recovery["update"] == 50
    assert boundary["resume_generation"] == 1
    population.close()


def test_no_restart_boundary_does_not_promote_stale_recovery(tmp_path: Path) -> None:
    population = FilesystemPopulation(tmp_path, policy_idx=0)
    population.start()
    population.publish(
        _snapshot(population, generation=1, objective=0.8),
        {"update": 1},
        _METADATA,
    )
    stale_checkpoint = tmp_path / "local-stale.pth"
    torch.save({"update": 0}, stale_checkpoint)
    population.publish_recovery(
        stale_checkpoint,
        {
            "policy_idx": 0,
            "population_id": "test-population",
            "generation": 0,
            "population_steps": 0,
            "update": 0,
            "restart_serial": 0,
            "params": {"algo_cfg.gamma": 0.99},
            "experiment_name": "policy-0",
            "parent_policy_idx": None,
            "exploit_token": None,
            "config_fingerprint": "compatible",
            "wandb_run_id": None,
        },
    )

    population.mark_generation_processed(1)

    recovery = yaml.safe_load(population.recovery_metadata.read_text())
    boundary = yaml.safe_load((population.policy_dir / "000001.yaml").read_text())
    assert recovery["generation"] == 0
    assert boundary["resume_generation"] == 1
    population.close()


def test_no_restart_boundary_does_not_promote_recovery_from_old_restart_serial(
    tmp_path: Path,
) -> None:
    population = FilesystemPopulation(tmp_path, policy_idx=0)
    population.start()
    population.publish(
        _snapshot(
            population,
            generation=2,
            objective=0.8,
            population_steps=20,
            update=2,
            restart_serial=2,
        ),
        {"update": 2},
        _METADATA,
    )
    old_lineage_checkpoint = tmp_path / "old-lineage.pth"
    torch.save({"update": 50}, old_lineage_checkpoint)
    population.publish_recovery(
        old_lineage_checkpoint,
        {
            "policy_idx": 0,
            "population_id": "test-population",
            "restart_serial": 1,
            "generation": 8,
            "population_steps": 800,
            "update": 50,
            "params": {"algo_cfg.gamma": 0.99},
            "experiment_name": "policy-0",
            "parent_policy_idx": None,
            "exploit_token": None,
            "config_fingerprint": "compatible",
            "wandb_run_id": None,
        },
    )

    population.mark_generation_processed(2)

    recovery = yaml.safe_load(population.recovery_metadata.read_text())
    boundary = yaml.safe_load((population.policy_dir / "000002.yaml").read_text())
    assert recovery["generation"] == 8
    assert recovery["restart_serial"] == 1
    assert boundary["resume_generation"] == 2
    population.close()


def test_shared_self_mutation_pins_the_iteration_snapshot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    observer, _, algo, collector = _observer(
        monkeypatch,
        tmp_path,
        config=replace(_pbt_config(tmp_path), num_policies=4),
    )
    observer.start("unused")
    peers = []
    for policy_idx, objective in ((1, 0.94), (2, 0.93), (3, 0.92)):
        peer = FilesystemPopulation(tmp_path, policy_idx=policy_idx)
        peer.start()
        peer.publish(
            _snapshot(
                peer,
                generation=1,
                objective=objective,
                fingerprint=observer.config_fingerprint,
            ),
            {"weights": torch.tensor([objective])},
            _METADATA,
        )
        peers.append(peer)

    result = observer.after_rollout(
        RolloutInfo(
            update=0,
            training_env_steps=4,
            completed_episode_count=2,
            completed_episode_extras={"true_objective": [0.91, 0.91]},
        )
    )
    assert result.action is StopAction.STOP_WITHOUT_SAVE
    request = yaml.safe_load((tmp_path / "restart.yaml").read_text())
    assert request["pbt_state"]["parent_policy_idx"] == 0
    pinned = Path(request["checkpoint"])
    assert torch.load(pinned, weights_only=False)["weights"].item() == pytest.approx(3.0)

    observer.population.release_pin(pinned)
    observer.close()
    for peer in peers:
        peer.close()


def test_existing_boundary_retry_uses_live_objective_for_replacement(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    observer, _, algo, collector = _observer(
        monkeypatch,
        tmp_path,
        config=replace(_pbt_config(tmp_path), num_policies=4, replace_fraction=0.25),
    )
    observer.start("unused")
    observer.population.publish(
        _snapshot(
            observer.population,
            generation=1,
            objective=0.9,
            fingerprint=observer.config_fingerprint,
        ),
        {"weights": torch.tensor([0.9])},
        _METADATA,
    )

    peers = []
    for policy_idx, objective in ((1, 1.0), (2, 0.8), (3, 0.7)):
        peer = FilesystemPopulation(tmp_path, policy_idx=policy_idx)
        peer.start()
        peer.publish(
            _snapshot(
                peer,
                generation=1,
                objective=objective,
                fingerprint=observer.config_fingerprint,
            ),
            {"weights": torch.tensor([objective])},
            _METADATA,
        )
        peers.append(peer)

    result = observer.after_rollout(
        RolloutInfo(
            update=0,
            training_env_steps=4,
            completed_episode_count=2,
            completed_episode_extras={"true_objective": [0.1, 0.1]},
        )
    )
    assert result.action is StopAction.STOP_WITHOUT_SAVE

    assert result.metrics["PBT/objective"] == pytest.approx(0.1)
    request = yaml.safe_load((tmp_path / "restart.yaml").read_text())
    assert request["pbt_state"]["parent_policy_idx"] == 1
    observer.population.release_pin(Path(request["checkpoint"]))
    observer.close()
    for peer in peers:
        peer.close()


def test_checkpoint_manager_state_is_recipient_local_and_atomic(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    observer, _, _, _ = _observer(monkeypatch, tmp_path)
    observer.start("unused")
    state = {
        "version": 1,
        "best_score": {20: 0.7},
        "best_ema": {20: 0.6},
        "last_reward": 3.0,
        "last_periodic_update": 4,
    }
    observer.persist(state)

    assert observer.load() == state
    assert not list(observer.population.policy_dir.glob(".*checkpoint_manager_state*.tmp"))
    observer.close()


def test_periodic_checkpoint_is_mirrored_as_one_atomic_recovery_pair(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    observer, _, _, _ = _observer(monkeypatch, tmp_path, clock_ready=False)
    observer.start("unused")
    local_checkpoint = tmp_path / "local" / "last_policy.pth"
    local_checkpoint.parent.mkdir()
    torch.save({"weights": torch.tensor([1.0])}, local_checkpoint)

    observer.after_checkpoint(str(local_checkpoint), update=25)
    first = yaml.safe_load(observer.population.recovery_metadata.read_text())
    first_checkpoint = Path(first["checkpoint"])
    assert first["generation"] == 0
    assert first["population_steps"] == 0
    assert first["update"] == 25
    assert first_checkpoint.is_file()

    second_local_checkpoint = tmp_path / "local" / "last_policy_2.pth"
    torch.save({"weights": torch.tensor([2.0])}, second_local_checkpoint)
    observer.population_steps = 100
    observer.after_checkpoint(str(second_local_checkpoint), update=50)
    second = yaml.safe_load(observer.population.recovery_metadata.read_text())
    second_checkpoint = Path(second["checkpoint"])
    assert second["population_steps"] == 100
    assert second["update"] == 50
    assert torch.load(second_checkpoint, weights_only=False)["weights"].item() == 2.0
    assert second_checkpoint != first_checkpoint
    assert not first_checkpoint.exists()

    observer.close()


def test_failed_recovery_metadata_commit_removes_new_checkpoint_even_with_old_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    observer, _, _, _ = _observer(monkeypatch, tmp_path)
    observer.start("unused")
    local_dir = tmp_path / "local"
    local_dir.mkdir()
    first_local = local_dir / "first.pth"
    second_local = local_dir / "second.pth"
    torch.save({"weights": torch.tensor([1.0])}, first_local)
    torch.save({"weights": torch.tensor([2.0])}, second_local)
    observer.after_checkpoint(str(first_local), update=25)
    old_metadata = yaml.safe_load(observer.population.recovery_metadata.read_text())
    old_checkpoint = Path(old_metadata["checkpoint"])

    original_replace = os.replace

    def fail_new_metadata(source: Path, destination: Path) -> None:
        if Path(destination) == observer.population.recovery_metadata:
            raise OSError("injected recovery metadata failure")
        original_replace(source, destination)

    monkeypatch.setattr(os, "replace", fail_new_metadata)
    with pytest.raises(OSError, match="injected recovery metadata failure"):
        observer.after_checkpoint(str(second_local), update=50)

    assert yaml.safe_load(observer.population.recovery_metadata.read_text()) == old_metadata
    assert old_checkpoint.is_file()
    assert list(observer.population.recovery_dir.glob("recovery_*.pth")) == [old_checkpoint]
    assert not list(observer.population.recovery_dir.glob(".*.tmp"))
    observer.close()


def test_recovery_publication_fsyncs_checkpoint_directory_before_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    population = FilesystemPopulation(tmp_path, policy_idx=0)
    population.start()
    source = tmp_path / "local.pth"
    torch.save({"weights": torch.tensor([1.0])}, source)
    fsynced: list[Path] = []
    monkeypatch.setattr(population, "_fsync_directory", lambda path: fsynced.append(path))

    population.publish_recovery(
        source,
        {
            "policy_idx": 0,
            "population_id": "test-population",
            "generation": 0,
            "population_steps": 0,
            "update": 1,
            "params": {"algo_cfg.gamma": 0.99},
            "experiment_name": "policy-0",
            "parent_policy_idx": None,
            "exploit_token": None,
            "config_fingerprint": "compatible",
            "wandb_run_id": None,
        },
    )

    assert fsynced == [population.recovery_dir, population.policy_dir]
    population.close()


def test_population_start_prunes_unreferenced_recovery_files(tmp_path: Path) -> None:
    population = FilesystemPopulation(tmp_path, policy_idx=0)
    population.start()
    source = tmp_path / "local.pth"
    torch.save({"weights": torch.tensor([1.0])}, source)
    referenced = population.publish_recovery(
        source,
        {
            "policy_idx": 0,
            "population_id": "test-population",
            "generation": 0,
            "population_steps": 0,
            "update": 1,
            "params": {"algo_cfg.gamma": 0.99},
            "experiment_name": "policy-0",
            "parent_policy_idx": None,
            "exploit_token": None,
            "config_fingerprint": "compatible",
            "wandb_run_id": None,
        },
    )
    population.close()
    orphan = population.recovery_dir / "recovery_orphan.pth"
    partial = population.recovery_dir / ".partial.tmp"
    torch.save({"orphan": True}, orphan)
    partial.write_bytes(b"partial")

    reopened = FilesystemPopulation(tmp_path, policy_idx=0)
    reopened.start()
    assert referenced.is_file()
    assert not orphan.exists()
    assert not partial.exists()
    reopened.close()


@pytest.mark.parametrize("pin_fresh_state", [False, True])
def test_pin_post_rename_fsync_failure_removes_unpublished_pin(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    pin_fresh_state: bool,
) -> None:
    population = FilesystemPopulation(tmp_path, policy_idx=0)
    population.start()
    source = tmp_path / "source.pth"
    torch.save({"weights": torch.tensor([1.0])}, source)
    original_fsync_directory = population._fsync_directory

    def fail_pin_directory_fsync(path: Path) -> None:
        if Path(path) == population.pin_dir:
            raise OSError("injected pin directory fsync failure")
        original_fsync_directory(path)

    monkeypatch.setattr(population, "_fsync_directory", fail_pin_directory_fsync)
    with pytest.raises(OSError, match="pin directory fsync failure"):
        if pin_fresh_state:
            population.pin_state({"weights": torch.tensor([2.0])})
        else:
            population.pin(source)

    assert not list(population.pin_dir.iterdir())
    population.close()


def _readiness_clock_skew_worker(rank: int, workspace: Path, rank0_ready: bool) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{workspace / 'rendezvous'}",
        rank=rank,
        world_size=2,
        # Wall-clock budgets cover a throttled CI runner importing torch twice.
        timeout=timedelta(seconds=120),
    )
    try:
        with pytest.MonkeyPatch.context() as monkeypatch:
            clock = SimpleNamespace(time=lambda: 100.0)
            monkeypatch.setattr(pbt_population, "time", clock)
            observer, _, algo, collector = _observer(
                monkeypatch,
                workspace,
                config=replace(_pbt_config(workspace), num_policies=4),
            )
            observer.dist_ctx = DistributedContext(
                device="cpu", local_rank=rank, global_rank=rank, world_size=2
            )
            # Ranks straddle the 30-second guard without relying on scheduling.
            local_ready = rank0_ready if rank == 0 else not rank0_ready
            observer.experiment_start = 69.99 if local_ready else 70.01
            observer.start("unused")
            try:
                for update, expected_generation in enumerate((int(rank0_ready), 3)):
                    if update == 1:
                        clock.time = lambda: 100.02
                    result = observer.after_rollout(
                        RolloutInfo(
                            update=update,
                            training_env_steps=8 * (update + 1),
                            completed_episode_count=2,
                            completed_episode_extras={
                                "true_objective": [0.1, 0.2] if rank == 0 else [0.8, 0.9]
                            },
                        )
                    )
                    # The controller driver performs this reduction immediately
                    # after the hook; it must not overlap boundary broadcasts.
                    agreed_action = StopAction(observer.dist_ctx.max_int(int(result.action)))
                    assert agreed_action is StopAction.CONTINUE
                    assert observer.generation == expected_generation
                    assert observer.population_steps == 4 + 8 * (update + 1)
                    if expected_generation:
                        assert result.metrics["PBT/objective"] == pytest.approx(0.15)
                    else:
                        assert "PBT/objective" not in result.metrics
            finally:
                observer.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("rank0_ready", [False, True])
def test_boundary_readiness_follows_rank_zero_despite_clock_skew(
    tmp_path: Path, rank0_ready: bool
) -> None:
    context = mp.get_context("spawn")
    processes = [
        context.Process(target=_readiness_clock_skew_worker, args=(rank, tmp_path, rank0_ready))
        for rank in range(2)
    ]
    try:
        for process in processes:
            process.start()
        deadline = time.monotonic() + 180
        for process in processes:
            process.join(timeout=max(0.0, deadline - time.monotonic()))
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            if process.pid is not None:
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=5)

    exitcodes = [process.exitcode for process in processes]
    workspace = sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*"))
    assert exitcodes == [0, 0], f"worker exit codes {exitcodes}; workspace {workspace}"
    assert (tmp_path / "000" / "000001.yaml").exists() == rank0_ready
    assert (tmp_path / "000" / "000003.yaml").is_file()
    assert not (tmp_path / "restart.yaml").exists()


def test_population_clock_initializes_before_update_and_jumps_to_current_iteration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    observer, _, algo, collector = _observer(
        monkeypatch,
        tmp_path,
        config=replace(
            _pbt_config(tmp_path),
            num_policies=4,
            population_steps=20,
        ),
        clock_ready=False,
    )
    observer.experiment_start = 0.0
    observer.start("unused")
    peers = []
    for policy_idx, objective in ((1, 1.0), (2, 0.8)):
        peer = FilesystemPopulation(tmp_path, policy_idx=policy_idx)
        peer.start()
        peer.publish(
            _snapshot(
                peer,
                generation=1,
                objective=objective,
                fingerprint=observer.config_fingerprint,
            ),
            {"weights": torch.tensor([objective])},
            _METADATA,
        )
        peers.append(peer)

    result = observer.after_rollout(
        RolloutInfo(
            update=0,
            training_env_steps=4,
            completed_episode_count=2,
            completed_episode_extras={"true_objective": [0.1, 0.2]},
        )
    )
    assert result.action is StopAction.CONTINUE
    assert observer.generation == 5
    assert observer.population_steps == 24

    result = observer.after_rollout(
        RolloutInfo(
            update=1,
            training_env_steps=24,
            completed_episode_count=0,
            completed_episode_extras={"true_objective": []},
        )
    )
    assert result.action is StopAction.STOP_WITHOUT_SAVE
    assert observer.generation == 6
    assert observer.population.checkpoint_path(6).is_file()
    assert not observer.population.checkpoint_path(1).exists()
    request = yaml.safe_load((tmp_path / "restart.yaml").read_text())
    observer.population.release_pin(Path(request["checkpoint"]))
    observer.close()
    for peer in peers:
        peer.close()


def test_cold_recovery_retries_an_unprocessed_published_boundary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = replace(
        _pbt_config(tmp_path),
        generation=1,
        population_steps=8,
        start_after=0,
        exploit_token="recovery-boundary-2",
        training_update=2,
    )
    observer, _, algo, collector = _observer(
        monkeypatch,
        tmp_path,
        config=config,
        clock_ready=False,
    )
    seed = FilesystemPopulation(tmp_path, policy_idx=0)
    seed.start()
    seed.publish(
        _snapshot(
            seed,
            generation=2,
            objective=0.01,
            fingerprint=observer.config_fingerprint,
            population_steps=8,
            update=2,
        ),
        {"published_before_launcher_crash": True},
        _METADATA,
    )
    seed.close()

    observer.experiment_start = 0.0
    observer.start("unused")
    result = observer.after_rollout(
        RolloutInfo(
            update=2,
            training_env_steps=4,
            completed_episode_count=2,
            completed_episode_extras={"true_objective": [0.01, 0.01]},
        )
    )
    assert result.action is StopAction.CONTINUE

    # The authoritative resume_generation=1 must not be rounded up from
    # population_steps=8 before selection gets a chance to consume boundary 2.
    assert observer.generation == 2
    committed = observer.population.latest(0, 2)
    assert committed is not None
    assert committed.resume_generation == 2
    observer.close()


def test_periodic_checkpoint_retry_preserves_an_unprocessed_boundary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = replace(_pbt_config(tmp_path), start_after=0)
    observer, _, algo, collector = _observer(
        monkeypatch,
        tmp_path,
        config=config,
        clock_ready=False,
    )
    seed = FilesystemPopulation(tmp_path, policy_idx=0)
    seed.start()
    seed.publish(
        _snapshot(
            seed,
            generation=2,
            objective=0.01,
            fingerprint=observer.config_fingerprint,
            population_steps=8,
            update=2,
        ),
        {"published_before_child_crash": True},
        _METADATA,
    )
    seed.close()

    observer.restore_checkpoint_extra_state(
        {
            "env_state": {"adr_level": 0},
            "pbt": {
                "policy_idx": 0,
                "population_id": config.population_id,
                "config_fingerprint": observer.config_fingerprint,
                "generation": 1,
                "population_steps": 8,
                "parent_policy_idx": None,
                "exploit_token": None,
                "params": {"algo_cfg.gamma": 0.99},
            },
        }
    )
    observer.experiment_start = 0.0
    observer.start("unused")

    result = observer.after_rollout(
        RolloutInfo(
            update=2,
            training_env_steps=4,
            completed_episode_count=2,
            completed_episode_extras={"true_objective": [0.01, 0.01]},
        )
    )
    assert result.action is StopAction.CONTINUE

    assert observer.generation == 2
    committed = observer.population.latest(0, 2)
    assert committed is not None
    assert committed.resume_generation == 2
    observer.close()


def test_best_archive_filename_uses_generation_and_raw_population_frame(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    observer, _, algo, collector = _observer(
        monkeypatch,
        tmp_path,
        config=replace(_pbt_config(tmp_path), population_steps=20),
        clock_ready=False,
    )
    observer.experiment_start = 0.0
    observer.start("unused")

    result = observer.after_rollout(
        RolloutInfo(
            update=0,
            training_env_steps=4,
            completed_episode_count=2,
            completed_episode_extras={"true_objective": [0.1, 0.2]},
        )
    )
    assert result.action is StopAction.CONTINUE

    result = observer.after_rollout(
        RolloutInfo(
            update=1,
            training_env_steps=24,
            completed_episode_count=0,
            completed_episode_extras={"true_objective": []},
        )
    )
    assert result.action is StopAction.CONTINUE

    archived_models = list((tmp_path / "best0").glob("*.pth"))
    assert len(archived_models) == 1
    assert "_iter_0006_" in archived_models[0].name
    assert archived_models[0].name.endswith("_frame24.pth")
    observer.close()


def test_a_filesystem_oserror_is_retried_and_any_other_error_surfaces_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waits: list[float] = []
    monkeypatch.setattr(pbt_population.time, "sleep", waits.append)
    outcomes = iter([OSError(errno.ESTALE, "stale file handle"), 7])

    def flaky() -> int:
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    assert pbt_population._retry_filesystem_op(flaky) == 7
    assert waits == [1]

    waits.clear()
    calls = []

    def corrupt() -> None:
        calls.append(None)
        raise KeyError("true_objective")

    with pytest.raises(KeyError, match="true_objective"):
        pbt_population._retry_filesystem_op(corrupt)
    assert len(calls) == 1 and waits == []


def test_the_archived_objective_rereads_the_whole_file_on_a_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A retry after a failed read starts the file again, never mid-stream."""
    metadata = tmp_path / "best.yaml"
    metadata.write_text(yaml.safe_dump({"true_objective": 2.5}))
    monkeypatch.setattr(pbt_population.time, "sleep", lambda _: None)
    real_open = open
    failures = iter([True, False])

    def open_once_failing(path, *args, **kwargs):
        handle = real_open(path, *args, **kwargs)
        if next(failures):
            handle.read()
            handle.close()
            raise OSError(errno.EIO, "read failed")
        return handle

    monkeypatch.setattr("builtins.open", open_once_failing)
    assert (
        pbt_population._retry_filesystem_op(pbt_population._archived_objective, str(metadata))
        == 2.5
    )


def test_mutation_result_must_be_complete_and_finite(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    observer, _, _, _ = _observer(monkeypatch, tmp_path)
    donor = _snapshot(
        FilesystemPopulation(tmp_path, policy_idx=1),
        generation=1,
        objective=1.0,
        fingerprint=observer.config_fingerprint,
    )
    with pytest.raises(ValueError, match="must be finite"):
        observer._commit_restart_request(
            donor=donor,
            checkpoint=tmp_path / "donor.pth",
            new_params={"algo_cfg.gamma": math.nan},
        )


def test_mutation_result_is_not_post_clamped_after_shared_mutation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    observer, _, _, _ = _observer(monkeypatch, tmp_path)
    donor = _snapshot(
        FilesystemPopulation(tmp_path, policy_idx=1),
        generation=1,
        objective=1.0,
        fingerprint=observer.config_fingerprint,
    )
    observer._commit_restart_request(
        donor=donor,
        checkpoint=tmp_path / "donor.pth",
        new_params={"algo_cfg.gamma": -10.0},
    )
    request = yaml.safe_load((tmp_path / "restart.yaml").read_text())
    assert request["new_params"]["algo_cfg.gamma"] == -10.0


def test_restart_request_restores_stale_donor_clock_with_monotonic_serial(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    observer, _, _, _ = _observer(
        monkeypatch,
        tmp_path,
        config=replace(
            _pbt_config(tmp_path),
            generation=8,
            population_steps=800,
            restart_serial=5,
            training_update=80,
            exploit_token="recipient-lineage-5",
        ),
    )
    donor = _snapshot(
        FilesystemPopulation(tmp_path, policy_idx=1),
        generation=3,
        objective=1.0,
        fingerprint=observer.config_fingerprint,
        population_steps=320,
        update=32,
        restart_serial=2,
    )

    observer._commit_restart_request(
        donor=donor,
        checkpoint=tmp_path / "donor.pth",
        new_params={"algo_cfg.gamma": 0.98},
    )

    request = yaml.safe_load((tmp_path / "restart.yaml").read_text())
    assert request["pbt_state"] == {
        "restart_serial": 6,
        "generation": 3,
        "population_steps": 320,
        "parent_policy_idx": 1,
        "exploit_token": request["pbt_state"]["exploit_token"],
        "training_update": 32,
    }


def test_restart_request_post_rename_fsync_failure_preserves_checkpoint_pin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    observer, _, algo, collector = _observer(
        monkeypatch,
        tmp_path,
        config=replace(_pbt_config(tmp_path), num_policies=4),
    )
    observer.start("unused")
    peers = []
    for policy_idx, objective in ((1, 1.0), (2, 0.8)):
        peer = FilesystemPopulation(tmp_path, policy_idx=policy_idx)
        peer.start()
        peer.publish(
            _snapshot(
                peer,
                generation=1,
                objective=objective,
                fingerprint=observer.config_fingerprint,
            ),
            {"weights": torch.tensor([objective])},
            _METADATA,
        )
        peers.append(peer)

    restart_parent = observer.restart_file.parent
    original_fsync_directory = observer.population._fsync_directory

    def fail_restart_directory_fsync(path: Path) -> None:
        if Path(path) == restart_parent:
            raise OSError("injected restart directory fsync failure")
        original_fsync_directory(path)

    monkeypatch.setattr(
        observer.population,
        "_fsync_directory",
        fail_restart_directory_fsync,
    )
    with pytest.raises(RuntimeError, match="restart directory fsync failure"):
        observer.after_rollout(
            RolloutInfo(
                update=0,
                training_env_steps=4,
                completed_episode_count=2,
                completed_episode_extras={"true_objective": [0.1, 0.2]},
            )
        )

    request = yaml.safe_load(observer.restart_file.read_text())
    pinned = Path(request["checkpoint"])
    assert pinned.is_file()
    observer.population.release_pin(pinned)
    observer.close()
    for peer in peers:
        peer.close()


def test_post_pin_summary_failure_propagates_and_releases_unused_pin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    observer, _, algo, collector = _observer(
        monkeypatch,
        tmp_path,
        config=replace(_pbt_config(tmp_path), num_policies=4),
    )
    observer.start("unused")
    peers = []
    for policy_idx, objective in ((1, 1.0), (2, 0.8)):
        peer = FilesystemPopulation(tmp_path, policy_idx=policy_idx)
        peer.start()
        peer.publish(
            _snapshot(
                peer,
                generation=1,
                objective=objective,
                fingerprint=observer.config_fingerprint,
            ),
            {"weights": torch.tensor([objective])},
            _METADATA,
        )
        peers.append(peer)

    original_summaries = _PbtStep._pbt_summaries
    call_count = 0

    def fail_second_summary(
        self: _PbtStep,
        params: dict[str, float | int],
        best_objective: float,
    ) -> None:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise RuntimeError("injected post-pin summary failure")
        original_summaries(self, params, best_objective)

    monkeypatch.setattr(_PbtStep, "_pbt_summaries", fail_second_summary)
    with pytest.raises(RuntimeError, match="injected post-pin summary failure"):
        observer.after_rollout(
            RolloutInfo(
                update=0,
                training_env_steps=4,
                completed_episode_count=2,
                completed_episode_extras={"true_objective": [0.1, 0.2]},
            )
        )

    assert call_count == 2
    assert not (tmp_path / "restart.yaml").exists()
    assert not list(observer.population.pin_dir.glob("restart_*.pth"))
    observer.close()
    for peer in peers:
        peer.close()


def test_shared_noise_level_population_does_not_restart_or_mutate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    observer, _, algo, collector = _observer(
        monkeypatch,
        tmp_path,
        config=replace(_pbt_config(tmp_path), num_policies=5, replace_fraction=0.4),
    )
    observer.start("unused")
    peers = []
    for policy_idx, objective in enumerate((0.0009, 0.0007, 0.0006, 0.0008), start=1):
        peer = FilesystemPopulation(tmp_path, policy_idx=policy_idx)
        peer.start()
        peer.publish(
            _snapshot(
                peer,
                generation=1,
                objective=objective,
                fingerprint=observer.config_fingerprint,
            ),
            {"weights": torch.tensor([objective])},
            _METADATA,
        )
        peers.append(peer)

    result = observer.after_rollout(
        RolloutInfo(
            update=0,
            training_env_steps=4,
            completed_episode_count=2,
            completed_episode_extras={"true_objective": [0.0001, 0.0001]},
        )
    )
    assert result.action is StopAction.CONTINUE
    assert result.metrics["PBT/bootstrap_gate_open"] == 0.0
    assert observer.generation == 1
    assert not (tmp_path / "restart.yaml").exists()
    observer.close()
    for peer in peers:
        peer.close()


def test_shared_equal_objectives_favor_the_higher_policy_index(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    observer, _, algo, collector = _observer(
        monkeypatch,
        tmp_path,
        config=replace(_pbt_config(tmp_path), num_policies=4, replace_fraction=0.25),
    )
    observer.start("unused")
    peers = []
    for policy_idx, objective in ((1, 0.5), (2, 1.0), (3, 1.0)):
        peer = FilesystemPopulation(tmp_path, policy_idx=policy_idx)
        peer.start()
        peer.publish(
            _snapshot(
                peer,
                generation=1,
                objective=objective,
                fingerprint=observer.config_fingerprint,
            ),
            {"weights": torch.tensor([objective])},
            _METADATA,
        )
        peers.append(peer)

    result = observer.after_rollout(
        RolloutInfo(
            update=0,
            training_env_steps=4,
            completed_episode_count=2,
            completed_episode_extras={"true_objective": [0.1, 0.1]},
        )
    )
    assert result.action is StopAction.STOP_WITHOUT_SAVE
    request = yaml.safe_load((tmp_path / "restart.yaml").read_text())
    assert request["pbt_state"]["parent_policy_idx"] == 3
    observer.population.release_pin(Path(request["checkpoint"]))
    observer.close()
    for peer in peers:
        peer.close()


@pytest.mark.parametrize(
    ("mutation_path", "role"),
    [
        ("algo_cfg.optimizer.lr", "policy"),
        ("critic.optimizer.lr", "critic"),
        ("algo_cfg.exploration.optimizer.lr", "exploration"),
    ],
)
@pytest.mark.parametrize(
    ("checkpoint_lr", "changed"),
    [(0.001, True), (0.002, False)],
)
def test_exploit_reapplies_only_an_lr_that_changed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    checkpoint_lr: float,
    changed: bool,
    mutation_path: str,
    role: str,
) -> None:
    raw_config = _pbt_config_dict(tmp_path)
    raw_config.update(
        {
            "exploit_token": "recipient-token",
            "training_update": 11,
            "mutation": {mutation_path: "mutate_float"},
        }
    )
    monkeypatch.setenv(PBT_RESTART_FILE_ENV, str(tmp_path / "restart.yaml"))
    env = _FakeEnv()
    algo = _FakeAlgo()
    collector = SimpleNamespace(rollout_horizon=2, num_envs=2, episode_count=2)
    resolved = {"algorithm": "ppo", "task": "task", "algo_cfg": {}}
    target = resolved
    for key in mutation_path.split(".")[:-1]:
        target = target.setdefault(key, {})
    target["lr"] = 0.002
    observer = PbtObserver(
        config=PbtConfig.from_dict(raw_config),
        env=env,
        algo=algo,
        collector=collector,
        dist_ctx=_FakeDistributedContext(),
        experiment_name="policy-0",
        asset_state=AssetPinState(pins={}, lineage={}),
        resolved_config=resolved,
    )

    observer.restore_checkpoint_extra_state(
        {
            "env_state": {"adr_level": 30},
            "pbt": {
                "policy_idx": 1,
                "population_id": observer.config.population_id,
                "config_fingerprint": observer.config_fingerprint,
                "generation": 1,
                "population_steps": 100,
                "parent_policy_idx": None,
                "exploit_token": "donor-token",
                "params": {mutation_path: checkpoint_lr},
            },
        }
    )

    assert algo.reapplied_lr_roles == ([{role}] if changed else [])
    assert observer.resume_update(3) == 11


def test_observer_publishes_full_state_and_requests_donor_restart(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    restart_file = tmp_path / "restart.yaml"
    monkeypatch.setenv(PBT_RESTART_FILE_ENV, str(restart_file))
    resolved = {
        "algorithm": "ppo",
        "task": "task",
        "policy": {"hidden_dims": [64]},
        "algo_cfg": {"gamma": 0.99},
        "critic": None,
        "obs_groups": {"obs": ["x"]},
    }
    env = _FakeEnv()
    algo = _FakeAlgo()
    collector = SimpleNamespace(rollout_horizon=2, num_envs=2, episode_count=2)
    dist_ctx = _FakeDistributedContext()
    config = replace(
        _pbt_config(tmp_path),
        num_policies=4,
        replace_fraction=0.25,
    )
    observer = PbtObserver(
        config=config,
        env=env,
        algo=algo,
        collector=collector,
        dist_ctx=dist_ctx,
        experiment_name="recipient-policy-0",
        asset_state=AssetPinState(pins={}, lineage={}),
        resolved_config=resolved,
    )
    observer._pbt_clock_initialized = True
    observer.initial_population_steps = 0
    observer.population_steps = observer.config.interval_steps
    observer.experiment_start = 0.0
    observer.start("unused")

    donor = FilesystemPopulation(tmp_path, policy_idx=1)
    donor.start()
    donor.publish(
        _snapshot(
            donor,
            generation=1,
            objective=1.0,
            fingerprint=observer.config_fingerprint,
            restart_serial=1,
        ),
        {"weights": torch.tensor([9.0]), "update": 7},
        _METADATA,
    )
    peer = FilesystemPopulation(tmp_path, policy_idx=2)
    peer.start()
    peer.publish(
        _snapshot(
            peer,
            generation=1,
            objective=0.8,
            fingerprint=observer.config_fingerprint,
        ),
        {"weights": torch.tensor([8.0]), "update": 7},
        _METADATA,
    )

    result = observer.after_rollout(
        RolloutInfo(
            update=0,
            training_env_steps=4,
            completed_episode_count=2,
            completed_episode_extras={"true_objective": [0.1, 0.2]},
        )
    )

    assert result.action is StopAction.STOP_WITHOUT_SAVE
    assert result.metrics["PBT/objective"] == pytest.approx(0.15)
    request = yaml.safe_load(restart_file.read_text())
    assert set(request) == {"new_params", "checkpoint", "experiment_name", "pbt_state"}
    assert request["pbt_state"] == {
        "restart_serial": 1,
        "generation": 1,
        "population_steps": 4,
        "parent_policy_idx": 1,
        "exploit_token": request["pbt_state"]["exploit_token"],
        "training_update": 1,
    }
    assert request["pbt_state"]["exploit_token"]
    assert request["new_params"] == {"algo_cfg.gamma": 0.99}
    pinned = Path(request["checkpoint"])
    assert pinned.is_file()
    assert torch.load(pinned, weights_only=False)["weights"].item() == 9.0
    best_models = list((tmp_path / "best0").glob("*.pth"))
    best_metadata = list((tmp_path / "best0").glob("*.yaml"))
    assert len(best_models) == len(best_metadata) == 1
    assert os.path.samefile(best_models[0], donor.checkpoint_path(1, 1))

    own_checkpoint = FilesystemPopulation(tmp_path, 0).checkpoint_path(1)
    own_state = torch.load(own_checkpoint, weights_only=False)
    assert own_state["weights"].item() == 3.0
    assert own_state["extra_state"]["env_state"] == {"adr_level": 20}

    replacement_observer = PbtObserver(
        config=replace(
            config,
            generation=1,
            population_steps=4,
            parent_policy_idx=1,
            exploit_token=request["pbt_state"]["exploit_token"],
            restart_serial=1,
            training_update=1,
        ),
        env=env,
        algo=algo,
        collector=collector,
        dist_ctx=dist_ctx,
        experiment_name="recipient-policy-0",
        asset_state=AssetPinState(pins={}, lineage={}),
        resolved_config=resolved,
    )
    replacement_observer.restore_checkpoint_extra_state(
        {
            "env_state": {"adr_level": 35},
            "pbt": {
                "policy_idx": 1,
                "population_id": replacement_observer.config.population_id,
                "config_fingerprint": replacement_observer.config_fingerprint,
                "generation": 99,
                "population_steps": 99,
                "parent_policy_idx": None,
                "exploit_token": None,
                "params": {"algo_cfg.gamma": 0.99},
            },
        }
    )
    assert env.adr_state == {"adr_level": 35}
    assert replacement_observer.generation == 1
    assert replacement_observer.population_steps == 4
    assert algo.reapplied_lr_roles == []
    assert replacement_observer.resume_update(7) == 1

    replacement_observer.restore_checkpoint_extra_state(
        {
            "env_state": {"adr_level": 36},
            "pbt": {
                "policy_idx": 0,
                "population_id": replacement_observer.config.population_id,
                "config_fingerprint": replacement_observer.config_fingerprint,
                "generation": 1,
                "population_steps": 5,
                "parent_policy_idx": 1,
                "exploit_token": request["pbt_state"]["exploit_token"],
                "params": {"algo_cfg.gamma": 0.99},
            },
        }
    )
    assert algo.reapplied_lr_roles == []
    assert replacement_observer.resume_update(5) == 5
    # The launcher's retry base still points here. Keep the bounded active pin
    # until a later exploit atomically replaces it, so an immediate crash can
    # resume the donor rather than reverting to a pre-exploit checkpoint.
    assert pinned.exists()
    observer.population.release_pin(pinned)
    observer.close()
    donor.close()
    peer.close()


def test_restore_keeps_restart_lineage_when_self_snapshot_generation_is_equal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv(PBT_RESTART_FILE_ENV, str(tmp_path / "restart.yaml"))
    config = replace(
        _pbt_config(tmp_path),
        generation=3,
        population_steps=100,
        parent_policy_idx=0,
    )
    env = _FakeEnv()
    algo = _FakeAlgo()
    collector = SimpleNamespace(rollout_horizon=2, num_envs=2, episode_count=0)
    observer = PbtObserver(
        config=config,
        env=env,
        algo=algo,
        collector=collector,
        dist_ctx=_FakeDistributedContext(),
        experiment_name="policy-0",
        asset_state=AssetPinState(pins={}, lineage={}),
        resolved_config={
            "algorithm": "ppo",
            "task": "task",
            "algo_cfg": {"gamma": 0.99},
            "pbt": {"num_policies": config.num_policies},
        },
    )

    observer.restore_checkpoint_extra_state(
        {
            "env_state": {"adr_level": 30},
            "pbt": {
                "policy_idx": 0,
                "population_id": observer.config.population_id,
                "config_fingerprint": observer.config_fingerprint,
                "generation": 3,
                "population_steps": 90,
                "parent_policy_idx": 1,
            },
        }
    )

    assert observer.generation == 3
    assert observer.population_steps == 100
    assert observer.parent_policy_idx == 0


def test_pbt_rejects_evaluation_early_stop_before_creating_population(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="evaluation.early_stop"):
        make_pbt_observer(
            pbt_config=_pbt_config_dict(tmp_path),
            env=_FakeEnv(),
            algo=_FakeAlgo(),
            collector=SimpleNamespace(rollout_horizon=2, num_envs=2, episode_count=2),
            dist_ctx=_FakeDistributedContext(),
            experiment_name="policy-0",
            asset_state=AssetPinState(pins={}, lineage={}),
            resolved_config={
                **_resolved_config(),
                "evaluation": {"enabled": True, "early_stop": {"patience": 3}},
            },
        )
    assert list(tmp_path.iterdir()) == []
