"""Filesystem-backed Population-Based Training for synchronous dex-rl runs."""

from __future__ import annotations

import copy
import errno
import fcntl
import hashlib
import math
import os
import random
import re
import shutil
import time
import uuid
from collections import deque
from collections.abc import Callable, Collection
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar

import numpy as np
import torch
import yaml
from dex_rl.utils.checkpoint import build_checkpoint_state
from dex_rl.utils.training_control import (
    ControlResult,
    RolloutInfo,
    StopAction,
    TrainingController,
)

from dextrah.deployment.checkpoint_metadata import CheckpointMetadata, sidecar_path
from dextrah.program.obs_layout import observation_catalog
from dextrah.training.dex_rl_artifacts import checkpoint_metadata_for_env
from dextrah.training.launch import MIN_PBT_POLICIES, PBT_RESTART_FILE_ENV
from dextrah.training.pbt.mutation import get_mutation_func, mutate

if TYPE_CHECKING:
    from dex_rl.core.algorithm import Algorithm
    from dex_rl.core.collector import Collector
    from dex_rl.utils.distributed import DistributedContext

    from dextrah.training.asset_pins import AssetPinState


_UNINITIALIZED_OBJECTIVE = float(-1e9)
"""The objective of a policy with no snapshot yet: below every published objective."""

# Every file of one best-policy archive starts with the archive's name, which
# ends in '_frame<frame>'; the greedy digits keep frame1 apart from frame12.
_BEST_ARCHIVE_NAME = re.compile(r".*_frame\d+")


def _flatten_params(
    params: dict[str, Any], prefix: str = "", separator: str = "."
) -> dict[str, Any]:
    """A nested config's leaves keyed by their dotted path."""
    flat: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, dict):
            flat.update(_flatten_params(value, f"{prefix}{key}{separator}", separator))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def _filter_params(params: dict[str, Any], params_to_mutate: Collection[str]) -> dict[str, Any]:
    """The parameters PBT mutates, a numeric string such as ``"1e-4"`` (which YAML
    leaves a string) read as a float."""
    filtered: dict[str, Any] = {}
    for key, value in params.items():
        if key in params_to_mutate:
            if isinstance(value, str):
                try:
                    value = float(value)
                except ValueError:
                    pass
            filtered[key] = value
    return filtered


_P = ParamSpec("_P")
_T = TypeVar("_T")


def _retry_filesystem_op(func: Callable[_P, _T], *args: _P.args, **kwargs: _P.kwargs) -> _T:
    """Call ``func``, retrying the spurious OSErrors of a network filesystem: five
    attempts, waiting 1, 2, 4, 8 and 16 seconds after each failure. Any other error is
    the caller's and surfaces at once."""
    num_attempts = 5
    for attempt in range(num_attempts):
        try:
            return func(*args, **kwargs)
        except OSError as exc:
            last_error = exc
            wait_sec = 2**attempt
            print(f"Exception {exc} when trying to execute {func}; retrying in {wait_sec}s...")
            time.sleep(wait_sec)
    last_error.add_note(f"{func} failed {num_attempts} times; giving up")
    raise last_error


def _archived_objective(metadata_path: str) -> float:
    """The ``true_objective`` an archived best's metadata records. It opens the file itself so
    that ``_retry_filesystem_op`` rereads it whole on each attempt: a retry on a stream a failed
    attempt had read from would load the rest of it."""
    with open(metadata_path, encoding="utf-8") as fobj:
        return yaml.safe_load(fobj)["true_objective"]


_LR_ROLE_BY_MUTATION_PATH = {
    "algo_cfg.optimizer.lr": "policy",
    "critic.optimizer.lr": "critic",
    "algo_cfg.exploration.optimizer.lr": "exploration",
}
_SUPPORTED_MUTATION_PATHS = {
    "algo_cfg.optimizer.lr",
    "algo_cfg.max_grad_norm",
    "algo_cfg.entropy_coef",
    "algo_cfg.value_coef",
    "algo_cfg.bounds_loss_coef",
    "algo_cfg.lr_scheduler.kl_threshold",
    "algo_cfg.clip_eps",
    "algo_cfg.num_epochs",
    "algo_cfg.gamma",
    "algo_cfg.lam",
    "critic.optimizer.lr",
    "algo_cfg.exploration.optimizer.lr",
}

_INTEGER_PARAM_PATHS = {"algo_cfg.num_epochs"}

# The generation and restart serial leading a population model or sidecar name.
_POPULATION_ARTIFACT_PREFIX = re.compile(r"(\d+)(?:\.r(\d+))?")


def _population_checkpoint_path(
    policy_dir: Path,
    generation: int,
    restart_serial: int,
) -> Path:
    """Return the immutable model path for one recipient lineage boundary."""
    stem = f"{generation:06d}"
    if restart_serial == 0:
        # The initial lineage has no restart suffix.
        return policy_dir / f"{stem}.pth"
    return policy_dir / f"{stem}.r{restart_serial:06d}.pth"


def _population_metadata_path(policy_dir: Path, generation: int) -> Path:
    """Return a generation's numeric metadata file, the snapshot's commit marker."""
    return policy_dir / f"{generation:06d}.yaml"


def _sidecar(checkpoint: Path) -> Path:
    """Return the checkpoint-metadata sidecar paired with a population model."""
    return Path(sidecar_path(str(checkpoint)))


class _RestartRequestPublicationError(RuntimeError):
    """Report whether the restart request became visible before publication failed."""

    def __init__(self, message: str, *, renamed: bool) -> None:
        super().__init__(message)
        self.renamed = renamed


def _required(config: dict[str, Any], key: str) -> Any:
    if key not in config:
        raise ValueError(f"pbt.enabled=true requires pbt.{key}")
    value = config[key]
    if isinstance(value, str) and value.strip() == "???":
        raise ValueError(f"pbt.enabled=true requires pbt.{key}; '???' is unresolved")
    return value


@dataclass(frozen=True)
class PbtConfig:
    """Validated filesystem-PBT configuration."""

    policy_idx: int
    num_policies: int
    population_id: str
    workspace: Path
    objective_key: str
    start_after: int
    interval_steps: int
    min_best_objective: float
    replace_fraction: float
    replace_threshold_frac_std: float
    replace_threshold_frac_absolute: float
    mutation_rate: float
    change_min: float
    change_max: float
    mutation: dict[str, str]
    generation: int = 0
    population_steps: int = 0
    parent_policy_idx: int | None = None
    exploit_token: str | None = None
    training_update: int | None = None
    restart_serial: int = 0

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> PbtConfig:
        """Build and validate an enabled filesystem-PBT configuration."""
        if not bool(config.get("enabled", False)):
            raise ValueError("PbtConfig requires pbt.enabled=true")
        backend = str(_required(config, "backend"))
        if backend != "filesystem":
            raise ValueError(f"PBT only supports backend='filesystem', got {backend!r}")

        workspace_text = str(_required(config, "workspace")).strip()
        if not workspace_text:
            raise ValueError("pbt.workspace must not be empty")
        workspace = Path(workspace_text).expanduser()
        if not workspace.is_absolute():
            raise ValueError(
                f"pbt.workspace must be an absolute shared path, got {workspace_text!r}"
            )
        raw_mutation = _required(config, "mutation")
        if not isinstance(raw_mutation, dict):
            raise TypeError(f"pbt.mutation must be a mapping, got {type(raw_mutation).__name__}")
        mutation = dict(raw_mutation)
        for path, function_name in mutation.items():
            if not isinstance(path, str) or not path:
                raise ValueError(f"pbt.mutation paths must be non-empty strings, got {path!r}")
            if not isinstance(function_name, str):
                raise TypeError(
                    f"pbt.mutation[{path!r}] must name a function, got "
                    f"{type(function_name).__name__}"
                )
            get_mutation_func(function_name)
        unsupported_paths = set(mutation) - _SUPPORTED_MUTATION_PATHS
        if unsupported_paths:
            raise ValueError(
                f"PBT does not support these mutation paths: {sorted(unsupported_paths)}"
            )

        result = cls(
            policy_idx=int(_required(config, "policy_idx")),
            num_policies=int(_required(config, "num_policies")),
            population_id=str(_required(config, "population_id")).strip(),
            workspace=workspace,
            objective_key=str(_required(config, "objective_key")),
            start_after=int(_required(config, "start_after")),
            interval_steps=int(_required(config, "interval_steps")),
            min_best_objective=float(_required(config, "min_best_objective")),
            replace_fraction=float(_required(config, "replace_fraction")),
            replace_threshold_frac_std=float(_required(config, "replace_threshold_frac_std")),
            replace_threshold_frac_absolute=float(
                _required(config, "replace_threshold_frac_absolute")
            ),
            mutation_rate=float(_required(config, "mutation_rate")),
            change_min=float(_required(config, "change_min")),
            change_max=float(_required(config, "change_max")),
            mutation=mutation,
            generation=int(config.get("generation", 0)),
            population_steps=int(config.get("population_steps", 0)),
            parent_policy_idx=(
                None
                if config.get("parent_policy_idx") is None
                else int(config["parent_policy_idx"])
            ),
            exploit_token=(
                None
                if config.get("exploit_token") is None
                else str(config["exploit_token"]).strip()
            ),
            training_update=(
                None if config.get("training_update") is None else int(config["training_update"])
            ),
            restart_serial=int(config.get("restart_serial", 0)),
        )
        result._validate()
        return result

    def _validate(self) -> None:
        if self.num_policies < MIN_PBT_POLICIES:
            raise ValueError(
                f"pbt.num_policies must be >= {MIN_PBT_POLICIES}, got {self.num_policies}"
            )
        if not 0 <= self.policy_idx < self.num_policies:
            raise ValueError(
                f"pbt.policy_idx={self.policy_idx} is outside [0, {self.num_policies})"
            )
        if not self.population_id:
            raise ValueError("pbt.population_id must not be empty")
        if not self.objective_key:
            raise ValueError("pbt.objective_key must not be empty")
        if self.start_after < 0:
            raise ValueError(f"pbt.start_after must be >= 0, got {self.start_after}")
        if self.interval_steps <= 0:
            raise ValueError(f"pbt.interval_steps must be positive, got {self.interval_steps}")
        if not math.isfinite(self.min_best_objective) or self.min_best_objective < 0.0:
            raise ValueError(
                "pbt.min_best_objective must be finite and non-negative, got "
                f"{self.min_best_objective}"
            )
        if not 0.0 < self.replace_fraction <= 0.5:
            raise ValueError(
                f"pbt.replace_fraction must be in (0, 0.5], got {self.replace_fraction}"
            )
        if not math.isfinite(self.replace_threshold_frac_std):
            raise ValueError("pbt.replace_threshold_frac_std must be finite")
        if self.replace_threshold_frac_std < 0.0:
            raise ValueError("pbt.replace_threshold_frac_std must be >= 0")
        if not math.isfinite(self.replace_threshold_frac_absolute):
            raise ValueError("pbt.replace_threshold_frac_absolute must be finite")
        if self.replace_threshold_frac_absolute < 0.0:
            raise ValueError("pbt.replace_threshold_frac_absolute must be >= 0")
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError(f"pbt.mutation_rate must be in [0, 1], got {self.mutation_rate}")
        if not math.isfinite(self.change_min) or not math.isfinite(self.change_max):
            raise ValueError("pbt.change_min and pbt.change_max must be finite")
        if not 1.0 <= self.change_min <= self.change_max:
            raise ValueError(
                "pbt change bounds must satisfy 1 <= change_min <= change_max, got "
                f"{self.change_min} and {self.change_max}"
            )
        if not self.mutation:
            raise ValueError("pbt.mutation must declare at least one mutable parameter")
        if self.generation < 0 or self.population_steps < 0:
            raise ValueError("pbt generation and population_steps must be non-negative")
        if self.exploit_token == "":
            raise ValueError("pbt.exploit_token must be null or a non-empty string")
        if self.training_update is not None and self.training_update < 0:
            raise ValueError("pbt.training_update must be non-negative")
        if self.restart_serial < 0:
            raise ValueError("pbt.restart_serial must be non-negative")
        if (self.exploit_token is None) != (self.training_update is None):
            raise ValueError(
                "pbt.exploit_token and pbt.training_update must either both be set or both be null"
            )


@dataclass(frozen=True)
class PopulationSnapshot:
    """One committed population snapshot and its selection metadata."""

    policy_idx: int
    population_id: str
    generation: int
    resume_generation: int
    population_steps: int
    update: int
    objective: float
    params: dict[str, float | int]
    checkpoint: Path
    experiment_name: str
    parent_policy_idx: int | None
    config_fingerprint: str
    wandb_run_id: str | None = None
    restart_serial: int = 0

    @classmethod
    def from_dict(cls, metadata: dict[str, Any]) -> PopulationSnapshot:
        """Validate deserialized snapshot metadata."""
        required = (
            "policy_idx",
            "population_id",
            "generation",
            "resume_generation",
            "population_steps",
            "update",
            "objective",
            "params",
            "checkpoint",
            "experiment_name",
            "config_fingerprint",
            "restart_serial",
        )
        missing = [key for key in required if key not in metadata]
        if missing:
            raise ValueError(f"PBT snapshot metadata is missing {missing}")
        params = _validated_numeric_params(metadata["params"], context="PBT snapshot params")
        snapshot = cls(
            policy_idx=int(metadata["policy_idx"]),
            population_id=str(metadata["population_id"]),
            generation=int(metadata["generation"]),
            resume_generation=int(metadata["resume_generation"]),
            population_steps=int(metadata["population_steps"]),
            update=int(metadata["update"]),
            objective=float(metadata["objective"]),
            params=params,
            checkpoint=Path(str(metadata["checkpoint"])),
            experiment_name=str(metadata["experiment_name"]),
            parent_policy_idx=(
                None
                if metadata.get("parent_policy_idx") is None
                else int(metadata["parent_policy_idx"])
            ),
            config_fingerprint=str(metadata["config_fingerprint"]),
            wandb_run_id=(
                None if metadata.get("wandb_run_id") is None else str(metadata["wandb_run_id"])
            ),
            restart_serial=int(metadata["restart_serial"]),
        )
        if snapshot.policy_idx < 0:
            raise ValueError(f"PBT snapshot policy_idx must be non-negative: {snapshot.policy_idx}")
        if not snapshot.population_id:
            raise ValueError("PBT snapshot population_id must not be empty")
        for name, value in (
            ("generation", snapshot.generation),
            ("resume_generation", snapshot.resume_generation),
            ("population_steps", snapshot.population_steps),
            ("update", snapshot.update),
            ("restart_serial", snapshot.restart_serial),
        ):
            if value < 0:
                raise ValueError(f"PBT snapshot {name} must be non-negative: {value}")
        if snapshot.resume_generation > snapshot.generation:
            raise ValueError(
                "PBT snapshot resume_generation cannot exceed its boundary "
                f"generation: {snapshot.resume_generation} > {snapshot.generation}"
            )
        if not math.isfinite(snapshot.objective):
            raise ValueError(f"PBT snapshot objective must be finite, got {snapshot.objective}")
        return snapshot

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_idx": self.policy_idx,
            "population_id": self.population_id,
            "generation": self.generation,
            "resume_generation": self.resume_generation,
            "population_steps": self.population_steps,
            "update": self.update,
            "objective": self.objective,
            "iteration": self.generation,
            "true_objective": self.objective,
            "frame": self.population_steps,
            "params": self.params,
            "checkpoint": str(self.checkpoint),
            "pbt_checkpoint": str(
                _population_metadata_path(self.checkpoint.parent, self.generation)
            ),
            "experiment_name": self.experiment_name,
            "parent_policy_idx": self.parent_policy_idx,
            "config_fingerprint": self.config_fingerprint,
            "wandb_run_id": self.wandb_run_id,
            "restart_serial": self.restart_serial,
        }


class FilesystemPopulation:
    """Atomic snapshot publication and acquisition on a shared filesystem."""

    def __init__(
        self,
        workspace: Path,
        policy_idx: int,
        num_policies: int | None = None,
    ) -> None:
        if num_policies is not None and num_policies < 1:
            raise ValueError(f"num_policies must be positive, got {num_policies}")
        self.workspace = workspace.resolve()
        self.policy_idx = policy_idx
        self.num_policies = num_policies
        self.policy_dir = self.workspace / f"{policy_idx:03d}"
        self.publishing_root = self.policy_dir / "publishing"
        self.publishing_dir = self.publishing_root / uuid.uuid4().hex
        self.pin_dir = self.policy_dir / "restart_checkpoints"
        self.recovery_dir = self.policy_dir / "recovery_checkpoints"
        self.recovery_metadata = self.policy_dir / "recovery.yaml"
        self._owner_lock_stream: Any | None = None

    def start(self) -> None:
        """Claim singleton ownership of this policy and prepare staging."""
        if self._owner_lock_stream is not None:
            return
        self.policy_dir.mkdir(parents=True, exist_ok=True)
        lock_stream = open(self.policy_dir / "owner.lock", "a+", encoding="utf-8")
        try:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            lock_stream.close()
            raise RuntimeError(
                f"PBT policy {self.policy_idx} already has a live owner in {self.workspace}"
            ) from error
        self._owner_lock_stream = lock_stream
        try:
            if self.publishing_root.exists():
                shutil.rmtree(self.publishing_root)
            self.publishing_dir.mkdir(parents=True, exist_ok=True)
            self._prune_recovery_orphans()
            self._prune_population_orphans()
        except BaseException:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)
            lock_stream.close()
            self._owner_lock_stream = None
            raise

    def close(self) -> None:
        """Remove private staging and release singleton policy ownership."""
        shutil.rmtree(self.publishing_dir, ignore_errors=True)
        if self._owner_lock_stream is not None:
            fcntl.flock(self._owner_lock_stream.fileno(), fcntl.LOCK_UN)
            self._owner_lock_stream.close()
            self._owner_lock_stream = None

    def publish(
        self,
        snapshot: PopulationSnapshot,
        state: dict[str, Any],
        checkpoint_metadata: CheckpointMetadata,
    ) -> None:
        """Publish the sidecar, then the model, and the metadata last as the commit marker.

        ``checkpoint_metadata`` is the ``_meta.pkl`` sidecar every dex-rl
        checkpoint carries, so a selected snapshot can be a teacher or a
        deployment input. A present model certifies its sidecar.
        """
        if self._owner_lock_stream is None:
            raise RuntimeError("FilesystemPopulation.start() must precede publish()")
        if snapshot.policy_idx != self.policy_idx:
            raise ValueError(
                f"Cannot publish policy {snapshot.policy_idx} from policy {self.policy_idx}"
            )
        checkpoint = self.checkpoint_path(snapshot.generation, snapshot.restart_serial)
        sidecar = _sidecar(checkpoint)
        metadata = self.metadata_path(snapshot.generation)
        if snapshot.checkpoint.resolve() != checkpoint.resolve():
            raise ValueError(
                f"PBT snapshot generation {snapshot.generation} restart serial "
                f"{snapshot.restart_serial} points to {snapshot.checkpoint}, expected {checkpoint}"
            )

        previous_checkpoint: Path | None = None
        if metadata.is_file():
            with open(metadata, encoding="utf-8") as stream:
                raw = yaml.safe_load(stream)
            if not isinstance(raw, dict):
                raise TypeError(f"PBT snapshot metadata must be a mapping: {metadata}")
            previous = PopulationSnapshot.from_dict(raw)
            if previous.policy_idx != self.policy_idx or previous.generation != snapshot.generation:
                raise ValueError(f"PBT snapshot identity mismatch while publishing {metadata}")
            expected_previous = _population_checkpoint_path(
                self.policy_dir,
                previous.generation,
                previous.restart_serial,
            ).resolve()
            if previous.checkpoint.resolve() != expected_previous:
                raise ValueError(
                    f"PBT snapshot {metadata} points to {previous.checkpoint}, "
                    f"expected {expected_previous}"
                )
            if previous.restart_serial > snapshot.restart_serial:
                raise ValueError(
                    "PBT snapshot publication would regress restart_serial: "
                    f"existing={previous.restart_serial}, requested={snapshot.restart_serial}"
                )
            if previous.restart_serial == snapshot.restart_serial and previous.checkpoint.is_file():
                return
            if previous.checkpoint.is_file():
                previous_checkpoint = previous.checkpoint.resolve()

        # A prior crash can leave the new lineage model and sidecar staged under
        # their final names while the numeric metadata still commits the
        # previous lineage. They are unreferenced and safe for this sole policy
        # owner to replace.
        checkpoint.unlink(missing_ok=True)
        sidecar.unlink(missing_ok=True)
        staged_checkpoint = self.publishing_dir / checkpoint.name
        staged_sidecar = self.publishing_dir / sidecar.name
        staged_metadata = self.publishing_dir / metadata.name
        staged_checkpoint.unlink(missing_ok=True)
        staged_sidecar.unlink(missing_ok=True)
        staged_metadata.unlink(missing_ok=True)

        checkpoint_metadata.save(str(staged_sidecar))
        self._fsync(staged_sidecar)
        os.replace(staged_sidecar, sidecar)
        torch.save(state, staged_checkpoint)
        self._fsync(staged_checkpoint)
        os.replace(staged_checkpoint, checkpoint)

        committed = PopulationSnapshot(
            policy_idx=snapshot.policy_idx,
            population_id=snapshot.population_id,
            generation=snapshot.generation,
            resume_generation=snapshot.resume_generation,
            population_steps=snapshot.population_steps,
            update=snapshot.update,
            objective=snapshot.objective,
            params=snapshot.params,
            checkpoint=checkpoint.resolve(),
            experiment_name=snapshot.experiment_name,
            parent_policy_idx=snapshot.parent_policy_idx,
            config_fingerprint=snapshot.config_fingerprint,
            wandb_run_id=snapshot.wandb_run_id,
            restart_serial=snapshot.restart_serial,
        )
        with open(staged_metadata, "w", encoding="utf-8") as stream:
            yaml.safe_dump(committed.to_dict(), stream, sort_keys=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staged_metadata, metadata)
        self._fsync_directory(self.policy_dir)
        # Keep the previous immutable model alive until the metadata atomically
        # points at the new one. Readers that raced the commit can either pin
        # the old inode or observe FileNotFoundError and retry selection.
        if previous_checkpoint is not None and previous_checkpoint != checkpoint.resolve():
            previous_checkpoint.unlink(missing_ok=True)
            _sidecar(previous_checkpoint).unlink(missing_ok=True)
            self._fsync_directory(self.policy_dir)
        self._prune_own_snapshots(committed)

    def checkpoint_path(self, generation: int, restart_serial: int = 0) -> Path:
        """Return this policy's immutable checkpoint path for one lineage."""
        return _population_checkpoint_path(self.policy_dir, generation, restart_serial)

    def metadata_path(self, generation: int) -> Path:
        """Return this policy's numeric metadata commit marker."""
        return _population_metadata_path(self.policy_dir, generation)

    def latest(self, policy_idx: int, generation: int) -> PopulationSnapshot | None:
        """Return the newest committed snapshot no newer than ``generation``."""
        policy_dir = self.workspace / f"{policy_idx:03d}"
        if not policy_dir.is_dir():
            return None
        snapshots: list[PopulationSnapshot] = []
        candidates = sorted(policy_dir.glob("*.yaml"), reverse=True)
        for path in candidates:
            try:
                candidate_generation = int(path.stem)
            except ValueError:
                continue
            try:
                with open(path, encoding="utf-8") as stream:
                    raw = yaml.safe_load(stream)
            except FileNotFoundError:
                # The owning worker prunes metadata before its paired model.
                # A reader may race between glob() and open(); simply try the
                # next committed candidate.
                continue
            if not isinstance(raw, dict):
                raise TypeError(f"PBT snapshot metadata must be a mapping: {path}")
            snapshot = PopulationSnapshot.from_dict(raw)
            if snapshot.policy_idx != policy_idx:
                raise ValueError(
                    f"PBT snapshot {path} declares policy {snapshot.policy_idx}, expected {policy_idx}"
                )
            if snapshot.generation != candidate_generation:
                raise ValueError(f"PBT snapshot {path} declares generation {snapshot.generation}")
            expected_checkpoint = _population_checkpoint_path(
                policy_dir,
                snapshot.generation,
                snapshot.restart_serial,
            ).resolve()
            if snapshot.checkpoint.resolve() != expected_checkpoint:
                raise ValueError(
                    f"PBT snapshot {path} points to {snapshot.checkpoint}, "
                    f"expected {expected_checkpoint}"
                )
            snapshots.append(snapshot)
        if not snapshots:
            return None

        # A restart starts a new recipient lineage whose learner clock can move
        # backward. Never expose a superseded lineage merely because its
        # numeric generation is closer to the caller's clock.
        newest_serial = max(snapshot.restart_serial for snapshot in snapshots)
        eligible = [
            snapshot
            for snapshot in snapshots
            if snapshot.restart_serial == newest_serial
            and snapshot.generation <= generation
            and snapshot.checkpoint.is_file()
        ]
        if not eligible:
            return None
        return max(
            eligible,
            key=lambda snapshot: (
                snapshot.generation,
                snapshot.population_steps,
                snapshot.update,
            ),
        )

    def load_population(self, num_policies: int, generation: int) -> dict[int, PopulationSnapshot]:
        """Load each policy's newest committed snapshot at or before an iteration."""
        snapshots: dict[int, PopulationSnapshot] = {}
        for policy_idx in range(num_policies):
            snapshot = self.latest(policy_idx, generation)
            if snapshot is not None:
                snapshots[policy_idx] = snapshot
        return snapshots

    def pin(self, checkpoint: Path) -> Path:
        """Acquire a recipient-owned immutable reference to a donor checkpoint."""
        if self._owner_lock_stream is None:
            raise RuntimeError("FilesystemPopulation.start() must precede pin()")
        pin_dir_existed = self.pin_dir.is_dir()
        self.pin_dir.mkdir(parents=True, exist_ok=True)
        if not pin_dir_existed:
            self._fsync_directory(self.policy_dir)
        identifier = uuid.uuid4().hex
        pending = self.pin_dir / f".{identifier}.tmp"
        pinned = self.pin_dir / f"restart_{identifier}.pth"
        renamed = False
        try:
            try:
                os.link(checkpoint, pending)
            except OSError as error:
                if error.errno != errno.EXDEV:
                    raise
                shutil.copyfile(checkpoint, pending)
                self._fsync(pending)
            os.replace(pending, pinned)
            renamed = True
            self._fsync_directory(self.pin_dir)
        except BaseException as error:
            for path in (pending, pinned) if renamed else (pending,):
                try:
                    path.unlink(missing_ok=True)
                except BaseException as cleanup_error:
                    error.add_note(
                        f"also failed to remove incomplete PBT pin {path}: {cleanup_error}"
                    )
            raise
        return pinned.resolve()

    def pin_state(self, state: dict[str, Any]) -> Path:
        """Atomically pin a freshly-built recipient state for self-mutation."""
        if self._owner_lock_stream is None:
            raise RuntimeError("FilesystemPopulation.start() must precede pin_state()")
        pin_dir_existed = self.pin_dir.is_dir()
        self.pin_dir.mkdir(parents=True, exist_ok=True)
        if not pin_dir_existed:
            self._fsync_directory(self.policy_dir)
        identifier = uuid.uuid4().hex
        pending = self.pin_dir / f".{identifier}.tmp"
        pinned = self.pin_dir / f"restart_{identifier}.pth"
        renamed = False
        try:
            torch.save(state, pending)
            self._fsync(pending)
            os.replace(pending, pinned)
            renamed = True
            self._fsync_directory(self.pin_dir)
        except BaseException as error:
            for path in (pending, pinned) if renamed else (pending,):
                try:
                    path.unlink(missing_ok=True)
                except BaseException as cleanup_error:
                    error.add_note(
                        f"also failed to remove incomplete PBT pin {path}: {cleanup_error}"
                    )
            raise
        return pinned.resolve()

    def publish_recovery(
        self,
        checkpoint_path: Path,
        metadata: dict[str, Any],
    ) -> Path:
        """Mirror one periodic checkpoint as an atomic bounded recovery pair."""
        if self._owner_lock_stream is None:
            raise RuntimeError("FilesystemPopulation.start() must precede publish_recovery()")
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        if metadata.get("policy_idx") != self.policy_idx:
            raise ValueError(
                f"Recovery metadata policy {metadata.get('policy_idx')!r} does not "
                f"match owner {self.policy_idx}"
            )
        if metadata.get("checkpoint") is not None:
            raise ValueError("Recovery metadata checkpoint path is population-owned")

        previous_checkpoint: Path | None = None
        if self.recovery_metadata.is_file():
            with open(self.recovery_metadata, encoding="utf-8") as stream:
                previous = yaml.safe_load(stream)
            if not isinstance(previous, dict):
                raise TypeError(
                    f"PBT recovery metadata must be a mapping: {self.recovery_metadata}"
                )
            declared = previous.get("checkpoint")
            if isinstance(declared, str):
                previous_checkpoint = Path(declared).expanduser().resolve()

        self.recovery_dir.mkdir(parents=True, exist_ok=True)
        identifier = uuid.uuid4().hex
        pending_checkpoint = self.recovery_dir / f".{identifier}.tmp"
        committed_checkpoint = self.recovery_dir / f"recovery_{identifier}.pth"
        pending_metadata = self.publishing_dir / f".recovery.{identifier}.yaml.tmp"
        metadata_committed = False
        try:
            try:
                os.link(checkpoint_path, pending_checkpoint)
            except OSError as error:
                if error.errno != errno.EXDEV:
                    raise
                shutil.copyfile(checkpoint_path, pending_checkpoint)
            self._fsync(pending_checkpoint)
            os.replace(pending_checkpoint, committed_checkpoint)
            # The model and metadata live in different directories. Make the
            # checkpoint directory entry durable before committing metadata
            # that makes it discoverable after a pod or server restart.
            self._fsync_directory(self.recovery_dir)

            committed_metadata = {
                **metadata,
                "version": 1,
                "checkpoint": str(committed_checkpoint.resolve()),
            }
            with open(pending_metadata, "w", encoding="utf-8") as stream:
                yaml.safe_dump(committed_metadata, stream, sort_keys=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(pending_metadata, self.recovery_metadata)
            metadata_committed = True
            self._fsync_directory(self.policy_dir)
        except BaseException:
            pending_checkpoint.unlink(missing_ok=True)
            pending_metadata.unlink(missing_ok=True)
            # An old recovery.yaml may already exist, so its mere presence
            # cannot tell us whether the new model became reachable. The flag
            # changes only after the new metadata replace succeeds.
            if not metadata_committed:
                committed_checkpoint.unlink(missing_ok=True)
            raise

        if (
            previous_checkpoint is not None
            and previous_checkpoint != committed_checkpoint.resolve()
            and previous_checkpoint.parent == self.recovery_dir.resolve()
        ):
            previous_checkpoint.unlink(missing_ok=True)
            self._fsync_directory(self.recovery_dir)
        return committed_checkpoint.resolve()

    def release_pin(self, checkpoint: Path) -> None:
        """Release one exact immutable pin after its launcher stops using it."""
        resolved = checkpoint.resolve()
        if resolved.parent != self.pin_dir.resolve():
            raise ValueError(f"Refusing to release a checkpoint outside {self.pin_dir}")
        resolved.unlink(missing_ok=True)

    def mark_generation_processed(self, generation: int) -> None:
        """Durably acknowledge a boundary that required no child restart.

        Publication records the pre-selection generation in both checkpoint
        and metadata so a crash during selection retries the boundary.
        Once selection returns ``None``, the newest periodic recovery (if one
        exists) is promoted first, then the boundary metadata is acknowledged.
        This ordering preserves newer learner progress accumulated while
        waiting to finish selection: a crash before promotion retries the
        boundary; after promotion it resumes the newer checkpoint at this
        generation.
        """
        if self._owner_lock_stream is None:
            raise RuntimeError(
                "FilesystemPopulation.start() must precede mark_generation_processed()"
            )
        metadata = self.policy_dir / f"{generation:06d}.yaml"
        with open(metadata, encoding="utf-8") as stream:
            raw = yaml.safe_load(stream)
        if not isinstance(raw, dict):
            raise TypeError(f"PBT snapshot metadata must be a mapping: {metadata}")
        snapshot = PopulationSnapshot.from_dict(raw)
        if snapshot.policy_idx != self.policy_idx or snapshot.generation != generation:
            raise ValueError(f"PBT snapshot identity mismatch while acknowledging {metadata}")
        if snapshot.resume_generation == generation:
            return
        if snapshot.resume_generation > generation:
            raise ValueError(
                f"PBT snapshot {metadata} has impossible resume_generation "
                f"{snapshot.resume_generation}"
            )
        self._promote_recovery_generation(snapshot)
        acknowledged = replace(snapshot, resume_generation=generation)
        staged = self.publishing_dir / f".{metadata.name}.{uuid.uuid4().hex}.tmp"
        try:
            with open(staged, "w", encoding="utf-8") as stream:
                yaml.safe_dump(acknowledged.to_dict(), stream, sort_keys=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(staged, metadata)
            descriptor = os.open(self.policy_dir, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        except BaseException:
            staged.unlink(missing_ok=True)
            raise

    def _promote_recovery_generation(self, boundary: PopulationSnapshot) -> None:
        """Make a newer periodic self-checkpoint reflect a consumed boundary."""
        if not self.recovery_metadata.is_file():
            return
        with open(self.recovery_metadata, encoding="utf-8") as stream:
            raw = yaml.safe_load(stream)
        if not isinstance(raw, dict):
            raise TypeError(f"PBT recovery metadata must be a mapping: {self.recovery_metadata}")
        if raw.get("policy_idx") != self.policy_idx:
            raise ValueError(
                f"PBT recovery metadata policy {raw.get('policy_idx')!r} does not "
                f"match owner {self.policy_idx}"
            )
        if raw.get("population_id") != boundary.population_id:
            raise ValueError(
                f"PBT recovery metadata belongs to another population: {raw.get('population_id')!r}"
            )
        if raw.get("config_fingerprint") != boundary.config_fingerprint:
            raise ValueError("PBT recovery metadata is checkpoint-incompatible")
        if "restart_serial" not in raw:
            raise ValueError("PBT recovery metadata is missing restart_serial")
        if raw["restart_serial"] != boundary.restart_serial:
            return
        current_generation = raw.get("generation")
        if (
            isinstance(current_generation, bool)
            or not isinstance(current_generation, int)
            or current_generation < 0
        ):
            raise ValueError(
                f"PBT recovery metadata has invalid generation: {current_generation!r}"
            )
        if current_generation == boundary.generation:
            return
        if current_generation > boundary.generation:
            raise ValueError(
                f"PBT recovery generation {current_generation} is ahead of "
                f"the acknowledged boundary {boundary.generation}"
            )

        recovery_steps = raw.get("population_steps")
        recovery_update = raw.get("update")
        for name, value in (
            ("population_steps", recovery_steps),
            ("update", recovery_update),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"PBT recovery metadata has invalid {name}: {value!r}")
        # A recovery file can survive from before an exploit. Relabel only a
        # self-checkpoint at least as new as this exact boundary and carrying
        # the same recipient hyperparameters. Otherwise the numeric boundary
        # is the safe recovery point: promoting stale weights would skip the
        # generation whose state they predate.
        if (
            recovery_steps < boundary.population_steps
            or recovery_update < boundary.update
            or raw.get("params") != boundary.params
        ):
            return

        promoted = {**raw, "generation": boundary.generation}
        staged = self.publishing_dir / f".recovery.ack.{uuid.uuid4().hex}.yaml.tmp"
        try:
            with open(staged, "w", encoding="utf-8") as stream:
                yaml.safe_dump(promoted, stream, sort_keys=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(staged, self.recovery_metadata)
            self._fsync_directory(self.policy_dir)
        except BaseException:
            staged.unlink(missing_ok=True)
            raise

    @staticmethod
    def _fsync(path: Path) -> None:
        with open(path, "rb") as stream:
            os.fsync(stream.fileno())

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def _prune_population_orphans(self) -> None:
        """Reclaim uncommitted lineage models and sidecars while holding policy ownership."""
        referenced: set[Path] = set()
        # Validate every commit marker before deleting anything. A crash can
        # leave either side of the model/metadata switch unreferenced.
        for metadata in self.policy_dir.glob("*.yaml"):
            if not metadata.stem.isdigit():
                continue
            with open(metadata, encoding="utf-8") as stream:
                raw = yaml.safe_load(stream)
            if not isinstance(raw, dict):
                raise TypeError(f"PBT snapshot metadata must be a mapping: {metadata}")
            snapshot = PopulationSnapshot.from_dict(raw)
            if snapshot.policy_idx != self.policy_idx or snapshot.generation != int(metadata.stem):
                raise ValueError(f"PBT snapshot identity mismatch while reconciling {metadata}")
            checkpoint = self.checkpoint_path(snapshot.generation, snapshot.restart_serial)
            if snapshot.checkpoint.resolve() != checkpoint.resolve():
                raise ValueError(
                    f"PBT snapshot {metadata} points to {snapshot.checkpoint}, expected {checkpoint}"
                )
            referenced.add(checkpoint)

        changed = False
        for candidate in self.policy_dir.iterdir():
            prefix = _POPULATION_ARTIFACT_PREFIX.match(candidate.name)
            if prefix is None:
                continue
            generation, serial = prefix.groups()
            model = self.checkpoint_path(int(generation), int(serial or 0))
            # Other files, including checkpoint-manager state and the numeric
            # metadata, are not population models or sidecars. Pins and
            # recovery files live in subdirectories.
            if candidate not in (model, _sidecar(model)):
                continue
            if model not in referenced:
                candidate.unlink(missing_ok=True)
                changed = True
        if changed:
            self._fsync_directory(self.policy_dir)

    def _prune_recovery_orphans(self) -> None:
        """Delete uncommitted recovery files while holding policy ownership."""
        if not self.recovery_dir.is_dir():
            return
        referenced: Path | None = None
        if self.recovery_metadata.is_file():
            with open(self.recovery_metadata, encoding="utf-8") as stream:
                raw = yaml.safe_load(stream)
            if not isinstance(raw, dict):
                raise TypeError(
                    f"PBT recovery metadata must be a mapping: {self.recovery_metadata}"
                )
            checkpoint = raw.get("checkpoint")
            if not isinstance(checkpoint, str):
                raise ValueError(
                    f"PBT recovery metadata is missing checkpoint: {self.recovery_metadata}"
                )
            referenced = Path(checkpoint).expanduser().resolve()
            if referenced.parent != self.recovery_dir.resolve():
                raise ValueError(
                    f"PBT recovery metadata points outside {self.recovery_dir}: {referenced}"
                )
            if not referenced.is_file():
                raise FileNotFoundError(
                    f"PBT recovery metadata points to a missing checkpoint: {referenced}"
                )

        changed = False
        for candidate in self.recovery_dir.iterdir():
            if candidate == referenced:
                continue
            if candidate.name.startswith(".") or (
                candidate.name.startswith("recovery_") and candidate.suffix == ".pth"
            ):
                candidate.unlink(missing_ok=True)
                changed = True
        if changed:
            self._fsync_directory(self.recovery_dir)

    def _prune_own_snapshots(self, current: PopulationSnapshot) -> None:
        """Apply laggard-aware retention and the 50-file cap."""
        metadata = sorted(
            (path for path in self.policy_dir.glob("*.yaml") if path.stem.isdigit()),
            key=lambda path: int(path.stem),
        )
        changed = False
        # Once the new lineage has a committed boundary, no selector may read
        # this policy's superseded lineages. Retire their metadata first; any
        # already-acquired donor/restart hard links keep the model inode alive.
        for stale_metadata in list(metadata):
            with open(stale_metadata, encoding="utf-8") as stream:
                raw = yaml.safe_load(stream)
            if not isinstance(raw, dict):
                raise TypeError(f"PBT snapshot metadata must be a mapping: {stale_metadata}")
            snapshot = PopulationSnapshot.from_dict(raw)
            if snapshot.restart_serial > current.restart_serial:
                raise ValueError(
                    "PBT snapshot retention found a future restart_serial: "
                    f"current={current.restart_serial}, snapshot={snapshot.restart_serial}"
                )
            if snapshot.restart_serial < current.restart_serial:
                self._remove_snapshot_pair(stale_metadata)
                metadata.remove(stale_metadata)
                changed = True

        if self.num_policies is not None:
            loaded_iterations: list[int] = []
            for policy_idx in range(self.num_policies):
                latest = self.latest(policy_idx, generation=current.generation)
                if latest is None:
                    loaded_iterations.append(0)
                    continue
                if latest.population_id != current.population_id:
                    raise ValueError(
                        f"PBT workspace contains another population: "
                        f"local={current.population_id!r}, "
                        f"policy {policy_idx}={latest.population_id!r}"
                    )
                if latest.config_fingerprint != current.config_fingerprint:
                    raise ValueError(
                        "PBT workspace mixes checkpoint-incompatible policies: "
                        f"local={current.config_fingerprint}, "
                        f"policy {policy_idx}={latest.config_fingerprint}"
                    )
                loaded_iterations.append(latest.generation)

            cleanup_threshold = min(loaded_iterations) - 20
            for stale_metadata in metadata:
                if int(stale_metadata.stem) > cleanup_threshold:
                    continue
                self._remove_snapshot_pair(stale_metadata)
                changed = True
            metadata = [path for path in metadata if path.is_file()]

        while len(metadata) > 50:
            candidates = metadata[:-20]
            if len(candidates) < 3:
                break
            best_candidate = 1
            best_gap = 10**18
            for idx in range(1, len(candidates) - 1):
                gap = int(candidates[idx + 1].stem) - int(candidates[idx - 1].stem)
                if gap < best_gap:
                    best_gap = gap
                    best_candidate = idx
            self._remove_snapshot_pair(candidates[best_candidate])
            metadata.remove(candidates[best_candidate])
            changed = True
        if changed:
            self._fsync_directory(self.policy_dir)

    def _remove_snapshot_pair(self, metadata: Path) -> None:
        """Retire the metadata commit marker before its paired model and sidecar."""
        with open(metadata, encoding="utf-8") as stream:
            raw = yaml.safe_load(stream)
        if not isinstance(raw, dict):
            raise TypeError(f"PBT snapshot metadata must be a mapping: {metadata}")
        snapshot = PopulationSnapshot.from_dict(raw)
        expected_checkpoint = _population_checkpoint_path(
            metadata.parent,
            snapshot.generation,
            snapshot.restart_serial,
        ).resolve()
        if snapshot.checkpoint.resolve() != expected_checkpoint:
            raise ValueError(
                f"PBT snapshot {metadata} points to {snapshot.checkpoint}, "
                f"expected {expected_checkpoint}"
            )
        metadata.unlink(missing_ok=True)
        expected_checkpoint.unlink(missing_ok=True)
        _sidecar(expected_checkpoint).unlink(missing_ok=True)


def _validated_numeric_params(
    params: Any,
    *,
    context: str,
    expected_paths: set[str] | None = None,
) -> dict[str, float | int]:
    """Validate one complete set of scalar PBT hyperparameters."""
    if not isinstance(params, dict):
        raise TypeError(f"{context} must be a mapping, got {type(params).__name__}")
    if expected_paths is not None and set(params) != expected_paths:
        raise ValueError(
            f"{context} has the wrong parameter paths: "
            f"expected={sorted(expected_paths)}, got={sorted(params)}"
        )

    validated: dict[str, float | int] = {}
    for path, value in params.items():
        if not isinstance(path, str) or not path:
            raise ValueError(f"{context} paths must be non-empty strings: {path!r}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{context} parameter {path!r} must be numeric, got {value!r}")
        if not math.isfinite(float(value)):
            raise ValueError(f"{context} parameter {path!r} must be finite, got {value}")
        if path in _INTEGER_PARAM_PATHS and not float(value).is_integer():
            raise ValueError(f"{context} parameter {path!r} must be an integer, got {value}")
        validated[path] = int(value) if path in _INTEGER_PARAM_PATHS else value
    return validated


def _set_path(config: dict[str, Any], path: str, value: Any) -> None:
    target: Any = config
    components = path.split(".")
    for component in components[:-1]:
        if not isinstance(target, dict) or component not in target:
            raise KeyError(f"PBT mutation path {path!r} is absent from the resolved config")
        target = target[component]
    leaf = components[-1]
    if not isinstance(target, dict) or leaf not in target:
        raise KeyError(f"PBT mutation path {path!r} is absent from the resolved config")
    target[leaf] = value


def _config_fingerprint(resolved_config: dict[str, Any], mutable_paths: dict[str, str]) -> str:
    """Hash the run contract while masking identity and mutable scalars."""
    payload = copy.deepcopy(resolved_config)
    for key in ("experiment_name", "seed", "device"):
        payload.pop(key, None)
    algo_cfg = payload.get("algo_cfg")
    if isinstance(algo_cfg, dict):
        # resolve_env_info records each distributed rank's CUDA device here.
        # Device ordinal is process placement, not checkpoint compatibility.
        algo_cfg.pop("device", None)
    pbt = payload.get("pbt")
    if isinstance(pbt, dict):
        for key in (
            "policy_idx",
            "workspace",
            "generation",
            "population_steps",
            "parent_policy_idx",
            "exploit_token",
            "training_update",
            "restart_serial",
        ):
            pbt.pop(key, None)
    for path in mutable_paths:
        _set_path(payload, path, "<PBT_MUTABLE>")
    serialized = yaml.safe_dump(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


@dataclass(frozen=True)
class _PbtDecision:
    """Result of one PBT selection step."""

    boundary_processed: bool
    donor: PopulationSnapshot | None = None
    checkpoint: Path | None = None
    new_params: dict[str, float | int] | None = None


class _PbtStep:
    """One PBT selection over the population's snapshots.

    Ranks the population on its published objectives, archives the population best,
    and decides whether this policy restarts from a donor (itself, when the donor is
    not far enough ahead) with mutated hyperparameters. The owner has already gated
    the boundary (a new generation, a full objective window, the warmup) and
    published this policy's snapshot, so selection starts from the population.
    """

    def __init__(
        self,
        *,
        owner: PbtObserver,
        population: dict[int, PopulationSnapshot],
        current: PopulationSnapshot,
        live_objective: float,
        metrics: dict[str, float],
    ) -> None:
        self._owner = owner
        self._population = population
        self._metrics = metrics
        self._selected_policy_idx: int | None = None
        self._pinned_checkpoint: Path | None = None
        self._pin_failed = False
        self._restart_params: dict[str, Any] | None = None

        config = owner.config
        self.generation = current.generation
        self.population_steps = current.population_steps
        # A boundary checkpoint may be reused after a pin race. Rank that
        # immutable snapshot while comparing it with the latest live window.
        self.live_objective = live_objective
        self.policy_idx = config.policy_idx
        self.pbt_num_policies = config.num_policies
        self.pbt_replace_fraction = config.replace_fraction
        self.pbt_replace_threshold_frac_std = config.replace_threshold_frac_std
        self.pbt_replace_threshold_frac_absolute = config.replace_threshold_frac_absolute
        self.pbt_mutation_rate = config.mutation_rate
        self.pbt_change_min = config.change_min
        self.pbt_change_max = config.change_max
        self.pbt_min_best_objective = config.min_best_objective
        self.pbt_workspace_dir = str(config.workspace)
        self.task_name = owner.task_name
        self.params = dict(current.params)
        self.params_to_mutate = dict(config.mutation)

    def run(self) -> _PbtDecision:
        """Select once and return the decision; the caller owns a returned pin."""
        try:
            self._select()
            if self._restart_params is None:
                return _PbtDecision(boundary_processed=not self._pin_failed)

            if self._selected_policy_idx is None:
                raise RuntimeError("PBT requested restart without selecting a policy")
            donor = self._population[self._selected_policy_idx]
            decision = _PbtDecision(
                boundary_processed=True,
                donor=donor,
                checkpoint=Path(self._restart_params["restart_from_checkpoint"]),
                new_params=dict(self._restart_params["new_params"]),
            )
            # The caller owns the pin after a complete decision is returned.
            self._pinned_checkpoint = None
            return decision
        except BaseException as error:
            if self._pinned_checkpoint is not None:
                try:
                    self._owner.population.release_pin(self._pinned_checkpoint)
                except BaseException as cleanup_error:
                    error.add_note(
                        "also failed to release unused PBT pin "
                        f"{self._pinned_checkpoint}: {cleanup_error}"
                    )
            raise

    def _select(self) -> None:
        """Rank, archive the best, and set ``_restart_params`` when this policy restarts."""
        print(
            f"Policy {self.policy_idx}: Env frames {self.population_steps / 1e6:.1f}M, "
            f"PBT generation {self.generation}"
        )
        checkpoints = self._load_population_checkpoints()

        print(f"Current policy {self.policy_idx} and {checkpoints=}")

        policies = list(range(self.pbt_num_policies))
        target_objectives = []
        for p in policies:
            if checkpoints[p] is None:
                target_objectives.append(_UNINITIALIZED_OBJECTIVE)
            else:
                target_objectives.append(checkpoints[p]["true_objective"])

        policies_sorted = sorted(zip(target_objectives, policies), reverse=True)
        objectives = [objective for objective, p in policies_sorted]
        best_objective = objectives[0]
        policies_sorted = [p for objective, p in policies_sorted]
        best_policy = policies_sorted[0]

        print(
            f"Policy {self.policy_idx}:  target_objectives={target_objectives}, "
            f"policy_idx_objective={target_objectives[self.policy_idx]}"
        )

        self._maybe_save_best_policy(best_objective, best_policy, checkpoints[best_policy])

        objectives_filtered = [o for o in objectives if o > _UNINITIALIZED_OBJECTIVE]

        self._pbt_summaries(self.params, best_objective)

        # Selection is meaningless while every objective is noise (e.g. the
        # accidental-success rate before any policy has learned the task):
        # ranking on it clones and restarts policies at random, and the
        # pre-takeoff reward dip makes the lineage about to succeed look worst.
        # No replacement or mutation restart until the best clears this bar.
        if best_objective < self.pbt_min_best_objective:
            print(
                f"Policy {self.policy_idx}: best objective {best_objective} is below "
                f"min_best_objective={self.pbt_min_best_objective}; population has no "
                "signal to select on yet, skipping replacement"
            )
            return

        replace_number = math.ceil(self.pbt_replace_fraction * self.pbt_num_policies)

        best_policies = policies_sorted[:replace_number]
        worst_policies = policies_sorted[-replace_number:]

        best_objectives = objectives[:replace_number]
        worst_objectives = objectives[-replace_number:]

        print(f"Policy {self.policy_idx}: PBT {best_policies=}, {worst_policies=}")
        print(f"Policy {self.policy_idx}: PBT {best_objectives=}, {worst_objectives=}")

        # A policy outside the worst group is still replaced when it is far behind the best.
        my_objective = self.live_objective
        significantly_behind_best = (best_objective > 0) and (my_objective < best_objective * 0.2)

        if self.policy_idx not in worst_policies and not significantly_behind_best:
            # don't touch the policies that are doing okay
            print(
                f"Current policy {self.policy_idx} is doing well, not among the {worst_policies=}"
            )
            return

        if significantly_behind_best and self.policy_idx not in worst_policies:
            print(
                f"Policy {self.policy_idx} objective ({my_objective}) is significantly behind "
                f"best ({best_objective}), considering for replacement"
            )

        if len(objectives_filtered) <= max(2, self.pbt_num_policies // 2):
            print(f"Policy {self.policy_idx}: Not enough data to start PBT, {objectives_filtered}")
            return

        print(
            f"Current policy {self.policy_idx} is among the {worst_policies=}, consider replacing weights"
        )
        print(
            f"Policy {self.policy_idx} objective: {my_objective}, {best_objective=} ({best_policy=})."
        )

        # The "best" group is sized by replace_fraction, not by merit: right after
        # the first takeoff it is one or two real leaders plus noise-level
        # policies. A noise-level donor always fails the objective-delta check
        # below and degrades the round to a mutation-only restart, so the
        # recipient loses the restart time and learns nothing. Only policies
        # that clear the same bar as the gate may donate weights.
        donor_policies = [
            p
            for p in best_policies
            if checkpoints[p]["true_objective"] >= self.pbt_min_best_objective
        ]
        if not donor_policies:
            # Unreachable while the gate above holds (the best policy clears the
            # bar and replace_number >= 1 keeps it in best_policies); a broken
            # invariant must not surface as an opaque IndexError.
            raise RuntimeError(
                f"Policy {self.policy_idx}: no donor clears min_best_objective="
                f"{self.pbt_min_best_objective} although best_objective={best_objective} "
                f"passed the gate; best_policies={best_policies}"
            )
        replacement_policy_candidate = random.choice(donor_policies)
        candidate_objective = checkpoints[replacement_policy_candidate]["true_objective"]
        objective_delta = candidate_objective - my_objective

        num_outliers = int(math.floor(0.2 * len(objectives_filtered)))
        print(f"Policy {self.policy_idx} num outliers: {num_outliers}")

        print(f"Policy {self.policy_idx} is going to be replaced by {replacement_policy_candidate}")

        if len(objectives_filtered) > num_outliers:
            # remove worst policies from the std calculation, this will allow us to keep improving even if 1-2 policies
            # crashed and can't keep improving. Otherwise, std value will be too large.
            objectives_std = np.std(sorted(objectives_filtered)[num_outliers:])
        else:
            objectives_std = np.std(objectives_filtered)

        objective_threshold = self.pbt_replace_threshold_frac_std * objectives_std
        absolute_threshold = self.pbt_replace_threshold_frac_absolute * abs(candidate_objective)

        if objective_delta > objective_threshold and objective_delta > absolute_threshold:
            # replace this policy with a candidate
            replacement_policy = replacement_policy_candidate
            print(f"Replacing underperforming policy {self.policy_idx} with {replacement_policy}")
        else:
            print(
                f"Policy {self.policy_idx}: Difference in objective value ({candidate_objective} "
                f"vs {my_objective}) is not sufficient to justify replacement,"
                f"{objective_delta=}, {objectives_std=}, {objective_threshold=}, {absolute_threshold=}"
            )
            # replacing with "self": keep the weights but mutate the hyperparameters
            replacement_policy = self.policy_idx

        restart_from_checkpoint = self._acquire_restart_checkpoint(
            replacement_policy,
            checkpoints[replacement_policy]["checkpoint"],
        )
        if restart_from_checkpoint is None:
            return

        # Decided to replace the policy weights!
        new_params = mutate(
            checkpoints[replacement_policy]["params"],
            self.params_to_mutate,
            self.pbt_mutation_rate,
            self.pbt_change_min,
            self.pbt_change_max,
        )

        self._pbt_summaries(new_params, best_objective)
        self._log_pbt_replacement(replacement_policy, best_objective)

        print(
            f"Policy {self.policy_idx}: Preparing to restart the process with mutated parameters!"
        )
        self._restart_params = {
            "new_params": new_params,
            "restart_from_checkpoint": restart_from_checkpoint,
        }

    def _load_population_checkpoints(self) -> dict[int, dict[str, Any] | None]:
        """Each policy's latest snapshot as the record selection reads."""
        checkpoints: dict[int, dict[str, Any] | None] = {}
        for policy_idx in range(self.pbt_num_policies):
            snapshot = self._population.get(policy_idx)
            checkpoints[policy_idx] = (
                None
                if snapshot is None
                else {
                    "true_objective": snapshot.objective,
                    # Mutation draws in sorted parameter order; keep that
                    # RNG-consumption order.
                    "params": dict(sorted(snapshot.params.items())),
                    "checkpoint": str(snapshot.checkpoint),
                }
            )
        return checkpoints

    def _maybe_save_best_policy(
        self,
        best_objective: float,
        best_policy_idx: int,
        best_policy_checkpoint: dict[str, Any],
    ) -> None:
        """Report the population best and archive it when it beats this policy's archive.

        The archive (``best<policy_idx>/`` in the workspace) keeps the three latest
        best snapshots whole: each a hard-linked model, its metadata and the
        checkpoint-metadata sidecar it was archived with.
        """
        self._metrics["PBT/best_objective"] = best_objective
        self._metrics["PBT/best_policy"] = float(best_policy_idx)
        self._metrics["PBT/bootstrap_gate_open"] = float(
            best_objective >= self.pbt_min_best_objective
        )
        try:
            self._archive_best_policy(best_objective, best_policy_idx, best_policy_checkpoint)
        except OSError as exc:
            # The archive is a copy of a population snapshot: a filesystem failure (a
            # resumed boundary re-linking an archived name, a full mount) skips it, and
            # the next new best archives again.
            print(f"Policy {self.policy_idx}: {exc!r} when archiving the best checkpoint")

    def _archive_best_policy(
        self,
        best_objective: float,
        best_policy_idx: int,
        best_policy_checkpoint: dict[str, Any],
    ) -> None:
        """Archive the population best when it beats this policy's archive."""
        best_policy_workspace_dir = os.path.join(self.pbt_workspace_dir, f"best{self.policy_idx}")
        _retry_filesystem_op(os.makedirs, best_policy_workspace_dir, exist_ok=True)

        best_objective_so_far = _UNINITIALIZED_OBJECTIVE
        archived = sorted(
            (f for f in os.listdir(best_policy_workspace_dir) if f.endswith(".yaml")), reverse=True
        )
        if archived:
            best_objective_so_far = _retry_filesystem_op(
                _archived_objective, os.path.join(best_policy_workspace_dir, archived[0])
            )

        if best_objective_so_far >= best_objective:
            # don't save the checkpoint if it is worse than the best checkpoint so far
            return

        print(f"Policy {self.policy_idx}: New best objective: {best_objective}!")

        archive_name = (
            f"{self.task_name}_best_obj_{best_objective:015.5f}_iter_{self.generation:04d}"
            f"_policy{best_policy_idx:03d}_frame{self.population_steps}"
        )
        best_model_path = os.path.join(best_policy_workspace_dir, f"{archive_name}.pth")
        best_metadata_path = os.path.join(best_policy_workspace_dir, f"{archive_name}.yaml")

        # Numeric donor metadata can be republished for a newer restart serial
        # after its old model is pinned. Archive the snapshot already selected.
        snapshot = self._population[best_policy_idx]
        # Retain the checkpoint without duplicating model data. Attachments are
        # linked first, so an archived model certifies them.
        attachments = self._best_policy_attachments(best_policy_idx, best_model_path)
        # The metadata lands whole or not at all: a partial one would sort first and be read
        # as this archive's best on every later boundary.
        metadata_staging_path = f"{best_metadata_path}.tmp"
        linked = []
        try:
            for source, destination in [
                *attachments,
                (best_policy_checkpoint["checkpoint"], best_model_path),
            ]:
                os.link(source, destination)
                linked.append(destination)
            with open(metadata_staging_path, "w", encoding="utf-8") as metadata_file:
                yaml.safe_dump(snapshot.to_dict(), metadata_file, sort_keys=False)
            os.replace(metadata_staging_path, best_metadata_path)
        except Exception:
            for path in linked:
                os.remove(path)
            if os.path.exists(metadata_staging_path):
                os.remove(metadata_staging_path)
            raise

        # Keep the three latest archives whole; a file named for no archive is
        # not retention's.
        archive_names = {
            f: match.group()
            for f in os.listdir(best_policy_workspace_dir)
            if (match := _BEST_ARCHIVE_NAME.match(f))
        }
        archives_to_keep = sorted(set(archive_names.values()), reverse=True)[:3]
        for best_policy_file, name in archive_names.items():
            if name not in archives_to_keep:
                os.remove(os.path.join(best_policy_workspace_dir, best_policy_file))

    def _best_policy_attachments(
        self,
        best_policy_idx: int,
        best_model_path: str,
    ) -> list[tuple[str, str]]:
        """Archive the selected snapshot's checkpoint-metadata sidecar beside its model.

        A snapshot published before population snapshots carried a sidecar has
        none: it is archived with its model and metadata alone, and that archive
        can neither be distilled from nor deployed.
        """
        snapshot = self._population[best_policy_idx]
        sidecar = _sidecar(snapshot.checkpoint)
        if not sidecar.is_file():
            print(
                f"Policy {self.policy_idx}: best snapshot {snapshot.checkpoint} has no "
                "checkpoint-metadata sidecar (published before snapshots carried one); "
                "its archive cannot be distilled from or deployed"
            )
            return []
        return [(str(sidecar), sidecar_path(best_model_path))]

    def _pbt_summaries(
        self,
        params: dict[str, float | int],
        best_objective: float,
    ) -> None:
        """Report the best objective and these hyperparameters."""
        self._metrics["PBT/best_objective"] = best_objective
        for path, value in params.items():
            self._metrics[f"PBT/params/{path}"] = float(value)

    def _log_pbt_replacement(self, replacement_policy: int, best_objective: float) -> None:
        """Report the donor (this policy itself for a mutation-only restart)."""
        self._metrics["PBT/donor_policy"] = float(replacement_policy)
        self._metrics["PBT/replaced"] = float(replacement_policy != self.policy_idx)
        self._metrics["PBT/best_objective_at_replace"] = best_objective

    def _acquire_restart_checkpoint(self, policy_idx: int, checkpoint: str) -> str | None:
        """Pin the selected checkpoint with the population's atomic ownership."""
        self._selected_policy_idx = policy_idx
        try:
            self._pinned_checkpoint = self._owner.population.pin(Path(checkpoint))
            return str(self._pinned_checkpoint)
        except FileNotFoundError:
            self._pin_failed = True
            return None


class PbtObserver(TrainingController):
    """Host controller and checkpoint selection store for filesystem PBT."""

    def __init__(
        self,
        *,
        config: PbtConfig,
        env: Any,
        algo: Algorithm,
        collector: Collector,
        dist_ctx: DistributedContext,
        experiment_name: str,
        resolved_config: dict[str, Any],
        asset_state: AssetPinState,
    ) -> None:
        restart_file = os.environ.get(PBT_RESTART_FILE_ENV)
        if not restart_file:
            raise RuntimeError(
                f"PBT requires {PBT_RESTART_FILE_ENV}; launch through "
                "python -m dextrah.training.launch"
            )
        if resolved_config.get("algorithm") != "ppo":
            raise ValueError("Filesystem PBT currently supports algorithm='ppo' only")
        self.config = config
        self.asset_state = asset_state
        self.env = env.unwrapped
        self.algo = algo
        self.collector = collector
        self.dist_ctx = dist_ctx
        self.experiment_name = experiment_name
        self.task_name = str(resolved_config["task"])
        self.restart_file = Path(restart_file)
        self.population = FilesystemPopulation(
            config.workspace,
            config.policy_idx,
            num_policies=config.num_policies,
        )
        # PBT ranks policies using one rank-0 episode window. Every DDP rank
        # mirrors that same window so the callback stays collective.
        if collector.num_envs <= 0:
            raise ValueError(f"PBT requires positive collector.num_envs, got {collector.num_envs}")
        self.objectives = deque(maxlen=collector.num_envs)
        self.generation = config.generation
        self.population_steps = config.population_steps
        self.initial_population_steps = -1
        self._pbt_clock_initialized = False
        self.experiment_start = time.time()
        self.parent_policy_idx = config.parent_policy_idx
        self._restored_exploit = False
        self._checkpoint_state_restored = False
        self._checkpoint_manager_state_path = (
            self.population.policy_dir / "checkpoint_manager_state.pth"
        )
        self.params = _validated_numeric_params(
            _filter_params(_flatten_params(resolved_config), config.mutation),
            context="initial PBT params",
            expected_paths=set(config.mutation),
        )
        unsupported_lr_paths = {
            path
            for path in config.mutation
            if path.endswith(".optimizer.lr") and path not in _LR_ROLE_BY_MUTATION_PATH
        }
        if unsupported_lr_paths:
            raise ValueError(
                "PBT cannot reapply these optimizer LR mutation paths: "
                f"{sorted(unsupported_lr_paths)}"
            )
        self.config_fingerprint = _config_fingerprint(resolved_config, config.mutation)

    def start(self, run_dir: str) -> None:
        """Initialize this policy's shared-filesystem workspace."""
        del run_dir
        self._validate_distributed_fingerprint()
        rank0_exception: Exception | None = None
        rank0_error: str | None = None
        if self.dist_ctx.is_rank0:
            try:
                self.population.start()
                self._persist_wandb_identity()
            except Exception as error:
                rank0_exception = error
                rank0_error = f"{type(error).__name__}: {error}"
        rank0_error = self.dist_ctx.broadcast_object(rank0_error, src=0)
        if rank0_error is not None:
            raise RuntimeError(f"rank-0 PBT startup failed: {rank0_error}") from rank0_exception

    def _validate_distributed_fingerprint(self) -> None:
        """Fail at startup if ranks disagree on the checkpoint contract."""
        if self.dist_ctx.world_size == 1:
            return
        fingerprints = self.dist_ctx.gather_object(self.config_fingerprint, dst=0)
        rank0_error = None
        if self.dist_ctx.is_rank0:
            assert fingerprints is not None
            if len(set(fingerprints)) != 1:
                details = ", ".join(
                    f"rank {rank}={fingerprint}" for rank, fingerprint in enumerate(fingerprints)
                )
                rank0_error = f"PBT config fingerprint differs across ranks: {details}"
        rank0_error = self.dist_ctx.broadcast_object(rank0_error, src=0)
        if rank0_error is not None:
            raise RuntimeError(rank0_error)

    def _persist_wandb_identity(self) -> None:
        """Make the recipient W&B run recoverable by a new outer launcher."""
        run_id = self._active_wandb_run_id()
        if run_id is None:
            return
        path = self.population.policy_dir / "wandb_identity.yaml"
        if path.is_file():
            with open(path, encoding="utf-8") as stream:
                existing = yaml.safe_load(stream)
            if not isinstance(existing, dict):
                raise TypeError(f"PBT W&B identity must be a mapping: {path}")
            if existing.get("population_id") != self.config.population_id:
                raise ValueError(f"PBT W&B identity belongs to another population: {path}")
            # The launcher should have restored this ID before W&B init. A
            # mismatch means continuity was already broken, so fail loudly.
            if existing.get("run_id") != run_id:
                raise ValueError(
                    f"PBT W&B identity changed from {existing.get('run_id')!r} to {run_id!r}"
                )
            return
        staged = path.with_suffix(".yaml.tmp")
        try:
            with open(staged, "w", encoding="utf-8") as stream:
                yaml.safe_dump(
                    {
                        "population_id": self.config.population_id,
                        "policy_idx": self.config.policy_idx,
                        "run_id": run_id,
                    },
                    stream,
                    sort_keys=False,
                )
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(staged, path)
            self.population._fsync_directory(path.parent)
        except BaseException:
            staged.unlink(missing_ok=True)
            raise

    def checkpoint_extra_state(
        self,
        *,
        generation: int | None = None,
        population_steps: int | None = None,
    ) -> dict[str, Any]:
        """Return host-owned state embedded in regular and PBT checkpoints."""
        return {
            **self.asset_state.extra_state(),
            "env_state": copy.deepcopy(self.env.get_adr_state()),
            "obs_contract": observation_catalog(self.env.observation_contract),
            "pbt": {
                "policy_idx": self.config.policy_idx,
                "population_id": self.config.population_id,
                "config_fingerprint": self.config_fingerprint,
                "generation": self.generation if generation is None else generation,
                "population_steps": (
                    self.population_steps if population_steps is None else population_steps
                ),
                "parent_policy_idx": self.parent_policy_idx,
                "exploit_token": self.config.exploit_token,
                "restart_serial": self.config.restart_serial,
                "params": dict(self.params),
            },
        }

    def load(self) -> dict[str, Any] | None:
        """Load this recipient's best-checkpoint high-water marks.

        The file is deliberately outside donor learner checkpoints.  Exploit
        therefore changes the policy while retaining this W&B run's own best
        history.
        """
        if not self.dist_ctx.is_rank0 or not self._checkpoint_manager_state_path.is_file():
            return None
        payload = torch.load(
            self._checkpoint_manager_state_path,
            map_location="cpu",
            weights_only=True,
        )
        if not isinstance(payload, dict):
            raise TypeError("PBT checkpoint-manager state must be a mapping")
        if payload.get("population_id") != self.config.population_id:
            raise ValueError(
                "PBT checkpoint-manager state belongs to another population: "
                f"{payload.get('population_id')!r}"
            )
        if payload.get("experiment_name") != self.experiment_name:
            raise ValueError(
                "PBT checkpoint-manager state belongs to another experiment: "
                f"{payload.get('experiment_name')!r}"
            )
        state = payload.get("selection_state")
        if not isinstance(state, dict):
            raise TypeError("PBT checkpoint-manager selection_state must be a mapping")
        return state

    def persist(self, state: dict[str, Any]) -> None:
        """Atomically persist this recipient's best-checkpoint state."""
        if not self.dist_ctx.is_rank0:
            return
        if not isinstance(state, dict):
            raise TypeError("checkpoint-manager selection state must be a mapping")
        path = self._checkpoint_manager_state_path
        path.parent.mkdir(parents=True, exist_ok=True)
        staged = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            torch.save(
                {
                    "population_id": self.config.population_id,
                    "experiment_name": self.experiment_name,
                    "selection_state": state,
                },
                staged,
            )
            self.population._fsync(staged)
            os.replace(staged, path)
            self.population._fsync_directory(path.parent)
        except BaseException:
            staged.unlink(missing_ok=True)
            raise

    def after_checkpoint(self, checkpoint_path: str, update: int) -> None:
        """Mirror a periodic learner checkpoint for cross-pod crash recovery."""
        if not self.dist_ctx.is_rank0:
            return
        self.population.publish_recovery(
            Path(checkpoint_path),
            {
                "policy_idx": self.config.policy_idx,
                "population_id": self.config.population_id,
                "generation": self.generation,
                "population_steps": self.population_steps,
                "update": int(update),
                "params": dict(self.params),
                "experiment_name": self.experiment_name,
                "parent_policy_idx": self.parent_policy_idx,
                "exploit_token": self.config.exploit_token,
                "restart_serial": self.config.restart_serial,
                "config_fingerprint": self.config_fingerprint,
                "wandb_run_id": self._active_wandb_run_id(),
            },
        )

    def restore_checkpoint_extra_state(self, extra_state: dict[str, Any] | None) -> None:
        """Restore ADR and recipient-local PBT progress after learner state."""
        if not isinstance(extra_state, dict):
            raise ValueError("A PBT resume checkpoint must contain extra_state")
        self.asset_state.check_restored(extra_state)
        if "env_state" not in extra_state:
            raise ValueError("A PBT resume checkpoint must contain extra_state.env_state")
        self.env.set_adr_state(copy.deepcopy(extra_state["env_state"]))

        pbt_state = extra_state.get("pbt")
        if not isinstance(pbt_state, dict):
            raise ValueError("A PBT resume checkpoint must contain extra_state.pbt")
        if pbt_state.get("population_id") != self.config.population_id:
            raise ValueError(
                "PBT resume checkpoint belongs to another population: "
                f"{pbt_state.get('population_id')!r}"
            )
        if pbt_state.get("config_fingerprint") != self.config_fingerprint:
            raise ValueError(
                "PBT resume checkpoint is incompatible with this resolved run: "
                f"checkpoint={pbt_state.get('config_fingerprint')!r}, "
                f"local={self.config_fingerprint!r}"
            )
        self._checkpoint_state_restored = True
        if int(pbt_state["policy_idx"]) == self.config.policy_idx:
            checkpoint_generation = int(pbt_state["generation"])
            if checkpoint_generation > self.generation:
                self.generation = checkpoint_generation
                parent = pbt_state.get("parent_policy_idx")
                self.parent_policy_idx = None if parent is None else int(parent)
            self.population_steps = max(self.population_steps, int(pbt_state["population_steps"]))

        checkpoint_exploit_token = pbt_state.get("exploit_token")
        self._restored_exploit = (
            self.config.exploit_token is not None
            and checkpoint_exploit_token != self.config.exploit_token
        )
        if self._restored_exploit:
            # Loading a donor (including a mutate-only self snapshot) restores
            # its optimizer and scheduler. Apply this recipient's newly
            # mutated LR once. Normal crash resumes carry the same token and
            # preserve the scheduler's live state.
            checkpoint_params = _validated_numeric_params(
                pbt_state.get("params"),
                context="PBT checkpoint params",
                expected_paths=set(self.config.mutation),
            )
            changed_lr_roles = {
                _LR_ROLE_BY_MUTATION_PATH[path]
                for path in self.config.mutation
                if path in _LR_ROLE_BY_MUTATION_PATH
                and checkpoint_params[path] != self.params[path]
            }
            if changed_lr_roles:
                self.algo.reapply_configured_optimizer_lrs(changed_lr_roles)

    def resume_update(self, checkpoint_update: int) -> int:
        """Resume from the donor's published update clock after an exploit."""
        if not self._restored_exploit:
            return checkpoint_update
        if self.config.training_update is None:
            raise ValueError("PBT exploit restore is missing pbt.training_update")
        return self.config.training_update

    def after_rollout(self, rollout: RolloutInfo) -> ControlResult:
        """Record objectives and run PBT before updating the sampled rollout.

        The rank committing a restart requests a stop without a final save.
        dex-rl agrees the action across ranks before stopping; the relaunched
        child restores the donor checkpoint.
        """
        if not self._pbt_clock_initialized:
            # An explicit launcher recovery clock can deliberately trail the
            # frame-derived iteration when a crash interrupted selection at a
            # published boundary. Preserve it so that boundary is retried.
            # Fresh/manual configurations have no exploit token and retain the
            # historical alignment to their current population frame.
            if self.config.exploit_token is None and not self._checkpoint_state_restored:
                self.generation = max(
                    self.generation,
                    self.population_steps // self.config.interval_steps,
                )
            self.initial_population_steps = self.population_steps
            self._pbt_clock_initialized = True
        completed = rollout.completed_episode_extras.get(self.config.objective_key, ())
        gathered = self.dist_ctx.all_gather_object(completed)
        gathered_counts = self.dist_ctx.all_gather_object(rollout.completed_episode_count)
        if len(gathered) != self.dist_ctx.world_size:
            raise RuntimeError(
                "PBT objective gather returned the wrong number of ranks: "
                f"expected {self.dist_ctx.world_size}, got {len(gathered)}"
            )
        if len(gathered_counts) != len(gathered):
            raise RuntimeError(
                "PBT episode-count gather returned the wrong number of ranks: "
                f"expected {len(gathered)}, got {len(gathered_counts)}"
            )
        rank0_values = gathered[0]
        expected_count = gathered_counts[0]
        if isinstance(expected_count, bool) or not isinstance(expected_count, int):
            raise ValueError(
                f"PBT rank 0 reported an invalid completed-episode count: {expected_count!r}"
            )
        if expected_count < 0 or len(rank0_values) != expected_count:
            raise ValueError(
                f"PBT rank 0 completed {expected_count} episodes but reported "
                f"{len(rank0_values)} {self.config.objective_key!r} values"
            )
        if not all(math.isfinite(value) for value in rank0_values):
            raise ValueError(
                f"PBT rank 0 reported a non-finite {self.config.objective_key!r}: {rank0_values}"
            )
        self.objectives.extend(rank0_values)

        metrics: dict[str, float] = {}
        metrics["PBT/generation"] = float(self.generation)
        metrics["PBT/population_steps"] = float(self.population_steps)
        metrics["PBT/objective_samples"] = float(len(self.objectives))

        should_restart = False
        iteration = self.population_steps // self.config.interval_steps
        boundary_ready = False
        if self.dist_ctx.is_rank0:
            objective_ready = len(self.objectives) >= self.collector.num_envs
            time_ready = time.time() - self.experiment_start >= 30.0
            steps_ready = (
                self.population_steps - self.initial_population_steps >= self.config.start_after
            )
            boundary_ready = (
                iteration > self.generation and objective_ready and time_ready and steps_ready
            )
        # Rank-local timers can straddle the warmup guard. Every rank must
        # agree before entering the boundary's collectives.
        boundary_ready = self.dist_ctx.broadcast_bool(boundary_ready, src=0)
        if boundary_ready:
            objective = float(np.mean(self.objectives))
            metrics["PBT/objective"] = objective
            next_generation = iteration
            boundary_processed = False
            rank0_exception: Exception | None = None
            rank0_error: str | None = None
            pinned_checkpoint: Path | None = None
            request_committed = False
            if self.dist_ctx.is_rank0:
                try:
                    snapshot = self._publish(rollout.update, objective, next_generation)
                    population = self.population.load_population(
                        self.config.num_policies, next_generation
                    )
                    self._validate_population(population)
                    metrics["PBT/population_available"] = float(len(population))
                    decision = _PbtStep(
                        owner=self,
                        population=population,
                        current=snapshot,
                        live_objective=objective,
                        metrics=metrics,
                    ).run()
                    pinned_checkpoint = decision.checkpoint
                    if decision.donor is None:
                        if decision.boundary_processed:
                            self.population.mark_generation_processed(next_generation)
                            boundary_processed = True
                    else:
                        if decision.checkpoint is None or decision.new_params is None:
                            raise RuntimeError(
                                "PBT selected a donor without a complete restart decision"
                            )
                        self._commit_restart_request(
                            donor=decision.donor,
                            checkpoint=decision.checkpoint,
                            new_params=decision.new_params,
                        )
                        request_committed = True
                        boundary_processed = True
                        should_restart = True
                except Exception as error:
                    if isinstance(error, _RestartRequestPublicationError):
                        # Once visible, a request must retain its checkpoint pin
                        # even if the following directory fsync fails.
                        request_committed = error.renamed
                    rank0_exception = error
                    rank0_error = f"{type(error).__name__}: {error}"
                    if pinned_checkpoint is not None and not request_committed:
                        try:
                            self.population.release_pin(pinned_checkpoint)
                        except Exception as cleanup_error:
                            rank0_error += (
                                "; additionally failed to release the unused pin: "
                                f"{type(cleanup_error).__name__}: {cleanup_error}"
                            )

            rank0_error = self.dist_ctx.broadcast_object(rank0_error, src=0)
            if rank0_error is not None:
                raise RuntimeError(
                    f"rank-0 PBT boundary failed: {rank0_error}"
                ) from rank0_exception

            boundary_processed = self.dist_ctx.broadcast_bool(boundary_processed, src=0)
            if boundary_processed:
                self.generation = next_generation
                metrics["PBT/generation"] = float(self.generation)
        samples = (
            self.collector.rollout_horizon * self.collector.num_envs * self.dist_ctx.world_size
        )
        self.population_steps += samples
        return ControlResult(
            action=StopAction.STOP_WITHOUT_SAVE if should_restart else StopAction.CONTINUE,
            metrics=metrics,
        )

    def close(self) -> None:
        """Release this process's singleton policy ownership."""
        if self.dist_ctx.is_rank0:
            self.population.close()

    def _publish(self, update: int, objective: float, generation: int) -> PopulationSnapshot:
        snapshot = PopulationSnapshot(
            policy_idx=self.config.policy_idx,
            population_id=self.config.population_id,
            generation=generation,
            resume_generation=self.generation,
            population_steps=self.population_steps,
            update=update,
            objective=objective,
            params=self.params,
            checkpoint=self.population.checkpoint_path(
                generation,
                self.config.restart_serial,
            ),
            experiment_name=self.experiment_name,
            parent_policy_idx=self.parent_policy_idx,
            config_fingerprint=self.config_fingerprint,
            wandb_run_id=self._active_wandb_run_id(),
            restart_serial=self.config.restart_serial,
        )
        state = build_checkpoint_state(
            self.algo,
            update,
            # The generation is not processed until selection finishes.
            # Keeping the old value in the checkpoint lets an outer restart
            # resume the boundary without silently skipping it.
            extra_state=self.checkpoint_extra_state(),
        )
        # The sidecar a CheckpointManager checkpoint carries, taken with the
        # state so its ADR level is the snapshot's.
        metadata = checkpoint_metadata_for_env(self.env, self.task_name)
        self.population.publish(snapshot, state, metadata)
        committed = self.population.latest(self.config.policy_idx, generation)
        if committed is None:
            raise RuntimeError("PBT snapshot publication did not produce a committed snapshot")
        if committed.generation != generation:
            raise RuntimeError(
                f"PBT published generation {generation} but loaded {committed.generation}"
            )
        if committed.config_fingerprint != self.config_fingerprint:
            raise ValueError(
                "Existing PBT snapshot is checkpoint-incompatible with this run: "
                f"local={self.config_fingerprint}, snapshot="
                f"{committed.config_fingerprint}"
            )
        if committed.population_id != self.config.population_id:
            raise ValueError(
                "Existing PBT snapshot belongs to another population: "
                f"local={self.config.population_id!r}, "
                f"snapshot={committed.population_id!r}"
            )
        if committed.experiment_name != self.experiment_name:
            raise ValueError(
                "Existing PBT snapshot belongs to another policy experiment: "
                f"local={self.experiment_name!r}, "
                f"snapshot={committed.experiment_name!r}"
            )
        return committed

    def _commit_restart_request(
        self,
        *,
        donor: PopulationSnapshot,
        checkpoint: Path,
        new_params: dict[str, float | int],
    ) -> None:
        """Publish a restart for the parameters the PBT selection chose."""
        new_params = _validated_numeric_params(
            new_params,
            context="PBT mutation result",
            expected_paths=set(self.config.mutation),
        )
        exploit_token = uuid.uuid4().hex
        self.parent_policy_idx = donor.policy_idx
        request = {
            "new_params": new_params,
            "checkpoint": str(checkpoint),
            "experiment_name": self.experiment_name,
            "pbt_state": {
                # The learner/PBT clock belongs to the selected checkpoint and
                # may legitimately move backward when the newest eligible
                # donor is stale.  restart_serial is the recipient-local,
                # monotonic orchestration clock used to order such requests.
                "restart_serial": self.config.restart_serial + 1,
                "generation": donor.generation,
                "population_steps": donor.population_steps,
                "parent_policy_idx": donor.policy_idx,
                "exploit_token": exploit_token,
                "training_update": donor.update,
            },
        }
        wandb_run_id = self._active_wandb_run_id()
        if wandb_run_id is not None:
            request["wandb_run_id"] = wandb_run_id
        self._write_restart_request(request)

    @staticmethod
    def _active_wandb_run_id() -> str | None:
        """Return the active recipient W&B identity without requiring W&B."""
        try:
            import wandb
        except ImportError:
            return None
        run = wandb.run
        return None if run is None else str(run.id)

    def _validate_population(self, population: dict[int, PopulationSnapshot]) -> None:
        """Reject mixed or checkpoint-incompatible shared workspaces."""
        mismatched_indices = {
            policy_idx: snapshot.policy_idx
            for policy_idx, snapshot in population.items()
            if policy_idx != snapshot.policy_idx
        }
        if mismatched_indices:
            raise ValueError(
                f"PBT population keys do not match snapshot policies: {mismatched_indices}"
            )
        foreign_populations = {
            snapshot.policy_idx: snapshot.population_id
            for snapshot in population.values()
            if snapshot.population_id != self.config.population_id
        }
        if foreign_populations:
            raise ValueError(
                "PBT workspace contains another population: "
                f"local={self.config.population_id!r}, peers={foreign_populations}"
            )
        incompatible = {
            snapshot.policy_idx: snapshot.config_fingerprint
            for snapshot in population.values()
            if snapshot.config_fingerprint != self.config_fingerprint
        }
        if incompatible:
            raise ValueError(
                "PBT population contains checkpoint-incompatible configs: "
                f"local={self.config_fingerprint}, peers={incompatible}"
            )
        incompatible_params = {
            snapshot.policy_idx: sorted(snapshot.params)
            for snapshot in population.values()
            if set(snapshot.params) != set(self.config.mutation)
        }
        if incompatible_params:
            raise ValueError(
                "PBT population has incompatible mutation parameters: "
                f"expected={sorted(self.config.mutation)}, peers={incompatible_params}"
            )
        for snapshot in population.values():
            _validated_numeric_params(
                snapshot.params,
                context=f"PBT policy {snapshot.policy_idx} params",
                expected_paths=set(self.config.mutation),
            )

    def _write_restart_request(self, request: dict[str, Any]) -> None:
        self.restart_file.parent.mkdir(parents=True, exist_ok=True)
        staged = self.restart_file.with_suffix(self.restart_file.suffix + ".tmp")
        renamed = False
        try:
            with open(staged, "w", encoding="utf-8") as stream:
                yaml.safe_dump(request, stream, sort_keys=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(staged, self.restart_file)
            renamed = True
            self.population._fsync_directory(self.restart_file.parent)
        except Exception as error:
            staged.unlink(missing_ok=True)
            raise _RestartRequestPublicationError(
                f"failed to publish PBT restart request: {error}",
                renamed=renamed,
            ) from error
        except BaseException:
            # Preserve the pin if an asynchronous exception arrives after the
            # rename.  Normal exception cleanup above cannot safely infer
            # whether the request will survive a process crash in that case.
            staged.unlink(missing_ok=True)
            raise


def make_pbt_observer(
    *,
    pbt_config: dict[str, Any] | None,
    env: Any,
    algo: Algorithm,
    collector: Collector,
    dist_ctx: DistributedContext,
    experiment_name: str,
    resolved_config: dict[str, Any],
    asset_state: AssetPinState,
) -> PbtObserver | None:
    """Build the observer only when the dex-rl config enables PBT."""
    if not pbt_config or not bool(pbt_config.get("enabled", False)):
        return None
    evaluation = resolved_config["evaluation"]
    if evaluation["enabled"] and evaluation["early_stop"] is not None:
        raise ValueError(
            "PBT does not support evaluation.early_stop: population snapshots "
            "do not retain evaluation plateau history"
        )
    return PbtObserver(
        config=PbtConfig.from_dict(pbt_config),
        env=env,
        algo=algo,
        collector=collector,
        dist_ctx=dist_ctx,
        experiment_name=experiment_name,
        resolved_config=resolved_config,
        asset_state=asset_state,
    )
