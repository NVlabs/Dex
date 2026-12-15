"""Durable PBT restart state, request validation, and checkpoint pins.

This module depends only on the standard library and PyYAML so recipe launch
and submission work without importing training or simulator dependencies.
"""

import errno
import fcntl
import math
import os
import re
import shutil
import uuid
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import yaml

from dextrah.training.errors import RecipeError


def pbt_disabled(cmd: list[str]) -> bool:
    """Validate the final boolean/numeric override and report an explicit opt-out."""
    enabled_override = None
    for token in cmd:
        key, separator, _ = token.partition("=")
        if separator and key.lstrip("+") == "pbt.enabled":
            enabled_override = token
    if enabled_override is None:
        return False

    # Match dex-rl's numeric-first coercion without importing its training runtime.
    value = enabled_override.partition("=")[2]
    for parse in (int, float, yaml.safe_load):
        try:
            enabled = parse(value)
        except (ValueError, yaml.YAMLError):
            continue
        if isinstance(enabled, (bool, int, float)) and not (
            isinstance(enabled, float) and not math.isfinite(enabled)
        ):
            return not bool(enabled)
        break
    raise RecipeError(
        f"Invalid PBT enable override {enabled_override!r}: expected a boolean or finite number"
    )


def normalize_pbt_command(cmd: list[str]) -> list[str]:
    """Canonicalize PBT overrides for the dex-rl parser, which expects bare keys."""
    normalized = []
    for token in cmd:
        key, separator, value = token.partition("=")
        key = key.lstrip("+")
        if separator and key.startswith("pbt."):
            token = f"{key}={value}"
        normalized.append(token)
    return normalized


_PYTORCH_ZIP_HEADER = b"PK\x03\x04"
_PYTORCH_CHECKPOINT_MEMBERS = frozenset(("data.pkl", "version"))
_ZIP_END_RECORD_SIGNATURE = b"PK\x05\x06"
_ZIP_END_RECORD_SIZE = 22
_ZIP_MAX_COMMENT_SIZE = (1 << 16) - 1


def checkpoint_is_complete(path: Path) -> bool:
    """Whether a candidate has a complete current-format torch.save archive.

    A checkpoint writer creates the local ZIP header before its central
    directory. A matching header with no readable directory is therefore an
    interrupted write and can be skipped. Anything else is an unexpected
    checkpoint format and must fail loudly.

    Raises:
        OSError: if the candidate cannot be read.
        RecipeError: if the candidate is not a current-format PyTorch archive.
    """
    with path.open("rb") as checkpoint_file:
        header = checkpoint_file.read(len(_PYTORCH_ZIP_HEADER))
        if len(header) < len(_PYTORCH_ZIP_HEADER):
            if _PYTORCH_ZIP_HEADER.startswith(header):
                print(f"[launch] ignoring incomplete checkpoint: {path}")
                return False
            raise RecipeError(f"unsupported checkpoint format: {path}")
        if header != _PYTORCH_ZIP_HEADER:
            raise RecipeError(f"unsupported checkpoint format: {path}")

        checkpoint_file.seek(0, os.SEEK_END)
        size = checkpoint_file.tell()
        tail_size = min(size, _ZIP_END_RECORD_SIZE + _ZIP_MAX_COMMENT_SIZE)
        checkpoint_file.seek(-tail_size, os.SEEK_END)
        tail = checkpoint_file.read()

    # A partial writer can contain an earlier signature-like tail. Requiring
    # the exact terminal record keeps that case skippable; zipfile.is_zipfile
    # would promote it to completed corruption and stop checkpoint fallback.
    end_record = tail.rfind(_ZIP_END_RECORD_SIGNATURE)
    if end_record < 0 or end_record + _ZIP_END_RECORD_SIZE > len(tail):
        print(f"[launch] ignoring incomplete checkpoint: {path}")
        return False
    comment_size = int.from_bytes(tail[end_record + 20 : end_record + 22], "little")
    if end_record + _ZIP_END_RECORD_SIZE + comment_size != len(tail):
        print(f"[launch] ignoring incomplete checkpoint: {path}")
        return False

    try:
        with zipfile.ZipFile(path) as archive:
            members = archive.namelist()
    except zipfile.BadZipFile as error:
        raise RecipeError(f"corrupt checkpoint archive: {path}") from error

    archive_roots: set[str] = set()
    relative_members: set[str] = set()
    for member in members:
        parts = member.rstrip("/").split("/")
        if not parts[0]:
            raise RecipeError(f"unsupported checkpoint format: {path}")
        archive_roots.add(parts[0])
        if member.endswith("/"):
            continue
        if len(parts) < 2:
            raise RecipeError(f"unsupported checkpoint format: {path}")
        relative_members.add("/".join(parts[1:]))
    if len(archive_roots) != 1 or not _PYTORCH_CHECKPOINT_MEMBERS <= relative_members:
        raise RecipeError(f"unsupported checkpoint format: {path}")
    return True


def _restart_generation(request: dict[str, object]) -> int:
    """Validate and return the recipient generation carried by a request."""
    pbt_state = request.get("pbt_state")
    if not isinstance(pbt_state, dict) or "generation" not in pbt_state:
        raise RecipeError("PBT restart request is missing pbt_state.generation")
    generation = pbt_state["generation"]
    if isinstance(generation, bool) or not isinstance(generation, int):
        raise RecipeError(f"PBT restart generation must be an integer, got {generation!r}")
    if generation < 0:
        raise RecipeError(f"PBT restart generation must be non-negative, got {generation}")
    return generation


def pbt_restart_progress(request: dict[str, object]) -> tuple[int, int, int, int]:
    """Return ``(restart_serial, generation, population_steps, training_update)``."""
    pbt_state = request.get("pbt_state")
    if not isinstance(pbt_state, dict):
        raise RecipeError("PBT restart request is missing pbt_state")
    generation = _restart_generation(request)
    values = []
    for key in ("restart_serial", "population_steps", "training_update"):
        if key not in pbt_state:
            raise RecipeError(f"PBT restart request is missing pbt_state.{key}")
        value = pbt_state[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise RecipeError(f"PBT restart {key} must be a non-negative integer, got {value!r}")
        values.append(value)
    return values[0], generation, values[1], values[2]


def pbt_command_progress(cmd: list[str]) -> tuple[int, int, int, int]:
    """Read orchestration and learner clocks from a rendered Hydra command."""
    parsed: dict[str, int] = {}
    for token in cmd:
        key, separator, value = token.partition("=")
        key = key.lstrip("+")
        if not separator or key not in {
            "pbt.generation",
            "pbt.population_steps",
            "pbt.training_update",
            "pbt.restart_serial",
        }:
            continue
        if value == "null" and key == "pbt.training_update":
            parsed[key] = 0
            continue
        try:
            numeric = int(value)
        except ValueError as error:
            raise RecipeError(f"PBT command has invalid {key}: {value!r}") from error
        if numeric < 0 or str(numeric) != value:
            raise RecipeError(f"PBT command has invalid {key}: {value!r}")
        parsed[key] = numeric
    return (
        parsed.get("pbt.restart_serial", 0),
        parsed.get("pbt.generation", 0),
        parsed.get("pbt.population_steps", 0),
        parsed.get("pbt.training_update", 0),
    )


def compare_pbt_progress(
    candidate: tuple[int, int, int, int],
    current: tuple[int, int, int, int],
) -> int | None:
    """Compare durable states, ordering lineages before their learner clocks.

    A new exploit increments ``restart_serial`` and may restore an older donor
    clock.  Within one serial, generation, frames, and updates must remain
    componentwise monotonic.  ``None`` denotes incomparable same-lineage
    clocks and therefore workspace corruption.
    """
    candidate_serial, *candidate_clock = candidate
    current_serial, *current_clock = current
    if candidate_serial != current_serial:
        return 1 if candidate_serial > current_serial else -1
    if candidate_clock == current_clock:
        return 0
    if all(left >= right for left, right in zip(candidate_clock, current_clock, strict=True)):
        return 1
    if all(left <= right for left, right in zip(candidate_clock, current_clock, strict=True)):
        return -1
    return None


def validate_pbt_restart_request(request: dict[str, object]) -> None:
    """Validate the complete launcher-facing PBT restart request schema."""
    checkpoint = request.get("checkpoint")
    experiment_name = request.get("experiment_name")
    new_params = request.get("new_params")
    if not isinstance(checkpoint, str) or not checkpoint:
        raise RecipeError(f"PBT restart checkpoint is invalid: {checkpoint!r}")
    if not isinstance(experiment_name, str) or not experiment_name:
        raise RecipeError(f"PBT restart experiment_name is invalid: {experiment_name!r}")
    if not isinstance(new_params, dict) or not new_params:
        raise RecipeError("PBT restart new_params must be a non-empty mapping")
    for path, value in new_params.items():
        if not isinstance(path, str) or not path:
            raise RecipeError(f"PBT restart has an invalid parameter path: {path!r}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RecipeError(f"PBT restart parameter {path!r} must be numeric, got {value!r}")
        if not math.isfinite(float(value)):
            raise RecipeError(f"PBT restart parameter {path!r} must be finite, got {value!r}")

    pbt_restart_progress(request)
    pbt_state = request["pbt_state"]
    assert isinstance(pbt_state, dict)
    for key in ("parent_policy_idx", "exploit_token"):
        if key not in pbt_state:
            raise RecipeError(f"PBT restart request is missing pbt_state.{key}")
    parent = pbt_state["parent_policy_idx"]
    if parent is not None and (
        isinstance(parent, bool) or not isinstance(parent, int) or parent < 0
    ):
        raise RecipeError(
            f"PBT restart parent_policy_idx must be null or a non-negative integer, got {parent!r}"
        )
    exploit_token = pbt_state["exploit_token"]
    if not isinstance(exploit_token, str) or not exploit_token:
        raise RecipeError(
            f"PBT restart exploit_token must be a non-empty string, got {exploit_token!r}"
        )
    run_id = request.get("wandb_run_id")
    if run_id is not None and (not isinstance(run_id, str) or not run_id):
        raise RecipeError(f"PBT request has invalid wandb_run_id: {run_id!r}")


def validated_restart_pin(cmd: list[str], checkpoint: object) -> Path:
    """Resolve an observer-created pin without permitting broad deletion."""
    values: dict[str, str] = {}
    for token in cmd:
        key, separator, value = token.partition("=")
        key = key.lstrip("+")
        if separator and key in ("pbt.workspace", "pbt.policy_idx"):
            values[key] = value
    missing = [key for key in ("pbt.workspace", "pbt.policy_idx") if key not in values]
    if missing:
        raise RecipeError(
            f"PBT command is missing launcher identity needed for pin cleanup: {missing}"
        )
    workspace = Path(values["pbt.workspace"]).expanduser().resolve()
    policy_idx = int(values["pbt.policy_idx"])
    expected_dir = (workspace / f"{policy_idx:03d}" / "restart_checkpoints").resolve()
    pin = Path(str(checkpoint)).expanduser().resolve()
    if pin.parent != expected_dir or not pin.name.startswith("restart_") or pin.suffix != ".pth":
        raise RecipeError(f"Refusing PBT pin outside {expected_dir}: {pin}")
    if not pin.is_file():
        raise RecipeError(f"PBT restart pin does not exist: {pin}")
    if not checkpoint_is_complete(pin):
        raise RecipeError(f"PBT restart pin is incomplete: {pin}")
    return pin


def release_restart_pin(pin: Path) -> None:
    """Best-effort retirement after the launcher no longer references a pin."""
    try:
        pin.unlink(missing_ok=True)
    except OSError as error:
        print(f"[launch] WARNING: could not retire stale PBT pin {pin}: {error}")


class PbtSupervisor:
    """Durable owner of one policy's child process and restart lineage.

    The observer intentionally exits the training child at every exploit.
    Keeping the rebuilt command only in the parent process would lose all
    mutations and the recipient clock when OSMO restarts that parent.  This
    supervisor holds a policy-scoped lock across child relaunches and commits
    each accepted request to shared storage before retiring the previous pin.
    Recovery also takes the worker's ownership lock so a surviving child
    cannot publish concurrently with reconciliation or pin cleanup.
    """

    _VERSION = 1

    def __init__(self, cmd: list[str]) -> None:
        values: dict[str, str] = {}
        for token in cmd:
            key, separator, value = token.partition("=")
            key = key.lstrip("+")
            if separator and key in (
                "pbt.workspace",
                "pbt.policy_idx",
                "pbt.population_id",
            ):
                values[key] = value
        identity_keys = {"pbt.workspace", "pbt.policy_idx", "pbt.population_id"}
        present = identity_keys & values.keys()
        if pbt_disabled(cmd) or not present:
            self.enabled = False
            self.policy_dir = None
            self.restart_file = None
            self.state_file = None
            self.completed_file = None
            self.wandb_identity_file = None
            self.wandb_run_id = None
            self.completed = False
            self._lock_stream = None
            self.active_request = None
            self.active_pin = None
            return
        missing = identity_keys - values.keys()
        if missing:
            raise RecipeError(f"PBT supervisor identity is incomplete; missing {sorted(missing)}")

        self.enabled = True
        self.workspace = Path(values["pbt.workspace"]).expanduser().resolve()
        self.policy_idx = int(values["pbt.policy_idx"])
        self.population_id = values["pbt.population_id"]
        self.policy_dir = self.workspace / f"{self.policy_idx:03d}"
        self.restart_file = self.policy_dir / "restart_request.yaml"
        self.state_file = self.policy_dir / "supervisor.yaml"
        self.completed_file = self.policy_dir / "completed.yaml"
        self.wandb_identity_file = self.policy_dir / "wandb_identity.yaml"
        self.wandb_run_id: str | None = None
        self.completed = False
        self._lock_stream = None
        self.active_request: dict[str, object] | None = None
        self.active_pin: Path | None = None

    def __enter__(self) -> "PbtSupervisor":
        if not self.enabled:
            return self
        assert self.policy_dir is not None
        self.policy_dir.mkdir(parents=True, exist_ok=True)
        lock_stream = open(self.policy_dir / "supervisor.lock", "a+", encoding="utf-8")
        try:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            lock_stream.close()
            raise RuntimeError(
                f"PBT policy {self.policy_idx} already has a live supervisor in {self.workspace}"
            ) from error
        self._lock_stream = lock_stream
        try:
            with self._worker_ownership():
                assert self.completed_file is not None
                if self.completed_file.is_file():
                    marker = self._load_mapping(self.completed_file, "completion marker")
                    if marker.get("version") != self._VERSION:
                        raise RecipeError(
                            f"Unsupported PBT completion marker version: {marker.get('version')!r}"
                        )
                    if marker.get("population_id") != self.population_id:
                        raise RecipeError(
                            "PBT completion marker belongs to another population: "
                            f"{marker.get('population_id')!r}"
                        )
                    if marker.get("policy_idx") != self.policy_idx:
                        raise RecipeError(
                            "PBT completion marker belongs to policy "
                            f"{marker.get('policy_idx')!r}, expected {self.policy_idx}"
                        )
                    self.completed = True
                    self._prune_unreferenced_pins(set())
                    return self
                self._refresh_recovery(local_checkpoint=None, current_progress=None)
            return self
        except BaseException:
            self._release_lock()
            raise

    def refresh_recovery(
        self,
        *,
        local_checkpoint: str | None = None,
        current_progress: tuple[int, int, int, int] | None = None,
    ) -> dict[str, object] | None:
        """Reconcile shared recovery only after the worker releases ownership.

        Args:
            local_checkpoint: Complete checkpoint from the current child's
                post-exploit checkpoint window. Its filename carries dex-rl's
                completed-update count.
            current_progress: Current command's restart serial, generation,
                population steps, and completed updates; omitted at startup.

        Returns:
            The pinned durable request when shared state wins, or ``None``
            when the caller should keep its local retry command. Shared state
            wins ties because it also acknowledges processed generations.
        """
        if not self.enabled:
            return None
        with self._worker_ownership():
            return self._refresh_recovery(
                local_checkpoint=local_checkpoint, current_progress=current_progress
            )

    def _refresh_recovery(
        self,
        *,
        local_checkpoint: str | None,
        current_progress: tuple[int, int, int, int] | None,
    ) -> dict[str, object] | None:
        self.wandb_run_id = self._load_wandb_identity()
        self.active_request = self._load_state()
        if self.active_request is not None:
            validate_pbt_restart_request(self.active_request)
            self._request_progress(self.active_request)

        assert self.restart_file is not None
        pending: dict[str, object] | None = None
        pending_error: RecipeError | None = None
        pending_pin: Path | None = None
        if self.restart_file.is_file():
            pending = self._load_mapping(self.restart_file, "restart request")
            try:
                validate_pbt_restart_request(pending)
                self._request_progress(pending)
                pending_pin = validated_restart_pin(
                    [
                        f"pbt.workspace={self.workspace}",
                        f"pbt.policy_idx={self.policy_idx}",
                    ],
                    pending.get("checkpoint"),
                )
            except RecipeError as error:
                # A newer recovery checkpoint can prove that the child
                # restored and progressed beyond an observer request whose
                # pin publication was interrupted.  Retain enough clock
                # information to make that decision, but never guess when
                # even the request progress is malformed.
                self._request_progress(pending)
                pending_error = error

        recovery = self._latest_population_request()
        if recovery is not None:
            validate_pbt_restart_request(recovery)
            self._request_progress(recovery)

        if pending_error is not None:
            proven_successors = [
                candidate
                for candidate in (self.active_request, recovery)
                if candidate is not None and self._is_newer(candidate, pending)
            ]
            if not proven_successors:
                raise pending_error
            # A strictly newer durable state makes the damaged pending
            # request obsolete.  Its file is retired below or by commit().
            pending = None
            pending_pin = None

        if pending is not None and self.active_request is not None:
            active_state = self.active_request.get("pbt_state")
            pending_state = pending.get("pbt_state")
            assert isinstance(active_state, dict)
            assert isinstance(pending_state, dict)
            same_identity = active_state.get("exploit_token") == pending_state.get(
                "exploit_token"
            ) and pending.get("checkpoint") == self.active_request.get("checkpoint")
            if same_identity and pending != self.active_request:
                raise RecipeError(
                    "PBT pending request reuses the active exploit "
                    "token/checkpoint with a divergent payload"
                )

        lineage_candidates = [
            (name, candidate)
            for name, candidate in (
                ("active", self.active_request),
                ("pending", pending),
                ("recovery", recovery),
            )
            if candidate is not None
        ]
        for index, (left_name, left) in enumerate(lineage_candidates):
            left_serial = self._request_progress(left)[0]
            for right_name, right in lineage_candidates[index + 1 :]:
                if self._request_progress(right)[0] != left_serial:
                    continue
                mismatches = [
                    field
                    for field in ("new_params", "experiment_name")
                    if left.get(field) != right.get(field)
                ]
                left_run_id = left.get("wandb_run_id")
                right_run_id = right.get("wandb_run_id")
                if (
                    left_run_id is not None
                    and right_run_id is not None
                    and left_run_id != right_run_id
                ):
                    mismatches.append("wandb_run_id")
                if mismatches:
                    raise RecipeError(
                        "PBT same-restart-serial states disagree on "
                        f"lineage fields {mismatches}: {left_name} vs "
                        f"{right_name}, restart_serial={left_serial}"
                    )

        selected = self.active_request
        selected_kind = "active"
        if pending is not None and self._is_newer(pending, selected):
            selected = pending
            selected_kind = "pending"
        if recovery is not None and self._is_newer(recovery, selected):
            selected = recovery
            selected_kind = "recovery"

        if selected is not None:
            selected_progress = self._request_progress(selected)
            for candidate_name, candidate in (
                ("active", self.active_request),
                ("pending", pending),
                ("recovery", recovery),
            ):
                if candidate is None or candidate is selected:
                    continue
                candidate_progress = self._request_progress(candidate)
                relation = compare_pbt_progress(
                    selected_progress,
                    candidate_progress,
                )
                if relation is None or relation < 0:
                    raise RecipeError(
                        "PBT durable clocks are incomparable: "
                        f"selected={selected_progress}, "
                        f"{candidate_name}={candidate_progress}"
                    )

        # If a pending request was not selected, only an identical active
        # request or a strictly newer selected state can safely supersede
        # it.  Incomparable/regressing clocks indicate workspace damage.
        if pending is not None and selected is not pending:
            duplicate_active = pending == self.active_request
            if not duplicate_active and (selected is None or not self._is_newer(selected, pending)):
                raise RecipeError(
                    "PBT pending request is not strictly superseded by the selected durable state"
                )
            pending = None
            pending_pin = None

        if selected is not None and current_progress is not None:
            selected_progress = self._request_progress(selected)
            relation = compare_pbt_progress(selected_progress, current_progress)
            if relation is None:
                raise RecipeError(
                    "PBT durable clocks are incomparable: "
                    f"command={current_progress}, shared={selected_progress}"
                )
            if relation < 0:
                return None
            if local_checkpoint is not None and selected_progress[0] == current_progress[0]:
                # CheckpointManager._save embeds the completed-update count.
                # Copies across filesystems change mtime without adding progress.
                match = re.fullmatch(
                    r"last_.*_ep_(\d+)_rew_[^/]+\.pth", Path(local_checkpoint).name
                )
                if match is None:
                    raise RecipeError(
                        f"Cannot read PBT retry checkpoint update from {local_checkpoint}"
                    )
                if int(match[1]) > selected_progress[3]:
                    # Keep the old token: adopting shared state first would
                    # make this local resume look like a donor restore.
                    return None

        if selected_kind != "active":
            # The predecessor pin is optional once a strictly newer state
            # has proved forward progress.  Load it when healthy so
            # commit() can retire it, but never let an obsolete missing or
            # corrupt pin prevent recovery through the successor.
            if self.active_request is not None:
                try:
                    self.active_pin = validated_restart_pin(
                        [
                            f"pbt.workspace={self.workspace}",
                            f"pbt.policy_idx={self.policy_idx}",
                        ],
                        self.active_request.get("checkpoint"),
                    )
                except RecipeError:
                    self.active_pin = None

            assert selected is not None
            if selected_kind == "pending":
                assert pending_pin is not None
                successor_pin = pending_pin
            else:
                source = Path(str(selected["checkpoint"]))
                successor_pin = self._pin_checkpoint(source)
                selected["checkpoint"] = str(successor_pin)
            # If commit fails after os.replace(supervisor.yaml), deleting
            # this pin would corrupt the newly durable state.  Leave it in
            # place on ambiguity; a later locked startup safely prunes
            # unreferenced crash-window pins.
            self.commit(selected, successor_pin)
        elif self.active_request is not None:
            # No successor proves forward progress, so the active state is
            # the only recovery source and its pin must be intact.
            self.active_pin = validated_restart_pin(
                [
                    f"pbt.workspace={self.workspace}",
                    f"pbt.policy_idx={self.policy_idx}",
                ],
                self.active_request.get("checkpoint"),
            )

        if self.restart_file.is_file() and pending is None:
            self.restart_file.unlink()
            self._fsync_policy_dir()
        preserved_pins = {self.active_pin} if self.active_pin is not None else set()
        if self.restart_file.is_file():
            pending = self._load_mapping(self.restart_file, "restart request")
            validate_pbt_restart_request(pending)
            preserved_pins.add(
                validated_restart_pin(
                    [
                        f"pbt.workspace={self.workspace}",
                        f"pbt.policy_idx={self.policy_idx}",
                    ],
                    pending.get("checkpoint"),
                )
            )
        self._prune_unreferenced_pins(preserved_pins)
        return self.active_request

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        del exc_type, exc_value, traceback
        self._release_lock()

    def _release_lock(self) -> None:
        if self._lock_stream is not None:
            fcntl.flock(self._lock_stream.fileno(), fcntl.LOCK_UN)
            self._lock_stream.close()
            self._lock_stream = None

    @contextmanager
    def _worker_ownership(self) -> Iterator[None]:
        """Exclude surviving workers during recovery; release before child launch."""
        if self._lock_stream is None:
            raise RuntimeError("PBT recovery requires the supervisor lock")
        assert self.policy_dir is not None
        with open(self.policy_dir / "owner.lock", "a+", encoding="utf-8") as stream:
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(
                    f"PBT policy {self.policy_idx} still has a live worker "
                    f"in {self.workspace}; recovery requires that worker to stop"
                ) from error
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def _load_mapping(self, path: Path, description: str) -> dict[str, object]:
        with open(path, encoding="utf-8") as stream:
            value = yaml.safe_load(stream)
        if not isinstance(value, dict):
            raise RecipeError(
                f"PBT {description} must be a mapping, got {type(value).__name__}: {path}"
            )
        return value

    def _load_state(self) -> dict[str, object] | None:
        assert self.state_file is not None
        if not self.state_file.is_file():
            return None
        state = self._load_mapping(self.state_file, "supervisor state")
        if state.get("version") != self._VERSION:
            raise RecipeError(f"Unsupported PBT supervisor state version: {state.get('version')!r}")
        if state.get("population_id") != self.population_id:
            raise RecipeError(
                "PBT supervisor state belongs to another population: "
                f"{state.get('population_id')!r}"
            )
        if state.get("policy_idx") != self.policy_idx:
            raise RecipeError(
                "PBT supervisor state belongs to policy "
                f"{state.get('policy_idx')!r}, expected {self.policy_idx}"
            )
        request = state.get("request")
        if not isinstance(request, dict):
            raise RecipeError("PBT supervisor state is missing a request mapping")
        return request

    def _load_wandb_identity(self) -> str | None:
        assert self.wandb_identity_file is not None
        if not self.wandb_identity_file.is_file():
            return None
        identity = self._load_mapping(self.wandb_identity_file, "W&B identity")
        if identity.get("population_id") != self.population_id:
            raise RecipeError(
                f"PBT W&B identity belongs to another population: {identity.get('population_id')!r}"
            )
        if identity.get("policy_idx") != self.policy_idx:
            raise RecipeError(
                "PBT W&B identity belongs to policy "
                f"{identity.get('policy_idx')!r}, expected {self.policy_idx}"
            )
        run_id = identity.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            raise RecipeError(f"PBT W&B identity has invalid run_id: {run_id!r}")
        return run_id

    def refresh_wandb_identity(self) -> None:
        """Adopt an identity the just-finished first child persisted."""
        if not self.enabled:
            return
        run_id = self._load_wandb_identity()
        if run_id is None:
            return
        if self.wandb_run_id is not None and self.wandb_run_id != run_id:
            raise RecipeError(f"PBT W&B identity changed from {self.wandb_run_id!r} to {run_id!r}")
        self.wandb_run_id = run_id

    def is_local_recovery_candidate(self, checkpoint: Path, *, restart_serial: int) -> bool:
        """Match the recorded run identity before considering local progress.

        The launcher cannot infer ownership from experiment names: independent
        local policies may use the same recipe name. The run config is written
        before training and records the policy and its starting restart serial.
        """
        config_path = checkpoint.parent.parent / "configs" / "dex_rl_exp.yaml"
        if not config_path.is_file():
            print(f"[launch] ignoring checkpoint without recorded PBT identity: {checkpoint}")
            return False
        config = self._load_mapping(config_path, "recorded run config")
        pbt = config.get("pbt")
        # Initial run configs may omit lineage state; mutation restarts state the serial.
        if (
            not isinstance(pbt, dict)
            or not pbt.get("enabled")
            or pbt.get("population_id") != self.population_id
            or pbt.get("policy_idx") != self.policy_idx
            or pbt.get("restart_serial", 0) != restart_serial
            or not isinstance(pbt.get("workspace"), str)
            or Path(pbt["workspace"]).expanduser().resolve() != self.workspace
        ):
            print(f"[launch] ignoring checkpoint from another PBT policy or lineage: {checkpoint}")
            return False
        return True

    @staticmethod
    def _request_progress(request: dict[str, object]) -> tuple[int, int, int, int]:
        return pbt_restart_progress(request)

    def _is_newer(
        self,
        candidate: dict[str, object],
        current: dict[str, object] | None,
    ) -> bool:
        if current is None:
            return True
        candidate_progress = self._request_progress(candidate)
        current_progress = self._request_progress(current)
        return compare_pbt_progress(candidate_progress, current_progress) == 1

    def _latest_population_request(self) -> dict[str, object] | None:
        """Recover the newest boundary or periodic shared self-checkpoint."""
        assert self.policy_dir is not None
        candidates: list[dict[str, object]] = []
        metadata = sorted(
            (path for path in self.policy_dir.glob("*.yaml") if path.stem.isdigit()),
            key=lambda path: int(path.stem),
            reverse=True,
        )
        for path in metadata:
            try:
                snapshot = self._load_mapping(path, "population snapshot")
            except FileNotFoundError:
                continue
            if snapshot.get("population_id") != self.population_id:
                raise RecipeError(
                    f"PBT snapshot {path} belongs to another population: "
                    f"{snapshot.get('population_id')!r}"
                )
            if snapshot.get("policy_idx") != self.policy_idx:
                raise RecipeError(
                    f"PBT snapshot {path} belongs to policy {snapshot.get('policy_idx')!r}"
                )
            generation = snapshot.get("generation")
            resume_generation = snapshot.get("resume_generation")
            population_steps = snapshot.get("population_steps")
            update = snapshot.get("update")
            params = snapshot.get("params")
            experiment_name = snapshot.get("experiment_name")
            parent_policy_idx = snapshot.get("parent_policy_idx")
            restart_serial = snapshot.get("restart_serial")
            if generation != int(path.stem):
                raise RecipeError(f"PBT snapshot {path} declares generation {generation!r}")
            if (
                isinstance(resume_generation, bool)
                or not isinstance(resume_generation, int)
                or not 0 <= resume_generation <= generation
            ):
                raise RecipeError(
                    f"PBT snapshot {path} has invalid resume_generation: {resume_generation!r}"
                )
            if not isinstance(params, dict) or not isinstance(experiment_name, str):
                raise RecipeError(f"PBT snapshot {path} has invalid params/name")
            for name, value in (
                ("population_steps", population_steps),
                ("update", update),
                ("restart_serial", restart_serial),
            ):
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise RecipeError(f"PBT snapshot {path} has invalid {name}: {value!r}")
            checkpoint_stem = f"{generation:06d}"
            checkpoint_name = (
                f"{checkpoint_stem}.pth"
                if restart_serial == 0
                else f"{checkpoint_stem}.r{restart_serial:06d}.pth"
            )
            checkpoint = (path.parent / checkpoint_name).resolve()
            declared_checkpoint = Path(str(snapshot.get("checkpoint"))).expanduser().resolve()
            if declared_checkpoint != checkpoint:
                raise RecipeError(
                    f"PBT snapshot {path} points to {declared_checkpoint}, expected {checkpoint}"
                )
            if not checkpoint.is_file():
                continue
            if not checkpoint_is_complete(checkpoint):
                raise RecipeError(f"PBT snapshot checkpoint is incomplete: {checkpoint}")
            candidates.append(
                {
                    "new_params": params,
                    "checkpoint": str(checkpoint),
                    "experiment_name": experiment_name,
                    "pbt_state": {
                        "restart_serial": restart_serial,
                        "generation": resume_generation,
                        "population_steps": population_steps,
                        "parent_policy_idx": parent_policy_idx,
                        "exploit_token": f"recovery-{uuid.uuid4().hex}",
                        "training_update": update,
                    },
                    **(
                        {"wandb_run_id": snapshot["wandb_run_id"]}
                        if snapshot.get("wandb_run_id")
                        else {}
                    ),
                }
            )

        recovery_path = self.policy_dir / "recovery.yaml"
        if recovery_path.is_file():
            recovery = self._load_mapping(recovery_path, "recovery metadata")
            if recovery.get("version") != 1:
                raise RecipeError(
                    f"PBT recovery metadata has unsupported version: {recovery.get('version')!r}"
                )
            if recovery.get("population_id") != self.population_id:
                raise RecipeError(
                    "PBT recovery metadata belongs to another population: "
                    f"{recovery.get('population_id')!r}"
                )
            if recovery.get("policy_idx") != self.policy_idx:
                raise RecipeError(
                    "PBT recovery metadata belongs to policy "
                    f"{recovery.get('policy_idx')!r}, expected {self.policy_idx}"
                )
            generation = recovery.get("generation")
            population_steps = recovery.get("population_steps")
            update = recovery.get("update")
            restart_serial = recovery.get("restart_serial")
            for name, value in (
                ("generation", generation),
                ("population_steps", population_steps),
                ("update", update),
                ("restart_serial", restart_serial),
            ):
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise RecipeError(f"PBT recovery metadata has invalid {name}: {value!r}")
            params = recovery.get("params")
            experiment_name = recovery.get("experiment_name")
            if not isinstance(params, dict) or not isinstance(experiment_name, str):
                raise RecipeError("PBT recovery metadata has invalid params/name")
            checkpoint = Path(str(recovery.get("checkpoint"))).expanduser().resolve()
            expected_dir = (self.policy_dir / "recovery_checkpoints").resolve()
            if (
                checkpoint.parent != expected_dir
                or not checkpoint.name.startswith("recovery_")
                or checkpoint.suffix != ".pth"
            ):
                raise RecipeError(
                    f"PBT recovery checkpoint is outside {expected_dir}: {checkpoint}"
                )
            if not checkpoint.is_file():
                raise RecipeError(f"PBT recovery checkpoint is missing: {checkpoint}")
            if not checkpoint_is_complete(checkpoint):
                raise RecipeError(f"PBT recovery checkpoint is incomplete: {checkpoint}")
            candidates.append(
                {
                    "new_params": params,
                    "checkpoint": str(checkpoint),
                    "experiment_name": experiment_name,
                    "pbt_state": {
                        "restart_serial": restart_serial,
                        "generation": generation,
                        "population_steps": population_steps,
                        "parent_policy_idx": recovery.get("parent_policy_idx"),
                        "exploit_token": f"recovery-{uuid.uuid4().hex}",
                        "training_update": update,
                    },
                    **(
                        {"wandb_run_id": recovery["wandb_run_id"]}
                        if recovery.get("wandb_run_id")
                        else {}
                    ),
                }
            )

        newest: dict[str, object] | None = None
        for candidate in candidates:
            if self._is_newer(candidate, newest):
                newest = candidate
        return newest

    def _pin_checkpoint(self, checkpoint: Path) -> Path:
        """Create an immutable supervisor-owned pin for snapshot recovery."""
        assert self.policy_dir is not None
        pin_dir = self.policy_dir / "restart_checkpoints"
        pin_dir_existed = pin_dir.is_dir()
        pin_dir.mkdir(parents=True, exist_ok=True)
        if not pin_dir_existed:
            self._fsync_policy_dir()
        identifier = uuid.uuid4().hex
        pending = pin_dir / f".{identifier}.tmp"
        pinned = pin_dir / f"restart_{identifier}.pth"
        renamed = False
        try:
            try:
                os.link(checkpoint, pending)
            except OSError as error:
                if error.errno != errno.EXDEV:
                    raise
                shutil.copyfile(checkpoint, pending)
                with open(pending, "rb") as stream:
                    os.fsync(stream.fileno())
            os.replace(pending, pinned)
            renamed = True
            self._fsync_directory(pin_dir)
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

    def pending_request(self) -> dict[str, object] | None:
        """Return a durable observer request that is not already committed."""
        if not self.enabled:
            return None
        assert self.restart_file is not None
        if not self.restart_file.is_file():
            return None
        request = self._load_mapping(self.restart_file, "restart request")
        if self.active_request is not None:
            active_state = self.active_request.get("pbt_state")
            pending_state = request.get("pbt_state")
            same_identity = (
                isinstance(active_state, dict)
                and isinstance(pending_state, dict)
                and active_state.get("exploit_token") == pending_state.get("exploit_token")
                and request.get("checkpoint") == self.active_request.get("checkpoint")
            )
            if same_identity and request != self.active_request:
                raise RecipeError(
                    "PBT pending request reuses the active exploit "
                    "token/checkpoint with a divergent payload"
                )
            if request == self.active_request:
                self.restart_file.unlink()
                self._fsync_policy_dir()
                return None
        return request

    def commit(self, request: dict[str, object], pin: Path) -> None:
        """Commit a validated request before releasing its predecessor."""
        if not self.enabled:
            raise RuntimeError("cannot commit state for a disabled PBT supervisor")
        assert self.state_file is not None
        assert self.restart_file is not None
        validate_pbt_restart_request(request)
        declared_pin = Path(str(request["checkpoint"])).expanduser().resolve()
        if declared_pin != pin.resolve():
            raise RecipeError(f"PBT request points to {declared_pin}, not its validated pin {pin}")
        request_run_id = request.get("wandb_run_id")
        state = {
            "version": self._VERSION,
            "population_id": self.population_id,
            "policy_idx": self.policy_idx,
            "request": request,
        }
        staged = self.state_file.with_suffix(".yaml.tmp")
        try:
            with open(staged, "w", encoding="utf-8") as stream:
                yaml.safe_dump(state, stream, sort_keys=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(staged, self.state_file)
            self._fsync_policy_dir()
        except BaseException:
            staged.unlink(missing_ok=True)
            raise

        previous_pin = self.active_pin
        self.active_request = request
        self.active_pin = pin
        if request_run_id is not None:
            assert isinstance(request_run_id, str)
            self.wandb_run_id = request_run_id
        self.restart_file.unlink(missing_ok=True)
        if previous_pin is not None and previous_pin != pin:
            release_restart_pin(previous_pin)
        self._fsync_policy_dir()
        self._prune_unreferenced_pins({pin})

    def complete(self) -> None:
        """Clear durable lineage only after the child finishes normally."""
        if not self.enabled:
            return
        assert self.state_file is not None
        assert self.restart_file is not None
        assert self.completed_file is not None
        marker = {
            "version": self._VERSION,
            "population_id": self.population_id,
            "policy_idx": self.policy_idx,
        }
        staged = self.completed_file.with_suffix(".yaml.tmp")
        try:
            with open(staged, "w", encoding="utf-8") as stream:
                yaml.safe_dump(marker, stream, sort_keys=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(staged, self.completed_file)
            self._fsync_policy_dir()
        except BaseException:
            staged.unlink(missing_ok=True)
            raise
        self.state_file.unlink(missing_ok=True)
        self.restart_file.unlink(missing_ok=True)
        self._fsync_policy_dir()
        if self.active_pin is not None:
            release_restart_pin(self.active_pin)
        self.active_request = None
        self.active_pin = None
        self.completed = True
        self._prune_unreferenced_pins(set())

    def _fsync_policy_dir(self) -> None:
        assert self.policy_dir is not None
        self._fsync_directory(self.policy_dir)

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def _prune_unreferenced_pins(self, preserved: set[Path]) -> None:
        """Retire crash-window pins while holding the policy supervisor lock."""
        assert self.policy_dir is not None
        pin_dir = self.policy_dir / "restart_checkpoints"
        if not pin_dir.is_dir():
            return
        preserved_resolved = {path.resolve() for path in preserved}
        changed = False
        for candidate in pin_dir.iterdir():
            if candidate.resolve() in preserved_resolved:
                continue
            if candidate.name.startswith(".") or (
                candidate.name.startswith("restart_") and candidate.suffix == ".pth"
            ):
                candidate.unlink(missing_ok=True)
                changed = True
        if changed:
            self._fsync_directory(pin_dir)
