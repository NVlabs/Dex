"""A surviving training worker must exclude supervisor recovery and cleanup."""

import fcntl
import multiprocessing
from collections.abc import Iterator
from contextlib import contextmanager
from multiprocessing.connection import Connection
from pathlib import Path

import pytest
import yaml

from dextrah.training.errors import RecipeError
from dextrah.training.pbt.restart_supervisor import PbtSupervisor


def _hold_worker_lock(policy_dir: Path, connection: Connection) -> None:
    with (policy_dir / "owner.lock").open("a+") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        connection.send("locked")
        connection.recv()
    connection.close()


@contextmanager
def _live_worker(policy_dir: Path) -> Iterator[None]:
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    worker = context.Process(target=_hold_worker_lock, args=(policy_dir, child))
    worker.start()
    child.close()
    try:
        assert parent.poll(10), "worker did not acquire owner.lock"
        assert parent.recv() == "locked"
        yield
    finally:
        if worker.is_alive():
            parent.send("release")
        worker.join(10)
        if worker.is_alive():
            worker.terminate()
            worker.join(10)
        parent.close()
        assert worker.exitcode == 0


def _supervisor(workspace: Path) -> PbtSupervisor:
    return PbtSupervisor(
        [
            f"pbt.workspace={workspace}",
            "pbt.policy_idx=0",
            "pbt.population_id=ownership-test",
        ]
    )


def _unpublished_pins(policy_dir: Path) -> tuple[Path, Path]:
    pin_dir = policy_dir / "restart_checkpoints"
    pin_dir.mkdir(parents=True, exist_ok=True)
    pin = pin_dir / "restart_unpublished.pth"
    partial = pin_dir / ".publication.tmp"
    pin.write_bytes(b"worker checkpoint awaiting request publication")
    partial.write_bytes(b"worker publication in progress")
    return pin, partial


@pytest.mark.parametrize("completed", [False, True])
def test_startup_refuses_surviving_worker_before_pruning(tmp_path: Path, completed: bool) -> None:
    policy_dir = tmp_path / "000"
    pins = _unpublished_pins(policy_dir)
    if completed:
        (policy_dir / "completed.yaml").write_text(
            yaml.safe_dump({"version": 1, "population_id": "ownership-test", "policy_idx": 0})
        )

    with _live_worker(policy_dir):
        with pytest.raises(RuntimeError, match="live.*(worker|owner)"):
            with _supervisor(tmp_path):
                pass
        assert all(pin.is_file() for pin in pins)
        assert not (policy_dir / "supervisor.yaml").exists()

    # Refusal releases supervisor.lock so a later launch can recover normally.
    with _supervisor(tmp_path) as supervisor:
        assert supervisor.completed is completed
        assert not any(pin.exists() for pin in pins)
        # Startup must release owner.lock before launching its own child.
        with _live_worker(policy_dir):
            pass


def test_crash_retry_refuses_surviving_worker_before_pruning(tmp_path: Path) -> None:
    policy_dir = tmp_path / "000"
    with _supervisor(tmp_path) as supervisor:
        pins = _unpublished_pins(policy_dir)
        with _live_worker(policy_dir):
            with pytest.raises(RuntimeError, match="live.*(worker|owner)"):
                supervisor.refresh_recovery(current_progress=(0, 0, 0, 0))
            assert all(pin.is_file() for pin in pins)
            assert not (policy_dir / "supervisor.yaml").exists()
        assert supervisor.refresh_recovery(current_progress=(0, 0, 0, 0)) is None
        assert not any(pin.exists() for pin in pins)
        with _live_worker(policy_dir):
            pass


def test_failed_startup_releases_both_locks(tmp_path: Path) -> None:
    policy_dir = tmp_path / "000"
    policy_dir.mkdir()
    recovery_file = policy_dir / "recovery.yaml"
    recovery_file.write_text("invalid metadata")

    with pytest.raises(RecipeError, match="must be a mapping"):
        with _supervisor(tmp_path):
            pass
    with _live_worker(policy_dir):
        pass
    recovery_file.unlink()
    with _supervisor(tmp_path):
        pass


def test_failed_retry_releases_worker_ownership(tmp_path: Path) -> None:
    policy_dir = tmp_path / "000"
    with _supervisor(tmp_path) as supervisor:
        recovery_file = policy_dir / "recovery.yaml"
        recovery_file.write_text("invalid metadata")
        with pytest.raises(RecipeError, match="must be a mapping"):
            supervisor.refresh_recovery()
        with _live_worker(policy_dir):
            pass
        recovery_file.unlink()
        assert supervisor.refresh_recovery() is None
