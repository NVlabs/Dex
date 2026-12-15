"""Local GPU/W&B restart smoke for the real Dextrah training host.

Uses only the dex-rl-recovery-smoke project of the --wandb_entity you name. Requires a W&B SDK
authenticated with write access to that entity, the simulator environment, an idle visible GPU
and the dex-rl under test importable (this driver reads the run with the same reader the host
uses). Runs stay available for inspection; this smoke never deletes remote data.

The first launcher is killed only once the reader verifies, from the run's own files, the
bundle of the launcher's newest local periodic save. A save's uploads finish in any order, so a
kill inside that window tears the bundle; the restart then refuses it by design (a person
resumes with --resume), and the smoke says so instead of reporting a recovery failure.
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from threading import Event

import wandb
from dex_rl.utils.logger import RunIdentity
from dex_rl.utils.recovery import CACHE_ENV, own_run_checkpoint

PROJECT = "dex-rl-recovery-smoke"
SEED = 42
# A save's ~330 MB checkpoint must finish uploading before the next save replaces it, or the
# run's files keep pairing one save's checkpoint with another's manifest and never verify. At
# 4.5-10 updates/s a 10-update cadence (~2 s) outran the upload for ten minutes, and 100 (~10 s)
# left the probe's own download inside the next save; 300 leaves 30-70 s.
SAVE_INTERVAL = 300


def kill_training(process: subprocess.Popen) -> None:
    """Kill the entire training session, including its asynchronous uploader."""
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=30)


def require_alive(process: subprocess.Popen, log: Path) -> None:
    if process.poll() is not None:
        raise RuntimeError(f"Training exited {process.returncode}; inspect {log}")


def newest_local_save(runs: Path) -> int | None:
    """The update of the newest periodic checkpoint the first launcher wrote locally.

    A best save between periodic boundaries also writes a ``last_*`` file, without a manifest,
    so only updates on the periodic cadence count.
    """
    updates = [
        update
        for path in runs.glob("**/nn/last_*.pth")
        if (match := re.search(r"_ep_(\d+)_rew_", path.name))
        and (update := int(match[1])) % SAVE_INTERVAL == 0
    ]
    return max(updates, default=None)


def verified_update(identity: RunIdentity, cache: Path) -> int | None:
    """The update of the bundle the host's reader verifies from the run's files right now."""
    os.environ[CACHE_ENV] = str(cache)
    bundle = own_run_checkpoint(identity, seed=SEED)
    return None if bundle is None else bundle.update


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wandb_entity", required=True, help="W&B entity to create the smoke runs in"
    )
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    run_id = f"restart-smoke-{uuid.uuid4().hex[:12]}"
    identity = RunIdentity(entity=args.wandb_entity, project=PROJECT, run_id=run_id)
    root = Path(tempfile.mkdtemp(prefix="dex-rl-restart-smoke-"))
    print(f"Smoke run: {identity.ref}; local evidence: {root}", flush=True)
    # Recovery deliberately refuses an unreadable or absent project. Create
    # the scratch project through an ordinary setup run before the first host.
    with wandb.init(entity=args.wandb_entity, project=PROJECT, id=f"{run_id}-setup", mode="online"):
        pass
    command = [
        sys.executable,
        "-u",
        "scripts/rl/train.py",
        "--algorithm",
        "ppo",
        "--task",
        "Dextrah-KukaAllegro-Pose-Lift-Program",
        "--config_path",
        "src/dextrah/envs/kuka_allegro/lift/agents/dex_rl_ppo_cfg.yaml",
        "--num_envs",
        "48",
        "--seed",
        str(SEED),
        "--visualizer",
        "none",
        "--wandb",
        "--wandb_entity",
        args.wandb_entity,
        "--wandb_project",
        PROJECT,
        "--wandb_run_id",
        run_id,
        "--experiment_name",
        run_id,
        "--resume_own_wandb_run",
        "--log_dir_root",
        str(root / "runs"),
        f"save_interval={SAVE_INTERVAL}",
        "rollout_horizon=4",
        "algo_cfg.seq_length=1",
        "algo_cfg.minibatch_size=192",
        "algo_cfg.num_epochs=1",
        "critic.minibatch_size=192",
        "critic.num_epochs=1",
        "env.starting_adr_increments=3",
    ]
    env = os.environ.copy()
    # A fresh launcher has no connection to this driver's W&B service. Sharing
    # it keeps the killed child's run registered and rejects the replacement.
    env.pop("WANDB_SERVICE", None)
    env[CACHE_ENV] = str(root / "cache-first")
    first_log = root / "first.log"
    deadline = time.monotonic() + args.timeout
    with first_log.open("w") as output:
        first = subprocess.Popen(
            command, stdout=output, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        try:
            last_error: Exception | None = None
            while True:
                require_alive(first, first_log)
                local = newest_local_save(root / "runs")
                if local is not None:
                    # A save whose uploads are still landing reads as torn: retry until its
                    # bundle verifies whole. Verifying downloads the checkpoint, so a save that
                    # began meanwhile is uploading now: kill only while the verified save is
                    # still the newest.
                    try:
                        verified = verified_update(identity, root / "cache-probe")
                        if verified == local == newest_local_save(root / "runs"):
                            break
                    except RuntimeError as e:
                        last_error = e
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"The newest local save never verified from the run's files "
                        f"(last reader error: {last_error}); inspect {first_log}"
                    )
                Event().wait(1)
        finally:
            kill_training(first)

    # Read again after the kill, from an empty cache: a save that started between the probe
    # and the kill may have torn the bundle.
    try:
        update = verified_update(identity, root / "cache-after-kill")
    except RuntimeError as e:
        raise RuntimeError(
            "The kill landed while a save was uploading, so the run is torn and a restart "
            f"refuses it by design; rerun the smoke. Reader: {e}"
        ) from e
    assert update is not None and update >= SAVE_INTERVAL, update
    env[CACHE_ENV] = str(root / "cache-fresh-launcher")
    second_log = root / "restart.log"
    with second_log.open("w") as output:
        second = subprocess.Popen(
            command, stdout=output, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        try:
            for _ in range(args.timeout):
                require_alive(second, second_log)
                text = second_log.read_text()
                match = re.search(r"\[resume\] Resuming from update (\d+)", text)
                if match:
                    assert int(match[1]) == update, (match[1], update)
                    assert f"[recovery] resuming {identity.ref} at update {update} " in text
                    assert "[resume] ADR curriculum restored" in text
                    print(
                        f"PASS: fresh launcher restored update {update} and ADR; {second_log}",
                        flush=True,
                    )
                    break
                Event().wait(1)
            else:
                raise TimeoutError(f"Restart never restored the learner; inspect {second_log}")
        finally:
            kill_training(second)


if __name__ == "__main__":
    main()
