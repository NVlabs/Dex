"""The real host's own-run recovery: a fresh launcher restores the bundle its last one saved.

W&B is an in-memory run-file store that keeps what the real one promises and nothing more: a run
file holds its newest upload only, an upload can be lost (a launcher killed between one
``wandb.save`` and the next), and the public API lists a run's files and downloads their current
bytes. The writer is real: dex-rl's ``CheckpointManager`` records the ``TrainingRunConfig`` this
host resolved and saves through the attached ``WandbLogger`` with ``train.py``'s own ADR sidecar
writer. The reader is the host's ``prepare_training_environment`` followed by ``train.py``'s own
ADR-restore block, so the checkpoint, its sidecar and the recorded config meet under the names
the host reads them by.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import wandb
from dex_rl.config import TrainingRunConfig
from dex_rl.utils.checkpoint import (
    CheckpointManager,
    checkpoint_attachment_path,
    resolve_checkpoint,
)
from dex_rl.utils.logger import WandbLogger
from dex_rl.utils.recovery import recover_own_run

from dextrah.deployment.checkpoint_metadata import CheckpointMetadata
from dextrah.training import dex_rl_simulation
from tests.program.adr_env_fake import CPUProgramEnv
from tests.test_pbt_resume_entrypoint import _adr_resume_code

TRAIN = Path(__file__).resolve().parents[1] / "scripts/rl/train.py"
RUN_ID = "host-run"
NAME = "host-experiment"
SIDECAR = f"nn/latest_{NAME}_meta.pkl"


class _RunFiles:
    """One W&B run's files: the training process's ``wandb.save`` and the public API's reads."""

    def __init__(self, run_dir: Path) -> None:
        self.files: dict[str, bytes] = {}
        self.lost: set[str] = set()  # run-file names whose next upload never lands
        self.active = SimpleNamespace(
            id=RUN_ID, dir=str(run_dir), config=SimpleNamespace(update=lambda *a, **k: None)
        )

    def save(self, path: str, base_path: str | None = None, policy: str = "live") -> None:
        name = os.path.relpath(path, base_path)
        if name in self.lost:
            self.lost.discard(name)
            return
        self.files[name] = Path(path).read_bytes()

    def api(self) -> SimpleNamespace:
        store = self

        class _File:
            def __init__(self, name: str) -> None:
                self.name = name

            def download(self, root: str = ".", replace: bool = False, **_: object):
                path = Path(root) / self.name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(store.files[self.name])
                return path.open()

        run = SimpleNamespace(id=RUN_ID, files=lambda *a, **k: [_File(n) for n in store.files])
        return SimpleNamespace(
            viewer=SimpleNamespace(username="ci"),
            project=lambda name, entity=None: SimpleNamespace(id="readable-project"),
            runs=lambda path, filters=None, **_: [run] if filters == {"name": RUN_ID} else [],
        )


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _RunFiles:
    (tmp_path / "wandb_run").mkdir()
    store = _RunFiles(tmp_path / "wandb_run")
    monkeypatch.setattr(wandb, "run", store.active)
    monkeypatch.setattr(wandb, "save", store.save)
    monkeypatch.setattr(wandb, "define_metric", lambda *a, **k: None)
    monkeypatch.setattr(wandb, "Api", store.api)
    monkeypatch.setenv("DEX_RL_RECOVERY_CACHE", str(tmp_path / "fresh-host-cache"))
    return store


def _args(seed: int, resume: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        task="Task",
        task_module="external",
        device="cpu",
        seed=seed,
        resume=resume,
        resume_own_wandb_run=True,
        allow_missing_adr_state=False,
        wandb_enabled=True,
        wandb_entity="nvidia",
        wandb_project="recovery-test",
        wandb_run_id=RUN_ID,
        wandb_mode="online",
    )


def _exp(seed: int) -> TrainingRunConfig:
    return TrainingRunConfig(algorithm="ppo", task="Task", num_envs=1, seed=seed)


def _host_sidecar_writer(monkeypatch: pytest.MonkeyPatch, adr_level: float):
    """``train.py``'s ``_make_checkpoint_attachment_writer``, with the env's ADR snapshot faked."""
    tree = ast.parse(TRAIN.read_text())
    make = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_make_checkpoint_attachment_writer"
    )
    namespace = {"checkpoint_attachment_path": checkpoint_attachment_path}
    exec(compile(ast.Module(body=[make], type_ignores=[]), str(TRAIN), "exec"), namespace)
    monkeypatch.setattr(
        "dextrah.training.dex_rl_artifacts.checkpoint_metadata_for_env",
        lambda unwrapped, task: CheckpointMetadata(adr_level=adr_level),
    )
    return namespace["_make_checkpoint_attachment_writer"](SimpleNamespace(unwrapped=None), "Task")


def _first_launcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, seed: int, updates: dict[int, float]
) -> dict[int, bytes]:
    """Rank 0 of the previous launcher: resolve the seed as the host does, record the run
    config, then save the periodic checkpoint of each ``update`` with that ADR level. Returns
    each save's checkpoint bytes."""
    exp = _exp(seed)
    exp.env = {"robot": {"joint_ordering": "physx"}}
    exp.task_overrides = ["physics=physx"]
    dex_rl_simulation.prepare_training_seed(exp, rank_offset=0)
    saved = {}
    for update, adr_level in updates.items():
        manager = CheckpointManager(
            str(tmp_path / "first-launcher" / "nn"),
            NAME,
            save_interval=1,
            checkpoint_attachment_writer=_host_sidecar_writer(monkeypatch, adr_level),
        )
        manager.set_logger(WandbLogger(attach=True))
        manager.save_metadata(exp.to_dict())
        learner = SimpleNamespace(
            checkpoint_state=lambda: {"weights": torch.full((3,), float(update))}
        )
        saved[update] = Path(manager.step(update - 1, {}, learner)).read_bytes()
    return saved


def _restart(
    monkeypatch: pytest.MonkeyPatch, *, seed: int, rank_offset: int
) -> tuple[SimpleNamespace, TrainingRunConfig, SimpleNamespace, list[str], object]:
    """A fresh launcher's rank running the host's pre-launch preparation."""
    args = _args(seed)
    exp = _exp(seed)
    monkeypatch.setattr("dex_rl.utils.launch.register_task", lambda *a: None)
    monkeypatch.setattr("dex_rl.utils.launch.configure_training_cameras", lambda *a: {})
    monkeypatch.setattr(TrainingRunConfig, "from_args", lambda *a: exp)
    # "Task" has no agent yaml: like from_args, its authored yaml is faked (empty)
    monkeypatch.setattr(dex_rl_simulation, "authored_agent_cfg", lambda args: {})
    monkeypatch.setattr("dextrah.assets.trees.task_trees", lambda task_id: {})
    cfg = SimpleNamespace(seed=0, robot=SimpleNamespace(joint_ordering="default"))
    monkeypatch.setattr("dex_rl.utils.env.parse_isaac_env_cfg", lambda *a, **k: cfg)
    monkeypatch.setattr(dex_rl_simulation, "finalize_training_env_cfg", lambda *a, **k: None)
    booted: list[str] = []
    runtime = SimpleNamespace(
        prepare=lambda *a: booted.append("prepare"), launch=lambda *a: booted.append("launch")
    )
    _, _, _, own_run, _ = dex_rl_simulation.prepare_training_environment(
        args, [], [], runtime, rank_offset=rank_offset, asset_roots={}
    )
    return args, exp, cfg, booted, own_run


def test_resume_own_run_host_restores_the_bundle_its_last_save_wrote(
    store: _RunFiles, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = _first_launcher(tmp_path, monkeypatch, seed=42, updates={4: 6.0, 5: 7.0})

    args, exp, cfg, booted, own_run = _restart(monkeypatch, seed=42, rank_offset=0)
    env = CPUProgramEnv()
    dist_ctx = SimpleNamespace(world_size=1, global_rank=0, is_rank0=True)
    resumed_checkpoint = resolve_checkpoint(args.resume, dist_ctx=dist_ctx)
    exec(
        _adr_resume_code(),
        {
            "args_cli": args,
            "pbt_enabled": False,
            "resumed_checkpoint": resumed_checkpoint,
            "env": SimpleNamespace(unwrapped=env),
            "dist_ctx": dist_ctx,
            "os": os,
        },
    )

    assert own_run.bundle.update == 5
    assert args.resume == own_run.bundle.path
    assert Path(args.resume).read_bytes() == saved[5]
    assert str(tmp_path / "fresh-host-cache") in args.resume
    assert env.stepper.num_increments() == 7
    assert exp.env == {"robot.joint_ordering": "physx"}
    assert exp.task_overrides == ["physics=physx"]
    assert cfg.robot.joint_ordering == "physx"
    assert booted == ["prepare", "launch"]


@pytest.mark.parametrize(
    ("recorded", "requested", "rank_offset"),
    [(42, 42, 0), (42, 42, 3), (-1, -1, 3), (42, -1, 0)],
    ids=["same-seed", "same-seed-rank-3", "unseeded-rank-3", "unseeded-restart"],
)
def test_resume_own_run_host_compares_the_requested_seed_on_every_rank(
    store: _RunFiles,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recorded: int,
    requested: int,
    rank_offset: int,
) -> None:
    """The lookup precedes the host's seed resolution: a rank's offset and a time-drawn seed are
    this launch's own, while the bundle records rank 0's seed of the launcher that saved it."""
    _first_launcher(tmp_path, monkeypatch, seed=recorded, updates={5: 7.0})
    args, exp, *_, own_run = _restart(monkeypatch, seed=requested, rank_offset=rank_offset)
    assert own_run.bundle.update == 5
    assert args.resume == own_run.bundle.path
    if requested != -1:
        assert exp.seed == requested + rank_offset


def test_resume_own_run_host_never_adopts_another_seed(
    store: _RunFiles, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _first_launcher(tmp_path, monkeypatch, seed=42, updates={5: 7.0})
    monkeypatch.setattr(
        dex_rl_simulation, "resolve_env_cfg", Mock(side_effect=AssertionError("config resolved"))
    )
    with pytest.raises(RuntimeError, match="records seed 42; this launch requests seed 7"):
        _restart(monkeypatch, seed=7, rank_offset=0)


def test_resume_own_run_host_refuses_a_torn_bundle_before_the_simulator_starts(
    store: _RunFiles, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second save's sidecar never lands: the run holds its checkpoint and manifest beside
    the first save's sidecar, and the restart refuses that pairing, naming the sidecar."""
    _first_launcher(tmp_path, monkeypatch, seed=42, updates={4: 6.0})
    store.lost.add(SIDECAR)
    _first_launcher(tmp_path, monkeypatch, seed=42, updates={5: 7.0})
    monkeypatch.setattr(
        dex_rl_simulation, "resolve_env_cfg", Mock(side_effect=AssertionError("config resolved"))
    )
    with pytest.raises(RuntimeError, match=rf"torn: {SIDECAR} fails its manifest checksum"):
        _restart(monkeypatch, seed=42, rank_offset=0)


def test_resume_own_run_explicit_resume_wins_without_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(wandb, "Api", Mock(side_effect=AssertionError("unexpected lookup")))
    args = _args(42, "/explicit/nn/checkpoint.pth")
    own_run = recover_own_run(args, _exp(42))
    assert args.resume == "/explicit/nn/checkpoint.pth"
    assert own_run.identity.run_id == RUN_ID
    assert own_run.bundle is None


@pytest.mark.parametrize("resume", [None, "/pbt/restart_pin.pth"])
def test_resume_own_run_pbt_refused_before_lookup(
    monkeypatch: pytest.MonkeyPatch,
    resume: str | None,
) -> None:
    monkeypatch.setattr(wandb, "Api", Mock(side_effect=AssertionError("unexpected lookup")))
    exp = TrainingRunConfig(algorithm="ppo", task="Task", num_envs=1, pbt={"enabled": True})
    with pytest.raises(ValueError, match="PBT"):
        recover_own_run(_args(42, resume), exp)


def test_resume_own_run_train_hands_the_recovery_to_training() -> None:
    """``train.py`` passes what the preparation recovered to ``run_sync_training``, which agrees
    the restored bundle across ranks and refuses a logger identity it does not share."""
    main = next(
        node
        for node in ast.parse(TRAIN.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    prepared = next(
        node
        for node in main.body
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "prepare_training_environment"
    )
    assert ast.unparse(prepared.targets[0].elts[3]) == "own_run"
    training = next(
        node.value
        for node in main.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "run_sync_training"
    )
    assert any(
        kw.arg == "own_run" and ast.unparse(kw.value) == "own_run" for kw in training.keywords
    )
