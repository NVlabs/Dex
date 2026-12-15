"""The program env on Newton MJWarp: each family that runs on Newton builds through
``gym.make`` and steps on the simulator, and the families it cannot build refuse at build.

The ``gpu`` half runs each id in a Kit child (the CPU suite keeps its runtime), its preset
resolved as every host resolves it (``physics=newton_mjwarp``). KA lift and KA reposing
(which spawns a scaled object per env) step fifty times on seeded random actions with a finite reward that moves across the steps in every env; every other
family steps once.
Every step's observations, reward and measured joint torque are finite, the solver replays
its captured CUDA graph (the env's own guard raises otherwise), no capture leaves memory
to its graph, and the physics manager leaves the decimation to DirectRLEnv's per-substep
loop.
"""

from __future__ import annotations

import os
import subprocess
import sys
import traceback
from pathlib import Path

import pytest
import torch

from dextrah.envs.kuka_allegro.cspace_reposing.program_env_cfg import (
    DextrahKukaAllegroCspaceReposingProgramEnvCfg,
)
from dextrah.envs.program_env_cfg import validate_program_cfg
from tests.program.asset_bindings import bind_probe_assets
from tests.program.newton_capacity import CAPACITY_OVERRIDE, resolve_stated

REPO_ROOT = Path(__file__).resolve().parents[2]
NEWTON_ENVS = 4
NEWTON_PROBE_OK = "NEWTON_SMOKE_PROBE_OK"
# Task-declared trees are bound in the child at the suite pins.
NEWTON_TASKS = (
    ("Dextrah-KukaAllegro-Cspace-Lift-Program", 50),
    ("Dextrah-KukaAllegro-Pose-Lift-Program", 1),
    ("Dextrah-KukaAllegro-Cspace-FMB-Program", 1),
    ("Dextrah-KukaAllegro-Cspace-Reposing-Program", 50),
    ("Dextrah-RizonSharpa-Lift-Program", 1),
    ("Dextrah-RizonSharpa-Cspace-FMB-Program", 1),
    ("Dextrah-RizonSharpa-Cspace-Reposing-Program", 1),
    ("Dextrah-RizonSharpa-Cspace-Reposing-Gravity-Anneal-Program", 1),
    ("Dextrah-RizonSharpa-Cspace-LWTestTube-Program", 1),
    ("Dextrah-RizonSharpa-Cspace-BookshelfShoe-Program", 1),
    ("Dextrah-RizonSharpa-Cspace-MotorRotorInsertion-Program", 1),
    ("Dextrah-RizonSharpa-Cspace-PlugSocket-Program", 1),
)
# Kit first: the gym_setup modules load pxr, and pxr loaded before Kit crashes its launch.
NEWTON_PROBE_BOOTSTRAP = (
    "import sys; task_id, steps = sys.argv[1], int(sys.argv[2]); "
    "from isaaclab.app import AppLauncher; "
    "app = AppLauncher(headless=True, device='cuda:0').app; "
    "from tests.program.test_newton_smoke import run_newton_probe; "
    "run_newton_probe(app, task_id, steps)"
)


@pytest.mark.parametrize(
    "cfg_class", [DextrahKukaAllegroCspaceReposingProgramEnvCfg], ids=["ka-reposing"]
)
def test_newton_smoke_per_env_spawning_tasks_validate_on_newton(cfg_class: type) -> None:
    """KA reposing spawns objects per env (per-env scale); on Newton each env's object is
    the prototype of its own world, so its cfg validates as stated."""
    cfg = resolve_stated(cfg_class(), "newton_mjwarp")
    assert cfg.spawns_objects_per_env() is True
    validate_program_cfg(cfg)


@pytest.mark.gpu
@pytest.mark.parametrize(("task_id", "steps"), NEWTON_TASKS, ids=[t for t, _ in NEWTON_TASKS])
def test_newton_smoke_on_the_simulator(task_id: str, steps: int) -> None:
    """``run_newton_probe`` for ``task_id`` in a Kit child."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    result = subprocess.run(
        [sys.executable, "-c", NEWTON_PROBE_BOOTSTRAP, task_id, str(steps)],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=1800,
        check=False,
    )
    tail = result.stdout[-20000:]
    assert result.returncode == 0, tail
    assert NEWTON_PROBE_OK in result.stdout, tail
    print(next(line for line in result.stdout.splitlines() if NEWTON_PROBE_OK in line))


def rewards_move_over_steps(rewards: torch.Tensor) -> bool:
    """Every env's reward changes across the rollout's steps; ``rewards`` is (steps, envs)."""
    return bool((rewards.std(dim=0) > 0).all())


def test_newton_smoke_child_import_does_not_discover_cases() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from tests.program.test_newton_smoke import run_newton_probe; "
            "assert 'tests.program.conftest' not in sys.modules",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(("task_id", "steps"), NEWTON_TASKS)
def test_newton_smoke_unexpected_missing_file_fails(
    monkeypatch: pytest.MonkeyPatch, task_id: str, steps: int
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    result = subprocess.CompletedProcess(
        args=[],
        returncode=1,
        stdout="NEWTON_SMOKE_ASSET_MISSING unexpected missing robot.usd",
    )
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: result)
    with pytest.raises(AssertionError, match="robot.usd"):
        try:
            test_newton_smoke_on_the_simulator(task_id, steps)
        except pytest.skip.Exception as skipped:
            pytest.fail(f"unexpected missing file was skipped: {skipped}")


def test_newton_smoke_reward_movement_is_per_env_over_steps() -> None:
    """A reward vector frozen over every step fails, even when the envs differ from each
    other; one env whose reward never moves fails too."""
    frozen = torch.tensor([0.0, 1.0, 2.0, 3.0]).repeat(50, 1)
    assert frozen.std() > 0
    assert not rewards_move_over_steps(frozen)
    moving = frozen + torch.linspace(0.0, 1.0, 50).unsqueeze(1)
    assert rewards_move_over_steps(moving)
    moving[:, 2] = 7.0
    assert not rewards_move_over_steps(moving)


def _finite(value: object, where: str) -> None:
    if isinstance(value, dict):
        for name, leaf in value.items():
            _finite(leaf, f"{where}.{name}")
    elif isinstance(value, torch.Tensor) and value.is_floating_point():
        assert torch.isfinite(value).all(), where


def audit_graph_owned_allocations() -> list[str]:
    """Record every Warp CUDA allocation made inside a graph capture and still live when
    that capture ends. Warp instantiates graphs ``AutoFreeOnLaunch``: such memory belongs to
    the graph once freed outside it, which made the physics step fault intermittently."""
    import warp as wp
    from warp._src import context

    live = {}  # ptr -> (size, capture number)
    escaped = []
    captures = [0]

    def wrap(allocator: type) -> None:
        allocate, deallocate = allocator.allocate, allocator.deallocate

        def audited_allocate(self, size):
            ptr = allocate(self, size)
            if self.device.is_capturing:
                live[ptr] = (size, captures[0])
            return ptr

        def audited_deallocate(self, ptr, size):
            live.pop(ptr, None)
            return deallocate(self, ptr, size)

        allocator.allocate, allocator.deallocate = audited_allocate, audited_deallocate

    wrap(context.CudaMempoolAllocator)
    wrap(context.CudaDefaultAllocator)
    capture_begin, capture_end = wp.capture_begin, wp.capture_end

    def audited_begin(*args, **kwargs):
        captures[0] += 1
        return capture_begin(*args, **kwargs)

    def audited_end(*args, **kwargs):
        graph = capture_end(*args, **kwargs)
        escaped.extend(
            f"capture {n}: {size} bytes" for size, n in live.values() if n == captures[0]
        )
        return graph

    wp.capture_begin, wp.capture_end = audited_begin, audited_end
    return escaped


def run_newton_probe(app, task_id: str, steps: int) -> None:
    """Child body (Kit launched by the caller): build ``task_id`` on Newton MJWarp, reset,
    then step ``steps`` times on seeded random actions in [-1, 1]. No capture leaves memory
    to its graph (``audit_graph_owned_allocations``)."""
    env = None
    try:
        graph_owned = audit_graph_owned_allocations()
        import gymnasium as gym
        from isaaclab_tasks.utils import parse_env_cfg

        from dextrah.envs import register_task
        from dextrah.nodes.fixture import FixtureSourceNode, board_prim_regex
        from dextrah.physics.backend import PhysicsBackend
        from dextrah.physics.reads import isaaclab_array_to_torch

        register_task(task_id)
        bind_probe_assets(task_id)
        device = "cuda:0"
        cfg = parse_env_cfg(
            task_id,
            device=device,
            num_envs=NEWTON_ENVS,
            overrides=["physics=newton_mjwarp", CAPACITY_OVERRIDE],
        )
        validate_program_cfg(cfg)
        env = gym.make(task_id, cfg=cfg)
        raw = env.unwrapped
        assert raw.physics_backend is PhysicsBackend.NEWTON, raw.physics_backend
        assert raw._physics_handles_decimation is False
        articulation = raw.program.graph.nodes["articulation"]
        obs, _ = env.reset()
        _finite(obs, "reset obs")
        generator = torch.Generator(device=device).manual_seed(0)
        rewards = []
        for step in range(steps):
            actions = (
                torch.rand(NEWTON_ENVS, raw.cfg.action_space, generator=generator, device=device)
                * 2
                - 1
            )
            obs, reward, _, _, _ = env.step(actions)
            _finite(obs, f"step {step} obs")
            assert torch.isfinite(reward).all(), (step, reward)
            torque = articulation.measured_joint_torque
            assert torque.shape == (NEWTON_ENVS, raw.profile.num_joints), torque.shape
            assert torch.isfinite(torque).all(), step
            rewards.append(reward.clone())
        assert not graph_owned, graph_owned
        rewards = torch.stack(rewards)
        if steps > 1:
            assert rewards_move_over_steps(rewards), rewards
        # The fixture's boards (authored pre-clone on Newton) are in the model: every
        # contact sensor on the board regex reads one finite row per env.
        boards = 0
        for fixture in raw.program.graph.nodes.values():
            if not isinstance(fixture, FixtureSourceNode):
                continue
            regex = board_prim_regex(fixture.cfg.entity_name, fixture.cfg.board_prim_name)
            sensors = [s for s in raw.scene.sensors.values() if s.cfg.prim_path == regex]
            assert sensors, f"no contact sensor on {regex}"
            for sensor in sensors:
                forces = isaaclab_array_to_torch(sensor.data.net_forces_w, name=regex)
                assert forces.shape[0] == NEWTON_ENVS and torch.isfinite(forces).all(), regex
                boards += 1
        print(
            f"{NEWTON_PROBE_OK} {task_id} steps={steps} reward min {rewards.min().item():.4g} "
            f"max {rewards.max().item():.4g} min per-env std over steps "
            f"{rewards.std(dim=0).min().item() if steps > 1 else 0:.4g} "
            f"torque absmax {torque.abs().max().item():.4g} board sensors {boards}",
            flush=True,
        )
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        os._exit(1)
    finally:
        if env is not None:
            env.close()
        app.close()
