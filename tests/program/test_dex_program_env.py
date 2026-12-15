"""DexProgramEnv's Kit-free surface: fail-loud ADR state, the curriculum tracks
each registered task's checkpoint carries, its one gym entry point, close(), and
the build-time dry cycle's reset-order audit on the real ADR stepper.

A malformed or missing ADR payload raises in words, the saved level is the
cross-rank minimum, and ``close()`` releases the program's buffers once.
"""

import gc
import weakref
from dataclasses import dataclass
from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch
from dex_tensors.engine import (
    AuditError,
    Feedback,
    GraphError,
    Node,
    NodeCfg,
    OutTensor,
    ProgressiveStatefulNode,
    build,
)
from gymnasium.envs.registration import load_env_creator
from isaaclab.envs import DirectRLEnv

from dextrah.envs.dex_program_env import DexProgramEnv
from dextrah.nodes.scene.adr_stepper import ADRStepperNodeCfg, adr_boundary
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.checks import HeldBinding, ResetOrderError, check_reset_order
from tests.program.adr_env_fake import NUM_ADR_INCREMENTS, CPUProgramEnv
from tests.program.conftest import TaskCase
from tests.program.test_generic_suite import _build_case

LEVEL = 7


# ── A malformed or missing payload raises in words; the level stays ─────────


@pytest.mark.parametrize(
    "payload, error, message",
    [
        (4, TypeError, "must be a mapping"),
        ({}, ValueError, "keys must be exactly"),
        ({"adr_increment": 3, "extra": 1}, ValueError, "keys must be exactly"),
        ({"adr_increment": True}, TypeError, "must be an integer"),
        ({"adr_increment": "3"}, TypeError, "must be an integer"),
        ({"adr_increment": -1}, ValueError, "non-negative"),
        (
            {"adr_increment": NUM_ADR_INCREMENTS + 1},
            ValueError,
            f"exceeds the task's num_adr_increments {NUM_ADR_INCREMENTS}",
        ),
    ],
)
def test_malformed_payload_raises_and_leaves_the_level(payload, error, message) -> None:
    env = CPUProgramEnv(level=LEVEL)
    env.program.reset()

    with pytest.raises(error, match=message):
        env.set_adr_state(payload)

    assert env.stepper.num_increments() == LEVEL
    assert float(env.program.buffer("adr_stepper.adr_level")) == float(LEVEL)


def test_missing_env_state_refuses_naming_the_opt_in(capsys: pytest.CaptureFixture[str]) -> None:
    env = CPUProgramEnv(level=LEVEL)

    with pytest.raises(ValueError, match="--allow_missing_adr_state"):
        env.set_adr_state(None)

    assert env.get_adr_state() == {"adr_increment": LEVEL}
    assert "WARNING" not in capsys.readouterr().out


def test_missing_env_state_opt_in_warns_and_keeps_the_level(
    capsys: pytest.CaptureFixture[str],
) -> None:
    env = CPUProgramEnv(level=LEVEL)

    env.set_adr_state(None, allow_missing=True)

    assert env.get_adr_state() == {"adr_increment": LEVEL}
    assert "no ADR env_state" in capsys.readouterr().out


def test_task_without_adr_accepts_only_none_or_zero() -> None:
    env = CPUProgramEnv(with_stepper=False)

    env.set_adr_state(None)
    env.set_adr_state({"adr_increment": 0})
    assert env.get_adr_state() == {"adr_increment": 0}

    with pytest.raises(ValueError, match="no ADR stepper"):
        env.validate_adr_state({"adr_increment": 9})
    with pytest.raises(ValueError, match="no ADR stepper"):
        env.set_adr_state({"adr_increment": 9})


def test_validate_adr_state_returns_an_owned_payload_without_mutating() -> None:
    env = CPUProgramEnv(level=LEVEL)
    env.program.reset()
    payload = {"adr_increment": 42}

    validated = env.validate_adr_state(payload)

    assert validated == payload
    assert validated is not payload
    assert env.stepper.num_increments() == LEVEL
    assert float(env.program.buffer("adr_stepper.adr_level")) == float(LEVEL)


def test_validate_probes_the_adr_table_before_any_restore() -> None:
    env = CPUProgramEnv()
    del env.cfg.adr_cfg_dict["num_increments"]

    with pytest.raises(KeyError, match="num_increments"):
        env.set_adr_state({"adr_increment": 3})


# ── The saved level is the last synchronized cross-rank minimum ──────────────


def test_get_adr_state_on_one_rank_is_the_last_synchronized_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WORLD_SIZE", "1")
    env = CPUProgramEnv(level=LEVEL, min_steps=0)
    env.program.reset()
    env.program.sync_multi_gpu()
    assert env.get_adr_state() == {"adr_increment": LEVEL}

    env.success.set(torch.tensor(1.0))
    env.program.reset()
    assert env.stepper.num_increments() == LEVEL + 1
    # The checkpoint carries the last synchronized level until the next sync.
    assert env.get_adr_state() == {"adr_increment": LEVEL}

    env.program.sync_multi_gpu()
    assert env.get_adr_state() == {"adr_increment": LEVEL + 1}
    assert env.get_adr_state() == {"adr_increment": env.stepper.num_increments()}


def test_get_adr_state_on_two_ranks_is_the_cross_rank_minimum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = CPUProgramEnv(level=37)
    env.program.reset()
    monkeypatch.setenv("WORLD_SIZE", "2")

    def reduce_min(value: torch.Tensor, *, op: torch.distributed.ReduceOp) -> None:
        assert op == torch.distributed.ReduceOp.MIN
        assert value.item() == 37
        value.fill_(35)

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce_min)
    env.program.sync_multi_gpu()

    assert env.stepper.num_increments() == 37
    assert env.get_adr_state() == {"adr_increment": 35}


# ── the checkpoint carries each registered task's own curriculum tracks ─────
#
# No registered task carries a curriculum track. Stated here, never derived from the marker, on
# the real built program: the fake's track declares the marker itself, so only this sees a
# production track node a task adds; a task that adds one states its tracks here.


def test_the_checkpoint_carries_the_tasks_curriculum_tracks(task_case: TaskCase) -> None:
    _, program = _build_case(task_case)

    carried = DexProgramEnv._curriculum_tracks(SimpleNamespace(program=program))

    assert set(carried) == set()


# ── registration: one entry point, resolved by gymnasium at make ────────────

PROGRAM_ENTRY_POINT = "dextrah.envs.dex_program_env:DexProgramEnv"


def test_every_program_task_registers_the_one_entry_point(task_case: TaskCase) -> None:
    # A string, so registering a task imports no Kit; gymnasium loads it at make.
    assert gym.spec(task_case.id).entry_point == PROGRAM_ENTRY_POINT


def test_the_entry_point_resolves_to_the_program_env() -> None:
    assert load_env_creator(PROGRAM_ENTRY_POINT) is DexProgramEnv


# ── close(): release through the program once, idempotent ───────────────────


def _record_native_close(monkeypatch: pytest.MonkeyPatch) -> list:
    closed = []

    def close_native(instance: DirectRLEnv) -> None:
        closed.append(instance)
        instance._is_closed = True

    monkeypatch.setattr(DirectRLEnv, "close", close_native)
    return closed


def test_close_releases_every_buffer_once(monkeypatch: pytest.MonkeyPatch) -> None:
    env = CPUProgramEnv(level=LEVEL)
    env.program.reset()
    env._is_closed = False
    closed = _record_native_close(monkeypatch)
    level_buffer = weakref.ref(env.program.buffer("adr_stepper.adr_level"))
    success_buffer = weakref.ref(env.program.graph.buffer("success"))
    assert level_buffer() is not None and success_buffer() is not None
    wrapper = gym.Wrapper(env)

    wrapper.close()
    wrapper.close()

    assert closed == [env]
    assert env.program.released
    with pytest.raises(GraphError, match="released"):
        env.program.reset()
    with pytest.raises(GraphError, match="released"):
        env.program.buffer("adr_stepper.adr_level")
    gc.collect()
    assert level_buffer() is None
    assert success_buffer() is None
    # Introspection survives the release: the checkpoint hooks still find the node.
    assert env._adr_stepper() is env.stepper


def test_closed_env_keeps_the_program_and_skips_native_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Built closed, as a half-built env is before DirectRLEnv.__init__ opens it.
    env = CPUProgramEnv(level=LEVEL)
    closed = _record_native_close(monkeypatch)

    gym.Wrapper(env).close()

    assert closed == []
    assert not env.program.released
    env.program.reset()
    assert env.stepper.num_increments() == LEVEL


# ── the build-time dry cycle audits the reset order after the real reset wave ─
#
# DexProgramEnv._dry_cycle() is Program.setup() followed by check_reset_order:
# the reset wave inside setup is where every reset runs for real, and the audit
# refuses before it (nothing recorded), so the order inside the method is what
# makes the gate see the resets at all. The generic suite's CPU boundary no-ops
# the scene sources' resets (the stepper's included), so these pin the method on
# the Kit-free fake, whose stepper and ADR are real: the stepper's designed
# Feedback read is recorded and returned as held, and the same read resolved
# through a stateless chain is refused.


class _Metric(ProgressiveStatefulNode):
    def __init__(self, cfg: NodeCfg) -> None:
        self.mean = OutTensor(shape=())

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self.mean = torch.tensor(0.0)

    def step(self) -> None:
        self.mean = self.mean + 0.5


@dataclass(kw_only=True)
class _MetricCfg(NodeCfg):
    class_type = _Metric


class _Rate(Node):
    def __init__(self, cfg: NodeCfg, *, mean: object) -> None:
        self.mean = mean
        self.out = OutTensor()

    def compute(self) -> None:
        self.out = self.mean * 1.0


@dataclass(kw_only=True)
class _RateCfg(NodeCfg):
    class_type = _Rate


def _stepper_env(*, through_chain: bool) -> CPUProgramEnv:
    """The fake env over the real ADR stepper reading a success metric registered
    after it: wired as the designed Feedback, or resolved through a stateless chain
    on top of it. The program is built, not set up — ``_dry_cycle()`` does that."""
    env = CPUProgramEnv(with_stepper=False)
    with build("stepper_reset_audit", info=SimpleNamespace(device="cpu")) as graph:
        metric_fb = Feedback()
        mean_success = metric_fb
        if through_chain:
            mean_success = _RateCfg().make(mean=metric_fb, name="success_rate").out
        stepper = ADRStepperNodeCfg(**adr_boundary(env.cfg)).make(
            env, mean_success=mean_success, name="adr_stepper"
        )
        metric = _MetricCfg().make(name="success_metric")
        metric_fb.connect(metric.mean)

    def pre_physics_step(actions: torch.Tensor) -> None:
        metric.step()

    def get_observations() -> dict[str, torch.Tensor]:
        return {"policy": stepper.adr_level}

    env.program = graph.program(
        pre_physics_step=pre_physics_step, get_observations=get_observations
    )
    return env


def test_dry_cycle_audits_the_reset_order_after_the_real_reset_wave() -> None:
    env = _stepper_env(through_chain=False)
    # Before the cycle nothing is recorded and the audit refuses; _dry_cycle()
    # passing is the proof it ran the audit after the reset wave, not before.
    with pytest.raises(AuditError, match="no reset-stage read was recorded"):
        check_reset_order(env.program)

    env._dry_cycle()

    assert ("adr_stepper", "success_metric.mean", "reset") in env.program.graph.observed_reads()
    assert check_reset_order(env.program) == (HeldBinding("adr_stepper", "success_metric.mean"),)


def test_dry_cycle_refuses_the_real_stepper_reset_through_a_stateless_chain() -> None:
    env = _stepper_env(through_chain=True)
    with pytest.raises(
        ResetOrderError,
        match=r"adr_stepper\.reset\(\) -> success_rate -> success_metric\.mean",
    ):
        env._dry_cycle()


# ── physics backend: the env shell's Newton checks ──────────────────────────


def test_newton_steps_are_checked_for_cuda_graph_replay_once_per_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import dextrah.newton.capture as newton_capture

    calls: list[tuple[str, int]] = []
    monkeypatch.setattr(
        newton_capture, "require_runtime_cuda_graph", lambda *args: calls.append(args)
    )
    env = CPUProgramEnv()
    env._require_cuda_graph()  # PhysX: no Newton runtime to ask
    assert calls == []
    env._newton_solver = "MJWarpSolverCfg"
    env._require_cuda_graph()
    env._require_cuda_graph()
    assert calls == [("MJWarpSolverCfg", 1), ("MJWarpSolverCfg", 2)]


def test_a_physics_manager_that_folds_the_decimation_is_refused() -> None:
    env = CPUProgramEnv()
    env._physics_handles_decimation = False
    env._require_per_substep_loop()
    env._physics_handles_decimation = True
    with pytest.raises(RuntimeError, match=r"folds decimation=2 into one step\(\)"):
        env._require_per_substep_loop()


@pytest.mark.parametrize(("world_count", "raises"), [(2, False), (1, True)])
def test_newton_requires_one_physics_world_per_env(
    monkeypatch: pytest.MonkeyPatch, world_count: int, raises: bool
) -> None:
    # Patch the attribute, not sys.modules: the production import path stays live.
    newton_physics = pytest.importorskip("isaaclab_newton.physics")
    monkeypatch.setattr(
        newton_physics,
        "NewtonManager",
        SimpleNamespace(get_model=lambda: SimpleNamespace(world_count=world_count)),
    )
    env = CPUProgramEnv()
    env._require_one_world_per_env()  # PhysX: no Newton model to ask
    env.physics_backend = PhysicsBackend.NEWTON
    if raises:
        with pytest.raises(RuntimeError, match="constructed 1 physics worlds for 2 environments"):
            env._require_one_world_per_env()
    else:
        env._require_one_world_per_env()


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_a_runtime_physics_refusal_closes_the_opened_env(
    monkeypatch: pytest.MonkeyPatch, cleanup_fails: bool
) -> None:
    closed = _record_native_close(monkeypatch)
    if cleanup_fails:

        def close_fails(instance: DirectRLEnv) -> None:
            raise OSError("kit gone")

        monkeypatch.setattr(DirectRLEnv, "close", close_fails)
    env = CPUProgramEnv()
    env._is_closed = False  # opened, as DirectRLEnv.__init__ leaves it
    env._physics_handles_decimation = False
    env._check_runtime_physics()  # PhysX, per-substep loop: nothing to refuse
    assert closed == [] and not env.program.released

    env._physics_handles_decimation = True
    with pytest.raises(RuntimeError, match=r"folds decimation=2") as refusal:
        env._check_runtime_physics()

    assert env.program.released
    if cleanup_fails:
        assert refusal.value.__notes__ == ["environment cleanup also failed: OSError('kit gone')"]
    else:
        assert closed == [env]
        assert not hasattr(refusal.value, "__notes__")
