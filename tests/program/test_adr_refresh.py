"""Curriculum refreshes reach every environment without moving episode dwell."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Literal

import pytest
import torch
from dex_tensors.engine import ExternalInput, Graph, build, external

pytest.importorskip("isaaclab")
from isaaclab.managers import EventManager, EventTermCfg
from isaaclab_isaacsim.physics import PhysxCfg
from isaaclab_newton.physics import NewtonCfg

from dextrah.envs.program_env_cfg import assemble_runtime_cfg, validate_program_cfg
from dextrah.nodes.scene.adr_stepper import ADRStepperNode, ADRStepperNodeCfg
from dextrah.physics.backend import physics_backend
from dextrah.program.bases import Info
from tests.program.conftest import TaskCase
from tests.program.newton_capacity import resolve_stated

Backend = Literal["physx", "newton"]
Transition = Literal["success", "follow"]


@pytest.mark.parametrize("preset", ["physx", "newton_mjwarp"])
@pytest.mark.parametrize("dwell", [0, 7])
def test_adr_refresh_assembled_terms_keep_the_declared_dwell(
    task_case: TaskCase, preset: str, dwell: int
) -> None:
    cfg = resolve_stated(task_case.cfg_factory(), preset)
    assert cfg.physics_reset_dwell == 0
    cfg.physics_reset_dwell = dwell
    validate_program_cfg(cfg)
    assert cfg.physics_reset_dwell == dwell
    cfg.min_steps_for_dr_change = 13
    assemble_runtime_cfg(cfg)
    terms = vars(cfg.events)
    assert terms.keys() == cfg.physics_dr().keys()
    assert terms
    for name, term in terms.items():
        assert term.mode == "reset", name
        assert term.min_step_count_between_reset == dwell, name


def _apply_physics(
    env: SimpleNamespace,
    env_ids: torch.Tensor,
    column: int,
    value_range: tuple[float, float],
) -> None:
    assert value_range[0] == value_range[1]
    env.physics_values[env_ids, column] = value_range[0]
    env.physics_samples[env_ids, column] += 1
    env.term_calls.append((column, tuple(env_ids.tolist()), value_range))


@dataclass
class _Curriculum:
    env: SimpleNamespace
    graph: Graph
    stepper: ADRStepperNode
    signal: ExternalInput


def _curriculum(backend: Backend, transition: Transition) -> _Curriculum:
    physics = PhysxCfg() if backend == "physx" else NewtonCfg()
    env = SimpleNamespace(
        num_envs=4,
        device="cpu",
        cfg=SimpleNamespace(sim=SimpleNamespace(physics=physics)),
        physics_backend=physics_backend(physics),
        sim=SimpleNamespace(is_playing=lambda: True),
        physics_values=torch.zeros(4, 2),
        physics_samples=torch.zeros(4, 2, dtype=torch.int64),
        term_calls=[],
    )
    dwell = 0 if backend == "physx" else 10
    env.event_manager = EventManager(
        {
            "mass": EventTermCfg(
                func=_apply_physics,
                mode="reset",
                min_step_count_between_reset=dwell,
                params={"column": 0, "value_range": (1.0, 1.0)},
            ),
            "friction": EventTermCfg(
                func=_apply_physics,
                mode="reset",
                min_step_count_between_reset=dwell,
                params={"column": 1, "value_range": (10.0, 10.0)},
            ),
        },
        env,
    )
    with build("adr_refresh", info=Info(4, "cpu")) as graph:
        signal = external("signal", shape=())
        stepper = ADRStepperNodeCfg(
            adr_cfg_dict={
                "num_increments": 2,
                "mass": {"value_range": (3.0, 3.0)},
                "friction": {"value_range": (30.0, 30.0)},
            },
            adr_custom_cfg_dict={},
            starting_adr_increments=0,
            enable_adr=True,
            enable_adr_advancement=True,
            num_adr_increments=2,
            success_for_adr=0.8,
            min_steps_for_dr_change=2,
        ).make(
            env,
            mean_success=signal if transition == "success" else None,
            follow_fraction=signal if transition == "follow" else None,
            name="stepper",
        )
    signal.set(torch.tensor(0.0))
    # Reach the success gate's patience without changing the initial level.
    graph.reset(torch.tensor([0], dtype=torch.int32))
    graph.reset(torch.tensor([0], dtype=torch.int32))
    return _Curriculum(env, graph, stepper, signal)


@pytest.mark.parametrize("backend", ["physx", "newton"])
@pytest.mark.parametrize("transition", ["success", "follow"])
def test_adr_refresh_updates_all_envs_and_preserves_episode_dwell(
    backend: Backend,
    transition: Transition,
) -> None:
    curriculum = _curriculum(backend, transition)
    env = curriculum.env
    manager = env.event_manager
    all_ids = torch.arange(4, dtype=torch.int32)
    early_ids = all_ids[::2]
    late_ids = all_ids[1::2]
    manager.apply("reset", env_ids=early_ids, global_env_step_count=0)
    manager.apply("reset", env_ids=late_ids, global_env_step_count=3)
    torch.testing.assert_close(env.physics_values, torch.tensor([[1.0, 10.0]]).repeat(4, 1))
    assert env.physics_samples.tolist() == [[1, 1]] * 4
    env.term_calls.clear()

    curriculum.signal.set(torch.tensor(1.0 if transition == "success" else 0.5))
    # Only one episode ends; the new curriculum must still reach all four rows.
    curriculum.graph.reset(late_ids[:1])
    assert curriculum.stepper.num_increments() == 1
    assert curriculum.stepper.adr_level.item() == 1.0
    torch.testing.assert_close(env.physics_values, torch.tensor([[2.0, 20.0]]).repeat(4, 1))
    assert env.physics_samples.tolist() == [[2, 2]] * 4
    assert env.term_calls == [
        (0, (0, 1, 2, 3), (2.0, 2.0)),
        (1, (0, 1, 2, 3), (20.0, 20.0)),
    ]

    # The curriculum refresh must not become a new episode-reset timestamp.
    for step, newton_counts, physx_count in (
        (9, [2, 2, 2, 2], 3),
        (10, [3, 2, 3, 2], 4),
        (12, [3, 2, 3, 2], 5),
        (13, [3, 3, 3, 3], 6),
    ):
        manager.apply("reset", env_ids=all_ids, global_env_step_count=step)
        counts = [physx_count] * 4 if backend == "physx" else newton_counts
        assert env.physics_samples.tolist() == [[count, count] for count in counts]
        torch.testing.assert_close(env.physics_values, torch.tensor([[2.0, 20.0]]).repeat(4, 1))


@pytest.mark.parametrize("backend", ["physx", "newton"])
@pytest.mark.parametrize("transition", ["success", "follow"])
def test_adr_refresh_does_not_resample_without_a_level_change(
    backend: Backend,
    transition: Transition,
) -> None:
    curriculum = _curriculum(backend, transition)
    env = curriculum.env
    ids = torch.arange(4, dtype=torch.int32)
    env.event_manager.apply("reset", env_ids=ids, global_env_step_count=0)
    env.term_calls.clear()
    curriculum.graph.reset(ids[:1])
    assert curriculum.stepper.num_increments() == 0
    assert env.physics_samples.tolist() == [[1, 1]] * 4
    assert env.term_calls == []
