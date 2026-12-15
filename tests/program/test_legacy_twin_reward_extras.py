"""Reward infos retain the transition that produced them across later graph updates."""

import pytest
import torch

from dextrah.robots.base import create_action_layout
from tests.program.cases.kuka_allegro_cspace_lift import CASE as LIFT
from tests.program.cases.kuka_allegro_insertion import CASE as INSERTION
from tests.program.cases.kuka_allegro_reposing import CASE as REPOSING
from tests.program.cases.kuka_allegro_reposing_gravity_anneal import CASE as GRAVITY_ANNEAL
from tests.program.conftest import TaskCase
from tests.program.test_generic_suite import _build_case, _setup_case


@pytest.mark.parametrize(
    "case", [LIFT, REPOSING, INSERTION, GRAVITY_ANNEAL], ids=lambda case: case.id
)
def test_drift_reward_extras_preserve_transition(
    case: TaskCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, program = _build_case(case)
    program = _setup_case(case, env, program, monkeypatch)
    actions = torch.zeros(env.num_envs, create_action_layout(env.profile).total_dim)
    reported, at_report = [], []
    for level in (1.0, 2.0):
        program.graph.pin(program.graph.ref("adr_stepper.adr_level"), torch.tensor(level))
        program.pre_physics_step(actions)
        for _ in range(env.cfg.decimation):
            program.apply_action()
        program.get_dones()
        _, extras = program.get_rewards()
        # On the ADR ramp the objective is the level, independent of rewards.
        torch.testing.assert_close(extras["true_objective"], torch.full((env.num_envs,), level))
        reported.append(extras)
        at_report.append({key: value.clone() for key, value in extras.items()})
        # The reset pass reseeds ADR-scheduled state (gravity_z) at the pinned level.
        program.reset(torch.tensor([0]))
        program.get_observations()

    for key, value in at_report[0].items():
        torch.testing.assert_close(reported[0][key], value, msg=key)
    torch.testing.assert_close(reported[0]["true_objective"], torch.ones(env.num_envs))
    torch.testing.assert_close(reported[0]["true_objective_mean"], torch.tensor(1.0))
    if "gravity_z" in at_report[0]:
        # The reset between the two transitions moved gravity, so a live buffer would show.
        assert not torch.equal(at_report[0]["gravity_z"], at_report[1]["gravity_z"])
