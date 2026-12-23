"""The program constructor initializes event ranges before the first episode."""

from collections.abc import Sequence
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from dex_tensors.engine import Program, build
from gymnasium import spaces
from isaaclab.envs import DirectRLEnv

from dextrah.deployment.program.sim_worker import _plant_env
from dextrah.envs.dex_program_env import DexProgramEnv
from dextrah.nodes.scene.adr_stepper import (
    ADRStepperNode,
    ADRStepperNodeCfg,
    IsaacADRStepper,
    adr_boundary,
)
from dextrah.program.bases import Info
from dextrah.robots.kuka_allegro.profile import KUKA_ALLEGRO_PROFILE_CFG
from tests.program.fakes import RecordingADRSim


class RecordingRanges:
    """Record the live term ranges at each reset-mode event application."""

    available_modes = ("reset",)

    def __init__(self, calls: list[str]) -> None:
        self.calls = calls
        self.terms = {
            "material": SimpleNamespace(params={"friction": (1.0, 1.0)}),
            "mass": SimpleNamespace(params={"scale": (1.0, 1.0)}),
        }
        self.applied: list[dict[str, dict[str, tuple[float, float]]]] = []

    def get_term_cfg(self, name: str) -> SimpleNamespace:
        return self.terms[name]

    def apply(self, *, env_ids: Sequence[int], mode: str, global_env_step_count: int) -> None:
        assert mode == "reset"
        self.calls.append("events")
        self.applied.append({name: deepcopy(term.params) for name, term in self.terms.items()})


class RecordingRealADRSim(RecordingADRSim):
    """Keep the replay recorder while exercising the production ADR setup."""

    def __init__(self, calls: list[str]) -> None:
        super().__init__()
        self.lifecycle = calls

    def setup(self, node: ADRStepperNode) -> None:
        self.record("setup", node)
        self.lifecycle.append("adr_setup")
        IsaacADRStepper().setup(node)


def _nothing() -> None:
    pass


def _cpu_plant(
    monkeypatch: pytest.MonkeyPatch,
    level: int,
    *,
    advancement: bool,
) -> tuple[DexProgramEnv, RecordingRanges, list[str]]:
    calls: list[str] = []
    events = RecordingRanges(calls)
    recorder = RecordingRealADRSim(calls)

    def program(env: DexProgramEnv) -> Program:
        with build("adr_start", info=Info(2, "cpu"), profile=env.profile) as graph:
            ADRStepperNodeCfg(**adr_boundary(env.cfg)).make(
                env,
                sim_io=recorder,
                name="adr_stepper",
            )
        return graph.program(get_observations=lambda: {"policy": {}})

    cfg = SimpleNamespace(
        profile_cfg=KUKA_ALLEGRO_PROFILE_CFG,
        sim=SimpleNamespace(physics=None),
        build_program=program,
        non_robot_action_dim=lambda: 0,
        decimation=1,
        starting_adr_increments=level,
        num_adr_increments=50,
        enable_adr=True,
        enable_adr_advancement=advancement,
        success_for_adr=0.8,
        min_steps_for_dr_change=2,
        adr_cfg_dict={
            "num_increments": 50,
            "material": {"friction": (0.0, 3.0)},
            "mass": {"scale": (0.5, 2.0)},
        },
        adr_custom_cfg_dict={},
        events=True,
        action_noise_model=None,
        observation_noise_model=None,
        policy_observations_at_decision_steps=False,
    )

    def scene_shell(env: DexProgramEnv, cfg: SimpleNamespace, render_mode: str | None) -> None:
        # Keep DexProgramEnv construction and both reset hooks real; only Kit services
        # and unrelated observation-space and observation-contract discovery are replaced.
        env.scene = SimpleNamespace(num_envs=2, reset=lambda env_ids: None)
        env.sim = SimpleNamespace(
            device="cpu",
            get_setting=lambda key: False,
            render_context=SimpleNamespace(reset_scene_state_cadence=_nothing),
        )
        env.event_manager = events
        env.episode_length_buf = torch.zeros(2, dtype=torch.int64)
        env._sim_step_counter = 0
        env._physics_handles_decimation = False

    monkeypatch.setattr(DirectRLEnv, "__init__", scene_shell)
    monkeypatch.setattr(DexProgramEnv, "_derive_observation_space", lambda self: spaces.Dict({}))
    monkeypatch.setattr(DexProgramEnv, "_observation_contract", lambda self: None)
    monkeypatch.setattr(DexProgramEnv, "_configure_gym_env_spaces", lambda self: None)
    # This minimal graph has no reset-time tensor reads to audit.
    monkeypatch.setattr("dextrah.envs.dex_program_env.check_reset_order", lambda program: ())
    env = _plant_env(cfg, {})
    return env, events, calls


@pytest.mark.parametrize(
    "level,advancement,expected",
    [
        (0, True, {"material": {"friction": (1.0, 1.0)}, "mass": {"scale": (1.0, 1.0)}}),
        (25, False, {"material": {"friction": (0.5, 2.0)}, "mass": {"scale": (0.75, 1.5)}}),
        (50, False, {"material": {"friction": (0.0, 3.0)}, "mass": {"scale": (0.5, 2.0)}}),
    ],
)
def test_constructor_sets_ranges_before_first_reset(
    monkeypatch: pytest.MonkeyPatch,
    level: int,
    advancement: bool,
    expected: dict[str, dict[str, tuple[float, float]]],
) -> None:
    env, events, calls = _cpu_plant(monkeypatch, level, advancement=advancement)
    assert {name: term.params for name, term in events.terms.items()} == expected
    assert calls == ["adr_setup", "adr_setup"]
    assert events.applied == []

    env._reset_idx(torch.tensor([0, 1], dtype=torch.int32))
    assert calls == ["adr_setup", "adr_setup", "events", "adr_setup"]
    assert events.applied == [expected]
    env._reset_idx(torch.tensor([1], dtype=torch.int32))
    assert events.applied == [expected, expected]
    assert env.get_adr_state() == {"adr_increment": level}


def test_restored_ranges_are_sampled_on_the_next_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    env, events, _ = _cpu_plant(monkeypatch, 0, advancement=True)
    env.set_adr_state({"adr_increment": 25})
    assert events.applied == []

    env._reset_idx(torch.tensor([0, 1], dtype=torch.int32))
    assert events.applied == [
        {
            "material": {"friction": (0.5, 2.0)},
            "mass": {"scale": (0.75, 1.5)},
        }
    ]
    assert env.get_adr_state() == {"adr_increment": 25}
