"""The ADR curriculum paced by sustained success: the streak node and the stepper's use of it."""

from types import SimpleNamespace

import pytest
import torch
from dex_tensors.engine import Feedback, build, external

from dextrah.nodes.scene.adr_stepper import ADRStepperNodeCfg, adr_boundary
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.bases import Info
from dextrah.tasks.nodes.episode import SuccessStreakNodeCfg
from tests.program.adr_env_fake import NUM_ADR_INCREMENTS, CPUProgramEnv, EventManager

NUM_ENVS = 4
ALL = torch.arange(NUM_ENVS)


class _StreakEnv(CPUProgramEnv):
    """The CPU env shell around a stepper that advances on a streak node's flag."""

    def __init__(self, *, steps: int, threshold: float, level: int = 0, advancement: bool = True):
        self._is_closed = True
        self.cfg = SimpleNamespace(
            starting_adr_increments=level,
            num_adr_increments=NUM_ADR_INCREMENTS,
            adr_cfg_dict={
                "num_increments": NUM_ADR_INCREMENTS,
                "material": {"friction": (0.0, 3.0)},
            },
            adr_custom_cfg_dict={"reward": {"weight": (1.0, 2.0)}},
            enable_adr=True,
            enable_adr_advancement=advancement,
            success_for_adr=threshold,
            min_steps_for_dr_change=steps,
        )
        self.physics_backend = PhysicsBackend.PHYSX
        self.event_manager = EventManager()
        with build("adr_streak_test", info=Info(NUM_ENVS, "cpu")) as graph:
            self.in_region = external("in_region", shape=(NUM_ENVS,), dtype=torch.bool)
            sustained = Feedback()
            self.stepper = ADRStepperNodeCfg(**adr_boundary(self.cfg)).make(
                self, sustained_success=sustained, name="adr_stepper"
            )
            self.streak = SuccessStreakNodeCfg(
                threshold=threshold,
                steps=steps,
                num_adr_increments=NUM_ADR_INCREMENTS,
                advancement=advancement,
            ).make(in_region=self.in_region, adr_level=self.stepper.adr_level)
            sustained.connect(self.streak.sustained)
        self.graph = graph
        self.in_region.set(torch.zeros(NUM_ENVS, dtype=torch.bool))
        graph.reset()

    @property
    def num_envs(self) -> int:
        return NUM_ENVS

    def step(self, in_region: list[bool]) -> bool:
        """One env step's measurement; returns whether success is now sustained."""
        self.in_region.set(torch.tensor(in_region))
        self.streak.step()
        return bool(self.streak.sustained)


THREE, TWO = [True, True, True, False], [True, True, False, False]


def test_success_is_sustained_after_a_run_of_qualifying_steps() -> None:
    env = _StreakEnv(steps=3, threshold=0.5)

    assert not env.step(THREE)
    assert not env.step(THREE)
    # Half the envs is not more than half: the run starts over.
    assert not env.step(TWO)
    assert int(env.streak.streak) == 0
    assert not env.step(THREE)
    assert not env.step(THREE)
    assert env.step(THREE)


def test_only_a_reset_of_every_env_starts_the_run_over() -> None:
    env = _StreakEnv(steps=3, threshold=0.5)
    env.step(THREE)
    env.step(THREE)

    env.graph.reset(torch.tensor([0, 2]))
    assert int(env.streak.streak) == 2

    env.graph.reset(ALL)
    assert int(env.streak.streak) == 0


def test_the_level_advances_once_at_the_reset_sustained_success_forces() -> None:
    env = _StreakEnv(steps=2, threshold=0.5)
    env.step(THREE)
    # An ordinary episode end before success is sustained moves nothing.
    env.graph.reset(torch.tensor([1]))
    assert env.stepper.num_increments() == 0
    assert env.event_manager.term_calls == 0

    assert env.step(THREE)
    env.graph.reset(ALL)

    assert env.stepper.num_increments() == 1
    assert float(env.stepper.adr_level) == 1.0
    # The new ranges reach every env's scene at once.
    assert env.event_manager.term_calls == 1
    # The run starts over at the new level: the next reset does not advance again.
    assert not bool(env.streak.sustained)
    env.graph.reset(ALL)
    assert env.stepper.num_increments() == 1


def test_sustained_success_must_end_every_envs_episode() -> None:
    env = _StreakEnv(steps=1, threshold=0.5)
    assert env.step(THREE)

    with pytest.raises(RuntimeError, match="this reset covers 2 of 4 envs"):
        env.graph.reset(torch.tensor([0, 1]))


def test_nothing_qualifies_once_the_curriculum_cannot_advance() -> None:
    at_top = _StreakEnv(steps=1, threshold=0.5, level=NUM_ADR_INCREMENTS)
    assert not at_top.step(THREE)

    pinned = _StreakEnv(steps=1, threshold=0.5, advancement=False)
    assert not pinned.step(THREE)
    pinned.graph.reset(ALL)
    assert pinned.stepper.num_increments() == 0


def test_the_last_level_is_reached_and_then_held() -> None:
    env = _StreakEnv(steps=1, threshold=0.5, level=NUM_ADR_INCREMENTS - 1)
    assert env.step(THREE)
    env.graph.reset(ALL)
    assert env.stepper.num_increments() == NUM_ADR_INCREMENTS

    assert not env.step(THREE)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [({"threshold": 1.5}, "must lie in"), ({"steps": 0}, "must be >= 1")],
)
def test_streak_cfg_refuses_values_no_run_can_meet(
    overrides: dict[str, float], message: str
) -> None:
    fields = {"threshold": 0.4, "steps": 5, "num_adr_increments": 50, "advancement": True}
    with pytest.raises(ValueError, match=message):
        SuccessStreakNodeCfg(**{**fields, **overrides})


def test_a_stepper_takes_one_success_signal() -> None:
    env = _StreakEnv(steps=1, threshold=0.5)
    with build("adr_two_signals", info=Info(NUM_ENVS, "cpu")):
        flag = external("flag", shape=())
        with pytest.raises(ValueError, match="wire one"):
            ADRStepperNodeCfg(**adr_boundary(env.cfg)).make(
                env, sustained_success=flag, follow_fraction=flag
            )
