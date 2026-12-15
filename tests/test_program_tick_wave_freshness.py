"""The apply_action tick contract: mid-step reads must not starve the wave.

DirectRLEnv runs, per env.step: decimation x (_apply_action -> sim.step),
then episode_length_buf += 1, then _get_dones / _get_rewards /
_get_observations. Idempotent sources subscribed via
``refresh_on=sim_tick.tick`` refresh lazily on the first read that finds
them stale — so the tick must fire AFTER apply_action's own reads (the
wrench). A tick fired before them is consumed mid-step, and the
dones/rewards/obs waves then serve state captured before the final
physics substep: observations one substep stale, and the episode timeout
evaluated on the pre-increment counter (episodes truncate one control
step late).

Drives the REAL ``LiftTask.apply_action`` unbound against a stub carrying
a live Tick + EpisodeStateNode, so a reordering of the shipped hook body
fails here without Isaac Sim.
"""

from types import SimpleNamespace

import torch
from dex_tensors.engine import Tick, build

from dextrah.tasks.lift import LiftTask
from dextrah.tasks.nodes.episode import EpisodeStateNodeCfg

NUM_ENVS = 4
DECIMATION = 2
MAX_EPISODE_LENGTH = 5


class FakeEnv:
    def __init__(self):
        self.episode_length_buf = torch.zeros(NUM_ENVS, dtype=torch.long)
        self.max_episode_length = MAX_EPISODE_LENGTH


class WrenchStub:
    """Performs the real wrench's mid-step source read."""

    def __init__(self, episode):
        self._episode = episode
        self.wrench_force = torch.zeros(NUM_ENVS, 3)
        self.wrench_torque = torch.zeros(NUM_ENVS, 3)

    def step(self):
        _ = self._episode.episode_step_count


class ObjStub:
    def apply_wrench(self, force, torque):
        pass


def _drive_env_step(task, env):
    """One DirectRLEnv step: hooks in driver order, sim mutations between."""
    for _ in range(DECIMATION):
        LiftTask.apply_action(task)
        # sim.step() — physics advances; graph-external state mutates.
    env.episode_length_buf += 1
    # the dones wave
    return (task.episode.episode_step_count.clone(), task.episode.episode_timeout.clone())


def test_dones_wave_sees_post_increment_episode_state():
    env = FakeEnv()
    with build("g") as g:
        tick = Tick()
        episode = EpisodeStateNodeCfg().make(env, refresh_on=tick.tick)
    g.reset()
    task = SimpleNamespace(
        sim_tick=tick, episode=episode, wrench=WrenchStub(episode), obj=ObjStub()
    )

    for step in range(1, MAX_EPISODE_LENGTH + 1):
        step_count, timeout = _drive_env_step(task, env)
        assert step_count.eq(step).all(), (
            f"dones wave saw episode_step_count={step_count[0].item()} "
            f"after driver step {step} — stale pre-increment read"
        )
        expected_timeout = step >= MAX_EPISODE_LENGTH - 1
        assert timeout.eq(expected_timeout).all(), (
            f"episode_timeout={timeout[0].item()} after driver step {step}, "
            f"expected {expected_timeout} (truncation must not shift by a step)"
        )
