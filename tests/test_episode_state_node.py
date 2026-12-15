"""EpisodeStateNode first-episode phase dispersal: a synchronized start
(fresh launch / reset-seeded swap) + timeout-only truncation phase-locks
the whole env cohort at the episode period — randomizing only the FIRST
episode's timeout disperses phases while leaving steady-state episode
statistics untouched.

Semantics under test (v2 — the first cut keyed on the env_ids-is-None
reset branch, but DirectRLEnv's boot reset passes ALL indices, so the
draw was overwritten before training started; dispersal now keys on a
per-env pending flag consumed by each env's first real reset):
- boot sequence reset(None) -> reset(all_indices) leaves randomized maxes;
- an env's second reset restores full length;
- adopt() never truncates carried mid-flight episodes and, since timers
  carry verbatim (a dispersed cohort stays dispersed), does NOT re-arm
  the pending flag by default — re-dispersal is opt-in per hot push via
  the ADOPT_PHASE_DISPERSAL seam, for cohorts that are actually
  phase-locked (the re-arm's only cost elsewhere is the
  post-push SR blip from truncated first episodes);
- (v3) a FULL-cohort reset re-disperses even after the
  pending flags are consumed: an Option-A checkpoint restore issues an
  all-env reset wave after boot spent the flags, which used to pin
  everyone to full length and re-phase-lock the cohort (the s2r launch
  sawtooth). Only orchestration ever resets all envs at once, so
  steady-state partial resets keep the flag semantics."""

from types import SimpleNamespace

import torch
from dex_tensors.engine import build

from dextrah.tasks.nodes.episode import EpisodeStateNode, EpisodeStateNodeCfg

N = 512
FULL = 600
ALL = torch.arange(N)


class Info:
    num_envs = N
    device = "cpu"


def _env(step=0):
    return SimpleNamespace(
        num_envs=N,
        device="cpu",
        episode_length_buf=torch.full((N,), step, dtype=torch.long),
        max_episode_length=FULL,
    )


def _node(**cfg_kw):
    env = _env()
    with build("g", info=Info()):
        node = EpisodeStateNodeCfg(**cfg_kw).make(env)
    return node, env


def _boot(node):
    """The real boot sequence: graph dry-cycle reset(None), then
    DirectRLEnv.reset() -> _reset_idx(ALL indices)."""
    node.reset()
    node.reset(env_ids=ALL)


class TestFirstEpisodeRandomization:
    def test_default_off_times_out_at_episode_length(self):
        node, env = _node()
        _boot(node)
        assert (node._episode_max == FULL).all()
        env.episode_length_buf[:] = FULL - 2
        node.refresh()
        assert not node.episode_timeout.any()
        env.episode_length_buf[:] = FULL - 1
        node.refresh()
        assert node.episode_timeout.all()

    def test_boot_reset_with_all_indices_keeps_randomization(self):
        # THE 08-30 field bug: boot passes ALL indices, which the first
        # cut treated as "second episode" and pinned to full length.
        node, env = _node(randomize_first_episode_length=True)
        _boot(node)
        maxes = node._episode_max
        low = int(round(0.2 * FULL))
        assert (maxes >= low).all() and (maxes <= FULL).all()
        # actually dispersed, not constant (512 draws over a 480-wide
        # range: >100 distinct values with overwhelming probability)
        assert maxes.unique().numel() > 100

    def test_second_episode_runs_full_length(self):
        node, env = _node(randomize_first_episode_length=True)
        _boot(node)
        done = torch.nonzero(node._episode_max < FULL).squeeze(-1)[:7]
        node.reset(env_ids=done)
        assert (node._episode_max[done] == FULL).all()
        # and the flag stays consumed on the third reset too
        node.reset(env_ids=done)
        assert (node._episode_max[done] == FULL).all()

    def test_timeout_fires_at_randomized_max(self):
        node, env = _node(randomize_first_episode_length=True)
        _boot(node)
        target = int(node._episode_max[0].item())
        env.episode_length_buf[0] = target - 1
        node.refresh()
        assert node.episode_timeout[0]
        env.episode_length_buf[1] = int(node._episode_max[1].item()) - 2
        node.refresh()
        assert not node.episode_timeout[1]

    def test_min_fraction_floor(self):
        node, env = _node(randomize_first_episode_length=True, first_episode_min_fraction=0.9)
        _boot(node)
        assert (node._episode_max >= int(round(0.9 * FULL))).all()

    def test_adopt_default_carries_without_redispersal(self):
        # timers carry verbatim through a swap, so an
        # already-dispersed cohort stays dispersed — adopt must NOT
        # re-arm by default (re-arming buys only the post-push SR blip)
        node, env = _node(randomize_first_episode_length=True)
        env.episode_length_buf[:] = FULL - 10
        node.adopt()
        assert (node._episode_max == FULL).all()
        node.refresh()
        assert not node.episode_timeout.any()
        assert (node.episode_step_count == FULL - 10).all()
        assert not node._dispersal_pending.any()
        # flag stays consumed: a PARTIAL reset runs full length (a full
        # wave would re-disperse by the v3 rule regardless of the flag)
        some = ALL[:16]
        node.reset(env_ids=some)
        assert (node._episode_max[some] == FULL).all()

    def test_adopt_seam_opt_in_rearms_dispersal(self, monkeypatch):
        # the hot-push cure for a phase-locked cohort is opt-in:
        # a push targeting a locked cohort sets ADOPT_PHASE_DISPERSAL
        from dextrah.tasks.nodes import episode as mod

        monkeypatch.setattr(mod, "ADOPT_PHASE_DISPERSAL", True)
        node, env = _node(randomize_first_episode_length=True)
        env.episode_length_buf[:] = FULL - 10
        node.adopt()
        assert (node._episode_max == FULL).all()  # never truncate carried
        node.reset(env_ids=ALL)
        assert node._episode_max.unique().numel() > 100

    def test_adopt_with_dispersal_off_stays_off(self, monkeypatch):
        # even an opt-in push cannot disperse a cfg that never enabled it
        from dextrah.tasks.nodes import episode as mod

        monkeypatch.setattr(mod, "ADOPT_PHASE_DISPERSAL", True)
        node, env = _node()
        node.adopt()
        node.reset(env_ids=ALL)
        assert (node._episode_max == FULL).all()


class TestRestoreWaveRedispersal:
    def test_full_cohort_reset_redisperses_after_flags_consumed(self):
        # THE 09-02 field bug (s2r launch sawtooth): the Option-A
        # checkpoint restore issues an all-env reset wave AFTER the boot
        # reset consumed the one-shot flags; the wave pinned every env to
        # full length with zeroed timers and re-phase-locked the cohort,
        # discarding the boot dispersal before a single first episode
        # finished. A full-cohort reset re-phase-locks by definition, so
        # it must re-disperse.
        node, env = _node(randomize_first_episode_length=True)
        _boot(node)
        node.reset(env_ids=ALL)  # the restore-induced wave
        assert node._episode_max.unique().numel() > 100
        assert not node._dispersal_pending.any()

    def test_partial_reset_after_wave_runs_full_length(self):
        # post-wave steady state is untouched: an env's next (partial)
        # reset restores full length
        node, env = _node(randomize_first_episode_length=True)
        _boot(node)
        node.reset(env_ids=ALL)
        done = ALL[:7]
        node.reset(env_ids=done)
        assert (node._episode_max[done] == FULL).all()

    def test_full_wave_with_dispersal_off_stays_full(self):
        node, env = _node()
        _boot(node)
        node.reset(env_ids=ALL)
        assert (node._episode_max == FULL).all()
