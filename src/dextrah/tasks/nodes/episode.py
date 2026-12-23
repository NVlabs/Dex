"""Episode state and success metrics.

``EpisodeStateNode`` is an IDEMPOTENT mirror, not progressive — it
copies ``env.episode_length_buf`` (DirectRLEnv maintains the counter);
re-copying is idempotent, so it rides ``refresh_on=`` and needs no
line in any hook.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.program.bases import IdempotentPrivilegedNode, ProgressiveComputeNode

if TYPE_CHECKING:
    from dextrah.envs.dex_program_env import DexProgramEnv


# ── HOT-PUSH seam: phase re-dispersal at adopt (default
# OFF, opt in per push) ──
# Episode timers carry verbatim through a swap, so a cohort dispersed
# once stays dispersed forever — the unconditional adopt() re-arm was
# only ever needed to un-lock cohorts that predated the dispersal fix
# (the boot reset passes ALL indices, so a pre-fix cohort ran phase-locked
# from birth). Its cost is the post-push SR blip: every env's next
# reset draws a truncated first episode, and truncated episodes measure
# as failures at the episode-end point. Set True ONLY on a push whose
# target cohort is actually phase-locked (adopting a pre-fix lineage,
# or after a full-cohort forced reset); the installing push itself runs
# this new code at adopt, so flipping the default is blip-free.
ADOPT_PHASE_DISPERSAL: bool = False


class TimeInSuccessNode(ProgressiveComputeNode):
    """Dwell-time accumulator — the canonical measurement-side transition.
    step() in _get_dones, post-sim, pre-reset."""

    def __init__(self, cfg: TimeInSuccessNodeCfg, *, in_region: Ref) -> None:
        self.in_region = in_region
        self.time_in_success = OutTensor()

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            # Seed from info, NOT from zeros_like(self.in_region): a reset-
            # stage read would resolve the whole stateless success chain —
            # including the goal feedbacks, unseeded on the very first reset.
            self.time_in_success = torch.zeros(self.info.num_envs, device=self.info.device)
        else:
            self.time_in_success[env_ids] = 0.0

    def step(self) -> None:
        t = self.time_in_success
        self.time_in_success = torch.where(self.in_region, t + self.cfg.dt, torch.zeros_like(t))

    # swap-continuity carry: envs mid-dwell would otherwise restart the
    # success timer at every push (their success deferred by the full
    # dwell — a small but systematic per-push SR haircut)
    def get_state(self) -> dict[str, torch.Tensor] | None:
        if not isinstance(self.time_in_success, torch.Tensor):
            return None
        return {"time_in_success": self.time_in_success.detach().cpu().clone()}

    def set_state(self, blob: dict[str, torch.Tensor]) -> None:
        carried = blob["time_in_success"]
        if tuple(carried.shape) != tuple(self.time_in_success.shape):
            raise ValueError(
                f"TimeInSuccessNode.set_state: shape mismatch {tuple(carried.shape)} vs "
                f"{tuple(self.time_in_success.shape)} (the carried cohort differs)"
            )
        self.time_in_success = carried.to(self.time_in_success.device)


@dataclass(kw_only=True)
class TimeInSuccessNodeCfg(NodeCfg):
    class_type = TimeInSuccessNode
    dt: float  # env step period


class SuccessMetricNode(ProgressiveComputeNode):
    """Snapshot of mean(in_success_region), stepped in _get_dones right
    after the dwell timer - the measurement point. OWNED state, so the ADR
    stepper's feedback read at reset returns the END-OF-EPISODE value
    regardless of reset order (dirty stops at progressive state, and the
    stepper resets before this node does). So the stepper's Feedback
    lands on owned state, the ordinary feedback => owned rule."""

    def __init__(
        self, cfg: SuccessMetricNodeCfg, *, in_region: Ref, mask: Ref | None = None
    ) -> None:
        self.in_region = in_region
        # optional per-env mask: the mean over the masked envs only (a
        # phase's own success rate — the stand -> insert ladder gates on
        # the hole episodes); falls back to the population mean while
        # no env is masked in, so the gate never reads an empty set
        self.mask = mask
        self.mean_success = OutTensor(shape=())

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:  # population metric: full reseeds only
            self.mean_success = torch.tensor(0.0, device=self.info.device)

    def step(self) -> None:
        hits = self.in_region.float()
        if self.mask is not None:
            # the mask fallback is DATA, not control flow: step() runs once
            # per env step and the hot path carries no .item() syncs
            m = self.mask.float()
            count = m.sum()
            masked_mean = (hits * m).sum() / count.clamp(min=1.0)
            self.mean_success = torch.where(count > 0, masked_mean, hits.mean())
            return
        self.mean_success = hits.mean()

    # ── swap-continuity carry ────────────────────────────────────────────
    # A rebuilt graph reseeds mean_success to 0, which stalls the ADR
    # stepper's advance gate until the next full measurement. Tiny state,
    # cheap to carry.

    def get_state(self) -> dict[str, float]:
        return {"mean_success": float(self.mean_success.item())}

    def set_state(self, blob: dict[str, float]) -> None:
        self.mean_success = torch.tensor(float(blob["mean_success"]), device=self.info.device)


@dataclass(kw_only=True)
class SuccessMetricNodeCfg(NodeCfg):
    class_type = SuccessMetricNode


class SuccessStreakNode(ProgressiveComputeNode):
    """Whether the population has held the success region for a run of env
    steps: the ADR stepper's per-step success signal, where SuccessMetricNode's
    is per episode.

    Stepped in _get_dones after the success metric. A step qualifies when more
    than ``threshold`` of the envs are in the region, counted over every rank
    of a distributed run so that all ranks agree; ``sustained`` (0-d bool) is
    set once ``steps`` consecutive steps qualified. The task ends every env's
    episode on it, and that reset of every env starts the run anew. Nothing
    qualifies while the curriculum cannot advance: with ``advancement`` off or
    ``adr_level`` at ``num_adr_increments``. OWNED state, like the metric's:
    the stepper's feedback read at reset returns the value of the step that
    ended the episodes.
    """

    def __init__(self, cfg: SuccessStreakNodeCfg, *, in_region: Ref, adr_level: Ref) -> None:
        self.in_region = in_region
        self.adr_level = adr_level
        self.streak = OutTensor(shape=(), dtype=torch.long)
        # Allocated here so the stepper's reset reads False before the first reset.
        self.sustained = OutTensor(shape=(), dtype=torch.bool)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None or len(env_ids) == self.info.num_envs:
            device = self.info.device
            self.streak = torch.zeros((), dtype=torch.long, device=device)
            self.sustained = torch.zeros((), dtype=torch.bool, device=device)

    def step(self) -> None:
        cfg = self.cfg
        if not cfg.advancement:
            return
        in_region = self.in_region
        counts = torch.stack(
            (
                in_region.sum(dtype=torch.float64),
                torch.full((), in_region.shape[0], dtype=torch.float64, device=in_region.device),
            )
        )
        if dist.is_initialized() and dist.get_world_size() > 1:
            # Pooled counts, not a mean of rank means: every rank steps its
            # streak on the same number, so every rank ends its episodes on
            # the same step.
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        qualifies = (counts[0] > cfg.threshold * counts[1]) & (
            self.adr_level < cfg.num_adr_increments
        )
        self.streak = (self.streak + 1) * qualifies
        self.sustained = self.streak >= cfg.steps


@dataclass(kw_only=True)
class SuccessStreakNodeCfg(NodeCfg):
    class_type = SuccessStreakNode
    threshold: float  # fraction of the envs that must be in the region
    steps: int  # consecutive qualifying env steps before ``sustained``
    num_adr_increments: int  # the curriculum's last level
    advancement: bool  # whether the curriculum advances at all

    def __post_init__(self) -> None:
        super().__post_init__()
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"SuccessStreakNodeCfg.threshold={self.threshold}: must lie in [0, 1]")
        if self.steps < 1:
            raise ValueError(f"SuccessStreakNodeCfg.steps={self.steps}: must be >= 1")


# ── episode bookkeeping ──────────────────────────────────────────────────────


class EpisodeStateNode(IdempotentPrivilegedNode):
    """Idempotent mirror of DirectRLEnv's episode counter (census
    correction: the env maintains episode_length_buf; copying it is a sync,
    not a transition). Wire ``refresh_on=sim_tick.tick`` — no hook line.

    ``randomize_first_episode_length`` truncates each env's FIRST episode
    at an independent uniform time in [min_fraction·max, max]: a fresh
    launch (or a swap seeded with reset) starts every env at the same
    phase, and with timeout the dominant termination the cohort stays
    phase-locked indefinitely — every rollout then holds a single
    episode-phase slice across all envs (correlated updates) and per-step
    mean metrics sweep a sawtooth at the episode period. One randomized
    first cycle disperses the phases; every later episode runs full
    length, so steady-state episode statistics are untouched."""

    def __init__(self, cfg: EpisodeStateNodeCfg, env: DexProgramEnv) -> None:
        self.env = env
        self.episode_step_count = OutTensor()
        self.episode_timeout = OutTensor()

    def _random_max(self, shape, ref: torch.Tensor) -> torch.Tensor:
        full = int(self.env.max_episode_length)
        low = max(1, int(round(self.cfg.first_episode_min_fraction * full)))
        return torch.randint(low, full + 1, shape, dtype=ref.dtype, device=ref.device)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        # Dispersal keys on a per-env pending flag, NOT on the env_ids-is-
        # None branch: DirectRLEnv's boot reset passes ALL indices (never
        # None), so a None-branch draw is overwritten before training
        # starts — each env's first real reset must do the draw.
        buf = self.env.episode_length_buf
        full = int(self.env.max_episode_length)
        disperse = self.cfg.randomize_first_episode_length
        if env_ids is None:
            self.episode_step_count = torch.zeros_like(buf)
            self.episode_timeout = torch.zeros(buf.shape, dtype=torch.bool, device=buf.device)
            if disperse:
                self._episode_max = self._random_max(buf.shape, buf)
            else:
                self._episode_max = torch.full(buf.shape, full, dtype=buf.dtype, device=buf.device)
            self._dispersal_pending = torch.full(
                buf.shape, disperse, dtype=torch.bool, device=buf.device
            )
        else:
            self.episode_step_count[env_ids] = 0
            self.episode_timeout[env_ids] = False
            # A FULL-cohort reset re-phase-locks by definition — every env
            # restarts at step 0 together — so it must re-disperse even when
            # the pending flags were already consumed. Concretely: an
            # Option-A checkpoint restore issues an all-env reset wave AFTER
            # the boot reset spent the one-shot flags; without this the wave
            # discards the boot draws and the cohort rides a sawtooth until
            # natural failures desync it. Only orchestration (boot/restore)
            # ever resets all envs at once, so steady-state partial resets
            # are untouched.
            full_wave = int(env_ids.numel()) == int(buf.shape[0])
            if disperse and full_wave:
                self._episode_max[env_ids] = self._random_max((int(env_ids.numel()),), buf)
                self._dispersal_pending[env_ids] = False
                return
            pending = self._dispersal_pending[env_ids]
            if disperse and bool(pending.any()):
                draws = self._random_max(pending.shape, buf)
                self._episode_max[env_ids] = torch.where(
                    pending, draws, torch.full_like(draws, full)
                )
                self._dispersal_pending[env_ids] = False
            else:
                self._episode_max[env_ids] = full

    def adopt(self) -> None:
        # Carry swap: adopted episodes are mid-flight with real history —
        # never truncate them early; full length for everyone. Phase
        # re-dispersal is OPT-IN per push (ADOPT_PHASE_DISPERSAL): timers
        # carry verbatim, so an already-dispersed cohort stays dispersed
        # and re-arming would only buy the post-push SR blip. Arm it only
        # when the adopted cohort is actually phase-locked — that re-arm
        # (each env's NEXT reset draws a randomized length) is what makes
        # the dispersal cure hot-pushable onto a live locked cohort.
        buf = self.env.episode_length_buf
        self.episode_step_count = buf.clone()
        self.episode_timeout = torch.zeros(buf.shape, dtype=torch.bool, device=buf.device)
        self._episode_max = torch.full(
            buf.shape, int(self.env.max_episode_length), dtype=buf.dtype, device=buf.device
        )
        self._dispersal_pending = torch.full(
            buf.shape,
            bool(self.cfg.randomize_first_episode_length) and ADOPT_PHASE_DISPERSAL,
            dtype=torch.bool,
            device=buf.device,
        )

    def refresh(self) -> None:
        env = self.env
        self.episode_step_count = env.episode_length_buf
        self.episode_timeout = env.episode_length_buf >= self._episode_max - 1


@dataclass(kw_only=True)
class EpisodeStateNodeCfg(NodeCfg):
    class_type = EpisodeStateNode
    randomize_first_episode_length: bool = (
        False  # stagger initial resets across the environment batch
    )
    # floor for the randomized first episode, as a fraction of the full
    # length: must clear the settle re-anchor (1.0s of 10s) with margin
    first_episode_min_fraction: float = 0.2
