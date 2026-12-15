"""Observation delay: a training-side model of the age a robot stream's frame has when the
policy reads it.

On the robot every camera and the TacMap block arrive on their own clocks and the host stages
the newest delivery (latest wins), so the policy reads frames older than the joints and, across
streams, of different ages. In training every source is read at one simulated instant. A delayed
stream instead serves, per env, the frame the stream showed ``idx`` control steps back.

The model, one rule for every stream (each range is a stated cfg field; ``(0, 0)`` everywhere
serves the current frame):

- per env at reset: a whole-step delay ``d`` uniform over the integers of ``delay_steps`` and a
  fraction ``phi`` uniform over ``delay_fraction``;
- per step: ``idx = d + Bernoulli(phi)``: the fraction is a sub-step capture phase, realised as
  a held frame with that probability (no substep render);
- per lane, a probability drawn per env at reset from that lane's ``lane_fractions`` range: one
  more frame back with that probability each step. A stereo pair is one group with the eyes as
  lanes, so the eyes share ``d`` and ``phi`` and the later eye adds the pair's skew in whole
  frames (its expected skew is the drawn fraction of a step, its worst one frame); the TacMap
  block's lanes are its fingers;
- never back in time: a lane's ``idx`` grows by at most one per step (the robot's newest-stamp
  rule), so a lane following another by a fraction never serves a newer frame than it. The cap
  trims the realised ages a little below the drawn ones (a skew drawn at 0.3 realises about
  0.25 frames beside a 0.5 phase);
- never across a reset: on its reset step an env serves the current frame, as an undelayed
  stream does, and ``idx`` is then capped by the episode's frames, so the first frames repeat
  until ``d`` older ones exist.

Every frame served is one the undelayed stream showed: two nodes per group. The ring
(``ObservationDelayNode``, progressive) steps at the start of each cycle (a family's
``pre_physics_step``), when its sources still hold the frames the last observation read (a
camera re-renders only after the next physics tick, and lazily, after the step's resets). It
pushes them, draws ``idx`` and gathers each lane's frame ``idx`` steps back. The select
(``DelaySelectNode``, stateless) serves, at observation time, the live source where ``idx`` is
0 and the gathered frame elsewhere. A reset sets ``idx`` to 0. A builder makes no node for a
stream whose ranges are all zero (the ring refuses them), so such a stream's graph, random
stream and observation are unchanged.

Both nodes are privileged: the robot reads its streams at their real age, so they exist only in
the simulator's process. The select's outputs carry the source's output names, so each reader
and each deployment port keeps its name.
They accept but do not read ``env``: their bases set ``requires_env``, which ``make()``
checks at construction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.program.bases import PrivilegedNode, ProgressivePrivilegedNode
from dextrah.program.contract import delay_node, delay_ring_node

if TYPE_CHECKING:
    from dextrah.envs.dex_program_env import DexProgramEnv


def ring_capacity(
    owner: str,
    delay_steps: tuple[int, int],
    delay_fraction: tuple[float, float],
    lane_fractions: tuple[tuple[float, float], ...],
) -> int:
    """The past frames a ring holds: the largest ``idx`` the ranges reach (the current frame is
    the live source's). Zero where every range is zero.

    Refuses an invalid range first (``check_delay_ranges``), so a builder that skips the ring at
    zero still checks what was stated."""
    check_delay_ranges(owner, delay_steps, delay_fraction, lane_fractions)
    return delay_steps[1] + (delay_fraction[1] > 0.0) + any(hi > 0.0 for _, hi in lane_fractions)


def check_delay_ranges(
    owner: str,
    delay_steps: tuple[int, int],
    delay_fraction: tuple[float, float],
    lane_fractions: tuple[tuple[float, float], ...],
) -> None:
    """Refuses an invalid range, naming ``owner``: its arity and element types as well as its
    bounds."""
    _check_pair(owner, "delay_steps", delay_steps, (int,))
    _check_pair(owner, "delay_fraction", delay_fraction, (int, float))
    for value in lane_fractions:
        _check_pair(owner, "lane_fractions", value, (int, float))
    lo, hi = delay_steps
    if not 0 <= lo <= hi:
        raise ValueError(
            f"{owner}.delay_steps: (lo, hi) whole control steps with 0 <= lo <= hi "
            f"(got {delay_steps!r})"
        )
    for field, value in (
        ("delay_fraction", delay_fraction),
        *(("lane_fractions", r) for r in lane_fractions),
    ):
        if not 0.0 <= value[0] <= value[1] < 1.0:
            raise ValueError(
                f"{owner}.{field}: a fraction range is (lo, hi) with 0 <= lo <= hi < 1 "
                f"(got {value!r})"
            )


def _check_pair(owner: str, field: str, value: object, types: tuple[type, ...]) -> None:
    """Refuses ``value`` unless it is a ``(lo, hi)`` tuple of ``types`` (a bool is none)."""
    if not (
        isinstance(value, tuple)
        and len(value) == 2
        and all(isinstance(v, types) and not isinstance(v, bool) for v in value)
    ):
        names = " or ".join(t.__name__ for t in types)
        raise ValueError(f"{owner}.{field}: a (lo, hi) tuple of {names} (got {value!r})")


def _uniform(lo: float, hi: float, n: int, like: torch.Tensor) -> torch.Tensor | float:
    """``n`` draws uniform on ``[lo, hi]``; a zero-width range draws nothing."""
    if lo == hi:
        return lo
    return lo + (hi - lo) * torch.rand(n, device=like.device, dtype=like.dtype)


class ObservationDelayNode(ProgressivePrivilegedNode):
    """The ring and the index rule (module docstring). A subclass binds each source as the
    input ``src_<channel>`` and says how a channel's rows follow the lanes (``_slots``). Per
    channel it outputs ``held_<channel>``, each row's frame ``idx`` steps back, and
    ``live_<channel>``, where ``idx`` is 0 and the select serves the live source instead."""

    def __init__(self, cfg: ObservationDelayNodeCfg, env: DexProgramEnv, **sources: Ref) -> None:
        self.cfg = cfg  # ``_slots`` reads it below; ``make`` sets it only after construction
        if set(sources) != set(cfg.channels):
            raise ValueError(
                f"{type(cfg).__name__}: wired sources {sorted(sources)} are not the cfg's "
                f"channels {sorted(cfg.channels)}"
            )
        num_envs, device = self.info.num_envs, self.info.device
        lanes = len(cfg.lane_fractions)
        self._phase = cfg.delay_fraction[1] > 0.0
        self._lanes = any(hi > 0.0 for _, hi in cfg.lane_fractions)
        self._d = torch.zeros(num_envs, dtype=torch.long, device=device)
        self._phi = torch.zeros(num_envs, device=device)
        self._lane_fraction = torch.zeros(num_envs, lanes, device=device)
        self._prev = torch.zeros(num_envs, lanes, dtype=torch.long, device=device)
        self._valid = torch.zeros(num_envs, 1, dtype=torch.long, device=device)
        self._all_envs = torch.arange(num_envs, device=device)
        # the step's work buffers: the draws, their outcomes, idx and the ring slots
        self._u_phase = torch.zeros(num_envs, device=device)
        self._held = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self._u_lane = torch.zeros(num_envs, lanes, device=device)
        self._lagged = torch.zeros(num_envs, lanes, dtype=torch.bool, device=device)
        self._idx = torch.zeros(num_envs, lanes, dtype=torch.long, device=device)
        self._slot = torch.zeros(num_envs, lanes, dtype=torch.long, device=device)
        self._live = torch.ones(num_envs, lanes, dtype=torch.bool, device=device)
        # per channel: its rows' live flags; made on the first frame (its shape): the ring,
        # its rows flat over (slot, leading row), each leading row's offset, the gathered row
        # indices and the gathered frames
        self._live_rows = {ch: self._slots(ch, self._live).clone() for ch in cfg.channels}
        self._rings: dict[str, torch.Tensor] = {}
        self._rows: dict[str, torch.Tensor] = {}
        self._offsets: dict[str, torch.Tensor] = {}
        self._picks: dict[str, torch.Tensor] = {}
        self._head = 0
        for channel in cfg.channels:
            setattr(self, f"src_{channel}", sources[channel])
            setattr(self, f"held_{channel}", OutTensor())
            setattr(self, f"live_{channel}", OutTensor())

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        cfg = self.cfg
        if env_ids is None:
            env_ids = self._all_envs
        n = env_ids.shape[0]
        lo, hi = cfg.delay_steps
        self._d[env_ids] = (
            lo if lo == hi else torch.randint(lo, hi + 1, (n,), device=self._d.device)
        )
        self._phi[env_ids] = _uniform(*cfg.delay_fraction, n, self._phi)
        for lane, (lo_f, hi_f) in enumerate(cfg.lane_fractions):
            self._lane_fraction[env_ids, lane] = _uniform(lo_f, hi_f, n, self._phi)
        self._prev[env_ids] = 0
        self._valid[env_ids] = 0  # no frame of the new episode is in the ring yet
        self._live[env_ids] = True  # the reset step serves the current frame
        self._publish_live()

    def step(self) -> None:
        capacity = self.cfg.capacity
        self._head = (self._head + 1) % capacity
        for channel in self.cfg.channels:
            frame = getattr(self, f"src_{channel}")  # the frame the last observation read
            if channel not in self._rings:
                self._make_ring(channel, frame)
            self._rings[channel][self._head] = frame
        self._valid.add_(1).clamp_(max=capacity)
        idx = self._idx
        idx.copy_(self._d.unsqueeze(1).expand_as(idx))
        if self._phase:
            torch.lt(self._u_phase.uniform_(), self._phi, out=self._held)
            idx.add_(self._held.unsqueeze(1))
        if self._lanes:
            torch.lt(self._u_lane.uniform_(), self._lane_fraction, out=self._lagged)
            idx.add_(self._lagged)
        torch.minimum(idx, self._prev.add_(1), out=idx)
        torch.minimum(idx, self._valid, out=idx)
        self._prev.copy_(idx)
        torch.eq(idx, 0, out=self._live)
        self._publish_live()
        # frame idx steps back is the ring's (idx - 1)-th newest; an idx-0 row gathers a slot
        # the select never serves
        slots = torch.neg(idx, out=self._slot).add_(self._head + 1).remainder_(capacity)
        for channel in self.cfg.channels:
            pick = self._picks[channel]
            torch.mul(self._slots(channel, slots), pick.numel(), out=pick).add_(
                self._offsets[channel]
            )
            held = getattr(self, f"held_{channel}")
            torch.index_select(
                self._rows[channel],
                0,
                pick.view(-1),
                out=held.view(pick.numel(), *held.shape[pick.dim() :]),
            )

    def _publish_live(self) -> None:
        for channel, rows in self._live_rows.items():
            rows.copy_(self._slots(channel, self._live))
            setattr(self, f"live_{channel}", rows)

    def _make_ring(self, channel: str, frame: torch.Tensor) -> None:
        """The channel's ring and gather buffers, on its first frame."""
        self._check_frame(channel, frame)
        capacity = self.cfg.capacity
        ring = self._rings[channel] = frame.new_zeros((capacity, *frame.shape))
        lead = self._slots(channel, self._slot).shape  # the rows following the lanes
        rows = lead.numel()
        self._rows[channel] = ring.view(capacity * rows, *frame.shape[len(lead) :])
        self._offsets[channel] = torch.arange(rows, device=frame.device).view(lead)
        self._picks[channel] = torch.zeros(lead, dtype=torch.long, device=frame.device)
        setattr(self, f"held_{channel}", torch.zeros_like(frame))

    def _check_frame(self, channel: str, frame: torch.Tensor) -> None:
        """Refuse a source frame the lanes cannot index (first step)."""

    def _slots(self, channel: str, per_lane: torch.Tensor) -> torch.Tensor:
        """A per-lane ``(num_envs, lanes)`` tensor as the channel's leading rows:
        ``(num_envs,)`` for a channel following one lane, ``(num_envs, lanes)`` for one whose
        dim 1 is the lanes."""
        raise NotImplementedError


@dataclass(kw_only=True)
class ObservationDelayNodeCfg(NodeCfg):
    """The ranges every delay node states (module docstring); no field has a default."""

    class_type = None
    # the delayed outputs, each named as the source output it delays
    channels: tuple[str, ...]
    # whole control steps (lo, hi), drawn per env at reset
    delay_steps: tuple[int, int]
    # the sub-step fraction (lo, hi) in [0, 1), drawn per env at reset: a held frame's
    # probability each step
    delay_fraction: tuple[float, float]
    # per lane, the (lo, hi) probability range of one more frame back each step
    lane_fractions: tuple[tuple[float, float], ...]
    # the past frames the ring holds (``ring_capacity`` of the ranges)
    capacity: int

    def __post_init__(self) -> None:
        super().__post_init__()
        name = type(self).__name__
        if not self.channels or len(set(self.channels)) != len(self.channels):
            raise ValueError(
                f"{name}.channels: distinct channel names, at least one (got {self.channels!r})"
            )
        if not self.lane_fractions:
            raise ValueError(f"{name}.lane_fractions: one range per lane, at least one lane")
        needed = ring_capacity(name, self.delay_steps, self.delay_fraction, self.lane_fractions)
        if needed == 0:
            raise ValueError(
                f"{name}: every range is zero, which serves the current frame; build no delay "
                "node for it"
            )
        if self.capacity != needed:
            raise ValueError(
                f"{name}.capacity {self.capacity}: the ranges reach {needed} frames back, so "
                f"the ring must hold exactly {needed} frames"
            )


class CameraDelayNode(ObservationDelayNode):
    """One camera timing group: a lone stream (one lane) or a stereo pair (the eyes as lanes,
    the earlier first). Each channel — a stream's raw RGB, depth or mask — follows its
    stream's lane (``channel_lanes``)."""

    def _slots(self, channel: str, per_lane: torch.Tensor) -> torch.Tensor:
        return per_lane[:, self.cfg.channel_lanes[self.cfg.channels.index(channel)]]


@dataclass(kw_only=True)
class CameraDelayNodeCfg(ObservationDelayNodeCfg):
    class_type = CameraDelayNode
    # per channel, the lane (the group's stream, in declaration order) it follows
    channel_lanes: tuple[int, ...]

    def __post_init__(self) -> None:
        super().__post_init__()
        lanes = len(self.lane_fractions)
        if len(self.channel_lanes) != len(self.channels) or not all(
            0 <= lane < lanes for lane in self.channel_lanes
        ):
            raise ValueError(
                f"CameraDelayNodeCfg.channel_lanes {self.channel_lanes!r}: one lane in "
                f"[0, {lanes}) per channel {self.channels!r}"
            )


class TactileDelayNode(ObservationDelayNode):
    """The TacMap block: one channel ``(N, F, H, W)`` whose fingers ``F`` are the lanes."""

    def _check_frame(self, channel: str, frame: torch.Tensor) -> None:
        fingers = len(self.cfg.lane_fractions)
        if frame.dim() < 2 or frame.shape[1] != fingers:
            raise ValueError(
                f"TactileDelayNode: {channel} is {tuple(frame.shape)}, its dim 1 must hold the "
                f"{fingers} fingers lane_fractions names"
            )

    def _slots(self, channel: str, per_lane: torch.Tensor) -> torch.Tensor:
        return per_lane


@dataclass(kw_only=True)
class TactileDelayNodeCfg(ObservationDelayNodeCfg):
    class_type = TactileDelayNode


class DelaySelectNode(PrivilegedNode):
    """Serves each channel under the source's output name: the live source where the ring's
    ``live_<channel>`` is set, the ring's ``held_<channel>`` elsewhere (module docstring)."""

    def __init__(self, cfg: DelaySelectNodeCfg, env: DexProgramEnv, **wires: Ref) -> None:
        expected = {f"{kind}_{ch}" for ch in cfg.channels for kind in ("src", "held", "live")}
        if set(wires) != expected:
            raise ValueError(
                f"DelaySelectNodeCfg: wired inputs {sorted(wires)} are not {sorted(expected)}"
            )
        for key, ref in wires.items():
            setattr(self, key, ref)
        for channel in cfg.channels:
            setattr(self, channel, OutTensor())
        self._served: set[str] = set()

    def compute(self) -> None:
        """The first compute assigns each output, which the engine keeps as its buffer; later
        ones write into that buffer (an own output read in its stage is the buffer)."""
        for channel in self.cfg.channels:
            src = getattr(self, f"src_{channel}")
            live = getattr(self, f"live_{channel}")
            held = getattr(self, f"held_{channel}")
            mask = live.view(*live.shape, *(1,) * (src.dim() - live.dim()))
            if channel in self._served:
                torch.where(mask, src, held, out=getattr(self, channel))
            else:
                setattr(self, channel, torch.where(mask, src, held))
                self._served.add(channel)


@dataclass(kw_only=True)
class DelaySelectNodeCfg(NodeCfg):
    class_type = DelaySelectNode
    # the delayed outputs, each named as the source output it serves
    channels: tuple[str, ...]

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.channels or len(set(self.channels)) != len(self.channels):
            raise ValueError(
                f"DelaySelectNodeCfg.channels: distinct channel names, at least one "
                f"(got {self.channels!r})"
            )


def delayed(
    ring_cfg: ObservationDelayNodeCfg, env: DexProgramEnv, source: str, frames: dict[str, Ref]
) -> tuple[ObservationDelayNode, dict[str, Ref]]:
    """Build a group's ring and select over the source frames ``frames`` (one per
    ``ring_cfg.channels``) of the node ``source``; returns the ring, which the family steps in
    ``pre_physics_step``, and the refs the readers wire, keyed as ``frames``."""
    ring = ring_cfg.make(
        env, name=delay_ring_node(source), **{ch: frames[ch] for ch in ring_cfg.channels}
    )
    wires = {}
    for ch in ring_cfg.channels:
        wires.update(
            {
                f"src_{ch}": frames[ch],
                f"held_{ch}": getattr(ring, f"held_{ch}"),
                f"live_{ch}": getattr(ring, f"live_{ch}"),
            }
        )
    select = DelaySelectNodeCfg(channels=ring_cfg.channels).make(
        env, name=delay_node(source), **wires
    )
    return ring, {ch: getattr(select, ch) for ch in ring_cfg.channels}
