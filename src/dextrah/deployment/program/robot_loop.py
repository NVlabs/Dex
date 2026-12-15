"""Plant-clock-paced execution of a program robot host, in the caller's thread."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

import torch

from dextrah.deployment.utils import GateStallMonitor, LoopTimer, TickPacer
from dextrah.program.contract import PORT

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from dextrah.deployment.program.host import RobotHost


class Plant(Protocol):
    """The SHM client surface; reads return unbatched joint arrays."""

    @property
    def cpp_seq(self) -> int: ...

    def read_state(self) -> tuple[NDArray[np.float64], NDArray[np.float64], int]: ...

    def read_state_episodic(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], int, int, int, int]: ...

    def write_cmd_position(
        self,
        pos: NDArray[np.generic],
        vel: NDArray[np.generic],
        *,
        rate_hz: float,
        cmd_reset_seq: int | None = None,
        cmd_read_seq: int | None = None,
    ) -> None: ...


class _DeviceFeeds:
    """One freshness policy for every declared source, including startup/reset. A source's
    delivery stages every port it returns; stamps and ages are kept per source."""

    def __init__(self, host: RobotHost, seconds_per_seq: float, stale_s: float) -> None:
        self.host = host
        self.seconds_per_seq = seconds_per_seq
        self.stale_s = stale_s
        self.stamps: dict[int, int] = {}  # feed index -> newest staged stamp
        self.received_seq: dict[int, int] = {}  # feed index -> plant seq of that delivery
        self.reset_wall_ns: int | None = None

    def poll(self, seq: int) -> None:
        for index, feed in enumerate(self.host.feeds):
            candidate = feed.poll()
            if candidate is None:
                continue
            values, stamp_ns = candidate
            previous = self.stamps.get(index)
            if previous is not None and stamp_ns <= previous:
                continue
            if self.reset_wall_ns is not None and stamp_ns < self.reset_wall_ns:
                continue
            for port, value in values.items():
                self.host.stage(port, value)
            self.stamps[index] = stamp_ns
            self.received_seq[index] = seq

    def wait(self, seq: int, *, reset_wall_ns: int | None, timeout_s: float) -> None:
        # The plant can be paused waiting for this command. This barrier uses
        # a shared monotonic wall deadline; normal-operation age uses plant time.
        self.reset_wall_ns = reset_wall_ns
        self.received_seq.clear()
        deadline = time.monotonic() + timeout_s
        while self.host.feeds:
            self.poll(seq)
            missing = [
                port
                for index, feed in enumerate(self.host.feeds)
                if index not in self.received_seq
                for port in feed.ports
            ]
            if not missing:
                return
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"device feeds {missing} supplied no fresh frame within {timeout_s:g}s "
                    f"of wall time (reset_wall_ns={reset_wall_ns})"
                )
            time.sleep(0.0002)

    def stage(self, seq: int) -> None:
        self.poll(seq)
        for index, feed in enumerate(self.host.feeds):
            received = self.received_seq[index]
            age_s = (seq - received) * self.seconds_per_seq
            if age_s > self.stale_s:
                names = feed.ports[0] if len(feed.ports) == 1 else feed.ports
                raise RuntimeError(
                    f"device feed {names!r} stale for {age_s:g}s of plant time; "
                    f"limit is {self.stale_s:g}s"
                )


@torch.no_grad()
def run(
    host: RobotHost,
    plant: Plant,
    *,
    until: Callable[[int], bool],
    episodic: bool,
    seq_per_tick: float,
    feed_stale_s: float,
    gate_stall_fatal: bool,
    reset_feed_timeout_s: float,
    commands: Callable[[], None] | None = None,
    timer: LoopTimer | None = None,
) -> None:
    """Gate, read once, stage, compute once and write once per control tick.

    Args:
        host: Built host with all device feeds supplied by the caller.
        plant: Attached SHM client (or another implementation of its surface).
        until: Stop when this returns true for the number of completed ticks.
        episodic: Read reset events and attach reset provenance to commands.
        seq_per_tick: Plant sequence counts per control period, with fractional carry.
        feed_stale_s: Maximum time without a new frame, measured in plant time.
        gate_stall_fatal: Raise on a stalled plant clock (required on a real plant).
        reset_feed_timeout_s: Shared wall-time deadline in seconds for all feeds
            at startup and after reset, when the plant may be paused.
        commands: Optional callback, called once per tick on this thread after
            staging joints and before reset or computation. Apply operator
            commands here so policy entry re-seeds from this tick's joints.
        timer: Optional per-section wall-clock timing of every tick (``gate``, ``read``,
            ``commands``, ``feeds``, ``tick`` up to the targets' device-to-host copy,
            ``write``), printed every window of ticks.

    All graph buffers retain their addresses. CPU staging derives shape and dtype
    from the host's plan buffers. The command copy to CPU is the device-to-host
    synchronization boundary; graph execution itself stays on the device.
    """
    for name, value in (
        ("step_dt", host.step_dt),
        ("seq_per_tick", seq_per_tick),
        ("feed_stale_s", feed_stale_s),
        ("reset_feed_timeout_s", reset_feed_timeout_s),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive, got {value!r}")
    if until(0):
        return
    pacer = TickPacer(seq_per_tick, start_seq=plant.cpp_seq)
    stall_monitor = GateStallMonitor(fatal=gate_stall_fatal)
    feeds = _DeviceFeeds(host, host.step_dt / seq_per_tick, feed_stale_s)
    q_stage = torch.empty_like(host.inputs[PORT.Q], device="cpu")
    qd_stage = torch.empty_like(host.inputs[PORT.QD], device="cpu")
    pos, vel = host.joint_targets()
    pos_stage = torch.empty_like(pos, device="cpu")
    vel_stage = torch.empty_like(vel, device="cpu")
    pos_array, vel_array = pos_stage.numpy().reshape(-1), vel_stage.numpy().reshape(-1)
    last_reset_seq = 0
    tick = 0

    if timer is not None:
        reset_count = host.reset_count
        timer.mark()
    while not until(tick):
        stall_monitor.start()
        seq = plant.cpp_seq
        while not pacer.due(seq):
            if until(tick):
                return
            stall_monitor.poll(seq)
            time.sleep(0.0002)
            seq = plant.cpp_seq
        if timer is not None:
            timer.record("gate")

        reset_wall_ns = None
        reset_event = False
        if episodic:
            q, qd, seq, reset_seq, done_mask, wall_ns = plant.read_state_episodic()
            if reset_seq > last_reset_seq:
                if done_mask != 1:
                    raise ValueError(
                        f"reset event {reset_seq} has done_mask={done_mask:#x}; "
                        "the single-environment robot host expects mask 0x1"
                    )
                reset_event = True
                reset_wall_ns = wall_ns
                last_reset_seq = reset_seq
        else:
            q, qd, seq = plant.read_state()
        pacer.advance(seq)

        q_stage.copy_(torch.from_numpy(q).reshape(q_stage.shape))
        qd_stage.copy_(torch.from_numpy(qd).reshape(qd_stage.shape))
        host.stage(PORT.Q, q_stage)
        host.stage(PORT.QD, qd_stage)
        if timer is not None:
            timer.record("read")
        if commands is not None:
            commands()
        if timer is not None:
            timer.record("commands")
        if tick == 0 or reset_event:
            # The fabric must seed from this read's measured joints, including
            # the first tick on plants without an episodic extension.
            host.reset()
            feeds.wait(seq, reset_wall_ns=reset_wall_ns, timeout_s=reset_feed_timeout_s)
        else:
            feeds.stage(seq)
        if timer is not None:
            timer.record("feeds")

        host.tick()
        pos, vel = host.joint_targets()
        pos_stage.copy_(pos)
        vel_stage.copy_(vel)
        if timer is not None:
            timer.record("tick")
        if episodic:
            plant.write_cmd_position(
                pos_array,
                vel_array,
                rate_hz=1.0 / host.step_dt,
                cmd_reset_seq=last_reset_seq,
                cmd_read_seq=seq,
            )
        else:
            plant.write_cmd_position(pos_array, vel_array, rate_hz=1.0 / host.step_dt)
        tick += 1
        if timer is not None:
            timer.record("write")
            # Reset-bearing ticks include startup or mode-entry work, not just steady state.
            timer.step(tick, reset=host.reset_count != reset_count)
            reset_count = host.reset_count
