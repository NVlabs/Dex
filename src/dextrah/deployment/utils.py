"""Deployment utilities."""

import struct
import time

import numpy as np


class LoopTimer:
    """Wall-clock time per section of a loop, printed as window means.

    ``mark()`` starts a section; ``record(name)`` closes it under ``name`` and starts
    the next; ``step(n)`` ends an iteration and, every ``window`` iterations, prints
    one ``[label]`` line: the iteration, the rate, each section's mean and the mean
    iteration time. Host-side clock reads only: a section ending in a device sync
    carries the device time it waited for.

    The rate and the sections measure one interval: both run from the window's first
    ``mark()`` to its last section boundary, so the section means sum to the mean
    iteration time. A tick that ran a host reset is counted in ``resets=`` because
    reset work is not steady state, and a window carrying one is not a steady rate.
    """

    def __init__(self, window: int, label: str) -> None:
        self.validate_window(window)
        self._window = window
        self._label = label
        self._sections: dict[str, float] = {}
        self._count = 0
        self._window_start: float | None = None
        self._mark_t = 0.0
        self._resets = 0

    @staticmethod
    def validate_window(window: int) -> None:
        """Validate the timing window at parser and construction boundaries."""
        if window < 1:
            raise ValueError(f"must be at least 1 tick, got {window}")

    def mark(self) -> None:
        self._mark_t = time.monotonic()
        if self._window_start is None:
            self._window_start = self._mark_t

    def record(self, name: str) -> None:
        now = time.monotonic()
        self._sections[name] = self._sections.get(name, 0.0) + now - self._mark_t
        self._mark_t = now

    def step(self, step_num: int, *, reset: bool = False) -> None:
        """Finish a tick; optionally flag its startup/reset cost in the window."""
        self._resets += reset
        self._count += 1
        if self._count < self._window:
            return
        if self._window_start is None:
            raise RuntimeError(f"[{self._label}] LoopTimer.step before the first mark()")
        sections = " | ".join(
            f"{name}={1000 * total / self._count:.2f}ms" for name, total in self._sections.items()
        )
        mean_ms = 1000 * (self._mark_t - self._window_start) / self._count
        if mean_ms <= 0:
            raise RuntimeError(f"[{self._label}] timing window must have positive duration")
        rate_hz = 1000 / mean_ms
        print(
            f"[{self._label}] step={step_num} rate={rate_hz:.1f}Hz resets={self._resets} | {sections} | "
            f"total={mean_ms:.2f}ms",
            flush=True,
        )
        self._sections = dict.fromkeys(self._sections, 0.0)
        self._count = 0
        self._window_start = self._mark_t
        self._resets = 0


class TickPacer:
    """Paces control ticks by the plant's own clock (``cpp_seq``).

    A tick is due when ``cpp_seq`` has advanced ``seq_per_tick`` counts since
    the last tick. ``seq_per_tick = control_dt * cpp_seq_hz``: the sim worker
    bumps once per physics step so this is exactly ``env_decimation``; the
    real C++ driver bumps at its command-thread rate (1 kHz on kuka_allegro),
    giving a non-integral period (16.67) that the fractional carry alternates
    (17/17/16) to hit the exact control rate on the driver's RT clock.

    Overshoot of a full count or more is dropped, not chased: the phase
    re-bases and the surplus is returned as missed counts — a stalled tick
    must not be followed by catch-up ticks at intervals the policy never
    trained on.
    """

    def __init__(self, seq_per_tick: float, start_seq: int):
        if seq_per_tick < 1.0:
            raise ValueError(
                f"TickPacer: seq_per_tick={seq_per_tick:.3f} < 1 — the plant "
                f"bumps cpp_seq slower than the control clock, so it cannot "
                f"pace the loop."
            )
        self._seq_per_tick = seq_per_tick
        self._last_seq = start_seq
        self._carry = 0.0

    def due(self, seq: int) -> bool:
        return (seq - self._last_seq) + self._carry >= self._seq_per_tick

    def advance(self, seq: int) -> int:
        """Consume the tick at ``seq``; returns dropped counts (0 normally)."""
        overshoot = (seq - self._last_seq) + self._carry - self._seq_per_tick
        self._last_seq = seq
        if overshoot < 1.0:
            self._carry = overshoot
            return 0
        self._carry = 0.0
        return int(overshoot)


class GateStallMonitor:
    """Report a frozen plant clock from inside the tick gate.

    A tick is due every control period (~17 ms); a gate spinning for a
    second means the plant stopped bumping ``cpp_seq`` (driver crashed or
    stopped, sim hung), not a slow tick. The ``[robot]`` heartbeat lives
    inside the tick body and never fires while gated, so without this
    monitor the wedge is silent. Constructed with ``fatal=True`` (real
    plants, not part of this release; the sim plant's is non-fatal), a
    long stall raises — a real robot must not sit armed on a dead plant.

    ``start()`` at gate entry, ``poll(seq)`` on every unsatisfied iteration.
    """

    FIRST_REPORT_S = 1.0
    REPORT_EVERY_S = 2.0
    FATAL_S = 5.0

    def __init__(self, fatal: bool):
        self._fatal = fatal
        self._gate_start = 0.0
        self._next_report = 0.0

    def start(self) -> None:
        self._gate_start = time.monotonic()
        self._next_report = self._gate_start + self.FIRST_REPORT_S

    def poll(self, seq: int) -> None:
        now = time.monotonic()
        if now < self._next_report:
            return
        stalled_s = now - self._gate_start
        if self._fatal and stalled_s >= self.FATAL_S:
            raise RuntimeError(
                f"[robot] plant clock stalled: cpp_seq={seq} for "
                f"{stalled_s:.1f}s — the C++ driver stopped bumping "
                f"cpp_seq. A real robot must not sit armed on a dead "
                f"plant."
            )
        print(
            f"[robot] plant clock stalled: cpp_seq={seq} for "
            f"{stalled_s:.1f}s (tick gate unsatisfied)",
            flush=True,
        )
        self._next_report = now + self.REPORT_EVERY_S


# The two-part device wire's header: (width, height, stamp ns) of the raw payload part.
FRAME_HEADER = struct.Struct("<iiq")
# The retired TacMap wire's header (fingers, height, width, stamp ns), named when an old
# publisher sends it (``parse_zmq_frame``).
LEGACY_TACTILE_HEADER = struct.Struct("<iiiq")


def pack_zmq_frame(payload: np.ndarray, hw: tuple[int, int], stamp_ns: int) -> list[bytes]:
    """Pack one uint8 payload into the two-part message ``parse_zmq_frame`` reads.

    Args:
        payload: The raw bytes' array: a camera's ``(H, W, 3)`` RGB, a TacMap's ``(F, H, W)``.
        hw: The ``(height, width)`` the header carries.
        stamp_ns: The sample's wall stamp.
    """
    if payload.dtype != np.uint8:
        raise ValueError(f"pack_zmq_frame: expected uint8 bytes, got {payload.dtype}")
    header = FRAME_HEADER.pack(hw[1], hw[0], stamp_ns)
    return [header, np.ascontiguousarray(payload).tobytes()]


def parse_zmq_frame(
    parts: list[bytes], hw: tuple[int, int], shape: tuple[int, ...]
) -> tuple[int, np.ndarray]:
    """Parse one two-part device message into (stamp ns, ``shape`` uint8 array).

    Wire format (robot-control's RealSense and Sharpa tactile publishers, the sim plants'
    cameras, the program sim worker's TacMap): a 16-byte ``<iiq`` header
    (width, height, timestamp_ns) part, then ``prod(shape)`` raw bytes. ``hw`` is the
    recorded ``(height, width)`` the header must carry and ``shape`` the payload's: a
    camera's ``(H, W, 3)``, a TacMap's ``(F, H, W)``. A size mismatch is a
    misconfiguration, not data.
    """
    if len(parts) != 2:
        raise ValueError(f"expected [header, payload], got {len(parts)} parts")
    if len(parts[0]) != FRAME_HEADER.size:
        legacy = (
            " (the legacy TacMap wire's [fingers, height, width, timestamp_ns]: its publisher "
            "predates the shared wire)"
            if len(parts[0]) == LEGACY_TACTILE_HEADER.size
            else ""
        )
        raise ValueError(
            f"expected a {FRAME_HEADER.size}-byte [width, height, timestamp_ns] header, got "
            f"{len(parts[0])} bytes{legacy}"
        )
    width, height, ts_ns = FRAME_HEADER.unpack(parts[0])
    if (height, width) != tuple(hw):
        raise ValueError(
            f"frame is {height}x{width}, the robot process expects {hw[0]}x{hw[1]} — wrong "
            "publisher or wrong deployment config."
        )
    size = int(np.prod(shape))
    if len(parts[1]) != size:
        raise ValueError(f"payload is {len(parts[1])} bytes, expected {size} (uint8 {shape})")
    return ts_ns, np.frombuffer(parts[1], dtype=np.uint8).reshape(shape)
