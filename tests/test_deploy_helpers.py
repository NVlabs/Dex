"""Deployment camera pairing and plant-clock pacing."""

import contextlib
import io
import time
import unittest

import numpy as np
import torch

from dextrah.deployment.utils import (
    GateStallMonitor,
    TickPacer,
)
from tests.ports import free_ports


class TestPairedCameraFeed(unittest.TestCase):
    """Wire-format parse + ts_ns pairing over a real loopback socket."""

    HW = (120, 160)
    PORTS = ("img_left_raw", "img_right_raw")

    def setUp(self):
        import zmq

        from dextrah.deployment.camera_feeds import PAIR_TOLERANCE_NS, zmq_pair
        from dextrah.deployment.program.ports import PortSpec

        self.left_port, self.right_port = free_ports(2)
        spec = PortSpec((1, *self.HW, 3), torch.uint8)
        self.receiver = zmq_pair(
            self.PORTS,
            (self.left_port, self.right_port),
            (spec, spec),
            PAIR_TOLERANCE_NS,
            lambda: 0,
            address="127.0.0.1",
        )
        ctx = zmq.Context.instance()
        self.push = []
        for port in (self.left_port, self.right_port):
            sock = ctx.socket(zmq.PUSH)
            sock.setsockopt(zmq.SNDHWM, 1)
            sock.connect(f"tcp://localhost:{port}")
            self.push.append(sock)

    def tearDown(self):
        for sock in self.push:
            sock.close(linger=0)
        self.receiver.close()

    def _send(self, eye: int, ts_ns: int, fill: int):
        import struct as _struct

        h, w = self.HW
        header = _struct.pack("<iiq", w, h, ts_ns)
        frame = np.full((h, w, 3), fill, dtype=np.uint8)
        self.push[eye].send_multipart([header, frame.tobytes()])

    def poll_pair(self) -> tuple[torch.Tensor, torch.Tensor, int] | None:
        delivered = self.receiver.poll()
        if delivered is None:
            return None
        frames, stamp = delivered
        return frames[self.PORTS[0]][0], frames[self.PORTS[1]][0], stamp

    def wait_first_pair(self, timeout_s: float) -> tuple[torch.Tensor, torch.Tensor, int]:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            pair = self.poll_pair()
            if pair is not None:
                return pair
            time.sleep(0.001)
        raise TimeoutError("No camera pair arrived before the test deadline")

    def wait_queued_frames(
        self, stamps: tuple[tuple[int, ...], tuple[int, ...]], timeout_s: float
    ) -> None:
        """Receive all candidates before letting a pairing poll consume either ring."""
        deadline = time.monotonic() + timeout_s
        for member, ring, expected in zip(self.receiver.members, self.receiver.rings, stamps):
            while not all(stamp in ring for stamp in expected):
                ring.update(member.drain())
                if all(stamp in ring for stamp in expected):
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Camera frames {expected} did not arrive before the deadline"
                    )
                time.sleep(0.001)

    def test_matched_pair_returned(self):
        self._send(0, ts_ns=1000, fill=7)
        self._send(1, ts_ns=1000, fill=9)
        left, right, ts = self.wait_first_pair(timeout_s=5.0)
        self.assertEqual(ts, 1000)
        self.assertEqual(int(left[0, 0, 0]), 7)
        self.assertEqual(int(right[0, 0, 0]), 9)

    def test_last_pair_stamps_refresh_only_on_match(self):
        t0 = (self.receiver.last_left_ts, self.receiver.last_right_ts)
        self._send(0, ts_ns=1000, fill=7)
        self._send(1, ts_ns=1000, fill=9)
        self.wait_first_pair(timeout_s=5.0)
        t1 = (self.receiver.last_left_ts, self.receiver.last_right_ts)
        self.assertGreater(t1, t0)
        self.assertIsNone(self.poll_pair())
        self.assertEqual((self.receiver.last_left_ts, self.receiver.last_right_ts), t1)

    def test_mismatched_ts_counts_and_holds(self):
        import time as _time

        # Beyond the production pairing tolerance: a 12 ms eye-to-eye gap
        # must never pair — count and hold instead.
        self._send(0, ts_ns=2_000_000, fill=1)
        self._send(1, ts_ns=14_000_000, fill=2)
        deadline = _time.monotonic() + 5.0
        pair = None
        while _time.monotonic() < deadline:
            pair = self.poll_pair()
            if self.receiver.pair_mismatches > 0:
                break
            _time.sleep(0.01)
        self.assertIsNone(pair)
        self.assertGreaterEqual(self.receiver.pair_mismatches, 1)

    def test_offset_stamps_pair_within_tolerance(self):
        # The rig condition: two driver processes stamp independently, a
        # few ms apart. Nearest-in-time pairing must deliver the pair and
        # report the OLDER eye's timestamp.
        self._send(0, ts_ns=10_000_000, fill=4)
        self._send(1, ts_ns=13_000_000, fill=5)
        left, right, ts = self.wait_first_pair(timeout_s=5.0)
        self.assertEqual(ts, 10_000_000)
        self.assertEqual(int(left[0, 0, 0]), 4)
        self.assertEqual(int(right[0, 0, 0]), 5)

    def test_tolerance_covers_free_running_60hz_phase_boundary(self) -> None:
        frame_period_ns = round(1e9 / 60)
        self._send(0, ts_ns=1_000_000_000, fill=4)
        self._send(
            1,
            ts_ns=1_000_000_000 + frame_period_ns // 2,
            fill=5,
        )

        left, right, ts = self.wait_first_pair(timeout_s=5.0)

        self.assertEqual(ts, 1_000_000_000)
        self.assertEqual(int(left[0, 0, 0]), 4)
        self.assertEqual(int(right[0, 0, 0]), 5)

    def test_overlap_selects_nearest_adjacent_candidate(self) -> None:
        frame_period_ns = round(1e9 / 60)
        left_ts = 1_000_000_000
        earlier_right_ts = left_ts - 8_400_000
        later_right_ts = earlier_right_ts + frame_period_ns
        self._send(1, ts_ns=earlier_right_ts, fill=4)
        self._send(0, ts_ns=left_ts, fill=5)
        self._send(1, ts_ns=later_right_ts, fill=6)
        self.wait_queued_frames(((left_ts,), (earlier_right_ts, later_right_ts)), timeout_s=5.0)

        pair = self.poll_pair()

        self.assertIsNotNone(pair)
        left, right, ts = pair
        self.assertEqual(ts, left_ts)
        self.assertEqual(int(left[0, 0, 0]), 5)
        self.assertEqual(int(right[0, 0, 0]), 6)

    def test_adjacent_captures_never_cross_pair(self):
        # Two captures one 60 Hz period apart, each with its own per-eye
        # offset: capture A must pair within itself, B within itself.
        period = 16_700_000
        self._send(0, ts_ns=1 * period, fill=10)
        self._send(1, ts_ns=1 * period + 3_000_000, fill=11)
        self._send(0, ts_ns=2 * period, fill=20)
        self._send(1, ts_ns=2 * period + 2_000_000, fill=21)
        self.wait_queued_frames(
            ((period, 2 * period), (period + 3_000_000, 2 * period + 2_000_000)),
            timeout_s=5.0,
        )

        first = self.poll_pair()
        self.assertIsNotNone(first)
        # Newest-first pairing: capture B is delivered; A's frames are
        # evicted as consumed-past, never mixed into B.
        left, right, ts = first
        self.assertEqual(int(left[0, 0, 0]), 20)
        self.assertEqual(int(right[0, 0, 0]), 21)
        self.assertEqual(ts, 2 * period)
        self.assertIsNone(self.poll_pair())

    def test_one_frame_never_pairs_twice(self):
        self._send(0, ts_ns=30_000_000, fill=1)
        self._send(1, ts_ns=31_000_000, fill=2)
        self.wait_first_pair(timeout_s=5.0)
        # A new left arrives near the ALREADY-CONSUMED right: no pair.
        self._send(0, ts_ns=33_000_000, fill=3)
        self.wait_queued_frames(((33_000_000,), ()), timeout_s=5.0)
        self.assertIsNone(self.poll_pair())

    def test_wrong_resolution_raises(self):
        import struct as _struct

        h, w = 60, 80
        header = _struct.pack("<iiq", w, h, 500)
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        self.push[0].send_multipart([header, frame.tobytes()])
        import time as _time

        deadline = _time.monotonic() + 5.0
        with self.assertRaisesRegex(ValueError, "robot process expects 120x160"):
            while _time.monotonic() < deadline:
                self.poll_pair()
                _time.sleep(0.01)


class TestTickPacer(unittest.TestCase):
    """The plant-clock gate: sim identity, real-rate averaging, re-base."""

    def test_sim_identity_matches_integer_decimation(self):
        # seq_per_tick = env_decimation = 2 (sim): due every 2 counts, zero
        # carry, dropped counts identical to the old delta - decimation.
        pacer = TickPacer(2.0, start_seq=0)
        self.assertFalse(pacer.due(1))
        self.assertTrue(pacer.due(2))
        self.assertEqual(pacer.advance(2), 0)
        self.assertFalse(pacer.due(3))
        self.assertTrue(pacer.due(4))
        self.assertEqual(pacer.advance(4), 0)
        # Plant surged 5 counts while the consumer stalled: 3 dropped, and
        # the next tick needs a fresh 2 counts (re-base, no catch-up).
        self.assertTrue(pacer.due(9))
        self.assertEqual(pacer.advance(9), 3)
        self.assertFalse(pacer.due(10))
        self.assertTrue(pacer.due(11))

    def test_fractional_rate_averages_exactly(self):
        # 1 kHz driver / 60 Hz control = 16.67 counts/tick: intervals must
        # alternate within {16, 17} and average to the exact control rate.
        pacer = TickPacer(1000.0 / 60.0, start_seq=0)
        tick_seqs = []
        for seq in range(1, 100_001):
            if pacer.due(seq):
                self.assertEqual(pacer.advance(seq), 0)
                tick_seqs.append(seq)
        intervals = [b - a for a, b in zip([0] + tick_seqs[:-1], tick_seqs)]
        self.assertEqual(set(intervals), {16, 17})
        self.assertAlmostEqual(len(tick_seqs), 6000, delta=1)

    def test_overshoot_rebases_not_catches_up(self):
        pacer = TickPacer(1000.0 / 60.0, start_seq=0)
        self.assertTrue(pacer.due(40))  # a 40-count stall
        self.assertEqual(pacer.advance(40), 23)
        self.assertFalse(pacer.due(40 + 16))  # full period again — no
        self.assertTrue(pacer.due(40 + 17))  # early catch-up tick

    def test_plant_slower_than_control_clock_raises(self):
        with self.assertRaisesRegex(ValueError, "cannot pace"):
            TickPacer(0.5, start_seq=0)


class TestGateStallMonitor(unittest.TestCase):
    """Frozen-plant-clock reporting: quiet window, report, fatal raise."""

    def test_quiet_inside_first_report_window(self):
        mon = GateStallMonitor(fatal=True)
        mon.start()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            mon.poll(seq=3)
        self.assertEqual(buf.getvalue(), "")

    def test_nonfatal_reports_without_raising(self):
        mon = GateStallMonitor(fatal=False)
        mon.FIRST_REPORT_S = 0.0
        mon.FATAL_S = 0.0
        mon.start()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            mon.poll(seq=3)
        self.assertIn("plant clock stalled: cpp_seq=3", buf.getvalue())

    def test_fatal_raises_past_fatal_window(self):
        mon = GateStallMonitor(fatal=True)
        mon.FIRST_REPORT_S = 0.0
        mon.FATAL_S = 0.0
        mon.start()
        with self.assertRaises(RuntimeError):
            mon.poll(seq=3)
