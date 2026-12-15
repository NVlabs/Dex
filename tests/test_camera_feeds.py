"""Camera feeds: ``match_pair``/``PairedCameraFeed`` selection, the two-part wire
checks, the stamp-domain guard and the SHM pair members.

The sequences carry their expected pairs, stamps and ``pair_mismatches`` written out
here, derived by hand from the matcher's rules (rings of 4 per eye; the newest unconsumed left
with the nearest unconsumed right within 8.5 ms; one-time consumption; both or neither; the
older eye's stamp; a poll with fresh frames on both eyes and no pair counts a mismatch).
"""

from __future__ import annotations

import struct
import time
import uuid
from collections import deque
from collections.abc import Iterator

import numpy as np
import pytest
import torch
import zmq

from dextrah.deployment import camera_feeds
from dextrah.deployment.camera_feeds import (
    PairedCameraFeed,
    ShmCameraFeed,
    match_pair,
    shm_pair,
    zmq_camera,
    zmq_pair,
)
from dextrah.deployment.program.ports import PortSpec
from dextrah.deployment.sim_shm import SimCameraSharedMemory
from tests.ports import free_ports

HW = (4, 6)
SPEC = PortSpec((1, *HW, 3), torch.uint8)
TOLERANCE_NS = 8_500_000
P = 16_666_667  # one 60 Hz period
B = 1_000_000_000
LEFT, RIGHT = "img_left_raw", "img_right_raw"
LEFT_TCP, RIGHT_TCP = 15580, 15581


def zero_clock() -> int:
    """The clock the hand-written stamps (1 s .. 2 s) sit near."""
    return 0


class ScriptedSocket:
    """A PULL socket whose queue the test fills; everything queued is delivered at once.

    ``backlog`` stands for the TCP stream behind the local pipe: a ``poll`` moves up to the
    RCVHWM of it into ``queue``, as ZMQ's I/O thread refills a drained pipe.
    """

    def __init__(self) -> None:
        self.queue: deque[list[bytes]] = deque()
        self.backlog: deque[list[bytes]] = deque()
        self.port: int | None = None

    def setsockopt(self, key: int, value: int) -> None:
        assert key == zmq.RCVHWM and value == 4

    def bind(self, address: str) -> None:
        self.port = int(address.rpartition(":")[2])

    def recv_multipart(self, *, flags: int) -> list[bytes]:
        assert flags == zmq.NOBLOCK
        if not self.queue:
            raise zmq.Again
        return self.queue.popleft()

    def poll(self, timeout: int, flags: int) -> int:
        assert flags == zmq.POLLIN
        while self.backlog and len(self.queue) < 4:
            self.queue.append(self.backlog.popleft())
        return zmq.POLLIN if self.queue else 0

    def close(self, *, linger: int) -> None:
        assert linger == 0


class ScriptedContext:
    def __init__(self) -> None:
        self.sockets: dict[int, ScriptedSocket] = {}
        self.made: list[ScriptedSocket] = []

    def socket(self, kind: int) -> ScriptedSocket:
        assert kind == zmq.PULL
        sock = ScriptedSocket()
        self.made.append(sock)
        return sock

    def by_port(self, port: int) -> ScriptedSocket:
        return next(sock for sock in self.made if sock.port == port)


@pytest.fixture
def context(monkeypatch: pytest.MonkeyPatch) -> ScriptedContext:
    ctx = ScriptedContext()
    monkeypatch.setattr(zmq.Context, "instance", lambda *args: ctx)
    return ctx


def frame_bytes(fill: int, hw: tuple[int, int] = HW) -> bytes:
    return np.full((*hw, 3), fill, dtype=np.uint8).tobytes()


def camera_message(stamp: int, fill: int, hw: tuple[int, int] = HW) -> list[bytes]:
    return [struct.pack("<iiq", hw[1], hw[0], stamp), frame_bytes(fill, hw)]


def test_bind_zmq_cameras_keeps_pairs_atomic_and_other_views_independent(
    context: ScriptedContext,
) -> None:
    wrist, overhead = "img_wrist_raw", "img_overhead_inspection_raw"
    specs = {LEFT: SPEC, RIGHT: SPEC, wrist: PortSpec((1, 3, 5, 3), torch.uint8), overhead: SPEC}
    tcp = {LEFT: 15580, RIGHT: 15581, wrist: 15582, overhead: 15583}
    feeds = camera_feeds.bind_zmq_cameras(
        specs, ((LEFT, RIGHT),), tcp, clock=zero_clock, address="127.0.0.1"
    )
    assert [feed.ports for feed in feeds] == [(LEFT, RIGHT), (wrist,), (overhead,)]
    for port, fill in ((LEFT, 11), (wrist, 33), (overhead, 44)):
        _, height, width, _ = specs[port].shape
        context.by_port(tcp[port]).queue.append(camera_message(B, fill, hw=(height, width)))
    assert feeds[0].poll() is None
    for feed, port, fill in ((feeds[1], wrist, 33), (feeds[2], overhead, 44)):
        frames, stamp = feed.poll()
        assert stamp == B and set(frames) == {port}
        assert tuple(frames[port].shape) == specs[port].shape
        assert torch.all(frames[port] == fill)
    context.by_port(tcp[RIGHT]).queue.append(camera_message(B + 1000, 22))
    frames, stamp = feeds[0].poll()
    assert stamp == B and set(frames) == {LEFT, RIGHT}
    assert torch.all(frames[LEFT] == 11) and torch.all(frames[RIGHT] == 22)
    assert all(feed.poll() is None for feed in feeds)


@pytest.mark.parametrize(
    ("ports", "pairs", "message"),
    [
        ({LEFT: 15580}, (), "ports: missing.*img_right_raw"),
        ({LEFT: 15580, RIGHT: 15580}, (), "ports must be distinct"),
        ({LEFT: 0, RIGHT: 15581}, (), "outside 1..65535"),
        ({LEFT: 15580, RIGHT: 15581}, ((LEFT, LEFT),), "two distinct"),
        (
            {LEFT: 15580, RIGHT: 15581},
            ((LEFT, RIGHT), (RIGHT, LEFT)),
            "more than one pair",
        ),
    ],
)
def test_bind_zmq_cameras_refuses_invalid_contract_before_binding(
    context: ScriptedContext,
    ports: dict[str, int],
    pairs: tuple[tuple[str, str], ...],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        camera_feeds.bind_zmq_cameras(
            {LEFT: SPEC, RIGHT: SPEC}, pairs, ports, clock=zero_clock, address="127.0.0.1"
        )
    assert context.made == []


class GroupArm:
    """``PairedCameraFeed`` with two ZMQ members on the two-part wire."""

    def __init__(self, ctx: ScriptedContext) -> None:
        self.feed = zmq_pair(
            (LEFT, RIGHT),
            (LEFT_TCP, RIGHT_TCP),
            (SPEC, SPEC),
            TOLERANCE_NS,
            zero_clock,
            address="127.0.0.1",
        )
        self.sockets = (ctx.by_port(LEFT_TCP), ctx.by_port(RIGHT_TCP))

    def send(self, eye: int, stamp: int, fill: int) -> None:
        self.sockets[eye].queue.append(camera_message(stamp, fill))

    def poll(self) -> tuple[int, int, int] | None:
        delivered = self.feed.poll()
        if delivered is None:
            return None
        frames, stamp = delivered
        assert set(frames) == {LEFT, RIGHT}
        assert all(tuple(f.shape) == SPEC.shape for f in frames.values())
        return int(frames[LEFT][0, 0, 0, 0]), int(frames[RIGHT][0, 0, 0, 0]), stamp

    @property
    def mismatches(self) -> int:
        return self.feed.pair_mismatches


# Each step: the frames sent ((eye, stamp, fill); eye 0 left, 1 right), then one poll and its
# expected (left fill, right fill, pair stamp) or None. Then the expected pair_mismatches.
SEQUENCES = {
    # Per-eye jitter within tolerance; a lone left waits for its partner without a mismatch.
    "jitter": (
        [
            ([(0, B, 1), (1, B + 3_000_000, 2)], (1, 2, B)),
            ([(0, B + P, 3), (1, B + P - 2_000_000, 4)], (3, 4, B + P - 2_000_000)),
            ([(0, B + 2 * P, 5)], None),
            ([(1, B + 2 * P + 8_400_000, 6)], (5, 6, B + 2 * P)),
        ],
        0,
    ),
    # Drops: the newest left pairs and the older left is consumed past; a lone right waits
    # without a mismatch; fresh frames on both eyes a period apart count one mismatch, and the
    # partner arriving later pairs and evicts the unpaired right.
    "drops": (
        [
            ([(0, B, 1), (0, B + P, 2), (1, B + P + 1_000_000, 3)], (2, 3, B + P)),
            ([(1, B + 2 * P, 4)], None),
            ([(0, B + 3 * P, 5)], None),
            ([(1, B + 3 * P + 500_000, 6)], (5, 6, B + 3 * P)),
            ([], None),
        ],
        1,
    ),
    # A 12 ms gap never pairs and counts on every poll while both stay fresh; the near right
    # pairs, after which the remaining right alone counts nothing.
    "mismatch": (
        [
            ([(0, B, 1), (1, B + 12_000_000, 2)], None),
            ([], None),
            ([(1, B + 1_000_000, 3)], (1, 3, B)),
            ([], None),
        ],
        2,
    ),
    # The right eye's phase drifts 2 ms per frame across the whole tolerance and beyond: every
    # frame within 8.5 ms pairs, the +10 ms frame does not (one mismatch), and the next left
    # re-locks onto it from one period later (16.67 - 10 = 6.67 ms).
    "phase_drift": (
        [
            (
                [(0, B + k * P, 2 * k), (1, B + k * P + d, 2 * k + 1)],
                (2 * k, 2 * k + 1, B + k * P + min(d, 0)),
            )
            for k, d in enumerate(range(-8_000_000, 8_000_001, 2_000_000))
        ]
        + [
            ([(0, B + 9 * P, 18), (1, B + 9 * P + 10_000_000, 19)], None),
            ([(0, B + 10 * P, 20)], (20, 19, B + 9 * P + 10_000_000)),
        ],
        1,
    ),
    # Ring overflow: six lefts keep the newest four; a right near an evicted left finds no
    # partner (one mismatch); a right near the newest left pairs.
    "ring_overflow": (
        [
            ([*((0, B + k * P, k) for k in range(6)), (1, B + P, 10)], None),
            ([(1, B + 5 * P + 1_000_000, 11)], (5, 11, B + 5 * P)),
        ],
        1,
    ),
}


@pytest.mark.parametrize("name", sorted(SEQUENCES))
def test_matcher_sequences(context: ScriptedContext, name: str) -> None:
    steps, mismatches = SEQUENCES[name]
    impl = GroupArm(context)
    for index, (sends, expected) in enumerate(steps):
        for eye, stamp, fill in sends:
            impl.send(eye, stamp, fill)
        assert impl.poll() == expected, f"step {index}"
    assert impl.mismatches == mismatches


def test_match_pair_is_the_selection_alone() -> None:
    left = {B: None, B + P: None}
    right = {B + P - 8_400_000: None, B + P + 1_000_000: None}
    assert match_pair(left, right, 0, 0, TOLERANCE_NS) == (B + P, B + P + 1_000_000)
    assert match_pair(left, right, B + P, 0, TOLERANCE_NS) is None
    assert match_pair(left, right, 0, B + P + 1_000_000, TOLERANCE_NS) is None


def test_match_pair_tolerance_is_inclusive_and_ties_take_the_first_right() -> None:
    left = {B: None}
    assert match_pair(left, {B + TOLERANCE_NS: None}, 0, 0, TOLERANCE_NS) == (B, B + TOLERANCE_NS)
    assert match_pair(left, {B - TOLERANCE_NS: None}, 0, 0, TOLERANCE_NS) == (B, B - TOLERANCE_NS)
    assert match_pair(left, {B + TOLERANCE_NS + 1: None}, 0, 0, TOLERANCE_NS) is None
    # Equal distance on both sides: the first-inserted (here the older) right wins.
    assert match_pair(left, {B - 1_000: None, B + 1_000: None}, 0, 0, TOLERANCE_NS) == (
        B,
        B - 1_000,
    )
    assert match_pair(left, {B + 1_000: None, B - 1_000: None}, 0, 0, TOLERANCE_NS) == (
        B,
        B + 1_000,
    )


def test_pair_drains_each_eye_through_its_tcp_backlog(context: ScriptedContext) -> None:
    """Each eye's socket holds four messages in its pipe and the rest in TCP. One poll
    reaches the newest frame on both eyes, so the eyes do not lag by their own backlog
    depths, which would leave their four-frame rings sharing no stamp."""
    arm = GroupArm(context)
    for eye, frames in ((0, 10), (1, 7)):
        for k in range(frames):
            arm.send(eye, B + k * P, k)
        socket = arm.sockets[eye]
        socket.backlog.extend(socket.queue)
        socket.queue.clear()
        socket.queue.extend(socket.backlog.popleft() for _ in range(4))
    assert arm.poll() == (6, 6, B + 6 * P)
    assert all(not s.queue and not s.backlog for s in arm.sockets)


def test_drain_yields_one_message_at_a_time(context: ScriptedContext) -> None:
    """A consumer keeps only what it selects: the drain never collects the backlog first."""
    zmq_camera(LEFT, LEFT_TCP, SPEC, zero_clock, address="127.0.0.1")  # binds the socket
    sock = context.by_port(LEFT_TCP)
    sock.queue.extend(camera_message(B + k * P, k) for k in range(3))
    drained = camera_feeds._drain(sock)
    next(drained)
    assert len(sock.queue) == 2


def test_pair_refuses_unequal_eyes(context: ScriptedContext) -> None:
    with pytest.raises(ValueError, match="unequal size"):
        zmq_pair(
            (LEFT, RIGHT),
            (LEFT_TCP, RIGHT_TCP),
            (SPEC, PortSpec((1, 5, 6, 3), torch.uint8)),
            TOLERANCE_NS,
            zero_clock,
            address="127.0.0.1",
        )


# ---- the two-part message: refused in the drain, before any ring or staging --------------------


BAD_RIGHT = {
    "three parts": ([*camera_message(B, 9), b""], r"expected \[header, payload\]"),
    "bad header": ([b"\0" * 8, frame_bytes(9)], "16-byte"),
    "short payload": ([struct.pack("<iiq", 6, 4, B), b"\0"], "payload"),
    "wrong size": (camera_message(B, 9, hw=(5, 6)), "expects 4x6"),
}


@pytest.mark.parametrize("case", sorted(BAD_RIGHT))
def test_pair_refuses_a_bad_message_before_its_ring(context: ScriptedContext, case: str) -> None:
    message, match = BAD_RIGHT[case]
    feed = GroupArm(context).feed
    context.by_port(LEFT_TCP).queue.append(camera_message(B, 1))
    context.by_port(RIGHT_TCP).queue.append(message)
    with pytest.raises(ValueError, match=match) as raised:
        feed.poll()
    assert f"port {RIGHT_TCP}" in str(raised.value)
    left_ring, right_ring = feed.rings
    assert list(left_ring) == [B] and int(left_ring[B][0, 0, 0]) == 1
    assert right_ring == {}


@pytest.mark.parametrize("case", sorted(BAD_RIGHT))
def test_independent_camera_refuses_a_bad_message(context: ScriptedContext, case: str) -> None:
    message, match = BAD_RIGHT[case]
    feed = zmq_camera(RIGHT, RIGHT_TCP, SPEC, zero_clock, address="127.0.0.1")
    sock = context.by_port(RIGHT_TCP)
    sock.queue.append(camera_message(B, 1))
    sock.queue.append(message)
    with pytest.raises(ValueError, match=match):
        feed.poll()
    # newest-wins never selected: nothing was staged
    assert feed.last_stamp == 0


def test_independent_camera_delivers_its_newest_frame(context: ScriptedContext) -> None:
    feed = zmq_camera(LEFT, LEFT_TCP, SPEC, zero_clock, address="127.0.0.1")
    sock = context.by_port(LEFT_TCP)
    for stamp, fill in [(B + P, 2), (B, 1), (B + 2 * P, 3)]:
        sock.queue.append(camera_message(stamp, fill))
    frames, stamp = feed.poll()
    frame = frames[LEFT]
    assert (stamp, int(frame[0, 0, 0, 0]), tuple(frame.shape)) == (B + 2 * P, 3, SPEC.shape)
    sock.queue.append(camera_message(B + P, 9))
    assert feed.poll() is None


# ---- the stamp-domain guard, on an injected clock ------------------------------------------


def epoch_clock() -> int:
    return 1_761_800_000_000_000_000  # an epoch instant in 2025


@pytest.mark.parametrize("paired", [False, True])
def test_startup_backlog_uses_newest_stamp_for_domain(
    context: ScriptedContext, paired: bool
) -> None:
    now = epoch_clock()
    if paired:
        feed = zmq_pair(
            (LEFT, RIGHT),
            (LEFT_TCP, RIGHT_TCP),
            (SPEC, SPEC),
            TOLERANCE_NS,
            epoch_clock,
            address="127.0.0.1",
        )
        ports = (LEFT_TCP, RIGHT_TCP)
    else:
        feed = zmq_camera(LEFT, LEFT_TCP, SPEC, epoch_clock, address="127.0.0.1")
        ports = (LEFT_TCP,)
    for port in ports:
        for seq in range(9):
            context.by_port(port).backlog.append(camera_message(now - (8 - seq) * 15 * 10**9, seq))
    frames, stamp = feed.poll()
    assert stamp == now
    if paired:
        assert all(torch.all(frame == 8) for frame in frames.values())
    else:
        assert torch.all(frames[LEFT] == 8)


def test_pair_names_the_wrong_domain_eye(context: ScriptedContext) -> None:
    now = epoch_clock()
    feed = zmq_pair(
        (LEFT, RIGHT),
        (LEFT_TCP, RIGHT_TCP),
        (SPEC, SPEC),
        TOLERANCE_NS,
        epoch_clock,
        address="127.0.0.1",
    )
    context.by_port(LEFT_TCP).queue.append(camera_message(now - 5_000_000, 1))
    # an uptime (CLOCK_MONOTONIC) stamp on the right eye
    context.by_port(RIGHT_TCP).queue.append(camera_message(123_456_000_000_000, 1))
    with pytest.raises(ValueError, match="host wall time") as raised:
        feed.poll()
    assert f"camera {RIGHT!r}" in str(raised.value)
    assert feed.rings[1] == {}


def test_independent_camera_refuses_an_uptime_stamp(context: ScriptedContext) -> None:
    feed = zmq_camera(LEFT, LEFT_TCP, SPEC, epoch_clock, address="127.0.0.1")
    context.by_port(LEFT_TCP).queue.append(camera_message(123_456_000_000_000, 1))
    with pytest.raises(ValueError, match=f"camera {LEFT!r}.*host wall time"):
        feed.poll()


def test_domain_guard_checks_the_first_sample_only(context: ScriptedContext) -> None:
    now = [epoch_clock()]
    feed = zmq_camera(LEFT, LEFT_TCP, SPEC, lambda: now[0], address="127.0.0.1")
    sock = context.by_port(LEFT_TCP)
    sock.queue.append(camera_message(now[0] - 1_000_000, 1))
    assert feed.poll() is not None
    now[0] += 3600 * 10**9  # an hour later: a content-age gate would refuse, the guard does not
    sock.queue.append(camera_message(epoch_clock() + P, 1))
    assert feed.poll() is not None


# ---- SHM members --------------------------------------------------------------------------


class Region:
    """A camera SHM region the sim worker's writer publishes: one slot, one frame per write."""

    def __init__(self, name: str, hw: tuple[int, int] = HW) -> None:
        self.name = name
        self.hw = hw
        self.writer = SimCameraSharedMemory(name, color_width=hw[1], color_height=hw[0])

    def write(self, stamp: int, fill: int) -> None:
        self.writer.write_color_frame(np.full((*self.hw, 3), fill, dtype=np.uint8), stamp)

    def close(self) -> None:
        self.writer.close()


@pytest.fixture
def regions() -> Iterator[dict[str, Region]]:
    tag = uuid.uuid4().hex[:12]
    made = {side: Region(f"{side}_{tag}") for side in ("cam_left", "cam_right")}
    yield made
    for region in made.values():
        region.close()


def shm_group(regions: dict[str, Region], clock=time.time_ns) -> PairedCameraFeed:
    names = (regions["cam_left"].name, regions["cam_right"].name)
    return shm_pair((LEFT, RIGHT), names, (SPEC, SPEC), clock)


def test_shm_pair_straddling_two_cycles_stages_nothing_then_pairs(regions) -> None:
    feed = shm_group(regions)
    offset = feed.members[0].offset_ns
    left, right = regions["cam_left"], regions["cam_right"]
    s = time.monotonic_ns()  # cycle n: the worker's one stamp on both regions
    left.write(s, 1)
    right.write(s, 1)
    right.write(s + P, 2)  # the right region already holds cycle n+1
    assert feed.poll() is None
    assert feed.pair_mismatches == 1
    left.write(s + P, 2)
    frames, stamp = feed.poll()
    assert (int(frames[LEFT][0, 0, 0, 0]), int(frames[RIGHT][0, 0, 0, 0])) == (2, 2)
    assert stamp == s + P + offset
    # a slot read twice is never a second sample
    assert feed.poll() is None
    assert feed.pair_mismatches == 1


def test_shm_pair_never_pairs_a_torn_read_across_cycles(regions) -> None:
    """Cycles 4 ms apart, inside the ZMQ pair tolerance: a poll that finds the left region at
    cycle n+1 and the right still at the unconsumed cycle n stages nothing, because the worker
    writes one stamp to both regions and an SHM pair matches equal stamps only."""
    feed = shm_group(regions)
    left, right = regions["cam_left"], regions["cam_right"]
    m = time.monotonic_ns()
    for region in (left, right):
        region.write(m, 1)  # cycle n, never polled
    left.write(m + 4_000_000, 2)  # cycle n+1 reached the left region only
    assert feed.poll() is None
    assert feed.pair_mismatches == 1
    right.write(m + 4_000_000, 2)
    frames, _ = feed.poll()
    assert (int(frames[LEFT][0, 0, 0, 0]), int(frames[RIGHT][0, 0, 0, 0])) == (2, 2)


def test_shm_pair_skipped_cycle_stays_unpaired(regions) -> None:
    feed = shm_group(regions)
    offset = feed.members[0].offset_ns
    left, right = regions["cam_left"], regions["cam_right"]
    m = time.monotonic_ns()  # the worker stamps CLOCK_MONOTONIC
    for region in (left, right):
        region.write(m, 1)
    assert feed.poll()[1] == m + offset
    left.write(m + P, 2)  # the right region skips cycle n+1
    assert feed.poll() is None
    for region in (left, right):
        region.write(m + 2 * P, 3)
    frames, stamp = feed.poll()
    assert (int(frames[LEFT][0, 0, 0, 0]), stamp) == (3, m + 2 * P + offset)
    assert feed.pair_mismatches == 0


def test_shm_pair_shares_one_offset_from_the_clock(regions) -> None:
    feed = shm_group(regions, epoch_clock)
    first, second = feed.members
    assert first.offset_ns == second.offset_ns
    assert abs(first.offset_ns - (epoch_clock() - time.monotonic_ns())) < 10**9


def test_shm_member_names_the_wrong_domain_eye(regions) -> None:
    # The epoch clock maps a monotonic stamp into the epoch; a device-tick stamp written as
    # if it were monotonic lands far from it and is refused on its own eye.
    feed = shm_group(regions, epoch_clock)
    regions["cam_left"].write(time.monotonic_ns(), 1)
    regions["cam_right"].write(time.monotonic_ns() + 10**18, 1)
    with pytest.raises(ValueError, match="camera region 'cam_right_.*host wall time"):
        feed.poll()


def test_shm_member_refuses_a_region_of_another_size(regions) -> None:
    """The region's header is checked against the plan's frame size when the eye attaches."""
    other = Region(f"cam_left_{uuid.uuid4().hex[:12]}", (5, 6))
    try:
        names = (other.name, regions["cam_right"].name)
        feed = shm_pair((LEFT, RIGHT), names, (SPEC, SPEC), time.time_ns)
        with pytest.raises(ValueError, match=f"shm_{other.name} .*5x6 \\(HxW\\), expected 4x6"):
            feed.poll()
    finally:
        other.close()


def test_shm_member_keeps_its_frame_past_the_next_read(regions) -> None:
    """A ring frame owns its bytes: the reader's buffer is overwritten by the next read."""
    feed = shm_group(regions)
    left = feed.members[0]
    m = time.monotonic_ns()
    regions["cam_left"].write(m, 1)
    ((_, first),) = left.drain()
    regions["cam_left"].write(m + P, 2)
    ((_, second),) = left.drain()
    assert (int(first[0, 0, 0]), int(second[0, 0, 0])) == (1, 2)


def test_independent_shm_feed_takes_its_offset_from_the_clock(regions, monkeypatch) -> None:
    monkeypatch.setattr(camera_feeds.time, "monotonic_ns", lambda: 100)
    feed = ShmCameraFeed(LEFT, regions["cam_left"].name, SPEC, lambda: 1_000)
    regions["cam_left"].write(500, 7)
    frame, stamp = feed.poll()
    assert stamp == 500 + (1_000 - 100)
    assert frame[LEFT].shape == (1, *HW, 3) and torch.all(frame[LEFT] == 7)


# ---- a real loopback pair ---------------------------------------------------------------------


def test_loopback_pair_over_existing_wire() -> None:
    left_tcp, right_tcp = free_ports(2)
    feed = zmq_pair(
        (LEFT, RIGHT),
        (left_tcp, right_tcp),
        (SPEC, SPEC),
        TOLERANCE_NS,
        time.time_ns,
        address="127.0.0.1",
    )
    ctx = zmq.Context.instance()
    pushes = []
    try:
        for port in (left_tcp, right_tcp):
            push = ctx.socket(zmq.PUSH)
            push.connect(f"tcp://localhost:{port}")
            pushes.append(push)
        now = time.time_ns()
        pushes[0].send_multipart(camera_message(now, 4))
        pushes[1].send_multipart(camera_message(now + 3_000_000, 5))
        deadline = time.monotonic() + 5.0
        delivered = None
        while delivered is None and time.monotonic() < deadline:
            delivered = feed.poll()
            time.sleep(0.005)
        assert delivered is not None
        frames, stamp = delivered
        assert stamp == now
        assert (int(frames[LEFT][0, 0, 0, 0]), int(frames[RIGHT][0, 0, 0, 0])) == (4, 5)
    finally:
        for push in pushes:
            push.close(linger=0)
        feed.close()


@pytest.mark.parametrize("paired", [False, True])
def test_loopback_startup_backlog_uses_newest_stamp(paired: bool) -> None:
    tcp = free_ports(2 if paired else 1)
    now = epoch_clock()
    if paired:
        feed = zmq_pair(
            (LEFT, RIGHT), tuple(tcp), (SPEC, SPEC), TOLERANCE_NS, epoch_clock, address="127.0.0.1"
        )
        sockets = [member.socket for member in feed.members]
    else:
        feed = zmq_camera(LEFT, tcp[0], SPEC, epoch_clock, address="127.0.0.1")
        sockets = [feed.socket]
    pushes = []
    try:
        for port in tcp:
            push = zmq.Context.instance().socket(zmq.PUSH)
            push.setsockopt(zmq.SNDTIMEO, 1000)
            push.connect(f"tcp://127.0.0.1:{port}")
            pushes.append(push)
            push.send_multipart(camera_message(now - 90 * 10**9, 1))
            push.send_multipart(camera_message(now, 2))
        assert all(sock.poll(1000, zmq.POLLIN) for sock in sockets)
        frames, stamp = feed.poll()
        assert stamp == now
        if paired:
            assert all(torch.all(frame == 2) for frame in frames.values())
        else:
            assert torch.all(frames[LEFT] == 2)
    finally:
        for push in pushes:
            push.close(linger=0)
        feed.close()
