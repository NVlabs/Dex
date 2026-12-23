"""Independent program cameras and the TacMap stream consume one two-part wire
(``camera_feeds.ZmqFeed``: ``zmq_camera`` and ``program.feeds.tactile_feed``); the sim
plant's other device streams are read from its stream regions (``ShmStreamFeed``).

The stamps are the ones these cases always used (100 to 1300 ns); the domain guard's clock
is stated beside them: 0, which puts every stamp within the bound.
"""

from __future__ import annotations

import struct
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import zmq

from dextrah.deployment import camera_feeds
from dextrah.deployment.camera_feeds import ZmqFeed, zmq_camera
from dextrah.deployment.program.feeds import (
    ShmStreamFeed,
    tactile_feed,
)
from dextrah.deployment.program.ports import PortSpec
from dextrah.deployment.program.sim_worker import stream_region
from dextrah.deployment.sim_shm import StreamSharedMemory
from dextrah.deployment.utils import pack_zmq_frame, parse_zmq_frame
from dextrah.program.contract import PORT
from tests.ports import free_ports

SPEC = PortSpec((1, 4, 6, 3), torch.uint8)
# five fingers' maps on a 4x6 grid, as the plan's TacMap port declares them
TACTILE_SPEC = PortSpec((1, 5, 4, 6), torch.uint8)
IN_ORDER = (0, 1, 2, 3, 4)  # the driver's finger order is the plan's
FLUSH_DEADLINE_S = 5.0


def clock() -> int:
    return 0


def camera_message(stamp: int, fill: int, hw: tuple[int, int] = (4, 6)) -> list[bytes]:
    height, width = hw
    return [
        struct.pack("<iiq", width, height, stamp),
        np.full((height, width, 3), fill, dtype=np.uint8).tobytes(),
    ]


class CameraSocket:
    """A local pipe with a separate backlog that arrives on the next socket poll."""

    def __init__(self) -> None:
        self.frames: deque[list[bytes]] = deque()
        self.backlog: deque[list[bytes]] = deque()
        self.options: dict[int, int] = {}
        self.bound = ""
        self.closed = False

    def setsockopt(self, key: int, value: int) -> None:
        self.options[key] = value

    def bind(self, address: str) -> None:
        self.bound = address

    def recv_multipart(self, *, flags: int) -> list[bytes]:
        assert flags == zmq.NOBLOCK
        if not self.frames:
            raise zmq.Again
        return self.frames.popleft()

    def poll(self, timeout: int, flags: int) -> int:
        assert 0 < timeout <= 1 and flags == zmq.POLLIN
        self.frames.extend(self.backlog)
        self.backlog.clear()
        return zmq.POLLIN if self.frames else 0

    def close(self, *, linger: int) -> None:
        assert linger == 0
        self.closed = True


@pytest.fixture
def camera_sockets(monkeypatch: pytest.MonkeyPatch) -> list[CameraSocket]:
    sockets = []

    def make_socket(kind: int) -> CameraSocket:
        assert kind == zmq.PULL
        result = CameraSocket()
        sockets.append(result)
        return result

    monkeypatch.setattr(zmq.Context, "instance", lambda: SimpleNamespace(socket=make_socket))
    return sockets


def test_camera_returns_newest_frame_with_its_stamp(camera_sockets: list[CameraSocket]) -> None:
    feed = zmq_camera("img_wrist_raw", 12345, SPEC, clock, address="10.0.0.7")
    receiver = camera_sockets[0]
    assert receiver.bound == "tcp://10.0.0.7:12345"
    assert 0 < receiver.options[zmq.RCVHWM] <= 4
    assert feed.poll() is None
    receiver.frames.extend([camera_message(100, 1), camera_message(300, 3), camera_message(200, 2)])
    frames, stamp = feed.poll()
    frame = frames[feed.ports[0]]
    assert stamp == 300
    assert frame.shape == SPEC.shape and frame.dtype == torch.uint8
    assert torch.all(frame == 3)
    assert feed.poll() is None
    receiver.frames.extend([camera_message(300, 8), camera_message(299, 9)])
    assert feed.poll() is None
    receiver.frames.append(camera_message(400, 4))
    frames, stamp = feed.poll()
    next_frame = frames[feed.ports[0]]
    assert stamp == 400 and torch.all(next_frame == 4)
    assert torch.all(frame == 3)
    feed.close()
    assert receiver.closed


def test_camera_drains_tcp_refills(camera_sockets: list[CameraSocket]) -> None:
    feed = zmq_camera("img_left_raw", 12345, SPEC, clock, address="127.0.0.1")
    camera_sockets[0].frames.append(camera_message(100, 1))
    camera_sockets[0].backlog.append(camera_message(200, 2))
    frames, stamp = feed.poll()
    frame = frames[feed.ports[0]]
    assert stamp == 200 and torch.all(frame == 2)


def test_cameras_progress_independently(camera_sockets: list[CameraSocket]) -> None:
    left = zmq_camera("img_left_raw", 12345, SPEC, clock, address="127.0.0.1")
    wrist_spec = PortSpec((1, 2, 5, 3), torch.uint8)
    wrist = zmq_camera("img_wrist_raw", 12346, wrist_spec, clock, address="127.0.0.1")
    camera_sockets[0].frames.append(camera_message(900, 9))
    frames, left_stamp = left.poll()
    left_frame = frames[left.ports[0]]
    assert left_stamp == 900 and torch.all(left_frame == 9)
    assert wrist.poll() is None
    camera_sockets[1].frames.append(camera_message(100, 1, (2, 5)))
    frames, wrist_stamp = wrist.poll()
    wrist_frame = frames[wrist.ports[0]]
    assert wrist_stamp == 100 and torch.all(wrist_frame == 1)
    assert wrist_frame.shape == (1, 2, 5, 3)
    assert left.poll() is None
    camera_sockets[1].frames.append(camera_message(200, 2, (2, 5)))
    assert wrist.poll()[1] == 200
    assert left.poll() is None


@pytest.mark.parametrize(
    "spec",
    [
        PortSpec((1, 4, 6, 3), torch.float32),
        PortSpec((2, 4, 6, 3), torch.uint8),
        PortSpec((1, 4, 6, 1), torch.uint8),
        PortSpec((4, 6, 3), torch.uint8),
        PortSpec((1, 0, 6, 3), torch.uint8),
    ],
)
def test_camera_refuses_unsupported_plan(
    spec: PortSpec, camera_sockets: list[CameraSocket]
) -> None:
    with pytest.raises(ValueError, match="img_wrist_raw.*12345.*plan declares"):
        zmq_camera("img_wrist_raw", 12345, spec, clock, address="127.0.0.1")
    assert not camera_sockets


@pytest.mark.parametrize(
    ("parts", "reason"),
    [
        (lambda: camera_message(100, 1, (2, 5)), "2x5.*4x6"),
        (lambda: [struct.pack("<iiq", 6, 4, 100), bytes(71)], "71.*72"),
        (lambda: [struct.pack("<iiq", 6, 4, 100), bytes(144)], "144.*72"),
        (lambda: [b"bad header", bytes(72)], "header"),
        (lambda: [struct.pack("<iiq", 6, 4, 100), bytes(72), b""], "got 3 parts"),
        (lambda: [bytes(72)], "got 1 parts"),
    ],
    ids=["size", "short", "long", "header", "three-part", "parts"],
)
def test_camera_refuses_undeclared_frames(
    parts: Callable[[], list[bytes]], reason: str, camera_sockets: list[CameraSocket]
) -> None:
    feed = zmq_camera("img_wrist_raw", 12345, SPEC, clock, address="127.0.0.1")
    camera_sockets[0].frames.append(parts())
    with pytest.raises(ValueError, match=f"img_wrist_raw.*12345.*{reason}"):
        feed.poll()


def publish_burst(port: int, messages: list[list[bytes]]) -> None:
    """Flush a burst to TCP before the stalled consumer resumes.

    Raises:
        AssertionError: Queued messages did not flush within the deadline.
    """
    context = zmq.Context()
    publisher = context.socket(zmq.PUSH)
    try:
        publisher.setsockopt(zmq.SNDTIMEO, 1000)
        publisher.setsockopt(zmq.SNDHWM, 1000)
        publisher.connect(f"tcp://127.0.0.1:{port}")
        for message in messages:
            publisher.send_multipart(message)
    finally:
        deadline = time.monotonic() + FLUSH_DEADLINE_S
        publisher.close(linger=int((FLUSH_DEADLINE_S + 1) * 1000))
        context.term()
    # term() also returns on linger expiry; the shorter deadline rejects that discard.
    assert time.monotonic() < deadline, "publisher did not flush within the deadline"


def test_publish_burst_refuses_unflushed_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unreachable consumer must fail even though finite linger bounds cleanup."""
    monkeypatch.setattr(f"{__name__}.FLUSH_DEADLINE_S", 0.05)
    (port,) = free_ports(1)
    with pytest.raises(AssertionError, match="publisher did not flush"):
        publish_burst(port, [camera_message(100, 1)])


@pytest.fixture
def loopback_camera() -> Iterator[tuple[ZmqFeed, int]]:
    (port,) = free_ports(1)
    feed = zmq_camera("img_wrist_raw", port, SPEC, clock, address="127.0.0.1")
    try:
        yield feed, port
    finally:
        feed.close()


def test_camera_loopback_newest_after_consumer_stalls(
    loopback_camera: tuple[ZmqFeed, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    # A burst is 60 RCVHWM pipes deep, so only a drain that keeps waiting through TCP refills
    # reaches its newest frame in one poll. The 1 ms production wait is a latency budget a loaded
    # host's I/O thread can miss; 100 ms keeps every refill while a drain that stops at the first
    # empty pipe still delivers the burst a few pipes at a time.
    monkeypatch.setattr(camera_feeds, "DRAIN_SETTLE_MS", 100)
    feed, port = loopback_camera
    pipes_per_burst = 60
    burst_size = pipes_per_burst * camera_feeds.RING
    for burst in range(4):
        first = 1000 + burst * burst_size
        publish_burst(port, [camera_message(first + index, index) for index in range(burst_size)])
        deadline = time.monotonic() + 5.0
        while (delivery := feed.poll()) is None:
            assert time.monotonic() < deadline, f"burst {burst}: nothing delivered"
        frames, stamp = delivery
        assert stamp == first + burst_size - 1, f"burst {burst}: delivered {stamp}"
        assert torch.all(frames[feed.ports[0]] == burst_size - 1)
        assert feed.poll() is None


def tactile_message(stamp: int, fill: int) -> list[bytes]:
    return pack_zmq_frame(np.full((5, 4, 6), fill, np.uint8), (4, 6), stamp)


@pytest.mark.parametrize(
    ("payload", "hw"),
    [
        (np.arange(72, dtype=np.uint8).reshape(4, 6, 3), (4, 6)),
        (np.arange(120, dtype=np.uint8).reshape(5, 4, 6), (4, 6)),
    ],
    ids=["camera", "tactile"],
)
def test_one_parse_round_trips_camera_and_tactile(payload: np.ndarray, hw: tuple[int, int]) -> None:
    parts = pack_zmq_frame(payload, hw, 1234)
    assert parts[0] == struct.pack("<iiq", hw[1], hw[0], 1234)
    stamp, parsed = parse_zmq_frame(parts, hw, payload.shape)
    assert stamp == 1234 and np.array_equal(parsed, payload)


def test_tactile_feed_keeps_the_max_stamp(camera_sockets: list[CameraSocket]) -> None:
    feed = tactile_feed(
        PORT.TACTILE_DEFORM_RAW, 12345, TACTILE_SPEC, IN_ORDER, clock, address="10.0.0.7"
    )
    receiver = camera_sockets[0]
    assert receiver.bound == "tcp://10.0.0.7:12345" and feed.ports == (PORT.TACTILE_DEFORM_RAW,)
    receiver.frames.extend([tactile_message(300, 3), tactile_message(100, 1)])
    receiver.backlog.append(tactile_message(200, 2))
    frames, stamp = feed.poll()
    frame = frames[PORT.TACTILE_DEFORM_RAW]
    assert stamp == 300 and frame.shape == (1, 5, 4, 6) and frame.dtype == torch.uint8
    assert torch.all(frame == 3)
    receiver.frames.append(tactile_message(250, 9))
    assert feed.poll() is None and feed.frames == 1 and feed.last_stamp_ns == 300


def test_tactile_feed_refuses_an_out_of_domain_stamp(camera_sockets: list[CameraSocket]) -> None:
    feed = tactile_feed(
        PORT.TACTILE_DEFORM_RAW, 12345, TACTILE_SPEC, IN_ORDER, lambda: 10**18, address="127.0.0.1"
    )
    camera_sockets[0].frames.append(tactile_message(5_000_000_000, 1))  # 5 s of uptime
    with pytest.raises(ValueError, match="TacMap.*12345.*CLOCK_REALTIME"):
        feed.poll()


@pytest.mark.parametrize(
    ("parts", "reason"),
    [
        (lambda: [bytes(20), bytes(120)], "20 bytes.*legacy TacMap"),
        (lambda: pack_zmq_frame(np.zeros((5, 6, 4), np.uint8), (6, 4), 100), "6x4.*4x6"),
        (lambda: pack_zmq_frame(np.zeros((4, 4, 6), np.uint8), (4, 6), 100), "96.*120"),
    ],
    ids=["legacy-header", "size", "fingers"],
)
def test_tactile_feed_refuses_undeclared_frames(
    parts: Callable[[], list[bytes]], reason: str, camera_sockets: list[CameraSocket]
) -> None:
    feed = tactile_feed(
        PORT.TACTILE_DEFORM_RAW, 12345, TACTILE_SPEC, IN_ORDER, clock, address="127.0.0.1"
    )
    camera_sockets[0].frames.append(parts())
    with pytest.raises(ValueError, match=f"TacMap.*12345.*{reason}"):
        feed.poll()


@pytest.mark.parametrize(
    "spec",
    [
        PortSpec((1, 5, 4, 6), torch.float32),
        PortSpec((2, 5, 4, 6), torch.uint8),
        PortSpec((5, 4, 6), torch.uint8),
        PortSpec((1, 0, 4, 6), torch.uint8),
    ],
)
def test_tactile_feed_refuses_unsupported_plan(
    spec: PortSpec, camera_sockets: list[CameraSocket]
) -> None:
    with pytest.raises(ValueError, match="TacMap.*12345.*plan declares"):
        tactile_feed(PORT.TACTILE_DEFORM_RAW, 12345, spec, IN_ORDER, clock, address="127.0.0.1")
    assert not camera_sockets


def test_tactile_feed_matches_the_drivers_fingers_into_the_plans_order(
    camera_sockets: list[CameraSocket],
) -> None:
    """The wire's map ``i`` is the plan's map ``driver_order[i]``: each lands at its plan
    index, whatever the driver's order."""
    driver_order = (4, 3, 2, 0, 1)
    feed = tactile_feed(
        PORT.TACTILE_DEFORM_RAW, 12345, TACTILE_SPEC, driver_order, clock, address="127.0.0.1"
    )
    wire = np.stack([np.full((4, 6), 10 + plan_index, np.uint8) for plan_index in driver_order])
    camera_sockets[0].frames.append(pack_zmq_frame(wire, (4, 6), 100))
    frames, _ = feed.poll()
    frame = frames[PORT.TACTILE_DEFORM_RAW]
    assert frame.shape == (1, 5, 4, 6)
    assert [int(frame[0, finger, 0, 0]) for finger in range(5)] == [10, 11, 12, 13, 14]


@pytest.mark.parametrize("driver_order", [(0, 1, 2, 3), (0, 1, 2, 3, 3), (1, 2, 3, 4, 5)])
def test_tactile_feed_refuses_a_driver_order_of_other_fingers(
    driver_order: tuple[int, ...], camera_sockets: list[CameraSocket]
) -> None:
    with pytest.raises(ValueError, match="TacMap.*12345.*no ordering of the plan's 5 maps"):
        tactile_feed(
            PORT.TACTILE_DEFORM_RAW, 12345, TACTILE_SPEC, driver_order, clock, address="127.0.0.1"
        )
    assert not camera_sockets


def test_two_part_frames_reach_the_tactile_feed_over_loopback() -> None:
    """The publishers' two-part wire (robot-control's Sharpa driver, the sim worker) onto a
    real PULL socket bound by ``tactile_feed``: the host stages the newest map of a burst,
    byte for byte."""
    (port,) = free_ports(1)
    feed = tactile_feed(
        PORT.TACTILE_DEFORM_RAW, port, TACTILE_SPEC, IN_ORDER, clock, address="127.0.0.1"
    )
    try:
        maps = np.arange(5 * 4 * 6, dtype=np.uint8).reshape(5, 4, 6)
        delivered_stamps: list[int] = []
        # The sentinel shares the older frames' pipe, so its arrival proves they were drained.
        for stamps in ((300,), (100, 200, 400)):
            publish_burst(
                port,
                [pack_zmq_frame(maps + stamp // 100, (4, 6), stamp) for stamp in stamps],
            )
            deadline = time.monotonic() + 5.0
            while (delivery := feed.poll()) is None:
                assert time.monotonic() < deadline, "the published frames never arrived"
            frames, stamp = delivery
            delivered_stamps.append(stamp)
            assert np.array_equal(
                frames[PORT.TACTILE_DEFORM_RAW][0].numpy(), maps + stamps[-1] // 100
            )
        assert delivered_stamps == [300, 400]
        assert feed.poll() is None and feed.frames == 2
    finally:
        feed.close()


# ---- the sim plant's stream regions ----------------------------------------------------------

STREAM_SPEC = PortSpec((1,), torch.int64)


@pytest.fixture
def stream() -> Iterator[tuple[str, StreamSharedMemory]]:
    """The plant's side of one stream region, and the SHM name the robot process is given."""
    shm_name = f"test_stream_{uuid.uuid4().hex[:12]}"
    region = stream_region(shm_name, PORT.INSTRUCTION_INDEX, STREAM_SPEC, create=True)
    yield shm_name, region
    region.close()


def _index(value: int) -> np.ndarray:
    return np.array([value], dtype=np.int64)


def test_stream_feed_delivers_each_newer_value_once_under_a_wall_stamp(
    stream: tuple[str, StreamSharedMemory],
) -> None:
    shm_name, region = stream
    feed = ShmStreamFeed(PORT.INSTRUCTION_INDEX, shm_name, STREAM_SPEC, time.time_ns)
    try:
        assert feed.poll() is None and feed.last_stamp_ns is None
        written = time.monotonic_ns()  # the plant stamps CLOCK_MONOTONIC
        region.write(_index(3), written)
        values, stamp = feed.poll()
        assert list(values) == [PORT.INSTRUCTION_INDEX]
        delivered = values[PORT.INSTRUCTION_INDEX]
        assert (delivered.tolist(), delivered.dtype) == ([3], torch.int64)
        assert stamp == written + feed.offset_ns == feed.last_stamp_ns
        assert abs(stamp - time.time_ns()) < 10**9
        assert feed.poll() is None, "a value read twice is never a second sample"
        region.write(_index(4), written)
        assert feed.poll() is None, "a write under the same stamp is not a newer sample"
        region.write(_index(5), written + 1)
        assert feed.poll()[0][PORT.INSTRUCTION_INDEX].tolist() == [5]
        assert delivered.tolist() == [3], "a delivered value owns its bytes"
        assert feed.frames == 2
    finally:
        feed.close()


def test_stream_feed_refuses_a_stamp_off_the_plants_clock(
    stream: tuple[str, StreamSharedMemory],
) -> None:
    shm_name, region = stream
    feed = ShmStreamFeed(PORT.INSTRUCTION_INDEX, shm_name, STREAM_SPEC, time.time_ns)
    try:
        region.write(_index(3), time.monotonic_ns() + 10**18)
        with pytest.raises(ValueError, match=f"stream region '{shm_name}_instruction_index'"):
            feed.poll()
    finally:
        feed.close()


def test_stream_feed_names_a_missing_region() -> None:
    feed = ShmStreamFeed(PORT.INSTRUCTION_INDEX, "test_stream_absent", STREAM_SPEC, time.time_ns)
    with pytest.raises(FileNotFoundError, match="shm_test_stream_absent_instruction_index"):
        feed.poll()


def test_stream_feed_refuses_a_region_of_another_shape(
    stream: tuple[str, StreamSharedMemory],
) -> None:
    shm_name, _ = stream
    wider = PortSpec((1, 2), torch.int64)
    feed = ShmStreamFeed(PORT.INSTRUCTION_INDEX, shm_name, wider, time.time_ns)
    with pytest.raises(ValueError, match="bytes"):
        feed.poll()
