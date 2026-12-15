"""Device feeds on the existing two-part header/bytes wire: cameras, independent or paired,
and the program TacMap stream, which is one more independent feed.

Each feed's newest sample in its first drain must lie within ``STAMP_DOMAIN_BOUND_S`` of the injected wall clock:
a monotonic or device-tick stamp is refused by feed name. It is a domain check, not an age
gate. The clock is a constructor parameter of every feed and member (production passes
``time.time_ns``); an SHM source also takes its monotonic-to-wall offset from it.

An independent source is a ``ZmqFeed`` (``zmq_camera``, or the TacMap stream) or a
``ShmCameraFeed``: its newest frame, its own stamp. A declared stereo pair is one ``PairedCameraFeed`` whose ``match_pair`` copies
the established stereo selection: rings of ``RING`` frames per eye, the newest unconsumed left with the nearest
unconsumed right within tolerance, each frame consumed once, both eyes or neither, the pair
stamped with the older eye's stamp. A ZMQ pair takes the free-running cameras' tolerance; an
SHM pair matches equal stamps only, because the sim worker writes one stamp to every camera
region of a render cycle.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from typing import TYPE_CHECKING, Protocol

import numpy as np
import torch

from dextrah.deployment.sim_shm import CameraShmClient
from dextrah.deployment.utils import parse_zmq_frame

if TYPE_CHECKING:
    from dextrah.deployment.program.host import Feed
    from dextrah.deployment.program.ports import PortSpec

# Check the newest drained stamp: startup can leave older frames queued in the same domain.
STAMP_DOMAIN_BOUND_S = 60.0
# frames kept per eye of a pair, also each ZMQ socket's RCVHWM
RING = 4
# an empty local pipe waits this long on its own socket for the I/O thread's TCP refill
DRAIN_SETTLE_MS = 1
# Half a nominal 60 Hz period plus 167 us for free-running camera timestamp jitter.
PAIR_TOLERANCE_NS = 8_500_000

Clock = Callable[[], int]


def camera_port_arg(text: str) -> tuple[str, int]:
    """Parse ``--camera_port <raw input>=<TCP port>``."""
    port, sep, number = text.partition("=")
    if not sep or not port or not number.isdigit() or not 1 <= int(number) <= 65535:
        raise argparse.ArgumentTypeError(f"{text!r} is not <camera input>=<TCP port in 1..65535>")
    return port, int(number)


def camera_binding_args(
    parser: argparse.ArgumentParser, given: list[tuple[str, int]] | None, flag: str
) -> dict[str, int] | None:
    """Reject repeated inputs in a parsed camera binding, preserving absent bindings."""
    if given is None:
        return None
    values = dict(given)
    if len(values) != len(given):
        parser.error(f"--{flag} names a camera twice: {[port for port, _ in given]}")
    return values


def bind_zmq_cameras(
    specs: Mapping[str, PortSpec],
    pairs: Sequence[tuple[str, str]],
    camera_ports: Mapping[str, int],
    *,
    address: str,
    clock: Clock,
) -> tuple[Feed, ...]:
    """Bind the artifact's RGB inputs, keeping each declared pair atomic.

    Args:
        specs: Batched ``(1, H, W, 3)`` uint8 camera inputs.
        pairs: Disjoint raw-input pairs in recorded preprocessing order.
        camera_ports: One distinct TCP port per raw input.
        address: The interface every camera socket binds.
        clock: Epoch nanosecond clock for each camera's first-sample domain check.

    Raises:
        ValueError: A missing/extra binding, invalid pair, shape or port.
    """
    if set(camera_ports) != set(specs):
        raise ValueError(
            f"camera ports: missing {sorted(set(specs) - set(camera_ports))}, "
            f"extra {sorted(set(camera_ports) - set(specs))}"
        )
    sizes = {port: camera_hw(spec, port) for port, spec in specs.items()}
    paired: set[str] = set()
    for pair in pairs:
        if len(pair) != 2 or len(set(pair)) != 2 or not set(pair) <= specs.keys():
            raise ValueError(f"camera pair {pair}: requires two distinct declared inputs")
        if paired.intersection(pair):
            raise ValueError(f"camera pair {pair}: an input belongs to more than one pair")
        if sizes[pair[0]] != sizes[pair[1]]:
            raise ValueError(f"camera pair {pair}: eyes have unequal sizes")
        paired.update(pair)
    for port, value in camera_ports.items():
        if type(value) is not int or not 1 <= value <= 65535:
            raise ValueError(f"camera {port}: port value {value!r} outside 1..65535")
    if len(set(camera_ports.values())) != len(camera_ports):
        raise ValueError("camera ports must be distinct")
    feeds: list[Feed] = []
    with ExitStack() as cleanup:
        for pair in pairs:
            feed = zmq_pair(
                pair,
                (camera_ports[pair[0]], camera_ports[pair[1]]),
                (specs[pair[0]], specs[pair[1]]),
                PAIR_TOLERANCE_NS,
                clock,
                address=address,
            )
            cleanup.callback(feed.close)
            feeds.append(feed)
        for port, spec in specs.items():
            if port in paired:
                continue
            camera = zmq_camera(port, camera_ports[port], spec, clock, address=address)
            cleanup.callback(camera.close)
            feeds.append(camera)
        # Successful construction transfers socket ownership to the caller.
        cleanup.pop_all()
    return tuple(feeds)


def camera_hw(spec: PortSpec, label: str) -> tuple[int, int]:
    """The ``(H, W)`` of a plan camera port.

    Raises:
        ValueError: the port is not ``(1, H, W, 3)`` torch.uint8.
    """
    if (
        len(spec.shape) != 4
        or spec.shape[0] != 1
        or spec.shape[-1] != 3
        or any(dim <= 0 for dim in spec.shape)
        or spec.dtype != torch.uint8
    ):
        raise ValueError(
            f"{label}: the plan declares {spec}; a camera port is (1, H, W, 3) torch.uint8"
        )
    return spec.shape[1], spec.shape[2]


def check_stamp_domain(label: str, stamp_ns: int, clock: Clock) -> None:
    """Refuse a newest startup stamp outside the host wall-clock domain."""
    offset_s = (stamp_ns - clock()) / 1e9
    if abs(offset_s) > STAMP_DOMAIN_BOUND_S:
        raise ValueError(
            f"{label}: its newest startup frame is stamped {stamp_ns} ns, {offset_s:+.3g} s from "
            f"host wall time (bound {STAMP_DOMAIN_BOUND_S:g} s); a device stamp is host "
            "CLOCK_REALTIME epoch ns, not a monotonic or device clock"
        )


def parse_message(
    parts: list[bytes], hw: tuple[int, int], shape: tuple[int, ...], label: str
) -> tuple[int, np.ndarray]:
    """Read the two-part wire, checking recorded dimensions and naming the feed on error."""
    try:
        return parse_zmq_frame(parts, hw, shape)
    except ValueError as exc:
        raise ValueError(f"{label}: {exc}") from exc


def _drain(socket) -> Iterator[list[bytes]]:
    """Yield every queued message on ``socket``, oldest first, through TCP refills.

    The local pipe holds at most ``RING`` messages and can empty before the I/O thread
    refills it from the TCP backlog, so an empty pipe waits ``DRAIN_SETTLE_MS`` on this
    socket alone, never another camera. Stopping at the first empty pipe would leave each
    socket's newest frames behind a backlog of its own depth: a pair's eyes then lag by
    different amounts and their rings stop sharing a stamp. Messages are yielded one at a
    time so a consumer keeps only what it selects, never the whole backlog.
    """
    import zmq

    while True:
        try:
            yield socket.recv_multipart(flags=zmq.NOBLOCK)
        except zmq.Again:
            if socket.poll(DRAIN_SETTLE_MS, zmq.POLLIN):
                continue
            return


def _pull_socket(address: str, tcp_port: int):
    import zmq

    socket = zmq.Context.instance().socket(zmq.PULL)
    socket.setsockopt(zmq.RCVHWM, RING)
    socket.bind(f"tcp://{address}:{tcp_port}")
    return socket


def _tensor(frame: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(frame.copy()).unsqueeze(0)


class ZmqFeed:
    """One independent PULL-bound source: its newest ``(1, *shape)`` sample and wall ns.

    A camera (``zmq_camera``) or the program TacMap stream: each advances independently, its
    header carrying ``hw``. Duplicate or older stamps never refresh the host's feed age. The
    socket binds ``address:tcp_port``.
    """

    def __init__(
        self,
        label: str,
        port: str,
        tcp_port: int,
        hw: tuple[int, int],
        shape: tuple[int, ...],
        clock: Clock,
        *,
        address: str,
    ) -> None:
        self.label = label
        self.ports = (port,)
        self.hw = hw
        self.shape = shape
        self.clock = clock
        self.last_stamp = 0
        self.frames = 0
        self.socket = _pull_socket(address, tcp_port)

    def poll(self) -> tuple[dict[str, torch.Tensor], int] | None:
        """Drain through TCP refills and return the newest unconsumed frame."""
        newest: tuple[int, np.ndarray] | None = None
        for parts in _drain(self.socket):
            stamp, frame = parse_message(parts, self.hw, self.shape, self.label)
            if newest is None or stamp > newest[0]:
                newest = stamp, frame
        if newest is None:
            return None
        newest_stamp, frame = newest
        if self.last_stamp == 0:
            check_stamp_domain(self.label, newest_stamp, self.clock)
        if newest_stamp <= self.last_stamp:
            return None
        self.last_stamp = newest_stamp
        self.frames += 1
        return {self.ports[0]: _tensor(frame)}, newest_stamp

    @property
    def last_stamp_ns(self) -> int | None:
        """Wall stamp of the last delivered sample, or None before the first delivery."""
        return self.last_stamp if self.frames else None

    def close(self) -> None:
        """Close the socket without waiting on queued messages."""
        self.socket.close(linger=0)


def zmq_camera(port: str, tcp_port: int, spec: PortSpec, clock: Clock, *, address: str) -> ZmqFeed:
    """An independent camera on its PULL socket at ``address:tcp_port``: ``(1, H, W, 3)`` RGB
    frames."""
    label = f"camera {port!r} port {tcp_port}"
    hw = camera_hw(spec, label)
    return ZmqFeed(label, port, tcp_port, hw, (*hw, 3), clock, address=address)


class ShmCameraFeed:
    """One independent camera SHM region: ``(1, H, W, 3)`` RGB bytes and a wall stamp in ns.

    The camera ABI stamps monotonic time; the offset taken from ``clock`` at construction
    translates it to wall time. The region attaches on first poll, after the caller has waited
    for the plant to publish readiness, and its header must match the plan's frame size.
    """

    def __init__(self, port: str, region: str, spec: PortSpec, clock: Clock) -> None:
        self.label = f"camera region {region!r}"
        self.hw = camera_hw(spec, self.label)
        self.ports = (port,)
        self.region = region
        self.reader: CameraShmClient | None = None
        self.last_stamp = 0
        self.frames = 0
        self.offset_ns = clock() - time.monotonic_ns()
        self.clock = clock

    def poll(self) -> tuple[dict[str, torch.Tensor], int] | None:
        """Return the newest complete frame since the last poll, or None."""
        if self.reader is None:
            self.reader = CameraShmClient(self.region, *self.hw)
        sample = self.reader.read()
        if sample is None or sample[1] <= self.last_stamp:
            return None
        _, stamp, image = sample
        if self.last_stamp == 0:
            check_stamp_domain(self.label, stamp + self.offset_ns, self.clock)
        self.last_stamp = stamp
        self.frames += 1
        # _tensor copies, so the reader may overwrite its buffer on the next read
        return {self.ports[0]: _tensor(image)}, stamp + self.offset_ns

    @property
    def last_stamp_ns(self) -> int | None:
        """Wall stamp of the last delivered sample, or None before the first delivery."""
        return self.last_stamp + self.offset_ns if self.frames else None

    def close(self) -> None:
        """Release an attached region."""
        if self.reader is not None:
            self.reader.close()


class Member(Protocol):
    """One eye of a ``PairedCameraFeed``."""

    label: str
    hw: tuple[int, int]

    def drain(self) -> Iterable[tuple[int, np.ndarray]]:
        """The samples not returned before, oldest first, as ``(wall stamp ns, HxWx3)``."""
        ...

    def close(self) -> None: ...


class ZmqMember:
    """A pair member on its own PULL socket at ``address:tcp_port``: drains every queued message
    through TCP refills."""

    def __init__(
        self, port: str, tcp_port: int, hw: tuple[int, int], clock: Clock, *, address: str
    ) -> None:
        self.label = f"camera {port!r} port {tcp_port}"
        self.hw = hw
        self.checked_domain = False
        self.clock = clock
        self.socket = _pull_socket(address, tcp_port)

    def drain(self) -> Iterator[tuple[int, np.ndarray]]:
        samples: dict[int, np.ndarray] = {}
        for parts in _drain(self.socket):
            stamp, frame = parse_message(parts, self.hw, (*self.hw, 3), self.label)
            samples[stamp] = frame
            if len(samples) > RING:
                del samples[min(samples)]
        if samples:
            if not self.checked_domain:
                check_stamp_domain(self.label, max(samples), self.clock)
                self.checked_domain = True
            yield from samples.items()

    def close(self) -> None:
        self.socket.close(linger=0)


class ShmMember:
    """A pair member on a camera SHM region: one atomic sample per new frame number.

    ``offset_ns`` is the group's one monotonic-to-wall offset, so a stamp written to both
    regions maps to identical wall values on both eyes.
    """

    def __init__(self, region: str, hw: tuple[int, int], offset_ns: int, clock: Clock) -> None:
        self.label = f"camera region {region!r}"
        self.hw = hw
        self.region = region
        self.offset_ns = offset_ns
        self.clock = clock
        self.reader: CameraShmClient | None = None
        self.checked_domain = False

    def drain(self) -> list[tuple[int, np.ndarray]]:
        if self.reader is None:
            self.reader = CameraShmClient(self.region, *self.hw)
        sample = self.reader.read()
        if sample is None:
            return []
        _, stamp, color = sample
        if not self.checked_domain:
            check_stamp_domain(self.label, stamp + self.offset_ns, self.clock)
            self.checked_domain = True
        # the reader overwrites its buffer on the next read; the ring keeps this frame
        return [(stamp + self.offset_ns, color.copy())]

    def close(self) -> None:
        if self.reader is not None:
            self.reader.close()


def match_pair(
    left_ring: Mapping[int, object],
    right_ring: Mapping[int, object],
    last_left_ts: int,
    last_right_ts: int,
    tolerance_ns: int,
) -> tuple[int, int] | None:
    """Select the newest unconsumed left stamp with the
    temporally nearest unconsumed right stamp within ``tolerance_ns``, or None."""
    for left_ts in sorted(left_ring, reverse=True):
        if left_ts <= last_left_ts:
            continue
        candidates = [
            right_ts
            for right_ts in right_ring
            if right_ts > last_right_ts and abs(right_ts - left_ts) <= tolerance_ns
        ]
        if candidates:
            return left_ts, min(candidates, key=lambda ts: abs(ts - left_ts))
    return None


class PairedCameraFeed:
    """A declared stereo pair: both eyes staged in one poll, or neither.

    ``ports`` is (left, right) in the plan's pair order; the members fill one ring each and
    ``match_pair`` selects. ``pair_mismatches`` counts polls with fresh frames on both eyes and
    no pair.
    """

    def __init__(
        self, ports: tuple[str, str], members: tuple[Member, Member], tolerance_ns: int
    ) -> None:
        if len(ports) != 2 or len(members) != 2 or ports[0] == ports[1]:
            raise ValueError(f"a camera pair has two distinct ports, got {ports}")
        if members[0].hw != members[1].hw:
            raise ValueError(
                f"camera pair {ports}: eyes of unequal size {members[0].hw} and {members[1].hw}"
            )
        self.ports = tuple(ports)
        self.members = tuple(members)
        self.tolerance_ns = tolerance_ns
        self.rings: tuple[dict[int, np.ndarray], dict[int, np.ndarray]] = ({}, {})
        self.last_left_ts = 0
        self.last_right_ts = 0
        self.pair_mismatches = 0
        self.frames = 0

    def poll(self) -> tuple[dict[str, torch.Tensor], int] | None:
        """Both eyes of the newest new matched pair and the older eye's stamp, or None."""
        for member, ring in zip(self.members, self.rings):
            for stamp, frame in member.drain():
                ring[stamp] = frame
                while len(ring) > RING:
                    del ring[min(ring)]
        left_ring, right_ring = self.rings
        best = match_pair(
            left_ring, right_ring, self.last_left_ts, self.last_right_ts, self.tolerance_ns
        )
        if best is None:
            fresh_left = any(ts > self.last_left_ts for ts in left_ring)
            fresh_right = any(ts > self.last_right_ts for ts in right_ring)
            if fresh_left and fresh_right:
                self.pair_mismatches += 1
            return None
        left_ts, right_ts = best
        self.last_left_ts, self.last_right_ts = left_ts, right_ts
        left, right = left_ring[left_ts], right_ring[right_ts]
        for stale in [ts for ts in left_ring if ts <= left_ts]:
            del left_ring[stale]
        for stale in [ts for ts in right_ring if ts <= right_ts]:
            del right_ring[stale]
        self.frames += 1
        return {self.ports[0]: _tensor(left), self.ports[1]: _tensor(right)}, min(left_ts, right_ts)

    @property
    def last_stamp_ns(self) -> int | None:
        """Wall stamp of the last delivered sample, or None before the first delivery."""
        return min(self.last_left_ts, self.last_right_ts) if self.frames else None

    def close(self) -> None:
        for member in self.members:
            member.close()


def zmq_pair(
    ports: tuple[str, str],
    tcp_ports: tuple[int, int],
    specs: tuple[PortSpec, PortSpec],
    tolerance_ns: int,
    clock: Clock,
    *,
    address: str,
) -> PairedCameraFeed:
    """A pair whose eyes are PULL sockets at ``address`` on the two-part camera wire."""
    return PairedCameraFeed(
        ports,
        tuple(
            ZmqMember(port, tcp, camera_hw(spec, f"camera {port!r}"), clock, address=address)
            for port, tcp, spec in zip(ports, tcp_ports, specs)
        ),
        tolerance_ns,
    )


def shm_pair(
    ports: tuple[str, str],
    regions: tuple[str, str],
    specs: tuple[PortSpec, PortSpec],
    clock: Clock,
) -> PairedCameraFeed:
    """A pair whose eyes are camera SHM regions, mapped to wall time by one offset.

    The eyes pair on equal stamps only: the sim worker writes one stamp to both regions of a
    render cycle, so any nonzero tolerance could pair a torn read's left of one cycle with
    the right of the previous one.
    """
    offset_ns = clock() - time.monotonic_ns()
    return PairedCameraFeed(
        ports,
        tuple(
            ShmMember(region, camera_hw(spec, f"camera {port!r}"), offset_ns, clock)
            for port, region, spec in zip(ports, regions, specs)
        ),
        0,
    )
