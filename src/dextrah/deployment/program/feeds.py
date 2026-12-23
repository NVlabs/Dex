"""The program's feeds beside the cameras (``dextrah.deployment.camera_feeds``): the TacMap
feed, one more independent ``ZmqFeed`` on the two-part camera wire, its maps matched by finger
name from the robot driver's order to the plan's; the sim plant's stream regions, one
``ShmStreamFeed`` per device stream that is neither the joints, a camera nor TacMap.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import torch

from dextrah.deployment.camera_feeds import ZmqFeed, check_stamp_domain
from dextrah.deployment.program.sim_worker import region_name, stream_region

if TYPE_CHECKING:
    from dextrah.deployment.camera_feeds import Clock
    from dextrah.deployment.program.ports import PortSpec
    from dextrah.deployment.sim_shm import StreamSharedMemory


class ShmStreamFeed:
    """One stream region of the sim plant: the port's newest value and a wall stamp in ns.

    The plant stamps monotonic time; the offset taken from ``clock`` at construction
    translates it to wall time. The region attaches on first poll, after the caller has
    waited for the plant to publish readiness, as a camera region does.
    """

    def __init__(self, port: str, shm_name: str, spec: PortSpec, clock: Clock) -> None:
        self.label = f"stream region {region_name(shm_name, port)!r}"
        self.ports = (port,)
        self.shm_name = shm_name
        self.spec = spec
        self.reader: StreamSharedMemory | None = None
        self.last_stamp = 0
        self.frames = 0
        self.offset_ns = clock() - time.monotonic_ns()
        self.clock = clock

    def poll(self) -> tuple[dict[str, torch.Tensor], int] | None:
        """Return the newest value written since the last poll, or None."""
        if self.reader is None:
            self.reader = stream_region(self.shm_name, self.ports[0], self.spec, create=False)
        sample = self.reader.read()
        if sample is None or sample[1] <= self.last_stamp:
            return None
        _, stamp, value = sample
        if self.last_stamp == 0:
            check_stamp_domain(self.label, stamp + self.offset_ns, self.clock)
        self.last_stamp = stamp
        self.frames += 1
        return {self.ports[0]: torch.from_numpy(value)}, stamp + self.offset_ns

    @property
    def last_stamp_ns(self) -> int | None:
        """Wall stamp of the last delivered sample, or None before the first delivery."""
        return self.last_stamp + self.offset_ns if self.frames else None

    def close(self) -> None:
        """Release an attached region."""
        if self.reader is not None:
            self.reader.close()


class TactileFeed(ZmqFeed):
    """A ``ZmqFeed`` whose ``(1, F, H, W)`` maps arrive in the driver's finger order and are
    delivered in the plan's ``finger_order``."""

    def __init__(
        self,
        label: str,
        port: str,
        tcp_port: int,
        shape: tuple[int, ...],
        driver_order: tuple[int, ...],
        clock: Clock,
        *,
        address: str,
    ) -> None:
        super().__init__(label, port, tcp_port, shape[1:], shape, clock, address=address)
        # wire position of each plan finger: the inverse of driver_order
        self.plan_order = [driver_order.index(finger) for finger in range(len(driver_order))]

    def poll(self) -> tuple[dict[str, torch.Tensor], int] | None:
        delivered = super().poll()
        if delivered is None:
            return None
        maps, stamp = delivered
        return {port: frame[:, self.plan_order] for port, frame in maps.items()}, stamp


def tactile_feed(
    port: str,
    tcp_port: int,
    spec: PortSpec,
    driver_order: tuple[int, ...],
    clock: Clock,
    *,
    address: str,
) -> TactileFeed:
    """The TacMap stream on its PULL socket at ``address:tcp_port``: ``(1, F, H, W)`` uint8 maps
    in the robot driver's finger order (``driver_order``, ``sim_worker.driver_order``), the
    header carrying ``(H, W)``, newest stamp first and stamp-domain checked like any camera. A
    message of another ``F``, ``H`` or ``W`` is refused in words.

    Raises:
        ValueError: the plan's port is not ``(1, F, H, W)`` torch.uint8, or ``driver_order``
            is no ordering of its ``F`` maps.
    """
    label = f"TacMap {port!r} port {tcp_port}"
    if (
        len(spec.shape) != 4
        or spec.shape[0] != 1
        or any(dim <= 0 for dim in spec.shape)
        or spec.dtype != torch.uint8
    ):
        raise ValueError(
            f"{label}: the plan declares {spec}; a TacMap port is (1, F, H, W) torch.uint8"
        )
    if sorted(driver_order) != list(range(spec.shape[1])):
        raise ValueError(
            f"{label}: driver order {driver_order} is no ordering of the plan's "
            f"{spec.shape[1]} maps"
        )
    return TactileFeed(label, port, tcp_port, spec.shape[1:], driver_order, clock, address=address)
