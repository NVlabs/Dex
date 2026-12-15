"""The program TacMap feed: one more independent ``ZmqFeed`` on the two-part camera wire (the
camera feeds are ``dextrah.deployment.camera_feeds``), its maps matched by finger name from the
robot driver's order to the plan's."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from dextrah.deployment.camera_feeds import ZmqFeed

if TYPE_CHECKING:
    from dextrah.deployment.camera_feeds import Clock
    from dextrah.deployment.program.ports import PortSpec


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
