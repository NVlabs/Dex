"""Free TCP ports for tests, drawn below the kernel's ephemeral range.

A probed port is released before the code under test binds it. Inside the ephemeral range
(``ip_local_port_range``) any outgoing connection can take it in between as its source port,
and loopback tests open many; below that range only an explicit bind can. The range is read
from Linux's ``/proc``, the only platform these tests run on.
"""

import random
import socket
from collections.abc import Iterable
from pathlib import Path

EPHEMERAL_RANGE = Path("/proc/sys/net/ipv4/ip_local_port_range")
# Above the ports services listen on and the fixed ports tests state (5590, 8080, 12345, ...).
PORT_FLOOR = 20000
# Draws per request before it fails: a random draw from ~12k ports is almost never taken, so
# running out means the host's range leaves too little room, not bad luck.
DRAWS = 100
# Seeded test RNGs would have concurrent workers draw the same ports.
_RANDOM = random.SystemRandom()
# A second loopback address: a socket the code under test binds on it leaves 127.0.0.1's port
# free, where one bound on every interface does not.
OTHER_LOOPBACK = "127.0.0.2"


def ephemeral_range() -> tuple[int, int]:
    """The kernel's ``(low, high)`` source-port range, both ends included."""
    low, high = EPHEMERAL_RANGE.read_text().split()
    return int(low), int(high)


def free_block(width: int) -> int:
    """A base port whose ``width`` consecutive ports from it are free, all below the ephemeral range.

    Raises:
        RuntimeError: No ``width`` ports fit below the ephemeral range, or none of ``DRAWS``
            draws was free.
    """
    low = _room(width)
    for _ in range(DRAWS):
        base = _RANDOM.randint(PORT_FLOOR, low - width)
        if bindable(range(base, base + width), ""):
            return base
    raise RuntimeError(
        f"no {width} consecutive free ports in [{PORT_FLOOR}, {low}) in {DRAWS} draws"
    )


def free_ports(count: int) -> list[int]:
    """``count`` distinct ports below the ephemeral range, free together when drawn.

    Raises:
        RuntimeError: No ``count`` ports fit below the ephemeral range, or none of ``DRAWS``
            draws was free.
    """
    low = _room(count)
    for _ in range(DRAWS):
        ports = _RANDOM.sample(range(PORT_FLOOR, low), count)
        if bindable(ports, ""):
            return ports
    raise RuntimeError(f"no {count} free ports in [{PORT_FLOOR}, {low}) in {DRAWS} draws")


def _room(count: int) -> int:
    """The ephemeral range's start, once ``count`` ports fit between the floor and it."""
    low, _ = ephemeral_range()
    if low - PORT_FLOOR < count:
        raise RuntimeError(
            f"no {count} ports fit between {PORT_FLOOR} and the ephemeral range's start {low} "
            f"({EPHEMERAL_RANGE})"
        )
    return low


def bindable(ports: Iterable[int], address: str) -> bool:
    """Whether every port binds on ``address`` (``""``: every interface, so a drawn port is free
    on whichever address the code under test binds)."""
    probes: list[socket.socket] = []
    try:
        for port in ports:
            probe = socket.socket()
            probes.append(probe)
            probe.bind((address, port))
        return True
    except OSError:
        return False
    finally:
        for probe in probes:
            probe.close()
