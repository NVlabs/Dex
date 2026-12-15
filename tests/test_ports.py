"""The test port helper draws only ports the kernel never hands out as a source port."""

import socket
from pathlib import Path

import pytest

from tests import ports
from tests.ports import PORT_FLOOR, ephemeral_range, free_block, free_ports


def test_drawn_ports_are_disjoint_from_the_configured_ephemeral_range() -> None:
    low, high = ephemeral_range()
    ephemeral = set(range(low, high + 1))
    singles = free_ports(8)
    base = free_block(6)
    block = list(range(base, base + 6))
    assert len(set(singles)) == 8
    assert ephemeral.isdisjoint(singles + block)
    assert all(PORT_FLOOR <= port < low for port in singles + block)


def test_no_room_below_the_ephemeral_range_fails_loud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configured = tmp_path / "ip_local_port_range"
    configured.write_text(f"{PORT_FLOOR + 2}\t60999\n")
    monkeypatch.setattr(ports, "EPHEMERAL_RANGE", configured)
    with pytest.raises(RuntimeError, match=rf"no 3 ports fit between {PORT_FLOOR} and"):
        free_block(3)
    with pytest.raises(RuntimeError, match=rf"no 3 ports fit between {PORT_FLOOR} and"):
        free_ports(3)


def test_a_taken_port_is_never_drawn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with socket.socket() as taken:
        taken.bind(("", 0))
        port = taken.getsockname()[1]
        configured = tmp_path / "ip_local_port_range"
        configured.write_text(f"{port + 1}\t{port + 2}\n")
        monkeypatch.setattr(ports, "EPHEMERAL_RANGE", configured)
        monkeypatch.setattr(ports, "PORT_FLOOR", port)
        with pytest.raises(RuntimeError, match=rf"no 1 consecutive free ports in \[{port}, "):
            free_block(1)
        with pytest.raises(RuntimeError, match=rf"no 1 free ports in \[{port}, "):
            free_ports(1)
