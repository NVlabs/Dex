"""TCP service keys and collision validation shared by deployment entry points."""

from collections.abc import Mapping

VISER_PORT_KEYS = ("port", "policy_port", "collision_port")
# The sim plant's optional object-pose stream.
VISER_OPTIONAL_KEYS = ("truth_port",)


def require_distinct_ports(ports: Mapping[str, int], *, context: str) -> None:
    """Refuse TCP services that bind the same port, naming every conflicting key."""
    keys_by_port: dict[int, list[str]] = {}
    for key, port in ports.items():
        keys_by_port.setdefault(port, []).append(key)
    shared = [keys for keys in keys_by_port.values() if len(keys) > 1]
    if shared:
        raise ValueError(
            f"{context} ports must be distinct; "
            f"each of these port groups names one TCP port: {shared}"
        )
