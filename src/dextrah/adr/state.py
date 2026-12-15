"""Validation for ADR state loaded from training checkpoints."""

from collections.abc import Mapping


def validate_adr_state_payload(env_state: Mapping[str, int]) -> dict[str, int]:
    """Return an owned, typed ADR checkpoint payload after strict validation."""
    if not isinstance(env_state, Mapping):
        raise TypeError("ADR state must be a mapping")
    if set(env_state) != {"adr_increment"}:
        raise ValueError("ADR state keys must be exactly ['adr_increment']")
    adr_increment = env_state["adr_increment"]
    if not isinstance(adr_increment, int) or isinstance(adr_increment, bool):
        raise TypeError("ADR state adr_increment must be an integer")
    if adr_increment < 0:
        raise ValueError("ADR state adr_increment must be non-negative")
    return {"adr_increment": adr_increment}


__all__ = ["validate_adr_state_payload"]
