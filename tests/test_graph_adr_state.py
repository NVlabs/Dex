"""Validation of shared ADR checkpoint payloads."""

import pytest

from dextrah.adr.state import validate_adr_state_payload


def test_adr_state_payload_is_strict_and_owned() -> None:
    state = {"adr_increment": 4}
    validated = validate_adr_state_payload(state)
    assert validated == state
    assert validated is not state

    with pytest.raises(TypeError, match="must be a mapping"):
        validate_adr_state_payload(4)
    with pytest.raises(ValueError, match="keys must be exactly"):
        validate_adr_state_payload({"adr_increment": 4, "extra": 1})
    with pytest.raises(TypeError, match="must be an integer"):
        validate_adr_state_payload({"adr_increment": True})
    with pytest.raises(ValueError, match="must be non-negative"):
        validate_adr_state_payload({"adr_increment": -1})
