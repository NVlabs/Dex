"""AGENTS.md stays short enough for an agent to read it whole."""

from pathlib import Path

# Agent tools that load AGENTS.md stop reading at 32,768 bytes, so whatever lies past that
# point (the closing `## Dependencies` section) silently never reaches them. The bound leaves
# headroom below that cut-off.
AGENTS_MD_MAX_BYTES = 30_000


def test_agents_md_fits_the_tool_read_limit() -> None:
    size = len((Path(__file__).resolve().parents[1] / "AGENTS.md").read_bytes())
    assert size <= AGENTS_MD_MAX_BYTES, (
        f"AGENTS.md is {size} bytes, over {AGENTS_MD_MAX_BYTES}: tools stop reading at 32,768 "
        "bytes, so its closing sections are cut off. Replace a list that mirrors code with a "
        "pointer to its source."
    )
