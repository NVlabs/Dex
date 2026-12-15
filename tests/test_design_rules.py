"""The design record keeps its entry shape, and AGENTS.md "## Design rules" is its repo-wide rules.

An entry is a top-level `- **Title.**` item; a record entry is one
line, so the item ends at its line. A `scope: repo` entry's title and rule (its text up to the
first ", because ") are its AGENTS.md line, word for word and in record order: an over-budget set
fails here and forces a decision instead of a dropped rule.
"""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RECORD_PATH = "src/dextrah/program/DESIGN.md"

# Agent tools stop reading a file at 32,768 bytes; the record is read whole by reviewers and the
# review packet, so its bound stays below that cut-off with room for one line's margin.
# A rule added at the bound is merged or trimmed in, never cut off.
RECORD_MAX_BYTES = 32_000
# An entry is one rule with its reason, detail and binds, not a port log.
ENTRY_MAX_BYTES = 600
# A rule is one general sentence, read whole as its AGENTS.md line.
RULE_MAX_BYTES = 200
GENERIC_LIBRARY_RULE = "Generic libraries stay generic"
CLOSING = (
    "Before editing a file, read the record entries whose `binds:` name it; declare any departure "
    "under *Departures from the design record* in the MR description."
)

LIVE = re.compile(r"- \*\*(?P<title>.+?)\.\*\* (?P<rule>.+?), because .+ binds: (?P<binds>.+)")
SUPERSEDED = re.compile(
    r"- \*\*(?P<title>.+?)\.\*\* \*Superseded by\* (?P<successor>.+?) \(.+\)\. binds: none"
)
# The review-packet and CI parsers drop any entry holding the marker, so it appears only as a
# superseded entry's marker.
SUPERSEDED_MARK = "*Superseded by*"
REPO_SCOPE = " scope: repo. binds: "
# The parsers' scope grammar: any spelling they read as repo-wide must be the canonical one.
SCOPE_REPO = re.compile(r"\bscope:\s*repo\b")


def _record_text() -> str:
    return (REPO / RECORD_PATH).read_text()


def _entries() -> list[str]:
    """Every record line after the first section heading, which must be a heading or an entry.

    The review-packet parsers read an entry anywhere in the file, so none may precede the first
    heading, where these gates would not read it.
    """
    lines = _record_text().splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("## "))
    early = [line[:80] for line in lines[:first] if line.startswith("- **")]
    assert not early, f"record entries before the first section heading: {early}"
    body = [line for line in lines[first:] if line.strip()]
    stray = [line for line in body if not line.startswith(("## ", "- **"))]
    assert not stray, f"record lines outside a one-line entry: {stray}"
    return [line for line in body if line.startswith("- **")]


def _live() -> list[re.Match[str]]:
    live = [e for e in _entries() if SUPERSEDED_MARK not in e]
    unshaped = [e[:80] for e in live if not LIVE.fullmatch(e)]
    assert not unshaped, (
        f"entries without the '<rule>, because <reason>. … binds:' shape: {unshaped}"
    )
    return [LIVE.fullmatch(e) for e in live]


def _design_rules_blocks() -> tuple[str, str, str]:
    """The section's intro, its one contiguous rule list and its closing sentence."""
    agents = (REPO / "AGENTS.md").read_text()
    section = re.search(r"(?ms)^## Design rules\n(.*?)(?=^## )", agents)
    assert section, "AGENTS.md has no '## Design rules' section"
    blocks = re.split(r"\n\s*\n", section[1].strip())
    assert len(blocks) == 3, (
        f"'## Design rules' must be three blocks (intro, one rule list without blank lines, "
        f"closing sentence); it has {len(blocks)}: {[b[:40] for b in blocks]}"
    )
    intro, rules, closing = blocks
    return intro, rules, closing


def test_record_fits_the_tool_read_limit() -> None:
    size = len(_record_text().encode())
    assert size <= RECORD_MAX_BYTES, (
        f"{RECORD_PATH} is {size} bytes, over {RECORD_MAX_BYTES}: merge entries stating one rule "
        "or move detail a bound file's docstring can carry."
    )


def test_every_entry_has_the_entry_shape() -> None:
    bad = []
    for entry in _entries():
        size = len(entry.encode())
        if size > ENTRY_MAX_BYTES:
            bad.append(f"{size} B > {ENTRY_MAX_BYTES}: {entry[:80]}")
        if SUPERSEDED_MARK in entry and not SUPERSEDED.fullmatch(entry):
            bad.append(f"{SUPERSEDED_MARK} outside a superseded entry's shape: {entry[:80]}")
    for m in _live():
        if len(m["rule"].encode()) > RULE_MAX_BYTES:
            bad.append(f"rule over {RULE_MAX_BYTES} B: {m['title']}")
        if SCOPE_REPO.search(m[0]) and REPO_SCOPE not in m[0]:
            bad.append(f"scope not spelled and placed as '{REPO_SCOPE.strip()}': {m['title']}")
    assert not bad, "\n".join(bad)


def test_titles_are_unique_and_superseded_entries_name_a_live_one() -> None:
    titles = [re.match(r"- \*\*(.+?)\.\*\*", e)[1] for e in _entries()]
    assert len(titles) == len(set(titles)), sorted(t for t in titles if titles.count(t) > 1)
    live = {m["title"] for m in _live()}
    for entry in _entries():
        if m := SUPERSEDED.fullmatch(entry):
            assert m["successor"] in live, (
                f"{m['title']} is superseded by unknown {m['successor']!r}"
            )


def test_bound_paths_are_canonical_and_exist() -> None:
    """Binds are backticked paths joined by ', ', each canonical and repo-relative as the review
    parsers require (they refuse an empty, '.' or '..' component, a backslash or a NUL) and each
    a file or a directory ending '/'."""
    bad = []
    for m in _live():
        paths = re.findall(r"`([^`]+)`", m["binds"])
        if m["binds"] != ", ".join(f"`{p}`" for p in paths):
            bad.append(f"{m['title']}: binds are not backticked paths joined by ', ': {m['binds']}")
        for path in paths:
            target = REPO / path
            parts = path.removesuffix("/").split("/")
            if any(part in ("", ".", "..") for part in parts) or {"\\", "\x00"} & set(path):
                bad.append(f"{m['title']}: {path} is not a canonical repo-relative path")
            elif not (target.is_dir() if path.endswith("/") else target.is_file()):
                bad.append(f"{m['title']}: {path} is not a file (or a directory ending '/')")
    assert not bad, "\n".join(bad)


def test_agents_md_design_rules_are_the_records_repo_wide_rules() -> None:
    intro, rules, closing = _design_rules_blocks()
    # The review-packet parsers take the record path from the section's first line, which must
    # hold exactly one backticked token.
    assert re.findall(r"`([^`]+)`", intro.splitlines()[0]) == [RECORD_PATH]
    projected = [f"- **{m['title']}.** {m['rule']}." for m in _live() if SCOPE_REPO.search(m[0])]
    assert rules.splitlines() == projected
    assert closing == CLOSING


def test_dex_tensors_agents_md_states_the_generic_library_rule() -> None:
    """The library's own guide restates its repo-wide rule as the root's line, never reworded."""
    (rule,) = [
        f"- **{m['title']}.** {m['rule']}." for m in _live() if m["title"] == GENERIC_LIBRARY_RULE
    ]
    guide = (REPO / "src/dex_tensors/AGENTS.md").read_text().splitlines()
    assert rule in guide, f"src/dex_tensors/AGENTS.md lacks the root's line, word for word: {rule}"
