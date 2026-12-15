"""Remove resolved lint exemptions: python -m tests.program.gen_lint_allowlist.

New violations must be fixed; regeneration cannot add exemptions. Code that
moves an exempt violation to a new key declares it, ``--move LINT OLD NEW``:
the move holds only when ``OLD`` is an exemption the tree no longer violates
and ``NEW`` a new violation of the same lint, so the list never grows.
"""

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

from tests.program.test_lints import Violation, render_allowlist, run_lints

Move = tuple[str, str, str]  # (lint, old key, new key)


def allowlist_delta(
    results: Mapping[str, Sequence[Violation]],
    allowlist: Mapping[str, Sequence[str]],
) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """Return new violations and unused exemptions, preserving each lint's identity."""
    actual = {(lint, violation.key) for lint, entries in results.items() for violation in entries}
    allowed = {(lint, key) for lint, entries in allowlist.items() for key in entries}
    return actual - allowed, allowed - actual


def move_problems(
    moves: Sequence[Move], new: set[tuple[str, str]], unused: set[tuple[str, str]]
) -> list[str]:
    """Why each declared move is not one resolved exemption reappearing as one new violation."""
    problems = []
    olds = [(lint, old) for lint, old, _ in moves]
    news = [(lint, key) for lint, _, key in moves]
    for lint, old, key in moves:
        if (lint, old) not in unused:
            problems.append(f"{lint}: {old} is not an exemption the tree resolved")
        if (lint, key) not in new:
            problems.append(f"{lint}: {key} is not a new violation")
    for kind, pairs in (("old", olds), ("new", news)):
        twice = sorted(pair for pair in set(pairs) if pairs.count(pair) > 1)
        problems += [f"{lint}: {key} is the {kind} key of two moves" for lint, key in twice]
    return problems


def regenerate(
    repo_root: Path, allowlist: Mapping[str, Sequence[str]], moves: Sequence[Move]
) -> None:
    """Rewrite the generated list only if every remaining violation is already exempt or
    carried by a declared move."""
    results = run_lints(repo_root)
    new, unused = allowlist_delta(results, allowlist)
    problems = move_problems(moves, new, unused)
    if problems:
        raise ValueError("Declared moves do not hold:\n" + "\n".join(f"  {p}" for p in problems))
    new -= {(lint, key) for lint, _, key in moves}
    if new:
        details = "\n".join(f"  {lint}: {key}" for lint, key in sorted(new))
        raise ValueError(f"New violations cannot grow the allowlist:\n{details}")
    destination = repo_root / "tests/program/lint_allowlist.py"
    destination.write_text(render_allowlist(results), encoding="utf-8")


def main() -> None:
    from tests.program.lint_allowlist import ALLOWLIST

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--move",
        nargs=3,
        action="append",
        default=[],
        metavar=("LINT", "OLD", "NEW"),
        help="an exempt violation moved from key OLD to key NEW (repeatable)",
    )
    args = parser.parse_args()
    regenerate(Path(__file__).resolve().parents[2], ALLOWLIST, [tuple(move) for move in args.move])


if __name__ == "__main__":
    main()
