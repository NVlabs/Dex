#!/usr/bin/env python3
"""Parse README and manual command examples with the launchers' own parsers, starting nothing."""

from __future__ import annotations

import argparse
import os
import re
import shlex
from collections.abc import Iterator
from pathlib import Path

import yaml
from build_site import MANUAL, ROOT, launcher_parsers

# train.py and play.py need Isaac Lab to build their parsers, so this check only counts
# their commands; tests/test_docs_commands.py parses them.
SIMULATOR_SCRIPTS = {"scripts/rl/train.py", "scripts/rl/play.py"}
# The wrapper a multi-GPU training command starts its script through.
DISTRIBUTED_RUN = ["python", "-m", "torch.distributed.run"]
# The argument naming the file each launcher reads, relative to the repository root.
LAUNCHER_FILES = {
    "dextrah.training.launch": "recipe_yaml",
    "dextrah.deployment.launch": "config",
}


def documented_commands() -> Iterator[tuple[Path, list[str]]]:
    """Yield each shell command of the README's and the manual's ``bash`` blocks, tokenized."""
    for path in [ROOT / "README.md", *sorted(MANUAL.rglob("*.md"))]:
        # A fence may be indented under a list item; its closing fence carries the same indent.
        pattern = r"^( *)```bash\n(.*?)\n\1```"
        for _, block in re.findall(pattern, path.read_text(), flags=re.S | re.M):
            for line in block.replace("\\\n", " ").splitlines():
                tokens = shlex.split(line, comments=True)
                if tokens:
                    yield path, tokens


def launcher_of(tokens: list[str]) -> str | None:
    """The launcher module a ``python -m`` command starts, or None for any other command."""
    if tokens[:2] == ["python", "-m"] and tokens[2] in LAUNCHER_FILES:
        return tokens[2]
    return None


def simulator_command(tokens: list[str]) -> tuple[str, list[str]] | None:
    """The simulator script a command runs and its arguments, or None for any other command.

    Leading ``NAME=value`` environment assignments are dropped, and the script may be
    started directly (``python <script>``) or through ``python -m torch.distributed.run``,
    whose own options precede the script and are written ``--option=value``.

    Raises:
        ValueError: A ``torch.distributed.run`` command does not start a simulator script, so
            an option written ``--option value`` cannot hide the command from the checks.
    """
    while tokens and re.fullmatch(r"[A-Za-z_]\w*=\S*", tokens[0]):
        tokens = tokens[1:]
    if tokens[: len(DISTRIBUTED_RUN)] == DISTRIBUTED_RUN:
        tokens = tokens[len(DISTRIBUTED_RUN) :]
        while tokens and tokens[0].startswith("-"):
            tokens = tokens[1:]
        script, arguments = (tokens[0], tokens[1:]) if tokens else (None, [])
        if script not in SIMULATOR_SCRIPTS:
            raise ValueError(
                f"torch.distributed.run starts {script!r}, not one of {sorted(SIMULATOR_SCRIPTS)};"
                " write its options as --option=value"
            )
    elif tokens[:1] == ["python"] and len(tokens) > 1:
        script, arguments = tokens[1], tokens[2:]
    else:
        return None
    if script not in SIMULATOR_SCRIPTS:
        return None
    return script, arguments


def check_launcher_command(
    path: Path,
    module: str,
    tokens: list[str],
    parsers: dict[str, argparse.ArgumentParser],
    copies: dict[str, str],
) -> None:
    """Parse one launcher command's own arguments strictly and check the file it names.

    Args:
        path: The page documenting the command.
        module: The launcher module the command starts.
        tokens: The tokenized command.
        parsers: Each launcher's parser, by module.
        copies: Files the page creates with ``cp`` before this command, absolute
            destination to source; a command naming one is checked against its source.

    Raises:
        ValueError: The launcher refuses the arguments, or the recipe or deploy config it names
            does not exist. A ``<placeholder>`` path is parsed but not looked up.
    """
    arguments = tokens[3:]
    if "--" in arguments:
        arguments = arguments[: arguments.index("--")]
    try:
        args = parsers[module].parse_args(arguments)
    except SystemExit as error:
        raise ValueError(
            f"{module} refuses a command in {path.name}: {shlex.join(tokens)}"
        ) from error
    named = getattr(args, LAUNCHER_FILES[module])
    if named is None or "<" in named:
        return
    named = copies.get(os.path.abspath(named), named)
    target = ROOT / named
    if not target.is_file():
        raise ValueError(f"{path.name} names a missing file: {named}")
    if not isinstance(yaml.safe_load(target.read_text()), dict):
        raise ValueError(f"{path.name} names a file that is not a YAML mapping: {named}")


def main() -> None:
    # Documented commands run from the repository root; the deploy launcher resolves its
    # --config against the working directory.
    os.chdir(ROOT)
    parsers = launcher_parsers()
    copies: dict[Path, dict[str, str]] = {}
    parsed = simulator = 0
    for path, tokens in documented_commands():
        page_copies = copies.setdefault(path, {})
        module = launcher_of(tokens)
        if tokens[0] == "cp" and len(tokens) == 3:
            page_copies[os.path.abspath(tokens[2])] = tokens[1]
        elif module is not None:
            check_launcher_command(path, module, tokens, parsers, page_copies)
            parsed += 1
        elif simulator_command(tokens) is not None:
            simulator += 1
    print(
        f"Parsed {parsed} documented launcher commands; {simulator} simulator-script commands "
        "need Isaac Lab and are parsed by tests/test_docs_commands.py. Nothing was started."
    )


if __name__ == "__main__":
    main()
