"""The README's and the manual's commands against the parsers the documented scripts build.

The docs check parses each launcher's own arguments without dex-rl or Isaac Lab. Here every
documented training-launcher command also goes through the launcher's own dry run; every
training command it renders and every documented ``scripts/rl/train.py`` command through the
parser ``scripts/rl/train.py`` builds and the checks it runs before starting; and every
documented playback line through the parser ``scripts/rl/play.py`` builds. A renamed flag or a
recipe the launcher refuses fails in the merge request that causes it. Nothing is started.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import io
import re
import shlex
import sys
from pathlib import Path

import pytest
import yaml
from dex_rl.utils.launch import add_camera_arg, build_play_parser, validate_train_args
from isaaclab.app import add_launcher_args

import dextrah.training.launch as training_launch
from dextrah.assets.trees import parse_asset_tree_flags
from dextrah.envs import list_tasks
from dextrah.training.launch import build_parser, main
from dextrah.training.stage_source import refuse_required_markers, train_parser

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts/docs"))

from check_examples import documented_commands, simulator_command  # noqa: E402

COMMANDS = [(path.relative_to(REPO), tokens) for path, tokens in documented_commands()]
TRAINING_LAUNCHES = [
    (path, tokens)
    for path, tokens in COMMANDS
    if tokens[:3] == ["python", "-m", "dextrah.training.launch"]
]
SIMULATOR_COMMANDS = [
    (path, command) for path, tokens in COMMANDS if (command := simulator_command(tokens))
]
PLAYBACKS = [
    (path, arguments)
    for path, (script, arguments) in SIMULATOR_COMMANDS
    if script == "scripts/rl/play.py"
]
TRAININGS = [
    (path, arguments)
    for path, (script, arguments) in SIMULATOR_COMMANDS
    if script == "scripts/rl/train.py"
]
LOCAL_PROFILE = "configs/local/osmo.toml"
EXAMPLE_PROFILE = "configs/osmo/dex.toml"
# play.py's own arguments name their types by builtin.
PLAY_ARGUMENT_TYPES = {"int": int, "float": float, "str": str}


def _ids(commands: list[tuple[Path, list[str]]]) -> list[str]:
    return [f"{path}:{index}" for index, (path, _) in enumerate(commands)]


def _filled(tokens: list[str]) -> list[str]:
    """The command with each ``<placeholder>`` and ``$VARIABLE`` replaced by a value every flag accepts."""
    return [re.sub(r"<[^<>]+>|\$\w+", "docs", token) for token in tokens]


def _play_parser() -> argparse.ArgumentParser:
    """``scripts/rl/play.py``'s parser: dex-rl's, the script's own arguments, Isaac Lab's."""
    parser = build_play_parser()
    script = ast.parse((REPO / "scripts/rl/play.py").read_text())
    for node in ast.walk(script):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "parser"
        ):
            names = [ast.literal_eval(argument) for argument in node.args]
            options: dict[str, object] = {}
            for keyword in node.keywords:
                if keyword.arg == "type":
                    if not (
                        isinstance(keyword.value, ast.Name)
                        and keyword.value.id in PLAY_ARGUMENT_TYPES
                    ):
                        raise ValueError(
                            f"play.py {names}: unsupported type {ast.unparse(keyword.value)}"
                        )
                    options["type"] = PLAY_ARGUMENT_TYPES[keyword.value.id]
                else:
                    try:
                        options[keyword.arg] = ast.literal_eval(keyword.value)
                    except ValueError as error:
                        raise ValueError(
                            f"play.py {names}: {keyword.arg}= is not a literal"
                        ) from error
            parser.add_argument(*names, **options)
    add_launcher_args(parser)
    add_camera_arg(parser)
    return parser


def test_the_docs_document_every_kind_of_command():
    assert TRAINING_LAUNCHES and PLAYBACKS and TRAININGS


def _check_train_arguments(arguments: list[str]) -> None:
    """Parse ``scripts/rl/train.py`` arguments and run its checks, as the script does first."""
    parser = train_parser()
    add_launcher_args(parser)
    add_camera_arg(parser)
    args, extra = parser.parse_known_args(arguments)
    validate_train_args(args, extra, parser)
    refuse_required_markers(args, extra)
    parse_asset_tree_flags(args.asset_tree)


@pytest.fixture
def documented_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    """The shell the pages assume: online W&B and a single launch process."""
    monkeypatch.delenv("WANDB_MODE", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)


def _dry_run(own: list[str], passthrough: list[str]) -> str:
    """The launcher's printed commands for its own arguments with ``--dry-run``, which it must accept.

    ``passthrough`` starts at ``--``; ``--dry-run`` goes before it, so nothing is started.
    """
    argv = [*own, "--dry-run", *passthrough]
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        assert main(argv) == 0, shlex.join(argv)
    return stdout.getvalue()


@pytest.mark.parametrize(("path", "tokens"), TRAINING_LAUNCHES, ids=_ids(TRAINING_LAUNCHES))
def test_every_documented_launch_renders_commands_train_py_accepts(
    path, tokens, monkeypatch, documented_shell
):
    argv = _filled(tokens[3:])
    split = argv.index("--") if "--" in argv else len(argv)
    own, passthrough = argv[:split], argv[split:]
    launch = build_parser().parse_args(own)
    if launch.local or launch.smoke:
        printed = _dry_run(own, passthrough)
    else:
        # A submission builds its jobs against the site profile, from the repository root
        # as documented; printing them fetches origin, so the submitter is stubbed. Each job
        # reruns the recipe with --local on its node, which renders the training commands.
        # The pages submit with configs/local/osmo.toml, the reader's untracked copy of the
        # example site profile with their site values set; a checkout has no such copy, so
        # the example stands in for that one path. Any other profile a page names must exist.
        monkeypatch.chdir(REPO)
        monkeypatch.setattr(training_launch, "submit_to_osmo", lambda submission, dry_run: 0)
        own = [EXAMPLE_PROFILE if token == LOCAL_PROFILE else token for token in own]
        _dry_run(own, passthrough)
        stage = ["--stage", launch.stage] if launch.stage else []
        node = ["--local", "--num_gpus", str(launch.num_gpus), "--recipe_yaml", launch.recipe_yaml]
        printed = _dry_run([*node, *stage], passthrough)
    rendered = [shlex.split(line) for line in printed.splitlines() if "scripts/rl/train.py" in line]
    assert rendered, f"{path}: no training command rendered for {shlex.join(tokens)}"
    for words in rendered:
        _check_train_arguments(words[words.index("scripts/rl/train.py") + 1 :])


@pytest.mark.parametrize(("path", "arguments"), TRAININGS, ids=_ids(TRAININGS))
def test_every_documented_train_py_command_passes_train_py_checks(
    path, arguments, documented_shell
):
    _check_train_arguments(_filled(arguments))


@pytest.mark.parametrize(("path", "arguments"), PLAYBACKS, ids=_ids(PLAYBACKS))
def test_every_documented_playback_parses_with_play_py_parser(path, arguments):
    args, extra = _play_parser().parse_known_args(_filled(arguments))
    assert not [token for token in extra if token.startswith("-")], (
        f"{path}: {shlex.join(arguments)}"
    )
    assert args.task is None or args.task in list_tasks(), f"{path}: unknown task {args.task}"


def test_the_quoted_recipe_is_the_shipped_recipe():
    page = (REPO / "docs/manual/tutorial-recipe.md").read_text()
    quoted = re.search(r"```yaml\n(.*?)\n```", page, flags=re.S).group(1)
    recipe = REPO / "configs/train/lift/kuka_allegro_lift_teacher.yaml"
    assert yaml.safe_load(quoted) == yaml.safe_load(recipe.read_text())
