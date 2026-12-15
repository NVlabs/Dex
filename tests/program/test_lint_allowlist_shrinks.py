"""Exemptions disappear with their violations; regeneration never blesses new
ones; the program lint scope has one spelling."""

import ast
import json
import subprocess
import tomllib
from collections.abc import Mapping, Sequence
from fnmatch import fnmatchcase
from pathlib import Path

import pytest

from tests.program import gen_lint_allowlist, test_lints, test_pitfall_lints
from tests.program.lint_allowlist import ALLOWLIST

ROOT = Path(__file__).resolve().parents[2]
# The program-env lint scope: the three program packages (the framework with the typed
# task-spec types, the node library and the task layer), the
# protocol, every task's program env cfg, spec and curricula, the reposing teacher tables, the
# RS insertion base and each robot's shared parts (<robot>/common.py). Declared once, in
# pyproject.toml's negated ruff key; pinned here.
PROGRAM_SCOPE = (
    "src/dextrah/program",
    "src/dextrah/nodes",
    "src/dextrah/tasks",
    "src/dextrah/envs/program_env_cfg.py",
    "src/dextrah/envs/**/program_env_cfg.py",
    "src/dextrah/envs/**/spec.py",
    "src/dextrah/envs/**/curricula.py",
    "src/dextrah/envs/*/cspace_reposing/obs_layouts.py",
    "src/dextrah/envs/rizon_sharpa/insertion/insertion_base.py",
    "src/dextrah/envs/*/common.py",
)


def assert_current_allowlist(
    results: Mapping[str, Sequence[test_lints.Violation]],
    allowlist: Mapping[str, Sequence[str]],
) -> None:
    new, unused = gen_lint_allowlist.allowlist_delta(results, allowlist)
    assert not new and not unused, (
        f"New violations: {sorted(new)}\n"
        f"Unused allowlist entries (regenerate to remove): {sorted(unused)}"
    )


@pytest.fixture
def violations() -> dict[str, list[test_lints.Violation]]:
    # one violation, so a test exempting it leaves nothing new
    tree = ast.parse(
        "class ANode(IdempotentPrivilegedNode):\n"
        "    def setup(self, env):\n"
        "        self._x = env.cfg.x_center\n"
    )
    return {"env_cfg_read": test_lints.lint_env_cfg_read(tree, test_lints.FIXTURE)}


def test_unused_entry_fails(violations: dict[str, list[test_lints.Violation]]) -> None:
    key = violations["env_cfg_read"][0].key
    with pytest.raises(AssertionError, match="Unused allowlist entries") as error:
        assert_current_allowlist({"env_cfg_read": []}, {"env_cfg_read": (key,)})
    assert key in str(error.value)


def test_new_violation_fails(violations: dict[str, list[test_lints.Violation]]) -> None:
    key = violations["env_cfg_read"][0].key
    with pytest.raises(AssertionError, match="New violations") as error:
        assert_current_allowlist(violations, {"env_cfg_read": ()})
    assert key in str(error.value)


def test_existing_violation_passes(violations: dict[str, list[test_lints.Violation]]) -> None:
    key = violations["env_cfg_read"][0].key
    assert_current_allowlist(violations, {"env_cfg_read": (key,)})


def test_exemption_cannot_move_between_lints(
    violations: dict[str, list[test_lints.Violation]],
) -> None:
    key = violations["env_cfg_read"][0].key
    with pytest.raises(AssertionError):
        assert_current_allowlist(violations, {"different_lint": (key,)})


def test_checked_in_allowlist_is_current() -> None:
    assert_current_allowlist(test_lints.run_lints(ROOT), ALLOWLIST)


def test_checked_in_allowlist_is_generated() -> None:
    expected = test_lints.render_allowlist(test_lints.run_lints(ROOT))
    assert (ROOT / "tests/program/lint_allowlist.py").read_text(encoding="utf-8") == expected


def test_generator_removes_resolved_entries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    violations: dict[str, list[test_lints.Violation]],
) -> None:
    key = violations["env_cfg_read"][0].key
    allowlist = {"env_cfg_read": (key, "old.py:Removed")}
    destination = tmp_path / "tests/program/lint_allowlist.py"
    destination.parent.mkdir(parents=True)
    destination.write_text("previous contents\n", encoding="utf-8")
    monkeypatch.setattr(gen_lint_allowlist, "run_lints", lambda root: violations)
    gen_lint_allowlist.regenerate(tmp_path, allowlist, ())
    assert destination.read_text(encoding="utf-8") == test_lints.render_allowlist(violations)
    # Re-running at the same tree is byte-for-byte stable.
    gen_lint_allowlist.regenerate(tmp_path, {"env_cfg_read": (key,)}, ())
    assert destination.read_text(encoding="utf-8") == test_lints.render_allowlist(violations)


def test_generator_refuses_growth_without_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    violations: dict[str, list[test_lints.Violation]],
) -> None:
    destination = tmp_path / "tests/program/lint_allowlist.py"
    destination.parent.mkdir(parents=True)
    destination.write_text("previous contents\n", encoding="utf-8")
    monkeypatch.setattr(gen_lint_allowlist, "run_lints", lambda root: violations)
    with pytest.raises(ValueError, match="New violations cannot grow the allowlist") as error:
        gen_lint_allowlist.regenerate(tmp_path, {"env_cfg_read": ()}, ())
    assert violations["env_cfg_read"][0].key in str(error.value)
    assert destination.read_text(encoding="utf-8") == "previous contents\n"


def test_generator_carries_a_declared_move(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    violations: dict[str, list[test_lints.Violation]],
) -> None:
    """Code that moves an exempt violation regenerates with ``--move``: the resolved old key
    leaves, the new key enters, the count stays."""
    key = violations["env_cfg_read"][0].key
    destination = tmp_path / "tests/program/lint_allowlist.py"
    destination.parent.mkdir(parents=True)
    monkeypatch.setattr(gen_lint_allowlist, "run_lints", lambda root: violations)
    move = ("env_cfg_read", "old.py:Moved", key)
    gen_lint_allowlist.regenerate(tmp_path, {"env_cfg_read": ("old.py:Moved",)}, (move,))
    assert destination.read_text(encoding="utf-8") == test_lints.render_allowlist(violations)


@pytest.mark.parametrize(
    ("allowlist", "move", "problem"),
    [
        # nothing at the old key to move
        (
            {"env_cfg_read": ()},
            ("env_cfg_read", "old.py:Moved", "{key}"),
            "old.py:Moved is not an exemption the tree resolved",
        ),
        # the old key is still violated: a second violation, not a move
        (
            {"env_cfg_read": ("{key}",)},
            ("env_cfg_read", "{key}", "{key}"),
            "{key} is not a new violation",
        ),
        # the new key is no violation of the move's lint
        (
            {"different_lint": ("old.py:Moved",)},
            ("different_lint", "old.py:Moved", "{key}"),
            "different_lint: {key} is not a new violation",
        ),
    ],
)
def test_generator_refuses_a_move_it_cannot_prove(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    violations: dict[str, list[test_lints.Violation]],
    allowlist: dict[str, tuple[str, ...]],
    move: tuple[str, str, str],
    problem: str,
) -> None:
    key = violations["env_cfg_read"][0].key
    allowlist = {
        lint: tuple(entry.format(key=key) for entry in keys) for lint, keys in allowlist.items()
    }
    move = tuple(part.format(key=key) for part in move)
    destination = tmp_path / "tests/program/lint_allowlist.py"
    destination.parent.mkdir(parents=True)
    destination.write_text("previous contents\n", encoding="utf-8")
    monkeypatch.setattr(gen_lint_allowlist, "run_lints", lambda root: violations)
    with pytest.raises(ValueError, match="Declared moves do not hold") as error:
        gen_lint_allowlist.regenerate(tmp_path, allowlist, (move,))
    assert problem.format(key=key) in str(error.value)
    assert destination.read_text(encoding="utf-8") == "previous contents\n"


RUFF_FIXTURES = {
    "BLE001": "def f():\n    try:\n        work()\n    except Exception:\n        recover()\n",
    "S110": "def f():\n    try:\n        work()\n    except Exception:\n        pass\n",
    "TRY300": "def f():\n    try:\n        work()\n        return 1\n    except ValueError:\n        return 0\n",
    "TRY203": "def f():\n    try:\n        work()\n    except ValueError:\n        raise\n",
}


def ruff_codes(source: str, filename: str) -> set[str]:
    result = subprocess.run(
        [
            "ruff",
            "check",
            "--config",
            str(ROOT / "pyproject.toml"),
            "--output-format",
            "json",
            "--stdin-filename",
            filename,
            "-",
        ],
        input=source,
        text=True,
        capture_output=True,
        cwd=ROOT,
        check=False,
    )
    assert result.returncode in (0, 1), result.stderr
    return {diagnostic["code"] for diagnostic in json.loads(result.stdout)}


def ruff_probe_files(roots: Sequence[str]) -> list[str]:
    """One stdin filename per scope root for the ruff probes: a directory root
    gets a hypothetical module at its top and one nested (ruff reads only the
    name), a file root or a file glob its files on disk."""
    files: list[str] = []
    for root in roots:
        if (ROOT / root).is_dir():
            files.extend((f"{root}/new_module.py", f"{root}/nested/new_module.py"))
        else:
            files.extend(test_lints.scoped_files(ROOT, (root,)))
    return files


PROGRAM_PROBES = ruff_probe_files(test_lints.SCOPE_ROOTS)


def _scope_root_of(filename: str, roots: Sequence[str]) -> str:
    """The scope root ``filename`` falls under: a file or glob root by match, a
    directory root by prefix; raises when none does."""
    for root in roots:
        if fnmatchcase(filename, root) or filename.startswith(root + "/"):
            return root
    raise ValueError(f"{filename} is under no scope root {roots}")


def test_program_scope_is_declared_once() -> None:
    """pyproject's negated ruff key is the one spelling of the program scope:
    both AST batteries and the ruff probes read it from there, and it names the
    program package, the typed task specs and the program env cfgs."""
    spellings = {
        "pyproject.toml": test_lints.program_scope_roots(ROOT),
        "test_lints.SCOPE_ROOTS": test_lints.SCOPE_ROOTS,
        "test_pitfall_lints.SCOPE_ROOTS": test_pitfall_lints.SCOPE_ROOTS,
        "ruff probes": tuple(
            dict.fromkeys(_scope_root_of(f, PROGRAM_SCOPE) for f in PROGRAM_PROBES)
        ),
    }
    assert all(spelling == PROGRAM_SCOPE for spelling in spellings.values()), spellings


def _defines_build_program(source: str) -> bool:
    return any(
        isinstance(stmt, ast.FunctionDef) and stmt.name == "build_program"
        for cls in test_lints.module_classes(ast.parse(source)).values()
        for stmt in cls.body
    )


def test_program_scope_covers_every_program_cfg() -> None:
    """A program cfg is a module whose class defines ``build_program``; the scope
    holds every one under ``src/dextrah/``, or the reader lint never sees the fields
    it declares and never checks the reads its builder reaches."""
    defining = sorted(
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "src" / "dextrah").rglob("*.py")
        if "build_program" in (source := path.read_text(encoding="utf-8"))
        and _defines_build_program(source)
    )
    assert test_lints.PROTOCOL_MODULE in defining
    scoped = set(test_lints.scoped_files(ROOT))
    outside = [path for path in defining if path not in scoped]
    assert not outside, f"program cfgs outside pyproject's program key: {outside}"


@pytest.mark.parametrize("rule", RUFF_FIXTURES)
@pytest.mark.parametrize("filename", PROGRAM_PROBES)
def test_ruff_rules_cover_program_paths(rule: str, filename: str) -> None:
    assert rule in ruff_codes(RUFF_FIXTURES[rule], filename)


@pytest.mark.parametrize(
    "filename",
    [
        "src/dextrah/ovrtx/new_module.py",
        "src/dextrah/deployment/new_module.py",
        "tests/program/test_new_module.py",
    ],
)
def test_ruff_rules_leave_paths_outside_the_program_scope_unchanged(filename: str) -> None:
    for source in RUFF_FIXTURES.values():
        assert not ruff_codes(source, filename) & RUFF_FIXTURES.keys()
    assert "F821" in ruff_codes("undefined_name\n", filename)


# The repo's lint with every per-file ignore lifted: what an exemption must still be needed
# under. Never ruff's defaults (``--isolated``): those lint at line length 88 with no
# first-party mapping and certify exemptions the repo's own `ruff check` never uses.
PROJECT_LINT = ("--config", str(ROOT / "pyproject.toml"), "--config", "lint.per-file-ignores={}")
RUFF_DEFAULTS = ("--isolated",)
# A 96-column import block: inside the repo's line length (100), past ruff's default (88).
LINE_LENGTH_PROBE = "from dextrah.program.bases import ComputeNode, Engine, IdempotentPrivilegedNode, Info, SceneNode\n"


def rule_codes(
    rule: str, filename: str, *, config: Sequence[str], source: str | None = None
) -> set[str]:
    """The codes ``ruff check --select rule`` reports for ``filename`` under ``config``;
    ``source`` lints that text as the file instead of reading it from disk."""
    command = ["ruff", "check", "--no-cache", *config, "--select", rule, "--output-format", "json"]
    command += ["--stdin-filename", filename, "-"] if source is not None else [filename]
    result = subprocess.run(
        command, input=source, cwd=ROOT, text=True, capture_output=True, check=False
    )
    assert result.returncode in (0, 1), result.stderr
    return {diagnostic["code"] for diagnostic in json.loads(result.stdout)}


def test_ruff_program_exemptions_are_still_needed() -> None:
    """Every per-file ignore under ``src/dextrah/`` still suppresses a violation under the repo's
    own lint — an exemption that fires only under ruff's defaults is dead config in the
    `ruff check` the lint battery runs."""
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    ignores = config["tool"]["ruff"]["lint"]["per-file-ignores"]
    for filename, rules in ignores.items():
        if not filename.startswith("src/dextrah/"):
            continue
        # These exemptions must name concrete files, never a directory or glob.
        assert (ROOT / filename).is_file(), filename
        for rule in rules:
            assert rule in rule_codes(rule, filename, config=PROJECT_LINT), (
                f"Unused Ruff exemption: {filename}: {rule}"
            )


def test_exemption_guard_measures_the_repo_lint() -> None:
    """The probe is clean under the guard's configuration and un-formatted under ruff's
    defaults, so the guard reads the repo's line length, not the tool's."""
    filename = "src/dextrah/program/probe.py"
    assert "I001" not in rule_codes("I001", filename, config=PROJECT_LINT, source=LINE_LENGTH_PROBE)
    assert "I001" in rule_codes("I001", filename, config=RUFF_DEFAULTS, source=LINE_LENGTH_PROBE)
