"""Every task follows the registration, resource and pre-simulator import contract."""

import ast
import builtins
import fnmatch
import importlib
import importlib.resources
import subprocess
import sys
import tomllib
from importlib.util import resolve_name
from pathlib import Path
from typing import TextIO

import dex_rl  # noqa: F401 -- registers the dexrl include scheme
import pytest
from neural_blocks.utils.yaml_load import load_yaml

from dextrah.envs import PROGRAM_TASK_MODULES
from dextrah.envs.registration import SUPPLIED_BY_RUN, AgentYaml

ROOT = Path(__file__).resolve().parents[1]
ENVS = ROOT / "src/dextrah/envs"


def test_every_registration_module_is_listed_once() -> None:
    modules = {
        ".".join(path.relative_to(ROOT / "src").with_suffix("").parts)
        for path in (ROOT / "src/dextrah/envs").rglob("gym_setup.py")
    }
    assert len(PROGRAM_TASK_MODULES) == len(set(PROGRAM_TASK_MODULES))
    assert set(PROGRAM_TASK_MODULES) == modules


# Each task dir that builds on another task's dir: it subclasses that cfg, reads that spec or
# trains against that teacher's table. Robot-level files (``<robot>/common.py``) and a task's
# own family level need no entry.
TASK_BUILDS_ON = {
    ("kuka_allegro/insertion/fmb", "kuka_allegro/cspace_reposing"),
    ("rizon_sharpa/clutter_lift", "rizon_sharpa/lift"),
    ("rizon_sharpa/insertion", "rizon_sharpa/cspace_reposing"),
    ("rizon_sharpa/peg_lift", "rizon_sharpa/cspace_reposing"),
}


def _imported_dir(name: str) -> Path | None:
    """The ``envs/`` dir owning the module or package ``name``, or None outside ``envs/``."""
    parts = name.split(".")
    if parts[:2] != ["dextrah", "envs"]:
        return None
    target = ENVS.joinpath(*parts[2:])
    # A ``from module import symbol`` name: climb to the module that binds it.
    while not (target.is_dir() or target.with_suffix(".py").is_file()):
        target = target.parent
    imported = target if target.is_dir() else target.parent
    # An ``agents`` dir holds the agent yamls of the dir above it.
    return imported.parent if imported.name == "agents" else imported


def _task_dir_imports() -> set[tuple[str, str]]:
    """Each (importer dir, imported dir) pair across task dirs, both relative to ``envs/``."""
    edges = set()
    for robot in ("droid", "kuka_allegro", "rizon_sharpa"):
        for source in (ENVS / robot).rglob("*.py"):
            importer = source.parent.relative_to(ENVS).as_posix()
            package = ".".join(source.parent.relative_to(ROOT / "src").parts)
            for node in ast.walk(ast.parse(source.read_text())):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    base = resolve_name("." * node.level + (node.module or ""), package)
                    names = [base, *(f"{base}.{alias.name}" for alias in node.names)]
                else:
                    continue
                for name in names:
                    imported = _imported_dir(name)
                    if imported is None or imported == ENVS:
                        continue
                    imported_dir = imported.relative_to(ENVS).as_posix()
                    if not (importer + "/").startswith(imported_dir + "/"):
                        edges.add((importer, imported_dir))
    return edges


def test_a_task_imports_only_its_own_dirs_the_robot_level_and_the_tasks_it_builds_on() -> None:
    assert _task_dir_imports() == TASK_BUILDS_ON


@pytest.mark.parametrize("mode", ["registration", "specs", "play", "scaffold"])
def test_entry_paths_without_simulator_or_mounted_assets(mode: str) -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "tests/program_task_pattern_probe.py"), mode],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"TASK-PATTERN-OK {mode}" in result.stdout


def test_import_probe_refuses_arbitrarily_named_cached_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests import program_task_pattern_probe as probe

    monkeypatch.setattr(probe, "ASSET_CACHE_ROOT", tmp_path / "cache")
    with pytest.raises(AssertionError, match="asset access before scene construction"):
        probe.refuse_mounted_assets("open", (str(tmp_path / "cache/hash/gen-1/files/mesh.usd"),))
    probe.refuse_mounted_assets("open", (str(tmp_path / "ordinary.py"),))


def test_scaffold_probe_reads_only_its_bound_robot_trees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests import program_task_pattern_probe as probe

    monkeypatch.setattr(probe, "ASSET_CACHE_ROOT", tmp_path / "cache")
    robot = tmp_path / "cache/robot/gen-1/files"
    probe.refuse_mounted_assets("open", (str(robot / "robot.usd"),), readable=(robot,))
    with pytest.raises(AssertionError, match="asset access before scene construction"):
        probe.refuse_mounted_assets(
            "open", (str(tmp_path / "cache/scene/gen-1/files/table.usd"),), readable=(robot,)
        )


def test_scaffold_probe_reads_tree_files_through_their_cache_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests import program_task_pattern_probe as probe

    cache = tmp_path / "cache"
    monkeypatch.setattr(probe, "ASSET_CACHE_ROOT", cache)
    blob = cache / "blobs/0a1b"
    blob.parent.mkdir(parents=True)
    blob.write_text("robot")
    robot = cache / "snapshots/c0ffee/robots/robot"
    robot.mkdir(parents=True)
    (robot / "robot.urdf").symlink_to(blob)
    probe.refuse_mounted_assets("open", (str(robot / "robot.urdf"),), readable=(robot,))
    with pytest.raises(AssertionError, match="asset access before scene construction"):
        probe.refuse_mounted_assets("open", (str(blob),), readable=(robot,))


@pytest.mark.parametrize("module_name", PROGRAM_TASK_MODULES)
def test_registered_yaml_include_closure_is_packaged(
    module_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    package_data = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"][
        "package-data"
    ]
    task_package = module_name.rsplit(".", 1)[0]
    opened: set[Path] = set()
    original_open = builtins.open

    def tracked_open(file: str | Path, mode: str = "r", *, encoding: str | None = None) -> TextIO:
        source = Path(file).resolve()
        if source.suffix in (".yaml", ".yml"):
            opened.add(source)
        return original_open(file, mode, encoding=encoding)

    for entry in importlib.import_module(module_name).TASKS:
        if entry.agent is SUPPLIED_BY_RUN:
            continue
        assert isinstance(entry.agent, AgentYaml), entry.id
        # Shared resources sit at the task's family level, never inside a sibling task.
        owner = entry.agent.package.removesuffix(".agents")
        assert task_package == owner or task_package.startswith(owner + "."), entry.id
        resource = importlib.resources.files(entry.agent.package).joinpath(entry.agent.yaml)
        assert resource.is_file(), entry.id
        with importlib.resources.as_file(resource) as source, monkeypatch.context() as patch:
            patch.setattr(builtins, "open", tracked_open)
            assert isinstance(load_yaml(source), dict), entry.id

    for source in opened:
        if not source.is_relative_to(ROOT / "src/dextrah"):
            continue  # Installed dependency presets own their own packaging.
        relative = source.relative_to(ROOT / "src")
        package = ".".join(relative.parent.parts)
        assert package.startswith("dextrah.envs."), source
        assert (source.parent / "__init__.py").is_file(), source
        assert package in package_data, source
        assert any(fnmatch.fnmatch(source.name, pattern) for pattern in package_data[package]), (
            source
        )
