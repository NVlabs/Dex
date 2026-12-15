"""Guard traversal reaches cold nodes, hot nodes and nested scene leaves."""

from __future__ import annotations

import inspect
import pkgutil
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType

import pytest

from dextrah.nodes.fabric import FabricNode
from dextrah.nodes.scene.articulation import ArticulationSourceNode
from dextrah.tasks.nodes.episode import EpisodeStateNode
from tests import test_hot_cold_contract as hot_cold
from tests.program import test_lints as lints
from tests.program import test_pitfall_lints as pitfalls
from tests.program import test_program_cfg_validation as cfg_validation
from tests.program import test_program_isolation as isolation
from tests.program import test_program_math_helpers as math_helpers

COLD_FILES = {Path(inspect.getfile(cls)) for cls in (FabricNode, ArticulationSourceNode)}
HOT_FILES = {Path(inspect.getfile(EpisodeStateNode))}


@pytest.mark.parametrize(
    ("guard", "expected"),
    [
        (math_helpers.test_no_node_file_defines_a_transform_helper, COLD_FILES | HOT_FILES),
        (math_helpers.test_no_program_module_redefines_a_shared_helper, COLD_FILES | HOT_FILES),
        (cfg_validation.test_require_cfg_runs_only_in_post_init, COLD_FILES | HOT_FILES),
        (hot_cold.test_cold_never_imports_hot, COLD_FILES),
        (hot_cold.test_hot_intra_subtree_imports_are_relative, HOT_FILES),
        (isolation.test_every_task_module_imports_only_shared_code_and_its_own_program, HOT_FILES),
    ],
    ids=lambda value: value.__name__ if callable(value) else None,
)
def test_source_guard_visits_representative_nodes(
    monkeypatch: pytest.MonkeyPatch, guard: Callable[[], None], expected: set[Path]
) -> None:
    read_text = Path.read_text
    visited: set[Path] = set()

    def read(path: Path, encoding: str | None = None, errors: str | None = None) -> str:
        visited.add(path)
        return read_text(path, encoding=encoding, errors=errors)

    monkeypatch.setattr(Path, "read_text", read)
    guard()
    assert expected <= visited, sorted(expected - visited)


@pytest.mark.parametrize("battery", [lints, pitfalls], ids=["lints", "pitfalls"])
def test_lint_scope_visits_representative_nodes(battery: ModuleType) -> None:
    discovered = {
        lints.REPO_ROOT / path
        for path in battery.scoped_files(lints.REPO_ROOT, battery.SCOPE_ROOTS)
    }
    assert COLD_FILES | HOT_FILES <= discovered


def test_cfg_discovery_walks_cold_hot_and_nested_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    walk_packages = pkgutil.walk_packages
    visited: set[str] = set()

    def walk(
        path: list[str], prefix: str, onerror: Callable[[str], None] | None = None
    ) -> Iterator[pkgutil.ModuleInfo]:
        for info in walk_packages(path, prefix, onerror):
            visited.add(info.name)
            yield info

    monkeypatch.setattr(pkgutil, "walk_packages", walk)
    cfg_validation.test_required_fields_are_pinned()
    assert {
        cls.__module__ for cls in (FabricNode, ArticulationSourceNode, EpisodeStateNode)
    } <= visited
