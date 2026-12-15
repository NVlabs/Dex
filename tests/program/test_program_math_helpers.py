"""``src/dextrah/geometry/transforms.py`` is the team's one copy of its rotation and pose helpers:
no program node file may define a transform helper of its own again, and no program module
may redefine a name the geometry module exports.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import dextrah
import dextrah.nodes
import dextrah.program
import dextrah.tasks
from dextrah.geometry import transforms

# The program env's three packages: the framework, the cold node library and the hot task layer.
PROGRAM_DIRS = tuple(
    Path(package.__file__).parent for package in (dextrah.program, dextrah.nodes, dextrah.tasks)
)
PKG_ROOT = Path(dextrah.__file__).parent

TRANSFORM_HELPER = re.compile(
    r"_?(quat|euler|rot|pose|axis_angle|rpy|identity_quat|base_)[a-z0-9_]*"
)


def _program_files() -> list[Path]:
    return sorted(path for root in PROGRAM_DIRS for path in root.rglob("*.py"))


def _defines_a_node(path: Path) -> bool:
    tree = ast.parse(path.read_text(), filename=str(path))
    return any(isinstance(n, ast.ClassDef) and n.name.endswith("Node") for n in tree.body)


def _node_files() -> list[Path]:
    """Every program module that defines a node class, found by its classes, not its name."""
    files = [path for path in _program_files() if _defines_a_node(path)]
    assert len(files) > 10, files  # the scan found the node library
    return files


def _module_functions(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    return [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]


def test_no_node_file_defines_a_transform_helper() -> None:
    defined = {
        f"{path.relative_to(PKG_ROOT)}:{name}"
        for path in _node_files()
        for name in _module_functions(path)
        if TRANSFORM_HELPER.fullmatch(name)
    }
    assert not defined, (
        f"node files define transform helpers {sorted(defined)}; move them to "
        "src/dextrah/geometry/transforms.py and import them"
    )


def test_no_program_module_redefines_a_shared_helper() -> None:
    shared = set(transforms.__all__)
    redefined = {
        f"{path.relative_to(PKG_ROOT)}:{name}"
        for path in _program_files()
        for name in _module_functions(path)
        if name.lstrip("_") in shared
    }
    assert not redefined, f"program modules re-define shared transform helpers: {sorted(redefined)}"
