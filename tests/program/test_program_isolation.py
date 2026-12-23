"""Each program is one isolation unit: it imports shared code and its own unit, never another
program or a robot package.

A program is a teacher and its students; a student may import its own teacher. The units are
named here, module by module (``PROGRAMS``), because a module's name does not say whether it
is a program: every task module that registers a builder must be in the table, and every other
task module is shared code, which imports no program. The package ``__init__`` is the boot
path: it imports every program so that their builders register, and nothing imports it for
code. The clutter lift is one declared unit of two modules (its foveated task subclasses the
state teacher). Robot facts reach a program through the env's profile and the cell that profile
names."""

import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TASK = ROOT / "src/dextrah/tasks"
TASK_PACKAGE = "dextrah.tasks"
ROBOT_PACKAGES = {
    f"dextrah.robots.{path.name}"
    for path in (ROOT / "src/dextrah/robots").iterdir()
    if path.is_dir() and (path / "__init__.py").exists()
}
# isolation unit -> its task modules
PROGRAMS = {
    "lift": ("lift",),
    "insertion": ("insertion",),
    "cspace_reposing": ("cspace_reposing",),
    "droid_lift": ("droid_lift",),
    "clutter_lift": ("clutter_lift", "foveated_clutter_lift", "fixed_camera_clutter_lift"),
}
UNIT_OF = {
    f"{TASK_PACKAGE}.{module}": unit for unit, modules in PROGRAMS.items() for module in modules
}


def _imported_names(node: ast.AST, package: str) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom):
        base = node.module or ""
        if node.level:
            base = resolve_name("." * node.level + base, package)
        return [base, *(f"{base}.{alias.name}" for alias in node.names)]
    return []


def _within(name: str, module: str) -> bool:
    return name == module or name.startswith(module + ".")


def _violations(source: str, module: str, *, is_package: bool = False) -> list[str]:
    """One line per offending import statement and offended rule."""
    own = UNIT_OF.get(module)
    package = module if is_package else module.rpartition(".")[0]
    failures = []
    for node in ast.walk(ast.parse(source)):
        names = _imported_names(node, package)
        robots = sorted(
            {robot for robot in ROBOT_PACKAGES for name in names if _within(name, robot)}
        )
        others = sorted(
            {
                unit
                for target, unit in UNIT_OF.items()
                for name in names
                if _within(name, target) and unit != own
            }
        )
        failures.extend(f"{node.lineno}: robot package import {robot}" for robot in robots)
        kind = "shared code" if own is None else f"program {own!r}"
        failures.extend(f"{node.lineno}: {kind} imports program {other!r}" for other in others)
    return failures


def _registers_a_builder(source: str) -> bool:
    return any(
        isinstance(node, ast.Call) and getattr(node.func, "id", None) == "register_program_builder"
        for node in ast.walk(ast.parse(source))
    )


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(TASK).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join([TASK_PACKAGE, *parts])


def test_every_task_module_imports_only_shared_code_and_its_own_program() -> None:
    failures = []
    for path in sorted(TASK.rglob("*.py")):
        if path == TASK / "__init__.py":
            continue  # the boot path (module docstring)
        failures.extend(
            f"{path.relative_to(ROOT)}:{failure}"
            for failure in _violations(
                path.read_text(), _module_name(path), is_package=path.name == "__init__.py"
            )
        )
    assert not failures, "\n".join(failures)


def test_every_module_that_registers_a_builder_is_a_named_program() -> None:
    modules = {_module_name(path) for path in TASK.rglob("*.py")}
    registering = {
        _module_name(path) for path in TASK.rglob("*.py") if _registers_a_builder(path.read_text())
    }
    named = set(UNIT_OF)
    assert registering <= named, f"builders outside PROGRAMS: {sorted(registering - named)}"
    assert named <= modules, f"PROGRAMS names missing modules: {sorted(named - modules)}"


@pytest.mark.parametrize(
    ("statement", "module"),
    [
        ("from .cspace_reposing import CspaceReposingTask", "insertion"),
        ("from .insertion import channel_widths", "cspace_reposing"),
        ("from dextrah.robots.kuka_allegro.constants import HAND_POSTURE_Q", "lift"),
        ("import dextrah.tasks.lift as lift", "insertion"),
        ("from . import cspace_reposing", "lift"),
        ("from .insertion import channel_widths", "vision"),
        ("from ..robots import kuka_allegro", "lift"),
    ],
)
def test_the_guard_rejects_cross_program_and_robot_package_imports(
    statement: str, module: str
) -> None:
    assert _violations(statement, f"{TASK_PACKAGE}.{module}")


@pytest.mark.parametrize(
    ("statement", "module"),
    [
        ("from .cspace_reposing import CspaceReposingTask", "cspace_reposing"),
        ("from .table_workspace import TableWorkspace", "insertion"),
        ("from .student_parts import VisionStudent", "cspace_reposing"),
        ("from dextrah.robots.cell import active_hand", "lift"),
        ("from dextrah.robots import robot_cell", "insertion"),
    ],
)
def test_the_guard_allows_shared_code_and_the_own_unit(statement: str, module: str) -> None:
    assert not _violations(statement, f"{TASK_PACKAGE}.{module}")


@pytest.mark.parametrize(
    ("module_path", "statement", "allowed"),
    [
        ("nodes/actions.py", "from ..lift import LiftTask", False),
        ("nodes/__init__.py", "from ..lift import LiftTask", False),
        ("nodes/actions.py", "from ..vision import Camera", True),
        ("nodes/__init__.py", "from ..vision import Camera", True),
        ("__init__.py", "from .lift import LiftTask", True),
    ],
)
def test_isolation_scan_checks_nested_hot_modules(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    module_path: str,
    statement: str,
    allowed: bool,
) -> None:
    import sys

    path = tmp_path / module_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(statement + "\n")
    monkeypatch.setattr(sys.modules[__name__], "TASK", tmp_path)
    monkeypatch.setattr(sys.modules[__name__], "ROOT", tmp_path)
    if allowed:
        test_every_task_module_imports_only_shared_code_and_its_own_program()
    else:
        with pytest.raises(AssertionError, match="shared code imports program 'lift'"):
            test_every_task_module_imports_only_shared_code_and_its_own_program()


def test_registration_scan_checks_nested_hot_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    path = tmp_path / "nodes/actions.py"
    path.parent.mkdir(parents=True)
    path.write_text("@register_program_builder('other')\ndef build(env): pass\n")
    for modules in PROGRAMS.values():
        for module in modules:
            (tmp_path / f"{module}.py").write_text("")
    monkeypatch.setattr(sys.modules[__name__], "TASK", tmp_path)
    with pytest.raises(AssertionError, match="builders outside PROGRAMS.*nodes.actions"):
        test_every_module_that_registers_a_builder_is_a_named_program()
