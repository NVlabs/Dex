"""The hot/cold import contract for hot code push.

Hot zone = ``dextrah.tasks``. Cold code must never import
it — the only crossing is the builder registry, by name, at graph-build
time. This is what makes whole-subtree snapshot reload sound by
construction: nothing outside the subtree can hold a stale binding into
it. These tests are the CI enforcement (AST-based — flags that an edge
exists; nothing here claims to prove absence of dynamic imports at push
time, which is the snapshot design's job).
"""

import ast
from importlib.util import resolve_name
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parent.parent
PKG_ROOT = REPO / "src" / "dextrah"
HOT_PREFIX = "dextrah.tasks"
HOT_DIR = PKG_ROOT / "tasks"

# The sanctioned crossing: the registry's one-time boot import of the
# installed task package (the same path a snapshot load takes).
ALLOWED_COLD_IMPORTERS = {PKG_ROOT / "program" / "registry.py"}


def _module_name(path: Path) -> str:
    rel = path.relative_to(PKG_ROOT.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _imports_of(path: Path, include_relative: bool = True) -> set[str]:
    """Absolute module names imported by the file (relative imports
    resolved against its package location; pass include_relative=False
    to see only level-0 absolute edges)."""
    tree = ast.parse(path.read_text(), filename=str(path))
    mod = _module_name(path)
    pkg_parts = mod.split(".")
    if path.name != "__init__.py":
        pkg_parts = pkg_parts[:-1]
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if node.module:
                    out.add(node.module)
            elif include_relative:
                base = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                out.add(".".join(base + ([node.module] if node.module else [])))
        elif isinstance(node, ast.Call):
            # importlib.import_module("literal") / __import__("literal")
            fn = node.func
            name = (
                fn.attr
                if isinstance(fn, ast.Attribute)
                else fn.id
                if isinstance(fn, ast.Name)
                else ""
            )
            if name in ("import_module", "__import__") and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    out.add(arg.value)
    return out


def _hot_edges(imports: set[str]) -> set[str]:
    return {i for i in imports if i == HOT_PREFIX or i.startswith(HOT_PREFIX + ".")}


def test_cold_never_imports_hot():
    violations = []
    for path in sorted(PKG_ROOT.rglob("*.py")):
        if HOT_DIR in path.parents or path in ALLOWED_COLD_IMPORTERS:
            continue
        edges = _hot_edges(_imports_of(path))
        if edges:
            violations.append(f"{path.relative_to(REPO)} imports {sorted(edges)}")
    assert not violations, (
        "cold code imports the hot task subtree (cross by name through "
        "dextrah.program.registry instead):\n" + "\n".join(violations)
    )


def test_hot_intra_subtree_imports_are_relative():
    """Intra-subtree imports must be relative so a snapshot package
    resolves within itself rather than reaching back to the installed
    tree by absolute name."""
    violations = []
    for path in sorted(HOT_DIR.rglob("*.py")):
        edges = _hot_edges(_imports_of(path, include_relative=False))
        if edges:
            violations.append(f"{path.relative_to(REPO)} imports {sorted(edges)}")
    assert not violations, (
        "hot modules import the subtree by ABSOLUTE name (use relative "
        "imports):\n" + "\n".join(violations)
    )


def test_hot_never_reaches_above_task() -> None:
    """Hot->cold imports must be ABSOLUTE, never parent-relative: a
    snapshot is imported as ``dexhot_<hash>.task``, where ``from ..bases
    import ...`` would resolve to ``dexhot_<hash>.bases`` — which doesn't
    exist. Parent-relative imports within nested hot packages are valid,
    provided their resolved target stays inside the hot subtree."""
    violations = []
    for path in sorted(HOT_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        module = _module_name(path)
        package = module if path.name == "__init__.py" else module.rpartition(".")[0]
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.level:
                continue
            relative = "." * node.level + (node.module or "")
            try:
                target = resolve_name(relative, package)
            except ImportError:
                violations.append(f"{path.relative_to(REPO)}:{node.lineno} invalid {relative}")
                continue
            if not _hot_edges({target}):
                violations.append(f"{path.relative_to(REPO)}:{node.lineno} from {relative}")
    assert not violations, (
        "hot modules reach above the task package with parent-relative "
        "imports (use absolute dextrah.program.<mod> instead):\n" + "\n".join(violations)
    )


@pytest.mark.parametrize(
    ("module_path", "statement", "allowed"),
    [
        ("nodes/actions.py", "from ..observations import packing", True),
        ("nodes/actions.py", "from . import scalar", True),
        ("nodes/__init__.py", "from .. import vision", True),
        ("nodes/actions/relative.py", "from ...observations import packing", True),
        ("lift.py", "from ..program import bases", False),
        ("__init__.py", "from .. import program", False),
        ("nodes/actions.py", "from ...program import bases", False),
        ("nodes/__init__.py", "from ... import program", False),
        ("nodes/actions.py", "from ..... import outside", False),
    ],
)
def test_relative_import_guard_respects_the_hot_subtree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    module_path: str,
    statement: str,
    allowed: bool,
) -> None:
    import sys

    package = tmp_path / "src/dextrah"
    hot = package / "tasks"
    path = hot / module_path
    path.parent.mkdir(parents=True)
    path.write_text(statement + "\n")
    monkeypatch.setattr(sys.modules[__name__], "REPO", tmp_path)
    monkeypatch.setattr(sys.modules[__name__], "PKG_ROOT", package)
    monkeypatch.setattr(sys.modules[__name__], "HOT_DIR", hot)
    if allowed:
        test_hot_never_reaches_above_task()
    else:
        with pytest.raises(AssertionError, match="reach above the task package"):
            test_hot_never_reaches_above_task()


def test_installed_registration_never_downgrades_snapshot():
    """The downgrade guard: after a snapshot (dexhot_*) registration is
    live, re-importing the installed tree (e.g. the boot fallback fired
    by a typo'd lookup) must NOT silently revert the builder — the exact
    silent-staleness class hot code push exists to kill."""
    from dextrah.program import registry

    original = registry.get_registration_info("lift")

    def snapshot_builder(env):
        return "from-snapshot"

    snapshot_builder.__module__ = "dexhot_deadbeef.task.lift"
    try:
        registry.register_program_builder("lift")(snapshot_builder)
        assert registry.get_registration_info("lift").builder is snapshot_builder

        # installed-tree re-registration (what _load_installed_task_package
        # triggers) must be ignored while the snapshot is active
        registry.register_program_builder("lift")(original.builder)
        info = registry.get_registration_info("lift")
        assert info.builder is snapshot_builder
        assert info.module == "dexhot_deadbeef.task.lift"

        # a NEWER snapshot still replaces (push-over-push is the revert path)
        def snapshot_builder_v2(env):
            return "from-snapshot-v2"

        snapshot_builder_v2.__module__ = "dexhot_cafef00d.task.lift"
        registry.register_program_builder("lift")(snapshot_builder_v2)
        assert registry.get_registration_info("lift").builder is snapshot_builder_v2
    finally:
        # restore the installed registration for other tests (allowed:
        # replacing a snapshot with installed is exactly what the guard
        # blocks, so clear via the internal dict as tests own the process)
        registry._REGISTRY["lift"] = original


def test_registry_replace_and_build_time_freshness():
    """A replacement registration (what a snapshot push does) must be
    picked up by the NEXT build — anything caching the callable at
    cfg-import time breaks swap freshness and must fail here."""
    from dextrah.program import registry

    original = registry.get_registration_info("insertion")
    assert original.module == "dextrah.tasks.insertion"

    sentinel = []

    @registry.register_program_builder("insertion")
    def fake_builder(env, spec, obs):  # simulates a dexhot_<hash> re-registration
        sentinel.append(env)
        return "swapped"

    try:
        info = registry.get_registration_info("insertion")
        assert info.builder is fake_builder
        assert info.module == __name__  # provenance: NOT the installed tree

        # the cfg's build path must resolve the REPLACEMENT
        from dextrah.compat.isaaclab_presets import resolve_presets
        from dextrah.envs.kuka_allegro.insertion.fmb.program_env_cfg import (
            DextrahKukaAllegroCspaceFMBProgramEnvCfg,
        )

        cfg = resolve_presets(DextrahKukaAllegroCspaceFMBProgramEnvCfg())
        env = SimpleNamespace(cfg=cfg)
        assert cfg.build_program(env) == "swapped"
        assert sentinel == [env]
    finally:
        registry.register_program_builder("insertion")(original.builder)
    assert registry.get_registration_info("insertion").builder is original.builder


def test_boot_lookup_loads_installed_tree():
    from dextrah.program import registry

    with pytest.raises(KeyError, match="no program builder registered"):
        registry.get_program_builder("no-such-builder")
    # the failed lookup above ran the boot import; the installed names
    # are now present
    names = set(registry.registered_builders())
    assert {"lift", "lift_distill", "insertion"} <= names
