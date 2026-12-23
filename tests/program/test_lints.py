"""AST lints over the program packages.

Scope: the program-env paths — the program package, the typed task-spec
package and the program env cfgs — declared once, as the negated per-file key
in ``pyproject.toml`` that confines ruff's exception rules to them;
``program_scope_roots`` reads it, one list for this battery, the pitfall
battery (``test_pitfall_lints.py``) and the ruff probes
(``test_lint_allowlist_shrinks.py``, which pins its content). Every lint is a
pure function over the modules' ASTs (no import of the linted code, CPU-only);
``run_lints`` applies them all to the scoped files. The checked-in
``lint_allowlist.py`` — rendered by ``render_allowlist`` through ``python -m
tests.program.gen_lint_allowlist``, never hand-edited — names today's
violations so the list can only shrink: a new violation fails
``test_tree_has_no_new_violation`` here, an unused entry fails
``test_lint_allowlist_shrinks.py``.

The reach of a set of calls (``Callables.closure``) follows functions by name
and methods by construction: a bare-name call reaches the free functions so
named, a call on any receiver but ``self`` / ``super()`` every function or
method so named; a call of a module-level class, or a bare-name argument naming
one, constructs it, which puts every method of it and of its bases in reach;
``self.<m>()`` and ``super().<m>()`` reach nothing by name (their methods are in
reach because their class is constructed).

The lints (key ``path:symbol``, symbol = the enclosing qualname):

- ``build_scope`` — ``NodeCfg.make()`` / ``Tick()`` only in the reach of a
  ``with build(...)`` block, followed across the scoped modules (a block class
  constructed inside a family's block is in scope wherever it is defined, and so
  is a class handed by bare name to a function owning a block; never at module
  or class scope); a call to a function that constructs outside its own blocks
  is checked the same way at every call site (a builder owning its block is
  free to call)
- ``env_cfg_read`` — no ``env.cfg`` / ``self.env.cfg`` read in node code
- ``env_side_channel`` — no ``env.<attr>`` load or store in node code beyond
  the env API (``num_envs``, ``device``, ``scene``, ...)
- ``string_lookup`` — no string node / port lookup outside ``contract.py``
- ``cfg_getattr_default`` — no ``getattr(cfg, ..., default)``, ``hasattr(cfg,
  ...)`` or ``cfg.get(...)`` on a cfg or on a field reached from one
  (``cfg.sim``, ``cfg.physics_adr_ranges["mass"]``), directly or through a
  name an ``=`` assignment in the same function binds from one
- ``node_cfg_default`` — no literal default on a ``NodeCfg`` field (a task fact
  belongs in the task, not the node)
- ``cfg_field_reader`` — every env-cfg field a cfg's ``build_program`` or
  ``program_inputs`` reads (itself or through its reach, the cfg followed
  through every name an ``=`` assignment binds from it, a tuple target element
  by element, and through the arguments it is passed as; the cfg's own
  ``self.<m>()`` calls are not followed) is declared on that cfg, a read in a
  reached method of a cfg class on that method's class; a read the
  registered builders or the engine drive (node ``setup_scene`` / ``reset``),
  reached by neither, is declared on some program cfg (key
  ``path:function:field``)
"""

from __future__ import annotations

import ast
import tomllib
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import pytest

from tests.program.lint_allowlist import ALLOWLIST

REPO_ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = "pyproject.toml"


def program_scope_roots(repo_root: Path) -> tuple[str, ...]:
    """The program-env lint scope, read from the one place it is declared: the
    negated ``per-file-ignores`` key in ``pyproject.toml`` that confines ruff's
    exception rules to the program paths (``"!{a,b,...}"``). A ``<dir>/**``
    entry is the directory root ``<dir>`` here; a file or a file glob is kept
    as spelled. Exactly one negated key may exist."""
    config = tomllib.loads((repo_root / PYPROJECT).read_text(encoding="utf-8"))
    ignores = config["tool"]["ruff"]["lint"]["per-file-ignores"]
    negated = [key for key in ignores if key.startswith("!")]
    if len(negated) != 1:
        raise ValueError(
            f"{PYPROJECT}: expected one negated per-file-ignores key (the program "
            f"scope), found {negated}"
        )
    key = negated[0]
    if not (key.startswith("!{") and key.endswith("}")):
        raise ValueError(
            f"{PYPROJECT}: the program scope key must be a negated brace glob "
            f"'!{{a,b}}', got {key!r}"
        )
    return tuple(entry.removesuffix("/**") for entry in key[2:-1].split(","))


SCOPE_ROOTS = program_scope_roots(REPO_ROOT)
PROTOCOL_MODULE = "src/dextrah/envs/program_env_cfg.py"
CONTRACT_MODULE = "src/dextrah/program/contract.py"
MODULE = "<module>"

# The engine node kinds and the program bases over them (bases.py); a class
# whose base chain (by name, within its module) reaches one is node code.
NODE_BASE_NAMES = frozenset(
    {
        "Node",
        "IdempotentStatefulNode",
        "ProgressiveStatefulNode",
        "ComputeNode",
        "PrivilegedNode",
        "IdempotentComputeNode",
        "IdempotentPrivilegedNode",
        "ProgressiveComputeNode",
        "ProgressivePrivilegedNode",
    }
)
NODE_CFG_BASE_NAMES = frozenset({"NodeCfg"})
# What a node may read from the env it is built on; everything else is a side
# channel (a value one node hangs on the env for another to find).
ENV_API = frozenset(
    {
        "num_envs",
        "device",
        "scene",
        "sim",
        "episode_length_buf",
        "max_episode_length",
        "event_manager",
        "profile",
    }
)
# The Isaac Lab DirectRLEnvCfg fields the stack reads on a program cfg; the
# program cfg classes declare everything else themselves.
DIRECT_RL_ENV_CFG_FIELDS = frozenset({"sim", "scene", "decimation", "episode_length_s", "seed"})
# Module-level sets in the protocol module naming the fields written at runtime.
PROTOCOL_WRITE_SETS = ("RUNTIME_FIELDS", "ENV_CONSTRUCTION_WRITES")

READER = "cfg_field_reader"


@dataclass(frozen=True)
class Violation:
    lint: str
    path: str
    symbol: str
    line: int
    message: str

    @property
    def key(self) -> str:
        return f"{self.path}:{self.symbol}"


Lint = Callable[[ast.Module, str], list[Violation]]
Trees = Mapping[str, ast.Module]
CrossModuleLint = Callable[[Trees], list[Violation]]


# ── scope and AST helpers ────────────────────────────────────────────────────


def scoped_files(repo_root: Path, roots: tuple[str, ...] = SCOPE_ROOTS) -> list[str]:
    """Repo-relative posix paths of every scoped ``.py``; a root that matches
    nothing raises (a moved package must move the scope, not empty it)."""
    files: set[str] = set()
    for root in roots:
        matches = list(repo_root.glob(root))
        if not matches:
            raise FileNotFoundError(f"lint scope root {root!r} matches nothing under {repo_root}")
        for match in matches:
            found = match.rglob("*.py") if match.is_dir() else (match,)
            files.update(p.relative_to(repo_root).as_posix() for p in found)
    return sorted(files)


def parse(repo_root: Path, path: str) -> ast.Module:
    return ast.parse((repo_root / path).read_text(encoding="utf-8"), filename=path)


def iter_scoped(tree: ast.Module) -> Iterator[tuple[ast.AST, str, ast.ClassDef | None]]:
    """Yield ``(node, symbol, enclosing_class)`` for every node: ``symbol`` is
    the dotted qualname of the innermost enclosing class or function
    (``<module>`` at module level), ``enclosing_class`` the innermost class."""

    def visit(parent: ast.AST, stack: list[str], cls: ast.ClassDef | None) -> Iterator:
        symbol = ".".join(stack) or MODULE
        for child in ast.iter_child_nodes(parent):
            yield child, symbol, cls
            if isinstance(child, ast.ClassDef):
                yield from visit(child, [*stack, child.name], child)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                yield from visit(child, [*stack, child.name], cls)
            else:
                yield from visit(child, stack, cls)

    yield from visit(tree, [], None)


def _base_name(expr: ast.expr) -> str | None:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    return None


def _called_name(call: ast.Call) -> str | None:
    return _base_name(call.func)


def module_classes(tree: ast.Module) -> dict[str, ast.ClassDef]:
    return {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}


def classes_derived_from(tree: ast.Module, base_names: frozenset[str]) -> set[str]:
    """Module-level classes whose base chain (by name, within the module)
    reaches one of ``base_names``."""
    classes = module_classes(tree)
    derived: set[str] = set()
    changed = True
    while changed:
        changed = False
        for name, cls in classes.items():
            if name in derived:
                continue
            bases = {_base_name(base) for base in cls.bases}
            if bases & (base_names | derived):
                derived.add(name)
                changed = True
    return derived


def _functions(tree: ast.Module) -> list[tuple[str, ast.AST, ast.ClassDef | None]]:
    """``(qualname, def, enclosing class)`` of every function in ``tree``."""
    out = []
    for node, symbol, cls in iter_scoped(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append((node.name if symbol == MODULE else f"{symbol}.{node.name}", node, cls))
    return out


def _direct_children(node: ast.AST) -> Iterator[ast.AST]:
    """Walk ``node`` without descending into nested function or class bodies."""
    for child in ast.iter_child_nodes(node):
        yield child
        if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield from _direct_children(child)


def _direct_calls(node: ast.AST) -> Iterator[ast.Call]:
    return (c for c in _direct_children(node) if isinstance(c, ast.Call))


def _calls_in(node: ast.AST) -> Iterator[ast.Call]:
    return (c for c in ast.walk(node) if isinstance(c, ast.Call))


def _is_self_or_super(expr: ast.expr) -> bool:
    """``self`` or a ``super(...)`` call: a receiver whose methods are in reach
    through its class's construction, never by name."""
    if isinstance(expr, ast.Name):
        return expr.id == "self"
    return (
        isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "super"
    )


Function = tuple[str, str, ast.AST]  # (path, qualname, def)


@dataclass(frozen=True)
class Callables:
    """Functions and module-level classes of a set of modules, by bare name."""

    funcs: dict[str, list[Function]]  # name -> every function and method so named
    free: dict[str, list[Function]]  # name -> the functions not defined in a class body
    classes: dict[str, list[tuple[str, ast.ClassDef]]]  # name -> (path, class)

    @classmethod
    def of(cls, trees: Trees) -> Callables:
        funcs: dict[str, list[Function]] = {}
        free: dict[str, list[Function]] = {}
        classes: dict[str, list[tuple[str, ast.ClassDef]]] = {}
        for path, tree in trees.items():
            for name, node in module_classes(tree).items():
                classes.setdefault(name, []).append((path, node))
            methods = {id(s) for c in ast.walk(tree) if isinstance(c, ast.ClassDef) for s in c.body}
            for qualname, fn, _ in _functions(tree):
                funcs.setdefault(fn.name, []).append((path, qualname, fn))
                if id(fn) not in methods:
                    free.setdefault(fn.name, []).append((path, qualname, fn))
        return cls(funcs, free, classes)

    def class_arguments(self, call: ast.Call) -> list[str]:
        """The bare-name arguments of ``call`` naming a class."""
        return [
            a.id
            for a in (*call.args, *(k.value for k in call.keywords))
            if isinstance(a, ast.Name) and a.id in self.classes
        ]

    def _chain(self, class_name: str) -> list[tuple[str, ast.ClassDef]]:
        """``(path, class)`` of ``class_name`` and, by base name, its bases."""
        found, todo, seen = [], [class_name], set()
        while todo:
            name = todo.pop()
            if name in seen:
                continue
            seen.add(name)
            for path, node in self.classes.get(name, ()):
                found.append((path, node))
                todo.extend(b for b in (_base_name(base) for base in node.bases) if b)
        return found

    def methods(self, class_name: str) -> list[Function]:
        """Every method of ``class_name`` and, by base name, of its bases."""
        return [
            (path, f"{node.name}.{stmt.name}", stmt)
            for path, node in self._chain(class_name)
            for stmt in node.body
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]

    def inits(self, class_name: str) -> list[Function]:
        """The ``__init__``s a call of ``class_name`` runs: its own and, by base
        name, its bases'."""
        return [f for f in self.methods(class_name) if f[2].name == "__init__"]

    def _resolve(self, call: ast.Call) -> tuple[list[Function], list[str]]:
        """``(functions reached by name, classes constructed)`` of one call. A
        call of a class name constructs it, and so does a bare-name argument
        naming one; a call of a bare name reaches the free functions so named, a
        call on any receiver but ``self`` / ``super()`` every function or
        method so named, a call on ``self`` / ``super()`` nothing by name."""
        built = self.class_arguments(call)
        if isinstance(call.func, ast.Attribute) and _is_self_or_super(call.func.value):
            return [], built
        name = _called_name(call)
        if name in self.classes:
            built.append(name)
        by_name = self.free if isinstance(call.func, ast.Name) else self.funcs
        return list(by_name.get(name, ())), built

    def closure(
        self, seeds: Iterator[ast.Call], built: tuple[str, ...] = ()
    ) -> set[tuple[str, str]]:
        """``(path, qualname)`` of every function in reach of the calls ``seeds``
        and the classes ``built``: what each call reaches by name, and every
        method of each class it constructs (and of that class's bases); each
        reached body seeds the next round."""
        reached: set[tuple[str, str]] = set()
        constructed: set[str] = set()
        calls, classes = list(seeds), list(built)
        while calls or classes:
            if classes:
                name = classes.pop()
                if name in constructed:
                    continue
                constructed.add(name)
                found = self.methods(name)
            else:
                found, more = self._resolve(calls.pop())
                classes.extend(more)
            for path, qualname, fn in found:
                if (path, qualname) not in reached:
                    reached.add((path, qualname))
                    calls.extend(_calls_in(fn))
        return reached


def _is_env(expr: ast.expr) -> bool:
    """``env`` or ``self.env``."""
    if isinstance(expr, ast.Name):
        return expr.id == "env"
    return (
        isinstance(expr, ast.Attribute)
        and expr.attr == "env"
        and isinstance(expr.value, ast.Name)
        and expr.value.id == "self"
    )


def _is_env_cfg(expr: ast.expr) -> bool:
    """``env.cfg`` or ``self.env.cfg``."""
    return isinstance(expr, ast.Attribute) and expr.attr == "cfg" and _is_env(expr.value)


def _is_cfg_like(expr: ast.expr) -> bool:
    """A cfg receiver: ``cfg``, ``<x>_cfg``, ``<recv>.cfg``, ``<recv>.<x>_cfg``."""
    name = _base_name(expr)
    return name is not None and (name == "cfg" or name.endswith("_cfg"))


def _str_const(expr: ast.expr) -> str | None:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value
    return None


def _is_str_key(expr: ast.expr) -> bool:
    return _str_const(expr) is not None or isinstance(expr, ast.JoinedStr)


def _attr_probe(call: ast.Call) -> tuple[ast.expr, str | None] | None:
    """``(receiver, attr)`` of a ``getattr(recv, "attr", ...)`` / ``hasattr(recv,
    "attr")`` call, ``None`` for any other call."""
    if (
        isinstance(call.func, ast.Name)
        and call.func.id in ("getattr", "hasattr")
        and len(call.args) >= 2
    ):
        return call.args[0], _str_const(call.args[1])
    return None


def _aggregate(lint: str, path: str, hits: list[tuple[str, int, str]]) -> list[Violation]:
    """One violation per symbol: first line, every detail once, in line order."""
    by_symbol: dict[str, list[tuple[int, str]]] = {}
    for symbol, line, detail in hits:
        by_symbol.setdefault(symbol, []).append((line, detail))
    violations = []
    for symbol, entries in by_symbol.items():
        entries.sort()
        details = list(dict.fromkeys(detail for _, detail in entries))
        violations.append(Violation(lint, path, symbol, entries[0][0], "; ".join(details)))
    return sorted(violations, key=lambda v: (v.line, v.symbol))


# ── the lints ────────────────────────────────────────────────────────────────


def _is_build_call(expr: ast.expr) -> bool:
    return isinstance(expr, ast.Call) and _called_name(expr) == "build"


def _is_build_block(node: ast.AST) -> bool:
    return isinstance(node, ast.With) and any(_is_build_call(i.context_expr) for i in node.items)


def _is_node_construction(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Attribute) and call.func.attr == "make":
        return "make()"
    if _called_name(call) == "Tick":
        return "Tick()"
    return None


def _constructing_names(
    trees: Trees, callables: Callables, in_block: Mapping[str, set[int]]
) -> set[str]:
    """Names whose call constructs outside every build block: a function with a
    construction, or a call to such a name, outside the blocks it contains (a
    class: its ``__init__`` chain), in any scoped module. A function owning a
    block protects what the block runs, so calling it needs no outer block."""
    unprotected = {
        (path, qualname): [c for c in _direct_calls(fn) if id(c) not in in_block[path]]
        for path, tree in trees.items()
        for qualname, fn, _ in _functions(tree)
    }
    constructing = {k for k, calls in unprotected.items() if any(map(_is_node_construction, calls))}
    names: set[str] = set()
    changed = True
    while changed:
        names = {
            name
            for name in (*callables.funcs, *callables.classes)
            if any(
                (p, q) in constructing
                for p, q, _ in [*callables.funcs.get(name, ()), *callables.inits(name)]
            )
        }
        grown = {
            k
            for k, calls in unprotected.items()
            if k not in constructing and any(_called_name(c) in names for c in calls)
        }
        constructing |= grown
        changed = bool(grown)
    return names


def lint_build_scope(trees: Trees) -> list[Violation]:
    """``.make()`` and ``Tick()`` only inside a ``with build(...)`` block or a
    function in its reach across the scoped modules (a class constructed there
    puts its methods and its bases' in scope wherever they are defined — a
    block constructed in a family's block is in scope — and a class handed by
    bare name to a function owning a block is constructed in that block, the
    students' ``_build_student_program(task_type, ...)``); module and class scope
    never. A call to a name that constructs outside its own blocks
    is itself a construction site, so a helper reached from one block is still
    checked at every other call — while a builder that owns its block is free
    to call. A call on ``self`` / ``super()`` is no site by name: what it runs
    is checked where it is defined, and its class where it is constructed, so
    a node whose ``__init__`` calls its base's is not read as building one."""
    callables = Callables.of(trees)
    in_block: dict[str, set[int]] = {path: set() for path in trees}
    seeds: list[ast.Call] = []
    for path, tree in trees.items():
        for node in ast.walk(tree):
            if _is_build_block(node):
                for stmt in node.body:
                    in_block[path].update(id(c) for c in ast.walk(stmt) if isinstance(c, ast.Call))
                    seeds.extend(_calls_in(stmt))
    owners = {
        fn.name
        for tree in trees.values()
        for _, fn, _ in _functions(tree)
        if any(map(_is_build_block, _direct_children(fn)))
    }
    handed = [
        name
        for tree in trees.values()
        for call in _calls_in(tree)
        if _called_name(call) in owners
        for name in callables.class_arguments(call)
    ]
    reached = callables.closure(iter(seeds), tuple(handed))
    constructors = _constructing_names(trees, callables, in_block)
    violations = []
    for path, tree in trees.items():
        hits = []
        for node, symbol, _ in iter_scoped(tree):
            if (
                not isinstance(node, ast.Call)
                or id(node) in in_block[path]
                or (path, symbol) in reached
            ):
                continue
            what = _is_node_construction(node)
            by_name = not (
                isinstance(node.func, ast.Attribute) and _is_self_or_super(node.func.value)
            )
            if what is None and by_name and _called_name(node) in constructors:
                what = f"{_called_name(node)}() (it constructs)"
            if what is not None:
                hits.append((symbol, node.lineno, f"{what} outside every build block"))
        violations.extend(_aggregate("build_scope", path, hits))
    return violations


def lint_env_cfg_read(tree: ast.Module, path: str) -> list[Violation]:
    """Node code reads ``env.cfg`` (the alias assignment ``x = env.cfg`` is the
    read); a node's facts arrive through its own cfg."""
    node_classes = classes_derived_from(tree, NODE_BASE_NAMES)
    hits = []
    for node, symbol, cls in iter_scoped(tree):
        if cls is None or cls.name not in node_classes or symbol == cls.name:
            continue
        if isinstance(node, ast.Attribute) and _is_env_cfg(node):
            hits.append((symbol, node.lineno, f"reads {ast.unparse(node)}"))
    return _aggregate("env_cfg_read", path, hits)


def lint_env_side_channel(tree: ast.Module, path: str) -> list[Violation]:
    """Node code loads or stores ``env.<attr>`` outside the env API."""
    node_classes = classes_derived_from(tree, NODE_BASE_NAMES)
    hits = []
    for node, symbol, cls in iter_scoped(tree):
        if cls is None or cls.name not in node_classes or symbol == cls.name:
            continue
        if isinstance(node, ast.Attribute) and _is_env(node.value):
            if node.attr not in ENV_API and node.attr != "cfg":
                verb = "stores" if isinstance(node.ctx, ast.Store) else "reads"
                hits.append((symbol, node.lineno, f"{verb} {ast.unparse(node)}"))
        elif isinstance(node, ast.Call):
            probe = _attr_probe(node)
            if probe is not None and _is_env(probe[0]) and probe[1] not in ENV_API | {"cfg"}:
                hits.append((symbol, node.lineno, f"probes {ast.unparse(node)}"))
    return _aggregate("env_side_channel", path, hits)


def lint_string_lookup(tree: ast.Module, path: str) -> list[Violation]:
    """A node or port found by string — ``.nodes["x"]``, ``.nodes.get("x")``,
    ``.buffer("x")``, ``.ref("x")``, f-strings included — outside contract.py,
    the one module that owns the names."""
    if path == CONTRACT_MODULE:
        return []
    hits = []
    for node, symbol, _ in iter_scoped(tree):
        if (
            isinstance(node, ast.Subscript)
            and _base_name(node.value) == "nodes"
            and _is_str_key(node.slice)
        ):
            hits.append((symbol, node.lineno, f"string lookup {ast.unparse(node)}"))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args:
            method, recv = node.func.attr, node.func.value
            is_nodes_get = method == "get" and _base_name(recv) == "nodes"
            if (is_nodes_get or method in ("buffer", "ref")) and _is_str_key(node.args[0]):
                hits.append((symbol, node.lineno, f"string lookup {ast.unparse(node)}"))
    return _aggregate("string_lookup", path, hits)


def _is_cfg_rooted(expr: ast.expr, aliases: frozenset[str] = frozenset()) -> bool:
    """A cfg-like receiver, a name in ``aliases``, or a chain of attribute /
    subscript links from one (``cfg.sim``, ``cfg.physics_adr_ranges["mass"]``,
    ``cfg.__dict__["sim"]``): a nested field is still the cfg's. A dunder as the
    receiver itself (``cfg.__dict__.get(...)``) is the object's protocol, not a
    field."""
    if isinstance(expr, ast.Attribute) and expr.attr.startswith("__"):
        return False
    while True:
        if _is_cfg_like(expr) or (isinstance(expr, ast.Name) and expr.id in aliases):
            return True
        if isinstance(expr, (ast.Attribute, ast.Subscript)):
            expr = expr.value
        else:
            return False


def _cfg_rooted_aliases(fn: ast.AST) -> frozenset[str]:
    """Locals of ``fn`` an ``=`` assignment binds (transitively) from a
    cfg-rooted expression, a tuple target element by element: ``x = cfg.f``
    makes ``x.get(k, d)`` the same fallback as ``cfg.f.get(k, d)``."""
    local: set[str] = set()
    changed = True
    while changed:
        changed = False
        for stmt in _direct_children(fn):
            if not isinstance(stmt, ast.Assign):
                continue
            for target, value in (b for t in stmt.targets for b in _bindings(t, stmt.value)):
                if (
                    isinstance(target, ast.Name)
                    and target.id not in local
                    and _is_cfg_rooted(value, frozenset(local))
                ):
                    local.add(target.id)
                    changed = True
    return frozenset(local)


def lint_cfg_getattr_default(tree: ast.Module, path: str) -> list[Violation]:
    """``getattr(cfg, name, default)``, ``hasattr(cfg, name)`` or ``cfg.get(...)``
    on a cfg or on a field reached from one (``cfg.sim``, ``cfg.ranges["x"]``),
    directly or through a local of the enclosing function bound from one: a
    field either exists or the cfg is wrong — never a fallback."""
    aliases: dict[str, frozenset[str]] = {}
    for qualname, fn, _ in _functions(tree):
        aliases[qualname] = aliases.get(qualname, frozenset()) | _cfg_rooted_aliases(fn)
    hits = []
    for node, symbol, _ in iter_scoped(tree):
        if not isinstance(node, ast.Call):
            continue
        local = aliases.get(symbol, frozenset())
        probe = _attr_probe(node)
        if probe is not None and _is_cfg_rooted(probe[0], local):
            is_getattr = isinstance(node.func, ast.Name) and node.func.id == "getattr"
            if not is_getattr or len(node.args) >= 3:
                hits.append((symbol, node.lineno, f"fallback {ast.unparse(node)}"))
        elif (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and _is_cfg_rooted(node.func.value, local)
        ):
            hits.append((symbol, node.lineno, f"fallback {ast.unparse(node)}"))
    return _aggregate("cfg_getattr_default", path, hits)


def _is_literal_default(expr: ast.expr) -> bool:
    """An int, float or str literal (negatives included) or a non-empty
    tuple/list of them — the shape of a task fact baked into a node."""
    if isinstance(expr, ast.Constant):
        return isinstance(expr.value, (int, float, str)) and not isinstance(expr.value, bool)
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub):
        return _is_literal_default(expr.operand)
    if isinstance(expr, (ast.Tuple, ast.List)):
        return bool(expr.elts) and all(_is_literal_default(e) for e in expr.elts)
    return False


def lint_node_cfg_default(tree: ast.Module, path: str) -> list[Violation]:
    """A ``NodeCfg`` field with a literal default (``None``, booleans, calls and
    ``class_type`` are switches and wiring, not facts)."""
    hits = []
    for name in classes_derived_from(tree, NODE_CFG_BASE_NAMES):
        for stmt in module_classes(tree)[name].body:
            if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                targets = [stmt.target]
            elif isinstance(stmt, ast.Assign):
                targets = stmt.targets
            else:
                continue
            for target in targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id != "class_type"
                    and _is_literal_default(stmt.value)
                ):
                    hits.append(
                        (f"{name}.{target.id}", stmt.lineno, f"default {ast.unparse(stmt.value)}")
                    )
    return _aggregate("node_cfg_default", path, hits)


# the per-module lints; the cross-module passes (build_scope, the reader) register
# below cfg_field_reader
LINTS: dict[str, Lint] = {
    "env_cfg_read": lint_env_cfg_read,
    "env_side_channel": lint_env_side_channel,
    "string_lookup": lint_string_lookup,
    "cfg_getattr_default": lint_cfg_getattr_default,
    "node_cfg_default": lint_node_cfg_default,
}


# ── the cfg-field-reader test ────────────────────────────────────────────────


def _class_body_names(cls: ast.ClassDef) -> set[str]:
    names: set[str] = set()
    for stmt in cls.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            names.add(stmt.target.id)
        elif isinstance(stmt, ast.Assign):
            names.update(t.id for t in stmt.targets if isinstance(t, ast.Name))
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(stmt.name)
    return names


def protocol_write_sets(tree: ast.Module) -> frozenset[str]:
    """The string members of the protocol module's runtime-write sets."""
    found: dict[str, set[str]] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id in PROTOCOL_WRITE_SETS:
                    found[target.id] = {
                        s for s in (_str_const(n) for n in ast.walk(stmt.value)) if s is not None
                    }
    missing = [name for name in PROTOCOL_WRITE_SETS if name not in found]
    if missing:
        raise ValueError(f"{PROTOCOL_MODULE} defines no module-level {', '.join(missing)}")
    return frozenset().union(*found.values())


BUILDER_METHODS = ("build_program", "program_inputs")


def _builder_methods(cls: ast.ClassDef) -> list[ast.FunctionDef]:
    """The builder methods ``cls``'s own body defines."""
    return [s for s in cls.body if isinstance(s, ast.FunctionDef) and s.name in BUILDER_METHODS]


def _chain_body_names(cls: ast.ClassDef, callables: Callables) -> set[str]:
    """Class-body names of ``cls`` and of its bases, by name across the modules."""
    names, todo, seen = set(), [cls.name], set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        for _, node in callables.classes.get(name, ()):
            names |= _class_body_names(node)
            todo.extend(b for b in (_base_name(base) for base in node.bases) if b)
    return names


Functions = list[tuple[str, ast.AST, ast.ClassDef | None]]
CfgParams = Mapping[str, frozenset[str]]  # function qualname -> parameters carrying the env cfg


def _is_cfg(expr: ast.expr, local: set[str], attrs: set[str], own: bool) -> bool:
    """``env.cfg``, a local alias of it (``local``: names bound from it or
    parameters receiving it), ``self.<attr>`` for ``attr`` in ``attrs``, or
    ``self`` itself when ``own`` (a cfg class's own method)."""
    if _is_env_cfg(expr):
        return True
    if isinstance(expr, ast.Name):
        return expr.id in local or (own and expr.id == "self")
    return (
        isinstance(expr, ast.Attribute)
        and expr.attr in attrs
        and isinstance(expr.value, ast.Name)
        and expr.value.id == "self"
    )


def _bindings(target: ast.expr, value: ast.expr) -> Iterator[tuple[ast.expr, ast.expr]]:
    """``(target, value)`` pairs one assignment target binds: a tuple or list
    target against a tuple or list value of its length, element by element
    (``cfg, rig = env.cfg, cell.tactile`` binds ``cfg`` to ``env.cfg`` alone);
    any other target, or one against a starred value whose positions are
    unknown, against the whole value."""
    if (
        isinstance(target, (ast.Tuple, ast.List))
        and isinstance(value, (ast.Tuple, ast.List))
        and len(target.elts) == len(value.elts)
        and not any(isinstance(e, ast.Starred) for e in value.elts)
    ):
        for element, element_value in zip(target.elts, value.elts, strict=True):
            yield from _bindings(element, element_value)
    else:
        yield target, value


def _cfg_aliases(fn: ast.AST, attrs: set[str], own: bool, params: frozenset[str]) -> set[str]:
    """Locals of ``fn`` holding the env cfg: ``params`` and every name an ``=``
    assignment binds (transitively) from a cfg, a tuple target element by
    element (only the element bound from a cfg is one); ``self.<attr>``
    bindings are added to ``attrs`` in place."""
    local: set[str] = set(params)
    changed = True
    while changed:
        changed = False
        for stmt in _direct_children(fn):
            if not isinstance(stmt, ast.Assign):
                continue
            for target, value in (b for t in stmt.targets for b in _bindings(t, stmt.value)):
                if not _is_cfg(value, local, attrs, own):
                    continue
                if isinstance(target, ast.Name) and target.id not in local:
                    local.add(target.id)
                    changed = True
                elif (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"
                    and target.attr not in attrs
                ):
                    attrs.add(target.attr)
                    changed = True
    return local


def _class_cfg_attrs(
    functions: Functions, self_is_cfg: frozenset[str], cfg_params: CfgParams
) -> dict[str, set[str]]:
    """Per class, the ``self.<attr>`` names any of its methods bound from a cfg
    (a method may alias an attribute another method bound)."""
    class_attrs: dict[str, set[str]] = {}
    changed = True
    while changed:
        changed = False
        for qualname, fn, cls in functions:
            if cls is None:
                continue
            attrs = class_attrs.setdefault(cls.name, set())
            before = len(attrs)
            _cfg_aliases(fn, attrs, qualname in self_is_cfg, cfg_params.get(qualname, frozenset()))
            changed |= len(attrs) != before
    return class_attrs


def _parameters_at(fn: ast.AST, positions: list[int], keywords: list[str]) -> set[str]:
    """The parameters of ``fn`` a call binds at ``positions`` and ``keywords``;
    a leading ``self`` / ``cls`` is the receiver, not a positional."""
    positional = [a.arg for a in (*fn.args.posonlyargs, *fn.args.args)]
    if positional and positional[0] in ("self", "cls"):
        positional = positional[1:]
    named = {a.arg for a in (*fn.args.args, *fn.args.kwonlyargs)}
    return {positional[i] for i in positions if i < len(positional)} | (set(keywords) & named)


def cfg_parameters(
    trees: Trees, callables: Callables, self_is_cfg: frozenset[tuple[str, str]]
) -> dict[tuple[str, str], frozenset[str]]:
    """``(path, qualname) -> parameters`` receiving the env cfg: the fixed point
    over every call whose argument is a cfg (``env.cfg``, an alias, a cfg
    method's ``self`` or a parameter already known to carry it), mapped by
    position and keyword onto every same-named callee (a class: its
    ``__init__`` chain) — ``build_program(self, ...)`` passing ``self`` to
    ``assemble_runtime_cfg(cfg, ...)`` makes that ``cfg`` the env cfg."""
    params: dict[tuple[str, str], set[str]] = {}
    changed = True
    while changed:
        changed = False
        for path, tree in trees.items():
            functions = _functions(tree)
            own_here = frozenset(q for p, q in self_is_cfg if p == path)
            params_here = {q: frozenset(params.get((path, q), ())) for q, _, _ in functions}
            class_attrs = _class_cfg_attrs(functions, own_here, params_here)
            for qualname, fn, cls in functions:
                own = qualname in own_here
                attrs = class_attrs.get(cls.name, set()) if cls is not None else set()
                local = _cfg_aliases(fn, set(attrs), own, params_here[qualname])
                for call in _direct_calls(fn):
                    positions = [
                        i for i, a in enumerate(call.args) if _is_cfg(a, local, attrs, own)
                    ]
                    keywords = [
                        k.arg
                        for k in call.keywords
                        if k.arg is not None and _is_cfg(k.value, local, attrs, own)
                    ]
                    if not positions and not keywords:
                        continue
                    name = _called_name(call)
                    for cpath, cqual, cfn in [
                        *callables.funcs.get(name, ()),
                        *callables.inits(name),
                    ]:
                        names = _parameters_at(cfn, positions, keywords)
                        held = params.setdefault((cpath, cqual), set())
                        if not names <= held:
                            held |= names
                            changed = True
    return {key: frozenset(names) for key, names in params.items()}


def env_cfg_reads(
    tree: ast.Module,
    self_is_cfg: frozenset[str] = frozenset(),
    cfg_params: CfgParams = MappingProxyType({}),
) -> list[tuple[str, int, str]]:
    """``(function qualname, line, field)`` for every env-cfg field use:
    ``env.cfg.x``, ``self.env.cfg.x``, ``<alias>.x`` for an alias bound from
    ``env.cfg`` in the function (a tuple target's element bound from it
    included), ``<param>.x`` for a parameter ``cfg_params`` names as
    receiving the cfg, ``self.<attr>.x`` for an attribute a method of
    the class bound from it (and a local rebound from that attribute),
    ``getattr(<any of those>, "x", ...)``, and ``self.x`` inside the functions
    named in ``self_is_cfg`` (a cfg class's own methods)."""
    functions = _functions(tree)
    class_attrs = _class_cfg_attrs(functions, self_is_cfg, cfg_params)
    reads = []
    for qualname, fn, cls in functions:
        own = qualname in self_is_cfg
        attrs = class_attrs.get(cls.name, set()) if cls is not None else set()
        local = _cfg_aliases(fn, set(attrs), own, cfg_params.get(qualname, frozenset()))
        for node in _direct_children(fn):
            if isinstance(node, ast.Attribute) and _is_cfg(node.value, local, attrs, own):
                reads.append((qualname, node.lineno, node.attr))
            elif isinstance(node, ast.Call):
                probe = _attr_probe(node)
                if (
                    probe is not None
                    and probe[1] is not None
                    and _is_cfg(probe[0], local, attrs, own)
                ):
                    reads.append((qualname, node.lineno, probe[1]))
    return reads


def cfg_field_reader(trees: Trees) -> list[Violation]:
    """Every cfg class defining a builder method (``build_program``, or
    ``program_inputs``, the keyword arguments the protocol's one
    ``build_program`` hands the registered builder) owns the reads of the
    functions in those methods' reach (themselves included, ``self`` being the
    cfg there). The cfg is followed through every name an ``=`` assignment
    binds from it, a tuple target element by element (``cfg, rig = env.cfg,
    cell.tactile`` binds ``cfg`` alone), and through the arguments it is passed
    as. The declared limit: the cfg's own ``self.<m>()`` calls reach nothing
    (the env constructs the cfg outside the scope), so a field read inside such
    a method is not checked; nor is the builder the registry resolves by
    ``PROGRAM`` reached (a name, not a call).
    Each owned read must be a name its class chain, the protocol's
    runtime-write sets or DirectRLEnvCfg declares; a read inside a reached
    method of a cfg class is checked against that class's chain alone, since
    the method runs only on its own class's instances (``assemble_runtime_cfg``'s
    ``cfg.derive_task_cfg()`` reaches every override by name from the
    protocol's builder). A read reached by no builder
    method (the registered builders, engine-driven node code) must be declared
    by some program cfg: one defining a builder method or assigning
    ``PROGRAM``."""
    if PROTOCOL_MODULE not in trees:
        raise ValueError(f"{PROTOCOL_MODULE} is not among the scoped modules")
    callables = Callables.of(trees)
    common = DIRECT_RL_ENV_CFG_FIELDS | protocol_write_sets(trees[PROTOCOL_MODULE])
    # a program cfg is found by what it defines, wherever it lives (a task's
    # program_env_cfg.py or a family base such as insertion_base.py)
    roots = [
        (path, cls)
        for path, tree in trees.items()
        for cls in module_classes(tree).values()
        if _builder_methods(cls) or "PROGRAM" in _class_body_names(cls)
    ]
    if not any(_builder_methods(cls) for _, cls in roots):
        raise ValueError(f"no scoped cfg class defines {' or '.join(BUILDER_METHODS)}")
    declared = {cls.name: common | _chain_body_names(cls, callables) for _, cls in roots}
    reached: dict[str, set[tuple[str, str]]] = {}
    for path, cls in roots:
        builders = _builder_methods(cls)
        reached[cls.name] = callables.closure(c for b in builders for c in _calls_in(b)) | {
            (path, f"{cls.name}.{b.name}") for b in builders
        }
    union = frozenset().union(*declared.values())
    # a reached method of a cfg class -> that class: it runs only on its own
    # class's instances, whichever builder dispatched to it by name
    home = {
        (p, q): c.name
        for owner in reached.values()
        for p, q in owner
        for _, c in roots
        if q.startswith(c.name + ".")
    }
    own_all = frozenset(home)
    params = cfg_parameters(trees, callables, own_all)

    violations = []
    for path, tree in trees.items():
        own = frozenset(q for p, q in own_all if p == path)
        params_here = {q: names for (p, q), names in params.items() if p == path}
        hits = []
        for qualname, line, field in env_cfg_reads(tree, own, params_here):
            cls = home.get((path, qualname))
            owners = [name for name, fns in reached.items() if (path, qualname) in fns]
            if cls is not None:
                lacking = [] if field in declared[cls] else [cls]
            elif owners:
                lacking = [name for name in owners if field not in declared[name]]
            else:
                lacking = [] if field in union else ["every program cfg"]
            if lacking:
                hits.append(
                    (
                        f"{qualname}:{field}",
                        line,
                        f"cfg field {field!r} undeclared by {', '.join(sorted(lacking))}",
                    )
                )
        violations.extend(_aggregate(READER, path, hits))
    return violations


# ── the run and the allowlist ────────────────────────────────────────────────

CROSS_MODULE_LINTS: dict[str, CrossModuleLint] = {
    "build_scope": lint_build_scope,
    READER: cfg_field_reader,
}
ALL_LINTS = (*LINTS, *CROSS_MODULE_LINTS)


def run_lints(repo_root: Path) -> dict[str, list[Violation]]:
    trees = {path: parse(repo_root, path) for path in scoped_files(repo_root)}
    results: dict[str, list[Violation]] = {name: [] for name in ALL_LINTS}
    for path, tree in trees.items():
        for name, lint in LINTS.items():
            results[name].extend(lint(tree, path))
    for name, lint in CROSS_MODULE_LINTS.items():
        results[name] = lint(trees)
    return results


ALLOWLIST_HEADER = """\
# generated by `python -m tests.program.gen_lint_allowlist`; do not edit.
#
# Program-package lint exemptions: today's violations of
# tests/program/test_lints.py, one `path:symbol` per line. The list only
# shrinks — a new violation fails test_lints.py, an unused entry fails
# test_lint_allowlist_shrinks.py; regenerate at every rebase.
"""


def render_allowlist(results: Mapping[str, list[Violation]]) -> str:
    """The one writer of ``lint_allowlist.py``: sorted lints, sorted unique keys."""
    lines = [ALLOWLIST_HEADER, "ALLOWLIST: dict[str, tuple[str, ...]] = {"]
    for lint in sorted(results):
        keys = sorted({v.key for v in results[lint]})
        if not keys:
            lines.append(f'    "{lint}": (),')
            continue
        lines.append(f'    "{lint}": (')
        lines.extend(f'        "{key}",' for key in keys)
        lines.append("    ),")
    lines.append("}")
    return "\n".join(lines) + "\n"


# ── tests ────────────────────────────────────────────────────────────────────

FIXTURE = "src/dextrah/program/fixture.py"

# lint -> (violating source, expected symbols, clean source)
FIXTURES: dict[str, tuple[str, set[str], str]] = {
    "build_scope": (
        """
from dex_tensors.engine import Tick

TICK = Tick()


class Holder:
    node = FooNodeCfg().make()


def helper(env):
    return FooNodeCfg().make(env)


def make_node():
    return FooNodeCfg().make()


def _stage(task):
    task.node = make_node()


class Rig:
    def assemble(self):
        _stage(self)


def build_program(env):
    with build("lift", profile=env.profile) as g:
        _stage(g)
    make_node()
    return g.program()
""",
        {MODULE, "Holder", "helper", "Rig.assemble", "build_program"},
        """
from dex_tensors.engine import Tick, build


def _wire(task):
    task.tick = Tick()
    task.foo = FooNodeCfg().make()


def make_node():
    return FooNodeCfg().make()


class Task:
    def __init__(self, env):
        _wire(self)
        self.bar = FooNodeCfg().make(env)
        self.node = make_node()


class DistillTask(Task):
    def __init__(self, env):
        super().__init__(env)
        self.baz = BazNodeCfg().make()


def build_program(env):
    with engine.build("lift", profile=env.profile) as g:
        task = DistillTask(env)
        direct = QuxNodeCfg().make()
        extra = make_node()
    return g.program()


PROGRAM = build_program(None)  # a builder owning its block needs no outer one
""",
    ),
    "env_cfg_read": (
        """
class ANode(IdempotentPrivilegedNode):
    def __init__(self, cfg, env):
        self.env = env

    def setup(self, env):
        env_cfg = env.cfg
        self._x = env_cfg.x_center

    def reset(self, env_ids=None):
        self._y = self.env.cfg.y_center
""",
        {"ANode.setup", "ANode.reset"},
        """
class ANode(IdempotentPrivilegedNode):
    def __init__(self, cfg, env):
        self._x = cfg.x_center
        self._n = env.num_envs


class Task:
    def __init__(self, env):
        cfg = env.cfg
        self._tol = cfg.goal_tolerance
""",
    ),
    "env_side_channel": (
        """
class ANode(IdempotentPrivilegedNode):
    def setup(self, env):
        env.robot = self._robot

    def reset(self, env_ids=None):
        paths = self.env._object_prim_paths
        if hasattr(self.env, "_board_prim_paths"):
            pass
""",
        {"ANode.setup", "ANode.reset"},
        """
class ANode(IdempotentPrivilegedNode):
    def __init__(self, cfg, env):
        self.env = env
        n = env.num_envs
        d = env.device

    def setup(self, env):
        env.scene.articulations["robot"] = self._robot

    def reset(self, env_ids=None):
        self.env.event_manager.apply(mode="reset", env_ids=env_ids)


class Task:
    def __init__(self, env):
        env.robot = None
""",
    ),
    "string_lookup": (
        """
def find(program, g, name):
    stepper = program.graph.nodes["adr_stepper"]
    level = program.buffer("adr_stepper/adr_level")
    adr = program.graph.nodes.get("adr")
    return g.ref(f"{name}/out")
""",
        {"find"},
        """
def find(program, g, key):
    stepper = program.graph.nodes[NODE.ADR_STEPPER]
    level = program.buffer(buffer_key(NODE.ADR_STEPPER, "adr_level"))
    adr = program.graph.nodes.get(NODE.ADR)
    process = Process("policy", inputs={"q": g.ref(key)})
    return g.buffer(key)
""",
    ),
    "cfg_getattr_default": (
        """
def read(cfg):
    a = getattr(cfg, "deploy_build", None)
    b = hasattr(cfg, "camera_cfg")


class ANode(ComputeNode):
    def __init__(self, cfg, env):
        c = cfg.get("x", 1)
        d = getattr(env.cfg, "y", 0)
        e = getattr(self._env_cfg, "z", 0)


def nested(cfg, env):
    f = cfg.physics_adr_ranges.get("object_scale_mass", {})
    g = getattr(cfg.sim, "dt", None)
    h = hasattr(env.cfg.scene, "num_envs")
    i = cfg.adr_custom_cfg_dict["mass"].get("lo", 0.0)
    j = getattr(cfg.__dict__["sim"], "dt", None)  # a field, reached through the namespace
    k = getattr(cfg.__class__.sim, "dt", None)


def aliased(cfg):
    ranges = cfg.physics_adr_ranges
    l = ranges.get("mass", {})


def aliased_element(cfg, params):
    count, sim = params, cfg.sim
    m = getattr(sim, "dt", None)


def aliased_twice(cfg):
    table = cfg.adr_custom_cfg_dict
    gravity = table["gravity"]
    n = gravity.get("z_component", ())
""",
        {"read", "ANode.__init__", "nested", "aliased", "aliased_element", "aliased_twice"},
        """
def read(cfg, params):
    a = cfg.deploy_build
    b = params.get("x", 1)
    c = params[cfg.key].get("lo", 0.0)
    d = cfg.__dict__.get("_derived", False)  # the object's namespace, not a field


class ANode(ComputeNode):
    def __init__(self, cfg, env):
        e = getattr(self, cfg.attr_name)
        f = hasattr(env_ids, "shape")
        g = getattr(cfg.sim, "dt")


def unaliased(cfg, params):
    count, sim = params, cfg.sim
    h = count.get("n", 0)  # bound from params, not from the cfg
    namespace = cfg.__dict__
    i = namespace.get("_derived", False)
    j = cfg.physics_adr_ranges.get


def outer(cfg):
    ranges = cfg.physics_adr_ranges

    def inner(ranges):  # its own local, not the enclosing alias
        return ranges.get("mass", {})

    return ranges["mass"]
""",
    ),
    "node_cfg_default": (
        """
class ANodeCfg(NodeCfg):
    class_type = ANode
    dist_threshold: float = 0.3
    trigger_every: int = 60
    reduce: str = "max"
    goal: tuple[float, float, float] = (-0.5, 0.0, 0.75)
    plain = 5


class BNodeCfg(ANodeCfg):
    weight: float = 1.0
""",
        {
            "ANodeCfg.dist_threshold",
            "ANodeCfg.trigger_every",
            "ANodeCfg.reduce",
            "ANodeCfg.goal",
            "ANodeCfg.plain",
            "BNodeCfg.weight",
        },
        """
class ANodeCfg(NodeCfg):
    class_type = ANode
    goal_tolerance: float | None = None  # required
    truncate: bool = False
    paths: tuple[str, ...] = ()
    fn: Callable = torch.relu
    terms: dict = field(default_factory=dict)


class NotACfg:
    x: int = 3
""",
    ),
}

# The reader's fixture tree: a protocol module (with the runtime assembler
# build_program passes the cfg to, which passes it on by keyword), a cfg
# module with two task cfgs on separate chains, and the program module their
# builders reach.
READER_MODULE = "src/dextrah/program/fixture_lift.py"
READER_CFG_MODULE = "src/dextrah/envs/fixture/lift/program_env_cfg.py"
READER_PROTOCOL_SOURCE = """
RUNTIME_FIELDS = frozenset({"events", "deploy_build", "adr_cfg_dict"})
ENV_CONSTRUCTION_WRITES = frozenset({"seed", "action_space"})


class CurriculumCfg:
    enable_adr: bool = True
    num_adr_increments: int = MISSING
    starting_adr_increments: int = 0
    start_at_max_adr: bool = False
    physics_adr_ranges = MISSING


class ProgramEnvCfg(DirectRLEnvCfg, CurriculumCfg):
    profile_cfg = MISSING

    def build_program(self, env, deploy=None):
        raise NotImplementedError
"""
READER_ASSEMBLER_SOURCE = """
def assemble_runtime_cfg(cfg, deploy=None):
    resolve_adr_start(None, settings=cfg)
    cfg.adr_cfg_dict = dict(num_increments=cfg.num_adr_increments, **cfg.{assemble_read})
    if deploy is not None:
        cfg.deploy_build = deploy.build


def resolve_adr_start(ckpt_start, *, settings):
    if settings.{resolve_read}:
        settings.starting_adr_increments = settings.num_adr_increments
    return settings.starting_adr_increments
"""
READER_CFG_SOURCE = """
from dextrah.envs.program_env_cfg import ProgramEnvCfg


class FixtureBaseCfg(ProgramEnvCfg):
    goal_tolerance: float = 0.1
    camera_cfg = None
    {extra}


class FixtureCfg(FixtureBaseCfg):
    use_mesh_objects: bool = True

    def build_program(self, env, deploy=None):
        assemble_runtime_cfg(self, deploy)
        self.sim.render_interval = 2
        return build_fixture_program(env, self.{self_read})


class OtherCfg(ProgramEnvCfg):
    goal_tolerance: float = 0.2
    success_for_adr: float = 0.4
    flip_reward: float = 1.0
    renderer_cfg = MISSING

    def build_program(self, env, deploy=None):
        return build_fixture_program(env, None)
"""
READER_PROGRAM_SOURCE = """
class Task:
    def __init__(self, env):
        cfg = env.cfg
        profile = env.profile
        self._tol = cfg.goal_tolerance
        self._n = cfg.scene.num_envs
        self._cam = env.cfg.camera_cfg
        self._mode = profile.cfg.action_mode
        self._flip = cfg.flip_reward


class DistillTask(Task):
    def __init__(self, env):
        super().__init__(env)
        self._mesh = env.cfg.use_mesh_objects


class ANode(IdempotentPrivilegedNode):
    def __init__(self, cfg, env):
        self.env = env
        self._own = cfg.own_field

    def setup(self, env):
        env_cfg = env.cfg
        self._env_cfg = env_cfg
        self._adr = env_cfg.num_adr_increments

    def reset(self, env_ids=None):
        env_cfg = self._env_cfg
        if env_cfg.enable_adr and self._env_cfg.success_for_adr:
            renderer = self.env.cfg.renderer_cfg.renderer_type
        self._unknown = self.env.cfg.nobody_declares_this


def build_fixture_program(env, extra):
    cfg = env.cfg
    with build("fixture", profile=env.profile) as g:
        task = Task(env)
    return getattr(cfg, "deploy_build", None), cfg.events
"""


def _reader_trees(
    extra: str = "",
    self_read: str = "goal_tolerance",
    assemble_read: str = "physics_adr_ranges",
    resolve_read: str = "start_at_max_adr",
) -> dict[str, ast.Module]:
    assembler = READER_ASSEMBLER_SOURCE.format(
        assemble_read=assemble_read, resolve_read=resolve_read
    )
    return {
        PROTOCOL_MODULE: ast.parse(READER_PROTOCOL_SOURCE + assembler),
        READER_CFG_MODULE: ast.parse(READER_CFG_SOURCE.format(extra=extra, self_read=self_read)),
        READER_MODULE: ast.parse(READER_PROGRAM_SOURCE),
    }


READER_CLEAN_EXTRA = "flip_reward: float = 0.5\n    nobody_declares_this = 1"


@pytest.fixture(scope="module")
def tree_results() -> dict[str, list[Violation]]:
    return run_lints(REPO_ROOT)


def _lint_source(lint: str, source: str, path: str = FIXTURE) -> list[Violation]:
    tree = ast.parse(source)
    return LINTS[lint](tree, path) if lint in LINTS else CROSS_MODULE_LINTS[lint]({path: tree})


@pytest.mark.parametrize("lint", sorted(FIXTURES))
def test_fixture_pair(lint: str) -> None:
    violating, expected, clean = FIXTURES[lint]
    found = _lint_source(lint, violating)
    assert {v.symbol for v in found} == expected, [(v.symbol, v.message) for v in found]
    assert all(v.lint == lint and v.key == f"{FIXTURE}:{v.symbol}" for v in found)
    assert _lint_source(lint, clean) == []


BLOCK_MODULE = "src/dextrah/tasks/block_fixture_block.py"
FAMILY_MODULE = "src/dextrah/tasks/family_fixture.py"
BLOCK_SOURCE = """
class Block:
    def __init__(self, env):
        self.node = FooNodeCfg().make(env)
"""
FAMILY_SOURCE = """
from ..blocks.fixture_block import Block


def build_program(env):
    with engine.build("lift", profile=env.profile) as g:
        block = Block(env)
    return g.program()
"""


def test_build_scope_follows_a_block_into_the_family_block() -> None:
    # a block constructs in its __init__ and owns no build block: alone it is a
    # violation; constructed inside another module's build block it is in scope
    block = ast.parse(BLOCK_SOURCE)
    assert {v.key for v in lint_build_scope({BLOCK_MODULE: block})} == {
        f"{BLOCK_MODULE}:Block.__init__"
    }
    assert lint_build_scope({BLOCK_MODULE: block, FAMILY_MODULE: ast.parse(FAMILY_SOURCE)}) == []
    # a call of the block outside every build block is still a construction site
    stray = ast.parse(FAMILY_SOURCE + "\nSTRAY = Block(None)\n")
    found = lint_build_scope({BLOCK_MODULE: block, FAMILY_MODULE: stray})
    assert {(v.key, v.message) for v in found} == {
        (f"{FAMILY_MODULE}:{MODULE}", "Block() (it constructs) outside every build block"),
    }


HANDED_SOURCE = """
class Task:
    def __init__(self, env):
        self.node = FooNodeCfg().make(env)

    def channels(self, env):
        return ()


class StudentTask(Task):
    def channels(self, env):
        return (*super().channels(env), BarNodeCfg().make(env))


class Stray:
    def __init__(self, env):
        self.node = FooNodeCfg().make(env)


def build_student(task_type, env):
    with engine.build("student", profile=env.profile) as g:
        task = task_type(env)
    return g.program()


def build_vision_student(env):
    return build_student(StudentTask, env)
"""


def test_build_scope_builds_a_class_handed_to_a_block_owner_in_its_block() -> None:
    # the students' _build_student_program: a class passed by bare name to a function
    # owning a build block is constructed in that block — every method of it
    # and of its bases is in scope; a class no block constructs is not
    found = lint_build_scope({FAMILY_MODULE: ast.parse(HANDED_SOURCE)})
    assert {v.key for v in found} == {f"{FAMILY_MODULE}:Stray.__init__"}


SUPER_SOURCE = """
class SourceNode:
    def __init__(self, cfg, env):
        self.env = env


class ClutterSourceNode(SourceNode):
    def __init__(self, cfg, env, object_source):
        super().__init__(cfg, env)
        self.object_source = object_source


class StrayTask(Task):
    def __init__(self, env):
        super().__init__(env)


STRAY = StrayTask(None)
"""


def test_build_scope_reads_a_call_on_super_through_its_class() -> None:
    # Task.__init__ constructs, so ``__init__`` is a constructing name. A node's
    # super().__init__() builds no node; a task's does, and is caught where the
    # task is constructed outside a block
    found = lint_build_scope({FAMILY_MODULE: ast.parse(HANDED_SOURCE + SUPER_SOURCE)})
    assert {(v.key, v.message) for v in found} == {
        (f"{FAMILY_MODULE}:Stray.__init__", "make() outside every build block"),
        (f"{FAMILY_MODULE}:{MODULE}", "StrayTask() (it constructs) outside every build block"),
    }


def test_string_lookup_exempts_contract_module() -> None:
    violating = FIXTURES["string_lookup"][0]
    assert lint_string_lookup(ast.parse(violating), CONTRACT_MODULE) == []
    assert lint_string_lookup(ast.parse(violating), FIXTURE)


def test_cfg_field_reader_fixture_pair() -> None:
    # FixtureCfg's build_program reads an undeclared field itself and reaches
    # Task.__init__, which reads flip_reward — declared by OtherCfg only.
    found = cfg_field_reader(_reader_trees(self_read="undeclared_thing"))
    assert {(v.key, v.message) for v in found} == {
        (
            f"{READER_CFG_MODULE}:FixtureCfg.build_program:undeclared_thing",
            "cfg field 'undeclared_thing' undeclared by FixtureCfg",
        ),
        (
            f"{READER_MODULE}:Task.__init__:flip_reward",
            "cfg field 'flip_reward' undeclared by FixtureCfg",
        ),
        (
            f"{READER_MODULE}:Task.__init__:camera_cfg",
            "cfg field 'camera_cfg' undeclared by OtherCfg",
        ),
        (
            f"{READER_MODULE}:ANode.reset:nobody_declares_this",
            "cfg field 'nobody_declares_this' undeclared by every program cfg",
        ),
    }
    clean = _reader_trees(extra=READER_CLEAN_EXTRA)
    assert {v.symbol for v in cfg_field_reader(clean)} == {"Task.__init__:camera_cfg"}


def test_cfg_field_reader_reach_is_per_cfg() -> None:
    # DistillTask.__init__ is reached by no build_program: its use_mesh_objects
    # read is checked against the union (FixtureCfg declares it), the engine-
    # driven ANode reads likewise (renderer_cfg from OtherCfg, the rest from
    # the protocol chain).
    found = cfg_field_reader(_reader_trees(extra=READER_CLEAN_EXTRA))
    assert [v.symbol for v in found] == ["Task.__init__:camera_cfg"]
    assert found[0].path == READER_MODULE and found[0].line == 8


# The protocol's shape: a cfg names its PROGRAM and hands the builder its
# program_inputs(); a cfg naming a PROGRAM alone still declares for the union.
INPUTS_CFG_MODULE = "src/dextrah/envs/fixture/inputs/program_env_cfg.py"
INPUTS_CFG_SOURCE = """
from dextrah.envs.program_env_cfg import ProgramEnvCfg


class InputsCfg(ProgramEnvCfg):
    PROGRAM: str = "inputs"
    inputs_field: float = 0.3

    def program_inputs(self):
        return {"spec": fixture_spec(self.inputs_field, self.missing_input)}


class NamedCfg(ProgramEnvCfg):
    PROGRAM: str = "named"
    nobody_declares_this = 1


def fixture_spec(field, other):
    return field, other
"""


def test_cfg_field_reader_roots_are_the_program_cfgs() -> None:
    trees = _reader_trees()
    trees[INPUTS_CFG_MODULE] = ast.parse(INPUTS_CFG_SOURCE)
    assert {(v.key, v.message) for v in cfg_field_reader(trees)} == {
        (
            f"{INPUTS_CFG_MODULE}:InputsCfg.program_inputs:missing_input",
            "cfg field 'missing_input' undeclared by InputsCfg",
        ),
        (
            f"{READER_MODULE}:Task.__init__:flip_reward",
            "cfg field 'flip_reward' undeclared by FixtureCfg",
        ),
        (
            f"{READER_MODULE}:Task.__init__:camera_cfg",
            "cfg field 'camera_cfg' undeclared by OtherCfg",
        ),
    }


# The constructed-class reach: a teacher cfg constructs the base task, a student
# cfg the subclass (directly or handing it to a builder by bare name), and a
# lift cfg an unrelated task whose __init__ calls super().__init__. Task calls
# self.channels(), which StudentTask overrides; setup() is an engine hook that
# nothing in the scope calls.
REACH_CFG_SOURCE = """
from dextrah.envs.program_env_cfg import ProgramEnvCfg


class TeacherCfg(ProgramEnvCfg):
    teacher_field: float = 0.1
    hook_field: float = 0.0

    def build_program(self, env, deploy=None):
        return Task(env)


class StudentCfg(ProgramEnvCfg):
    student_field: float = 0.2
    {student_fields}

    def build_program(self, env, deploy=None):
        return {student_build}


class LiftCfg(ProgramEnvCfg):
    lift_field: float = 0.3

    def build_program(self, env, deploy=None):
        return LiftTask(env)
"""
REACH_PROGRAM_SOURCE = """
class Task:
    def __init__(self, env):
        self._teacher = env.cfg.teacher_field
        self._channels = self.channels(env)

    def channels(self, env):
        return ()

    def setup(self, env):
        return None


class StudentTask(Task):
    def channels(self, env):
        return (*super().channels(env), env.cfg.student_field)

    def setup(self, env):
        return env.cfg.hook_field


class LiftTask:
    def __init__(self, env):
        super().__init__()
        self._lift = env.cfg.lift_field


def build_student(task_type, env):
    return task_type(env)
"""


def _reach_violations(student_build: str, student_fields: str) -> set[tuple[str, str]]:
    trees = {
        PROTOCOL_MODULE: ast.parse(READER_PROTOCOL_SOURCE),
        READER_CFG_MODULE: ast.parse(
            REACH_CFG_SOURCE.format(student_build=student_build, student_fields=student_fields)
        ),
        READER_MODULE: ast.parse(REACH_PROGRAM_SOURCE),
    }
    return {(v.key, v.message) for v in cfg_field_reader(trees)}


def test_cfg_field_reader_does_not_charge_a_base_constructor_with_subclass_reads() -> None:
    # TeacherCfg constructs Task, whose self.channels() is not resolved by name:
    # StudentTask's override (student_field) is not TeacherCfg's; LiftTask's
    # super().__init__() reaches no other class's __init__ (teacher_field).
    assert (
        _reach_violations(
            "StudentTask(env)", "teacher_field: float = 0.1\n    hook_field: float = 0.0"
        )
        == set()
    )


def test_cfg_field_reader_charges_a_subclass_constructor_with_its_overrides() -> None:
    # StudentCfg constructs StudentTask: every method of it and of Task is its
    # reach, the engine hook setup() included, whose hook_field it lacks.
    assert _reach_violations("StudentTask(env)", "teacher_field: float = 0.1") == {
        (
            f"{READER_MODULE}:StudentTask.setup:hook_field",
            "cfg field 'hook_field' undeclared by StudentCfg",
        ),
    }


def test_cfg_field_reader_counts_a_class_argument_as_constructed() -> None:
    # StudentCfg hands StudentTask to a builder by bare name: it constructs it,
    # so Task.__init__'s teacher_field, which StudentCfg lacks, is charged to it.
    assert _reach_violations("build_student(StudentTask, env)", "hook_field: float = 0.0") == {
        (
            f"{READER_MODULE}:Task.__init__:teacher_field",
            "cfg field 'teacher_field' undeclared by StudentCfg",
        ),
    }


def test_cfg_field_reader_follows_the_cfg_through_call_arguments() -> None:
    # FixtureCfg.build_program passes self to assemble_runtime_cfg(cfg, ...),
    # which passes its cfg on by keyword to resolve_adr_start(*, settings): a
    # read undeclared on FixtureCfg is flagged at either hop; OtherCfg, whose
    # build_program calls neither, owns none of them.
    trees = _reader_trees(extra=READER_CLEAN_EXTRA)
    own = frozenset(
        {
            (READER_CFG_MODULE, "FixtureCfg.build_program"),
            (READER_CFG_MODULE, "OtherCfg.build_program"),
        }
    )
    assert cfg_parameters(trees, Callables.of(trees), own) == {
        (PROTOCOL_MODULE, "assemble_runtime_cfg"): frozenset({"cfg"}),
        (PROTOCOL_MODULE, "resolve_adr_start"): frozenset({"settings"}),
    }
    for hop, knob in (
        ("assemble_runtime_cfg", "assemble_read"),
        ("resolve_adr_start", "resolve_read"),
    ):
        found = cfg_field_reader(
            _reader_trees(extra=READER_CLEAN_EXTRA, **{knob: "undeclared_ranges"})
        )
        assert {(v.key, v.message) for v in found} == {
            (
                f"{READER_MODULE}:Task.__init__:camera_cfg",
                "cfg field 'camera_cfg' undeclared by OtherCfg",
            ),
            (
                f"{PROTOCOL_MODULE}:{hop}:undeclared_ranges",
                "cfg field 'undeclared_ranges' undeclared by FixtureCfg",
            ),
        }, hop


# The protocol's derive hook: ProgramEnvCfg.build_program hands itself to the
# assembler, whose cfg.derive_task_cfg() call (a receiver other than self) puts
# every override in the protocol builder's reach by name; an override runs only
# on an instance of its own class.
DERIVE_PROTOCOL_SOURCE = """
RUNTIME_FIELDS = frozenset({"adr_cfg_dict"})
ENV_CONSTRUCTION_WRITES = frozenset({"seed"})


class ProgramEnvCfg(DirectRLEnvCfg):
    def derive_task_cfg(self):
        return None

    def build_program(self, env, deploy=None):
        assemble_runtime_cfg(self)


def assemble_runtime_cfg(cfg):
    cfg.derive_task_cfg()
"""
DERIVE_CFG_SOURCE = """
from dextrah.envs.program_env_cfg import ProgramEnvCfg


class TrackCfg(ProgramEnvCfg):
    PROGRAM: str = "track"
    track: float = 0.5
    lift_weight: float = 0.0

    def derive_task_cfg(self):
        self.lift_weight = self.{derive_read}
"""


def _derive_violations(
    derive_read: str, cfg_module: str = READER_CFG_MODULE
) -> set[tuple[str, str]]:
    trees = {
        PROTOCOL_MODULE: ast.parse(DERIVE_PROTOCOL_SOURCE),
        cfg_module: ast.parse(DERIVE_CFG_SOURCE.format(derive_read=derive_read)),
    }
    return {(v.key, v.message) for v in cfg_field_reader(trees)}


def test_cfg_field_reader_checks_a_cfg_method_against_its_own_class() -> None:
    # ProgramEnvCfg's builder reaches TrackCfg.derive_task_cfg by name: its reads
    # are TrackCfg's (track and lift_weight, which ProgramEnvCfg lacks, are clean);
    # a field TrackCfg's chain does not declare is charged to TrackCfg.
    assert _derive_violations("track") == set()
    assert _derive_violations("nobody_track") == {
        (
            f"{READER_CFG_MODULE}:TrackCfg.derive_task_cfg:nobody_track",
            "cfg field 'nobody_track' undeclared by TrackCfg",
        ),
    }


def test_cfg_field_reader_finds_a_program_cfg_outside_program_env_cfg_modules() -> None:
    # a family base (rizon_sharpa/insertion/insertion_base.py) names its PROGRAM in
    # a module of another name: its methods are checked like a task cfg's
    family_base = "src/dextrah/envs/fixture/family/family_base.py"
    assert _derive_violations("nobody_track", family_base) == {
        (
            f"{family_base}:TrackCfg.derive_task_cfg:nobody_track",
            "cfg field 'nobody_track' undeclared by TrackCfg",
        ),
    }


# The tactile students' binding: a constructed task binds the env cfg through a
# tuple assignment beside a non-cfg sibling and passes it on; the cfg's builder
# also reads a field through a method of its own called on self.
TUPLE_CFG_SOURCE = """
from dextrah.envs.program_env_cfg import ProgramEnvCfg


class TupleCfg(ProgramEnvCfg):
    {fields}

    def build_program(self, env, deploy=None):
        return TupleTask(env, self.task_spec())

    def task_spec(self):
        return self.spec_field
"""
TUPLE_PROGRAM_SOURCE = """
class TupleTask:
    def __init__(self, env, cell):
        cfg, rig = env.cfg, cell.tactile
        self._step = cfg.tuple_field
        self._bodies = rig.finger_bodies
        _check(cfg)


def _check(settings):
    return settings.passed_field
"""


def _tuple_violations(fields: str) -> set[tuple[str, str]]:
    trees = {
        PROTOCOL_MODULE: ast.parse(READER_PROTOCOL_SOURCE),
        READER_CFG_MODULE: ast.parse(TUPLE_CFG_SOURCE.format(fields=fields)),
        READER_MODULE: ast.parse(TUPLE_PROGRAM_SOURCE),
    }
    return {(v.key, v.message) for v in cfg_field_reader(trees)}


def test_cfg_field_reader_follows_a_cfg_bound_through_a_tuple_assignment() -> None:
    # TupleTask binds cfg from env.cfg element by element: its read and the read
    # of the helper it passes cfg to are TupleCfg's; rig, bound beside it from a
    # cell, is no cfg (finger_bodies is never charged). The declared limit: the
    # builder's self.task_spec() reaches nothing, so spec_field, which TupleCfg
    # lacks, is not charged either way.
    assert _tuple_violations("") == {
        (
            f"{READER_MODULE}:TupleTask.__init__:tuple_field",
            "cfg field 'tuple_field' undeclared by TupleCfg",
        ),
        (f"{READER_MODULE}:_check:passed_field", "cfg field 'passed_field' undeclared by TupleCfg"),
    }
    assert _tuple_violations("tuple_field: int = 1\n    passed_field: int = 2") == set()


@pytest.mark.parametrize(
    ("binding", "local", "attrs"),
    [
        ("cfg, rig = env.cfg, cell.tactile", {"cfg"}, set()),
        ("[rig, cfg] = (cell.tactile, self.env.cfg)", {"cfg"}, set()),
        ("cfg, (rig, alias) = env.cfg, (cell.tactile, env.cfg)", {"cfg", "alias"}, set()),
        ("self._cfg, self._rig = env.cfg, cell.tactile", set(), {"_cfg"}),
        ("rig, cfg = *cells, env.cfg", set(), set()),  # a starred value: positions unknown
        ("cfg, *rest = env.cfg, cell, cells", set(), set()),  # a starred target: lengths differ
        ("cfg, rig = pair", set(), set()),  # an unpacked value: no element is the cfg
    ],
)
def test_cfg_aliases_bind_a_tuple_target_element_by_element(
    binding: str, local: set[str], attrs: set[str]
) -> None:
    fn = ast.parse(f"def f(self, env, cell, cells, pair):\n    {binding}\n").body[0]
    bound: set[str] = set()
    assert (_cfg_aliases(fn, bound, False, frozenset()), bound) == (local, attrs)


def test_cfg_field_reader_collects_every_read_shape() -> None:
    fields = {
        (qualname, field) for qualname, _, field in env_cfg_reads(ast.parse(READER_PROGRAM_SOURCE))
    }
    assert fields == {
        ("Task.__init__", "goal_tolerance"),
        ("Task.__init__", "scene"),
        ("Task.__init__", "camera_cfg"),
        ("Task.__init__", "flip_reward"),
        ("DistillTask.__init__", "use_mesh_objects"),
        ("ANode.setup", "num_adr_increments"),
        ("ANode.reset", "enable_adr"),
        ("ANode.reset", "success_for_adr"),
        ("ANode.reset", "renderer_cfg"),
        ("ANode.reset", "nobody_declares_this"),
        ("build_fixture_program", "deploy_build"),
        ("build_fixture_program", "events"),
    }
    cfg_tree = ast.parse(READER_CFG_SOURCE.format(extra="", self_read="goal_tolerance"))
    own = frozenset({"FixtureCfg.build_program"})
    assert {(q, f) for q, _, f in env_cfg_reads(cfg_tree, own)} == {
        ("FixtureCfg.build_program", "sim"),
        ("FixtureCfg.build_program", "goal_tolerance"),
    }
    # a parameter reads only once cfg_params names it (deploy never does)
    assembler = ast.parse(
        READER_ASSEMBLER_SOURCE.format(
            assemble_read="physics_adr_ranges", resolve_read="start_at_max_adr"
        )
    )
    assert env_cfg_reads(assembler) == []
    params = {
        "assemble_runtime_cfg": frozenset({"cfg"}),
        "resolve_adr_start": frozenset({"settings"}),
    }
    assert {(q, f) for q, _, f in env_cfg_reads(assembler, cfg_params=params)} == {
        ("assemble_runtime_cfg", "adr_cfg_dict"),
        ("assemble_runtime_cfg", "num_adr_increments"),
        ("assemble_runtime_cfg", "physics_adr_ranges"),
        ("assemble_runtime_cfg", "deploy_build"),
        ("resolve_adr_start", "start_at_max_adr"),
        ("resolve_adr_start", "starting_adr_increments"),
        ("resolve_adr_start", "num_adr_increments"),
    }


def test_cfg_field_reader_requires_the_protocol_module() -> None:
    trees = _reader_trees()
    with pytest.raises(ValueError, match=PROTOCOL_MODULE):
        cfg_field_reader({p: t for p, t in trees.items() if p != PROTOCOL_MODULE})
    trees[PROTOCOL_MODULE] = ast.parse(
        "class ProgramEnvCfg:\n    def build_program(self, env): ...\n"
    )
    with pytest.raises(ValueError, match="RUNTIME_FIELDS"):
        cfg_field_reader(trees)


def test_scoped_files_fail_loud_on_a_root_matching_nothing(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text("x = 1\n")
    assert scoped_files(tmp_path, ("pkg",)) == ["pkg/a.py"]
    with pytest.raises(FileNotFoundError, match="missing/cfg.py"):
        scoped_files(tmp_path, ("pkg", "missing/cfg.py"))


def test_program_scope_roots_read_the_negated_ruff_key(tmp_path: Path) -> None:
    def pyproject(keys: str) -> None:
        (tmp_path / PYPROJECT).write_text(
            f'[tool.ruff.lint.per-file-ignores]\n"__init__.py" = ["F401"]\n{keys}\n',
            encoding="utf-8",
        )

    pyproject('"!{pkg/**,cfg.py,*/lift/cfg.py}" = ["BLE001"]')
    assert program_scope_roots(tmp_path) == ("pkg", "cfg.py", "*/lift/cfg.py")
    pyproject("")
    with pytest.raises(ValueError, match="expected one negated"):
        program_scope_roots(tmp_path)
    pyproject('"!{a/**}" = ["BLE001"]\n"!{b/**}" = ["S110"]')
    with pytest.raises(ValueError, match="expected one negated"):
        program_scope_roots(tmp_path)
    pyproject('"!pkg/**" = ["BLE001"]')
    with pytest.raises(ValueError, match="negated brace glob"):
        program_scope_roots(tmp_path)


def test_scope_covers_the_program_packages() -> None:
    files = scoped_files(REPO_ROOT)
    assert "src/dextrah/tasks/lift.py" in files
    assert "src/dextrah/program/specs/insertion.py" in files
    assert "src/dextrah/envs/rizon_sharpa/insertion/fmb/spec.py" in files
    assert "src/dextrah/envs/rizon_sharpa/insertion/fmb/program_env_cfg.py" in files
    assert "src/dextrah/envs/kuka_allegro/common.py" in files
    assert "src/dextrah/envs/rizon_sharpa/common.py" in files
    assert PROTOCOL_MODULE in files
    assert any(f.endswith("/lift/program_env_cfg.py") for f in files)
    assert "src/dextrah/envs/rizon_sharpa/insertion/insertion_base.py" in files


def test_allowlist_names_exactly_the_lints() -> None:
    assert set(ALLOWLIST) == set(ALL_LINTS)


@pytest.mark.parametrize("lint", ALL_LINTS)
def test_tree_has_no_new_violation(lint: str, tree_results: dict[str, list[Violation]]) -> None:
    allowed = set(ALLOWLIST[lint])
    new = [v for v in tree_results[lint] if v.key not in allowed]
    assert not new, f"new {lint} violations (fix them; the allowlist only shrinks):\n" + "\n".join(
        f"  {v.key} (line {v.line}): {v.message}" for v in new
    )


def test_render_allowlist_is_sorted_and_stable(tree_results: dict[str, list[Violation]]) -> None:
    rendered = render_allowlist(tree_results)
    assert rendered.startswith(ALLOWLIST_HEADER)
    assert rendered == render_allowlist({k: list(reversed(v)) for k, v in tree_results.items()})
    namespace: dict[str, object] = {}
    exec(compile(rendered, "lint_allowlist.py", "exec"), namespace)  # noqa: S102 — the rendered file
    assert namespace["ALLOWLIST"] == {
        lint: tuple(sorted({v.key for v in tree_results[lint]})) for lint in ALL_LINTS
    }
