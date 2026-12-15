"""Static guards against configuration and hot-path pitfalls in the program package.

Scope: the program scope ``test_lints.py``
reads from ``pyproject.toml`` (``SCOPE_ROOTS``) — the same files the eight-lint
battery walks, the typed task-spec package and the program env cfgs included.
Each lint is a pure function over a module's AST, or over every scoped module's
for a lint that follows calls across them (no import of the linted code,
CPU-only), the shape of the battery in ``test_lints.py``, whose helpers this
module imports and never edits. The hand-written ``pitfall_allowlist.py``
names the violations that stay, in two sets: ``ALLOWLIST`` (debt — fix and
owner, shrink-only) and ``HOST_BY_NATURE`` (design — why and owner, pinned,
not claimed to shrink). Both are pinned here; an entry whose site is gone
fails, and so does a violation outside both.

The lints (key ``path:symbol``, symbol = the qualname of the call site):

- ``host_sync`` — no ``.item()``, ``.cpu()``, ``.tolist()``, ``.numpy()``,
  ``float(self.x)``, ``int(self.x)`` or ``bool(self.x)`` (a self attribute, a
  subscript or a tensor reduction on one — ``bool(self.done.any())`` — or a
  local the same function bound to either — ``q = self.q`` then
  ``float(q[0])``; ``self.cfg`` / ``self.info`` / ``self.profile`` /
  ``self.env`` excepted — those hold Python values) in a node's stage bodies:
  the engine's ``compute`` / ``refresh`` / ``step`` / ``reset`` and everything
  they reach through ``self.<helper>()``, ``super().<method>()`` (the class's
  base chain within the module), bare same-module function calls, bare calls of a
  function a top-level ``from .<sibling> import`` or ``from <module> import``
  binds (a module split into a package's leaves stays one stage path; the hit is
  keyed at the module defining the function) and a
  simulator dependency (``self.<dep>.<op>(self, …)`` where an ``__init__``
  binds ``self.<dep> = resolve_sim_io(node, sim_io, Protocol, DEFAULTS, env)``:
  ``Default.<op>`` of every class the module-level ``DEFAULTS`` backend table
  names, and what it calls on its node parameter, the node's real sim bodies)
  and a backend implementation (``self._backend.<op>(…)`` where the class
  chain's ``def _backend`` returns ``backend_sim(node, Protocol, DEFAULTS,
  env)``: ``Default.<op>`` of every class in that table, as the node's when
  handed the node, else as the class's own body with the helpers it calls on
  ``self``). The table may be imported from another module, whose classes it
  names; a table the lint cannot resolve to a module-level dict of classes its
  module defines is an error. A sync on
  a stage path stalls the device every cycle and breaks CUDA-graph capture;
  ``setup_scene``, ``__init__`` and driver methods are not stages. A bare
  ``if self.flag:`` is not read: without types a Python flag attribute and a
  tensor look alike, the explicit ``bool()`` cast does not.
- ``os_environ`` — no ``os.environ``, ``os.getenv`` or ``from os import
  environ`` anywhere: a rank or world size is a ``torch.distributed`` fact,
  not an environment read.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator, Mapping

import pytest

from tests.program.pitfall_allowlist import ALLOWLIST, HOST_BY_NATURE
from tests.program.test_lints import (
    NODE_BASE_NAMES,
    REPO_ROOT,
    SCOPE_ROOTS,
    CrossModuleLint,
    Trees,
    Violation,
    _aggregate,
    _base_name,
    classes_derived_from,
    iter_scoped,
    module_classes,
    parse,
    scoped_files,
)

# The engine's per-cycle stages (dex-tensors ``_node.py`` ``_STAGES``).
STAGES = ("compute", "refresh", "step", "reset")
SYNC_METHODS = frozenset({"item", "cpu", "tolist", "numpy"})
SCALAR_CASTS = frozenset({"float", "int", "bool"})
# Tensor-valued reductions a scalar cast is wrapped around; shape and layout
# accessors (``numel``, ``dim``, ``size``) return Python values and are not here.
TENSOR_REDUCTIONS = frozenset(
    {
        "any",
        "all",
        "sum",
        "mean",
        "max",
        "min",
        "prod",
        "norm",
        "count_nonzero",
        "argmax",
        "argmin",
    }
)
# Self attributes holding Python values, never tensors.
NON_TENSOR_ATTRS = frozenset({"cfg", "info", "profile", "env"})
ENVIRON_IMPORTS = frozenset({"environ", "getenv"})
MODULE = "<module>"
# The helper binding a node's simulator dependency; its last argument is the default.
SIM_IO_RESOLVER = "resolve_sim_io"
# The helper a node's cached ``_backend`` returns its backend implementation through.
BACKEND_RESOLVER = "backend_sim"

Lint = Callable[[ast.Module, str], list[Violation]]
FunctionDef = (ast.FunctionDef, ast.AsyncFunctionDef)


# ── host_sync ────────────────────────────────────────────────────────────────


def _bindings(fn: ast.AST) -> dict[str, list[ast.expr]]:
    """``name -> [value, ...]`` for every ``name = value`` in ``fn`` (plain and
    annotated single-name targets), in source order."""
    out: dict[str, list[ast.expr]] = {}
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                out.setdefault(target.id, []).append(value)
    return out


def _is_self_tensor(
    expr: ast.expr, bindings: Mapping[str, list[ast.expr]], seen: frozenset[str] = frozenset()
) -> bool:
    """``self.<name>``, a subscript chain on one, a tensor reduction on one
    through any method chain (``bool(self.done.any())``, ``bool(q.abs().max())``),
    or a local the same function bound to either (``q = self.q`` then
    ``float(q[0])``), ``<name>`` not a Python-value holder (``float(self.cfg.scale)``,
    ``int(self.q.shape[0])``, ``int(self.q.numel())``, ``float(self._adr.level())``
    and ``cfg = self.cfg; float(cfg.dt)`` are clean; ``int(self.x.item())`` is the
    ``.item()``'s to report). A local bound more than once counts if any of its
    bindings is a self tensor."""
    reduced = False
    while True:
        if isinstance(expr, ast.Subscript):
            expr = expr.value
        elif isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
            if expr.func.attr in SYNC_METHODS:
                return False
            if not (reduced or expr.func.attr in TENSOR_REDUCTIONS):
                return False
            reduced = True
            expr = expr.func.value
        else:
            break
    if isinstance(expr, ast.Name):
        return expr.id not in seen and any(
            _is_self_tensor(value, bindings, seen | {expr.id})
            for value in bindings.get(expr.id, ())
        )
    return (
        isinstance(expr, ast.Attribute)
        and isinstance(expr.value, ast.Name)
        and expr.value.id == "self"
        and expr.attr not in NON_TENSOR_ATTRS
    )


def _is_sync_method(expr: ast.AST) -> bool:
    return (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr in SYNC_METHODS
    )


def _sync_calls(fn: ast.AST) -> Iterator[ast.Call]:
    """Every host-sync call in ``fn``: a sync method, or a scalar cast of a self
    tensor. One sync is reported once: ``x.cpu().numpy()`` at the ``.cpu()``
    (``.numpy()`` on a host tensor copies nothing from the device) and
    ``int(self.x.item())`` at the ``.item()`` (its argument is a call, not a
    tensor read)."""
    bindings = _bindings(fn)
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call):
            continue
        if _is_sync_method(node):
            if not _is_sync_method(node.func.value):
                yield node
        elif (
            isinstance(node.func, ast.Name)
            and node.func.id in SCALAR_CASTS
            and len(node.args) == 1
            and _is_self_tensor(node.args[0], bindings)
        ):
            yield node


class _Module:
    """Name resolution within one module: classes with their base chains,
    module-level functions, the methods a ``self.`` call dispatches to, and the
    names a top-level ``from .<sibling> import`` or absolute ``from <module>
    import`` binds, with the source path and name each comes from."""

    def __init__(self, tree: ast.Module, path: str) -> None:
        self.path = path
        self.classes = module_classes(tree)
        self.functions = {n.name: n for n in tree.body if isinstance(n, FunctionDef)}
        package = path.rpartition("/")[0]
        self.imports: dict[str, tuple[str, str]] = {}
        for n in tree.body:
            if not (isinstance(n, ast.ImportFrom) and n.module and n.level in (0, 1)):
                continue
            # The scope's modules are keyed by their path under the repo's src layout.
            root = "src" if n.level == 0 else package
            for alias in n.names:
                self.imports[alias.asname or alias.name] = (
                    f"{root}/{n.module.replace('.', '/')}.py",
                    alias.name,
                )
        self.dicts = {
            n.targets[0].id: n.value
            for n in tree.body
            if isinstance(n, ast.Assign)
            and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Name)
            and isinstance(n.value, ast.Dict)
        }

    def chain(self, class_name: str) -> list[str]:
        """The class and its bases within the module, nearest first."""
        out, todo = [], [class_name]
        while todo:
            name = todo.pop(0)
            if name in self.classes and name not in out:
                out.append(name)
                todo.extend(b for b in (_base_name(x) for x in self.classes[name].bases) if b)
        return out

    def method(
        self, class_name: str, name: str, after: str | None = None
    ) -> tuple[str, str, ast.AST] | None:
        """``(owner, qualname, def)`` of the method ``self.<name>()`` runs on an
        instance of ``class_name``; ``after`` an owner starts the search past it
        (``super().<name>()`` from that owner's body)."""
        chain = self.chain(class_name)
        if after is not None:
            chain = chain[chain.index(after) + 1 :]
        for owner in chain:
            for stmt in self.classes[owner].body:
                if isinstance(stmt, FunctionDef) and stmt.name == name:
                    return owner, f"{owner}.{name}", stmt
        return None

    def sim_io_defaults(
        self, class_name: str, attr: str, modules: Mapping[str, _Module]
    ) -> list[tuple[_Module, str]]:
        """``(module, class)`` of every default of the nearest ``self.<attr> =
        resolve_sim_io(node, sim_io, Protocol, DEFAULTS, env)`` an ``__init__`` in
        ``class_name``'s chain binds: the classes the module-level ``DEFAULTS`` backend
        table names, once each, in table order, with the module defining the table. A
        table that is not a module-level dict of classes its module defines raises: an
        unfollowed default would drop a sim body from the stage path."""
        for owner in self.chain(class_name):
            init = next(
                (
                    s
                    for s in self.classes[owner].body
                    if isinstance(s, FunctionDef) and s.name == "__init__"
                ),
                None,
            )
            for node in ast.walk(init) if init is not None else ():
                if (
                    isinstance(node, ast.Assign)
                    and len(node.targets) == 1
                    and _attr_of(node.targets[0], "self") == attr
                    and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == SIM_IO_RESOLVER
                ):
                    return self._table_classes(f"{owner}.__init__", node.value, 3, 5, modules)
        return []

    def backend_defaults(
        self, class_name: str, attr: str, modules: Mapping[str, _Module]
    ) -> list[tuple[_Module, str]]:
        """``(module, class)`` of every class of the table the nearest ``def <attr>`` in
        ``class_name``'s chain (a node's cached ``_backend``) returns through
        ``backend_sim(node, Protocol, DEFAULTS, env)``, once each, in table order; a
        table the lint cannot follow raises, as for ``sim_io_defaults``."""
        for owner in self.chain(class_name):
            fn = next(
                (
                    s
                    for s in self.classes[owner].body
                    if isinstance(s, FunctionDef) and s.name == attr
                ),
                None,
            )
            if fn is None:
                continue
            for node in ast.walk(fn):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == BACKEND_RESOLVER
                ):
                    return self._table_classes(f"{owner}.{attr}", node, 2, 4, modules)
            return []
        return []

    def _table_classes(
        self, where: str, call: ast.Call, index: int, arity: int, modules: Mapping[str, _Module]
    ) -> list[tuple[_Module, str]]:
        """``(module, class)`` of each class the module-level backend table ``call``
        names at ``index`` lists, the module being the one defining the table: this
        one, or the one an import binds the name from. A table that is not a
        module-level dict of classes its module defines raises: an unfollowed default
        would drop a sim body from the stage path."""
        args = call.args
        home, table = None, None
        if len(args) == arity and isinstance(args[index], ast.Name):
            name = args[index].id
            if name in self.dicts:
                home, table = self, self.dicts[name]
            elif name in self.imports:
                path, imported = self.imports[name]
                home = modules.get(path)
                table = None if home is None else home.dicts.get(imported)
        if table is None or not all(
            isinstance(v, ast.Name) and v.id in home.classes for v in table.values
        ):
            raise ValueError(
                f"{where}: {ast.unparse(call)} names no module-level dict of default classes the lint can follow"
            )
        return [(home, name) for name in dict.fromkeys(v.id for v in table.values)]


def _attr_of(expr: ast.expr, name: str | None) -> str | None:
    """``attr`` of a ``<name>.<attr>`` expression, else None."""
    if (
        isinstance(expr, ast.Attribute)
        and isinstance(expr.value, ast.Name)
        and expr.value.id == name
    ):
        return expr.attr
    return None


def _bind_method(
    call: ast.Call,
    method: tuple[str, str, ast.AST],
    receiver: tuple[str, str],
    receivers: Mapping[str, tuple[str, str]],
) -> tuple[str, str, ast.AST, dict[str, tuple[str, str]]]:
    """Keep both the implementation receiver and any node argument through a call.
    A receiver is ``(module path, class)``: a node handed to an operation in another
    module keeps resolving its methods in the module defining its class."""
    owner, qualname, fn = method
    params = fn.args.posonlyargs + fn.args.args
    bound = {params[0].arg: receiver}
    for param, arg in zip(params[1:], call.args):
        if isinstance(arg, ast.Name) and arg.id in receivers:
            bound[param.arg] = receivers[arg.id]
    for keyword in call.keywords:
        if (
            keyword.arg is not None
            and isinstance(keyword.value, ast.Name)
            and keyword.value.id in receivers
        ):
            bound[keyword.arg] = receivers[keyword.value.id]
    return owner, qualname, fn, bound


def _callee(
    call: ast.Call,
    module: _Module,
    owner: str | None,
    receivers: Mapping[str, tuple[str, str]],
    modules: Mapping[str, _Module],
) -> list[tuple[_Module, str | None, str, ast.AST, dict[str, tuple[str, str]]]]:
    """Reachable ``(module, owner, qualname, def, receiver classes)``: within the
    module, and a bare call of a function a sibling module defines.

    A simulator operation can call helpers on its own ``self`` and on the node
    passed to it. Preserve both bindings rather than treating the node as its self.
    """
    func = call.func
    if isinstance(func, ast.Name):
        fn = module.functions.get(func.id)
        if fn is not None:
            return [(module, None, func.id, fn, {})]
        path, name = module.imports.get(func.id, (None, None))
        sibling = modules.get(path)
        fn = None if sibling is None else sibling.functions.get(name)
        return [] if fn is None else [(sibling, None, name, fn, {})]
    if not isinstance(func, ast.Attribute):
        return []
    recv = func.value
    if isinstance(recv, ast.Name) and recv.id in receivers:
        path, class_name = receivers[recv.id]
        home = modules[path]
        found = home.method(class_name, func.attr)
    elif (
        isinstance(recv, ast.Call)
        and isinstance(recv.func, ast.Name)
        and recv.func.id == "super"
        and owner is not None
        and "self" in receivers
    ):
        path, class_name = receivers["self"]
        home = modules[path]
        found = home.method(class_name, func.attr, after=owner)
    elif (
        isinstance(recv, ast.Attribute)
        and isinstance(recv.value, ast.Name)
        and recv.value.id in receivers
    ):
        path, class_name = receivers[recv.value.id]
        home = modules[path]
        defaults = home.sim_io_defaults(class_name, recv.attr, modules)
        backends = home.backend_defaults(class_name, recv.attr, modules)
        reached = []
        for table_home, default in [*defaults, *backends]:
            op = table_home.method(default, func.attr)
            if op is not None:
                bound = _bind_method(call, op, (table_home.path, default), receivers)
                reached.append((table_home, *bound))
        return reached
    else:
        return []
    if found is None:
        return []
    return [(home, *_bind_method(call, found, (path, class_name), receivers))]


def stage_closure(trees: Trees) -> dict[tuple[str, str], tuple[ast.AST, set[str]]]:
    """``(path, qualname) -> (def, seeds)`` of every function a node stage reaches:
    the stage itself, the same-class and base-chain methods it calls on ``self``, the
    ``super()`` methods, the bare same-module and sibling-module functions and a
    simulator dependency default's operations (with their own helpers and node
    calls), transitively. A ``seed`` is the ``Class.stage`` the function was reached
    from."""
    modules = {path: _Module(tree, path) for path, tree in trees.items()}
    reached: dict[tuple[str, str], tuple[ast.AST, set[str]]] = {}
    seen: set[tuple[str, str, tuple[tuple[str, tuple[str, str]], ...], str]] = set()
    pending: list[tuple[_Module, str | None, str, ast.AST, dict[str, tuple[str, str]], str]] = []
    for path, tree in trees.items():
        module = modules[path]
        for class_name in sorted(classes_derived_from(tree, NODE_BASE_NAMES)):
            for stage in STAGES:
                found = module.method(class_name, stage)
                if found is not None:
                    receivers = {"self": (path, class_name)}
                    pending.append((module, *found, receivers, f"{class_name}.{stage}"))
    while pending:
        module, owner, qualname, fn, receivers, seed = pending.pop()
        reached.setdefault((module.path, qualname), (fn, set()))[1].add(seed)
        key = (module.path, qualname, tuple(sorted(receivers.items())), seed)
        if key in seen:
            continue
        seen.add(key)
        for call in ast.walk(fn):
            if isinstance(call, ast.Call):
                for callee in _callee(call, module, owner, receivers, modules):
                    pending.append((*callee, seed))
    return reached


def lint_host_sync(trees: Trees) -> list[Violation]:
    """A host sync on a node's stage path (see the module docstring), keyed at the
    module defining the function; the detail names the call and, for a helper,
    the stage that reaches it."""
    hits: dict[str, list[tuple[str, int, str]]] = {path: [] for path in trees}
    for (path, qualname), (fn, seeds) in stage_closure(trees).items():
        for call in _sync_calls(fn):
            via = "" if qualname in seeds else f" via {', '.join(sorted(seeds))}"
            hits[path].append((qualname, call.lineno, f"{ast.unparse(call)}{via}"))
    return [v for path, found in hits.items() for v in _aggregate("host_sync", path, found)]


# ── os_environ ───────────────────────────────────────────────────────────────


def _is_os(expr: ast.expr) -> bool:
    return isinstance(expr, ast.Name) and expr.id == "os"


def lint_os_environ(tree: ast.Module, path: str) -> list[Violation]:
    """``os.environ``, ``os.getenv(...)`` or ``from os import environ / getenv``
    anywhere in the module."""
    hits = []
    for node, symbol, _ in iter_scoped(tree):
        if isinstance(node, ast.Attribute) and node.attr == "environ" and _is_os(node.value):
            hits.append((symbol, node.lineno, "reads os.environ"))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "getenv"
            and _is_os(node.func.value)
        ):
            hits.append((symbol, node.lineno, f"calls {ast.unparse(node)}"))
        elif isinstance(node, ast.ImportFrom) and node.module == "os":
            names = sorted(a.name for a in node.names if a.name in ENVIRON_IMPORTS)
            if names:
                hits.append((symbol, node.lineno, f"imports {', '.join(names)} from os"))
    return _aggregate("os_environ", path, hits)


LINTS: dict[str, Lint] = {
    "os_environ": lint_os_environ,
}
CROSS_MODULE_LINTS: dict[str, CrossModuleLint] = {
    "host_sync": lint_host_sync,
}
ALL_LINTS = (*LINTS, *CROSS_MODULE_LINTS)


def run_lints(repo_root=REPO_ROOT) -> dict[str, list[Violation]]:
    trees = {path: parse(repo_root, path) for path in scoped_files(repo_root, SCOPE_ROOTS)}
    results: dict[str, list[Violation]] = {name: [] for name in ALL_LINTS}
    for path, tree in trees.items():
        for name, lint in LINTS.items():
            results[name].extend(lint(tree, path))
    for name, lint in CROSS_MODULE_LINTS.items():
        results[name] = lint(trees)
    return results


# ── tests ────────────────────────────────────────────────────────────────────

FIXTURE = "src/dextrah/program/fixture.py"

HOST_SYNC_VIOLATING = """
import torch
from dextrah.program.bases import IdempotentPrivilegedNode, ProgressiveComputeNode
from dextrah.nodes.scene.sim_io import resolve_sim_io


def sample(width):
    return width.item()


class IsaacReader:
    def read_sim(self, node):
        node._read_sim()


class NewtonReader:
    def read_sim(self, node):
        node._read_newton()


READER_SIMS = {PhysicsBackend.PHYSX: IsaacReader, PhysicsBackend.NEWTON: NewtonReader}


class Reader(IdempotentPrivilegedNode):
    def __init__(self, cfg, env, *, sim_io=None):
        self._sim_io = resolve_sim_io("Reader", sim_io, ReaderSim, READER_SIMS, env)

    def refresh(self):
        self._sim_io.read_sim(self)

    def _read_sim(self):
        self.pos_host = self.pos.cpu()

    def _read_newton(self):
        self.mass_host = self.mass.tolist()


class IsaacMass:
    def masses(self, obj, device):
        return self._read(obj).to(device)

    def _read(self, obj):
        return obj.data.default_mass.cpu()

    def author(self, node):
        node._author_isaac()


class NewtonMass(IsaacMass):
    def masses(self, obj, device):
        return obj.data.body_mass.item()


MASS_SIMS = {PhysicsBackend.PHYSX: IsaacMass, PhysicsBackend.NEWTON: NewtonMass}


class Weigher(IdempotentPrivilegedNode):
    @functools.cached_property
    def _backend(self):
        return backend_sim(type(self).__name__, MassSim, MASS_SIMS, self.env)

    def reset(self, env_ids=None):
        self.mass = self._backend.masses(self._object, self.env.device)
        self._backend.author(self)

    def _author_isaac(self):
        self.ids_host = self.ids.tolist()


class SpawnMixin:
    def _spawn(self, env_ids):
        noise = self.noise.item()
        ids = env_ids.cpu().numpy()
        tex = self.tex_ids.numpy()
        return sample(self.width) * noise, ids, tex


class Source(SpawnMixin, IdempotentPrivilegedNode):
    def reset(self, env_ids=None):
        self._spawn(env_ids)
        self.width_host = float(self.width)
        self.scale = float(self.cfg.scale)
        self.count = int(self.info.num_envs)

    def setup_scene(self, scene):
        self.cache = self.noise.cpu()


class Base(ProgressiveComputeNode):
    def step(self):
        self.q[:] = self.q + self.qd.tolist()[0]

    def compute(self):
        return int(self.q[0])

    def refresh(self):
        self.last = int(self.q.item())
        self.any_done = bool(self.done.any())


class Derived(Base):
    def step(self):
        super().step()
        self.n = int(self.q.shape[0])
        qd = self.qd[self.ids]
        self.m = float(qd[0])
        self.moving = bool(qd.abs().max())


class Driver:
    def reset(self):
        return self.x.item()
"""
HOST_SYNC_CLEAN = """
import torch
from dextrah.program.bases import IdempotentPrivilegedNode, ProgressiveComputeNode
from dextrah.nodes.scene.sim_io import resolve_sim_io


def on_host(tensor):
    return tensor.item()


class IsaacLoader:
    def load(self, node):
        node._load()


LOADER_SIMS = {PhysicsBackend.PHYSX: IsaacLoader, PhysicsBackend.NEWTON: IsaacLoader}


class Loader(IdempotentPrivilegedNode):
    def __init__(self, cfg, env, *, sim_io=None):
        self._sim_io = resolve_sim_io("Loader", sim_io, LoaderSim, LOADER_SIMS, env)

    def setup_scene(self, scene):
        self._sim_io.load(self)

    def _load(self):
        self.pos_host = self.pos.cpu()


class IsaacStage:
    def prepare(self, count):
        return count.item()


STAGE_SIMS = {PhysicsBackend.PHYSX: IsaacStage, PhysicsBackend.NEWTON: IsaacStage}


class Stager(IdempotentPrivilegedNode):
    @functools.cached_property
    def _backend(self):
        return backend_sim(type(self).__name__, StageSim, STAGE_SIMS, self.env)

    def setup_scene(self, scene):
        self._backend.prepare(self.count)


class Source(IdempotentPrivilegedNode):
    def __init__(self, cfg, env, *, info):
        self.scale = float(self.cfg.scale)
        self.host = self.noise.cpu().numpy()

    def setup_scene(self, scene):
        self.cache = on_host(self.noise)

    def reset(self, env_ids=None):
        self.scale = float(self.cfg.scale)
        self.count = int(self.info.num_envs)
        self.spawn = bool(self.cfg.spawn_per_env)
        self.n = int(self.q.shape[0])
        self.numel = int(self.q.numel())
        self.level = float(self._adr.num_increments())
        self.on = bool(self._adr.enabled())
        cfg = self.cfg
        self.dt = float(cfg.dt)
        shape = self.q.shape
        self.rows = int(shape[0])

    def sync_multi_gpu(self):
        return self.local.item()


class Integrator(ProgressiveComputeNode):
    def step(self):
        self.q[:] = self.q + self.qd * float(self.cfg.dt)


class Driver:
    def reset(self):
        return on_host(self.x)
"""
OS_ENVIRON_VIOLATING = """
import os
from os import environ

WORLD = os.environ.get("WORLD_SIZE", 1)


class Stepper:
    def sync(self):
        return int(os.environ["WORLD_SIZE"]) > 1

    def rank(self):
        return os.getenv("RANK")
"""
OS_ENVIRON_CLEAN = """
import os
import torch.distributed as dist
from os import path

ROOT = os.path.join("a", "b")


class Stepper:
    def sync(self):
        return dist.is_initialized() and dist.get_world_size() > 1
"""

# lint -> (violating source, expected symbols, clean source)
FIXTURES: dict[str, tuple[str, set[str], str]] = {
    "host_sync": (
        HOST_SYNC_VIOLATING,
        {
            "sample",
            "Reader._read_sim",
            "Reader._read_newton",
            "IsaacMass._read",
            "NewtonMass.masses",
            "Weigher._author_isaac",
            "SpawnMixin._spawn",
            "Source.reset",
            "Base.step",
            "Base.compute",
            "Base.refresh",
            "Derived.step",
        },
        HOST_SYNC_CLEAN,
    ),
    "os_environ": (
        OS_ENVIRON_VIOLATING,
        {MODULE, "Stepper.sync", "Stepper.rank"},
        OS_ENVIRON_CLEAN,
    ),
}


def _lint_source(lint: str, source: str, path: str = FIXTURE) -> list[Violation]:
    if lint in CROSS_MODULE_LINTS:
        return CROSS_MODULE_LINTS[lint]({path: ast.parse(source)})
    return LINTS[lint](ast.parse(source), path)


@pytest.fixture(scope="module")
def tree_results() -> dict[str, list[Violation]]:
    return run_lints()


@pytest.mark.parametrize("lint", sorted(FIXTURES))
def test_fixture_pair(lint: str) -> None:
    violating, expected, clean = FIXTURES[lint]
    found = _lint_source(lint, violating)
    assert {v.symbol for v in found} == expected, [(v.symbol, v.message) for v in found]
    assert all(v.lint == lint and v.key == f"{FIXTURE}:{v.symbol}" for v in found)
    assert _lint_source(lint, clean) == []


def test_host_sync_names_the_call_and_the_stage_reaching_a_helper() -> None:
    by_symbol = {v.symbol: v.message for v in _lint_source("host_sync", HOST_SYNC_VIOLATING)}
    assert by_symbol["Source.reset"] == "float(self.width)"
    # env_ids.cpu().numpy() is one sync, reported at the .cpu().
    assert by_symbol["SpawnMixin._spawn"] == (
        "self.noise.item() via Source.reset; env_ids.cpu() via Source.reset; self.tex_ids.numpy() via Source.reset"
    )
    assert by_symbol["sample"] == "width.item() via Source.reset"
    # A simulator dependency's defaults run the node's own bodies as the node: each
    # backend's, through the table.
    assert by_symbol["Reader._read_sim"] == "self.pos.cpu() via Reader.refresh"
    assert by_symbol["Reader._read_newton"] == "self.mass.tolist() via Reader.refresh"
    # A backend implementation's operations run as its own class, with its helpers; one
    # handed the node runs the node's bodies, as a simulator dependency's does.
    assert by_symbol["IsaacMass._read"] == "obj.data.default_mass.cpu() via Weigher.reset"
    assert by_symbol["NewtonMass.masses"] == "obj.data.body_mass.item() via Weigher.reset"
    assert by_symbol["Weigher._author_isaac"] == "self.ids.tolist() via Weigher.reset"
    # Derived.step reaches Base.step through super(); its own int(self.q.shape[0]) is clean,
    # its local bound to a self tensor is not, nor a reduction of that local.
    assert by_symbol["Base.step"] == "self.qd.tolist()"
    assert by_symbol["Derived.step"] == "float(qd[0]); bool(qd.abs().max())"
    assert by_symbol["Base.refresh"] == "self.q.item(); bool(self.done.any())"


def test_host_sync_follows_a_sibling_module_import() -> None:
    # A module split into a package's leaves keeps one stage path: a stage's bare call of a
    # function a sibling leaf defines is followed, and the hit is keyed at that sibling.
    package = "src/dextrah/program/fixture_package"
    source = """
from .geometry import sample_points as sample


class Source(IdempotentPrivilegedNode):
    def reset(self, env_ids):
        self.points = sample(self.width)
"""
    geometry = """
def sample_points(width):
    return width.item()
"""
    trees = {
        f"{package}/source.py": ast.parse(source),
        f"{package}/geometry.py": ast.parse(geometry),
    }
    found = [(v.key, v.message) for v in lint_host_sync(trees)]
    assert found == [(f"{package}/geometry.py:sample_points", "width.item() via Source.reset")]


def test_a_sim_io_table_the_lint_cannot_follow_is_an_error() -> None:
    # Reader.refresh is a stage reaching the dependency; its table now lives elsewhere.
    source = HOST_SYNC_VIOLATING.replace(
        'resolve_sim_io("Reader", sim_io, ReaderSim, READER_SIMS, env)',
        'resolve_sim_io("Reader", sim_io, ReaderSim, imported.READER_SIMS, env)',
    )
    assert source != HOST_SYNC_VIOLATING
    with pytest.raises(ValueError, match="names no module-level dict of default classes"):
        _lint_source("host_sync", source)


def test_a_backend_table_the_lint_cannot_follow_is_an_error() -> None:
    # Weigher.reset is a stage reaching its backend; its table now lives elsewhere.
    source = HOST_SYNC_VIOLATING.replace(
        "backend_sim(type(self).__name__, MassSim, MASS_SIMS, self.env)",
        "backend_sim(type(self).__name__, MassSim, imported.MASS_SIMS, self.env)",
    )
    assert source != HOST_SYNC_VIOLATING
    with pytest.raises(ValueError, match="Weigher._backend: .* names no module-level dict"):
        _lint_source("host_sync", source)


BACKEND_SIMS = """
class IsaacMass:
    def masses(self, obj):
        return obj.data.default_mass.cpu()


class NewtonMass(IsaacMass):
    def masses(self, obj):
        return obj.data.body_mass.item()


MASS_SIMS = {PhysicsBackend.PHYSX: IsaacMass, PhysicsBackend.NEWTON: NewtonMass}
"""
IMPORTING_NODE = """
from dextrah.nodes.mass import MASS_SIMS


class Weigher(IdempotentPrivilegedNode):
    @functools.cached_property
    def _backend(self):
        return backend_sim(type(self).__name__, MassSim, MASS_SIMS, self.env)

    def reset(self, env_ids=None):
        self.mass = self._backend.masses(self._object)
"""


def test_a_backend_table_imported_from_another_module_is_followed() -> None:
    # Both nodes of a backend share one table: the importer's stage reaches the table's
    # classes in the module defining them, and the hits are keyed there.
    trees = {
        "src/dextrah/nodes/mass.py": ast.parse(BACKEND_SIMS),
        "src/dextrah/nodes/scene/weigher.py": ast.parse(IMPORTING_NODE),
    }
    found = {(v.key, v.message) for v in lint_host_sync(trees)}
    assert found == {
        (
            "src/dextrah/nodes/mass.py:IsaacMass.masses",
            "obj.data.default_mass.cpu() via Weigher.reset",
        ),
        (
            "src/dextrah/nodes/mass.py:NewtonMass.masses",
            "obj.data.body_mass.item() via Weigher.reset",
        ),
    }


def test_an_imported_backend_op_handed_the_node_runs_the_node_body() -> None:
    # The handed node's methods resolve in the module defining its class, not the
    # table's; a same-named class in the table's module is not the node.
    sims = """
class IsaacReader:
    def read(self, node):
        node._read()


class Reader:
    def _read(self):
        pass


READERS = {PhysicsBackend.PHYSX: IsaacReader, PhysicsBackend.NEWTON: IsaacReader}
"""
    node = """
from dextrah.nodes.readers import READERS


class Reader(IdempotentPrivilegedNode):
    @functools.cached_property
    def _backend(self):
        return backend_sim("Reader", ReaderSim, READERS, self.env)

    def reset(self, env_ids=None):
        self._backend.read(self)

    def _read(self):
        self.values.tolist()
"""
    trees = {
        "src/dextrah/nodes/readers.py": ast.parse(sims),
        "src/dextrah/nodes/scene/reader.py": ast.parse(node),
    }
    found = {(v.key, v.message) for v in lint_host_sync(trees)}
    assert found == {
        ("src/dextrah/nodes/scene/reader.py:Reader._read", "self.values.tolist() via Reader.reset"),
    }


def test_a_backend_table_of_classes_its_module_does_not_define_is_an_error() -> None:
    # The table's module only imports its classes: their bodies are not in it to follow.
    sims = """
from dextrah.nodes.mass_impl import IsaacMass, NewtonMass

MASS_SIMS = {PhysicsBackend.PHYSX: IsaacMass, PhysicsBackend.NEWTON: NewtonMass}
"""
    trees = {
        "src/dextrah/nodes/mass.py": ast.parse(sims),
        "src/dextrah/nodes/scene/weigher.py": ast.parse(IMPORTING_NODE),
    }
    with pytest.raises(ValueError, match="Weigher._backend: .* names no module-level dict"):
        lint_host_sync(trees)


@pytest.mark.parametrize("dependency", ["_sim_io", "_backend"])
@pytest.mark.parametrize("stage", ["reset", "setup_scene"])
def test_handed_sim_operations_follow_their_own_helpers(dependency: str, stage: str) -> None:
    source = """
class IsaacReader:
    def read(self, node):
        self._helper(node)

    def _helper(self, source):
        self.cache.cpu()
        source._read()

class NewtonReader(IsaacReader):
    def _helper(self, source):
        super()._helper(source)
        self.cache.item()

READERS = {PhysicsBackend.PHYSX: IsaacReader, PhysicsBackend.NEWTON: NewtonReader}

class Reader(IdempotentPrivilegedNode):
    def __init__(self, cfg, env, *, sim_io=None):
        self._sim_io = resolve_sim_io("Reader", sim_io, ReaderSim, READERS, env)

    @functools.cached_property
    def _backend(self):
        return backend_sim("Reader", ReaderSim, READERS, self.env)

    def STAGE(self):
        self.DEPENDENCY.read(self)

    def _read(self):
        self.values.tolist()
""".replace("STAGE", stage).replace("DEPENDENCY", dependency)
    found = {v.symbol: v.message for v in _lint_source("host_sync", source)}
    if stage == "setup_scene":
        assert found == {}
    else:
        assert found == {
            "IsaacReader._helper": "self.cache.cpu() via Reader.reset",
            "NewtonReader._helper": "self.cache.item() via Reader.reset",
            "Reader._read": "self.values.tolist() via Reader.reset",
        }


def test_sim_io_resolver_is_the_scene_helper() -> None:
    # The dependency routes are followed by these names; a rename that misses one would
    # drop every real sim body behind it from the stage path without a red.
    tree = parse(REPO_ROOT, "src/dextrah/nodes/scene/sim_io.py")
    functions = {n.name for n in tree.body if isinstance(n, FunctionDef)}
    assert {SIM_IO_RESOLVER, BACKEND_RESOLVER} <= functions


def test_scope_is_the_shared_program_scope() -> None:
    files = scoped_files(REPO_ROOT, SCOPE_ROOTS)
    assert "src/dextrah/nodes/scene/articulation.py" in files
    assert "src/dextrah/nodes/fabric.py" in files
    assert "src/dextrah/program/specs/insertion.py" in files
    assert "src/dextrah/envs/rizon_sharpa/insertion/spec.py" in files
    assert "src/dextrah/envs/kuka_allegro/lift/program_env_cfg.py" in files


def _exempt(lint: str) -> set[str]:
    return set(ALLOWLIST[lint]) | set(HOST_BY_NATURE[lint])


@pytest.mark.parametrize("lint", sorted(ALL_LINTS))
def test_tree_has_no_new_violation(lint: str, tree_results: dict[str, list[Violation]]) -> None:
    new = [v for v in tree_results[lint] if v.key not in _exempt(lint)]
    assert not new, f"new {lint} violations (fix them; the allowlist only shrinks):\n" + "\n".join(
        f"  {v.key} (line {v.line}): {v.message}" for v in new
    )


# ── the allowlist (c3: the recorded sets — debt with fix and owner, shrink-only; host-by-nature
#    with why and owner, pinned) ──

SCENE = "src/dextrah/nodes/scene"
GATE = f"{SCENE}/adr_stepper.py:ADRStepperNode._check_and_advance_adr"
WORLD_SIZE_READ = f"{SCENE}/adr_stepper.py:ADRStepperNode.sync_multi_gpu"
# The recorded debt: each reset-stage site leaves with the fix its reason names. Shrinking
# edits this pin too, so growth takes two visible edits.
FABRIC = "src/dextrah/nodes/fabric.py"
TASK = "src/dextrah/tasks"
RECORDED_DEBT_HOST_SYNC = frozenset(
    {
        f"{FABRIC}:FabricNode.reset",
        f"{FABRIC}:_tensor_fingerprint",
        f"{SCENE}/adr_stepper.py:ADRStepperNode._follow_track",
        f"{TASK}/nodes/episode.py:EpisodeStateNode.reset",
    }
)
RECORDED_DEBT_OS_ENVIRON = frozenset(
    {
        WORLD_SIZE_READ,
    }
)
# The recorded host-by-nature sites: the gate and the USD writes. Not claimed to shrink;
# growth is a reviewed decision and edits this pin too.
RECORDED_HOST_BY_NATURE = frozenset(
    {
        GATE,
        f"{SCENE}/camera.py:CameraSourceNode._ensure_setup",
        f"{SCENE}/camera.py:CameraSourceNode.reset",
        f"{SCENE}/visual_randomization.py:VisualRandomizationNode.reset",
        f"{SCENE}/visual_randomization.py:VisualRandomizationNode._newton_visible_shapes_by_env",
        f"{SCENE}/visual_randomization.py:VisualRandomizationNode._ensure_newton_adr_initialized",
    }
)


def test_allowlist_sets_name_exactly_the_lints() -> None:
    assert set(ALLOWLIST) == set(ALL_LINTS)
    assert set(HOST_BY_NATURE) == set(ALL_LINTS)


def test_allowlist_is_exactly_the_recorded_set() -> None:
    assert set(ALLOWLIST["host_sync"]) == RECORDED_DEBT_HOST_SYNC
    assert set(ALLOWLIST["os_environ"]) == RECORDED_DEBT_OS_ENVIRON
    assert set(HOST_BY_NATURE["host_sync"]) == RECORDED_HOST_BY_NATURE
    assert set(HOST_BY_NATURE["os_environ"]) == set()


@pytest.mark.parametrize("lint", sorted(ALL_LINTS))
def test_allowlist_sets_are_disjoint(lint: str) -> None:
    assert not set(ALLOWLIST[lint]) & set(HOST_BY_NATURE[lint])


def test_allowlist_entries_name_fix_and_owner() -> None:
    for lint, entries in ALLOWLIST.items():
        for key, reason in entries.items():
            assert "fix:" in reason and "owner:" in reason, f"{lint} {key}: {reason!r}"


def test_allowlist_host_by_nature_entries_name_why_and_owner() -> None:
    for lint, entries in HOST_BY_NATURE.items():
        for key, reason in entries.items():
            assert "why:" in reason and "owner:" in reason, f"{lint} {key}: {reason!r}"
            assert "fix:" not in reason, f"{lint} {key} names a fix: it is debt, not host by nature"


@pytest.mark.parametrize("lint", sorted(ALL_LINTS))
def test_allowlist_entries_are_all_used(
    lint: str, tree_results: dict[str, list[Violation]]
) -> None:
    present = {v.key for v in tree_results[lint]}
    unused = sorted(_exempt(lint) - present)
    assert not unused, f"unused {lint} entries (the site is gone; remove them): {unused}"
