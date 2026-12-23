"""Node kinds and the local-member authoring machinery.

The three kinds:

- ``Node`` (stateless): ``compute()``, pulled on demand, memoized until an
  input changes.
- ``IdempotentStatefulNode``: owns state some other system maintains;
  optional ``refresh()`` re-syncs it lazily when a read finds it dirty
  (via ``refresh_on=`` or an upstream write). No ``refresh()`` = held.
- ``ProgressiveStatefulNode``: owns state whose ``step()`` IS the
  progression — explicit, non-idempotent, audited.

Authoring surface: inputs are constructor kwargs (bindings intercepted by
``__setattr__``), outputs/owned state are ``OutTensor()`` declarations, the
body reads and writes attributes. ``__init_subclass__`` wraps the user's
stage methods (compute/refresh/step/reset) with the engine's stage context,
so authors never call ``super()``.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import linecache
import sys
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, ClassVar

import torch

if TYPE_CHECKING:
    from typing import Self

from . import _cfgcheck, _context
from ._core import GraphError, InertValue, OutTensor, Ref, TensorRef, is_binding

# adopt/get_state/set_state are the swap-continuity hooks (seed from the
# live world; carry logical state across a graph rebuild): stage-scoped so
# their owned-tensor reads/writes pass the same ownership checks as reset's.
# detach is stage-scoped too, so a hook's own-output read is the raw buffer
# (no resolve: teardown must not re-run a producer whose hook already ran).
_STAGES = (
    "compute",
    "refresh",
    "step",
    "reset",
    "bind_scene",
    "adopt",
    "get_state",
    "set_state",
    "detach",
)

_AST_CACHE = {}


def _module_ast(filename: str) -> ast.Module | None:
    tree = _AST_CACHE.get(filename, False)
    if tree is not False:
        return tree
    src = "".join(linecache.getlines(filename))
    try:
        tree = ast.parse(src) if src else None
    except SyntaxError:
        tree = None
    _AST_CACHE[filename] = tree
    return tree


def _statement_at(tree: ast.Module, lineno: int) -> ast.stmt | None:
    """The smallest statement whose line span contains ``lineno``. Span
    containment (rather than exact line match) is what makes this robust to
    multi-line make() calls across Python versions."""
    best = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.stmt):
            continue
        end = getattr(node, "end_lineno", None) or node.lineno
        if node.lineno <= lineno <= end:
            span = end - node.lineno
            if best is None or span < best[0]:
                best = (span, node)
    return best[1] if best else None


def _assignment_name(skip: int, max_hops: int = 4) -> str | None:
    """Default node name: the assignment target of the statement that
    received this make() — ``noise_q = NoiseNodeCfg().make(...)`` names the
    node "noise_q", and attribute targets use the attribute
    (``self.noise_q = ...make(...)`` also names it "noise_q", so a bundle
    object's attributes ARE its exported node names). Bare
    ``return ...make(...)`` wrappers (helper functions, cfg make()
    overrides) are looked through to their caller's assignment. Purely a
    label: any ambiguity (no simple ``lhs =``, unavailable source) returns
    None and the class-name default stands."""
    try:
        frame = sys._getframe(skip + 1)
    except ValueError:
        return None
    for _ in range(max_hops):
        if frame is None:
            return None
        tree = _module_ast(frame.f_code.co_filename)
        if tree is None:
            return None
        stmt = _statement_at(tree, frame.f_lineno)
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
            if isinstance(target, ast.Name):
                return target.id
            if isinstance(target, ast.Attribute):
                # attribute targets name the node from the attribute:
                # ``self.noise_q = ...make(...)`` / ``core.noise_q = ...``
                # name it "noise_q" — building nodes as attributes of a
                # bundle object exports and names them in one statement
                return target.attr
        if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            if isinstance(stmt.target, ast.Name):
                return stmt.target.id
            if isinstance(stmt.target, ast.Attribute):
                return stmt.target.attr
        if isinstance(stmt, ast.Return):
            frame = frame.f_back
            continue
        return None
    return None


def _wrap_stage(stage: str, impl: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(impl)
    def wrapper(self: _NodeBase, *args: Any, **kwargs: Any) -> Any:
        return self._dx.graph._run_stage(self, stage, impl, args, kwargs)

    wrapper._dx_wrapped = True
    wrapper._dx_stage = stage
    return wrapper


class _NodeBase:
    _dx_kind = None
    requires_env = False

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        graph = _context.current_graph()
        obj = object.__new__(cls)
        object.__setattr__(obj, "_dx", graph._register_node(obj, cls))
        return obj

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for stage in _STAGES:
            impl = cls.__dict__.get(stage)
            if impl is not None and not getattr(impl, "_dx_wrapped", False):
                setattr(cls, stage, _wrap_stage(stage, impl))

    def __setattr__(self, name: str, value: Any) -> None:
        dx = self.__dict__.get("_dx")
        if dx is None:  # pre-registration safety
            object.__setattr__(self, name, value)
            return
        if isinstance(value, OutTensor):
            dx.graph._declare_output(self, name, value)
            return
        if is_binding(value):
            dx.graph._declare_input(self, name, value)
            return
        if name in dx.slots:
            dx.graph._write_output(self, name, value)
            return
        if name in dx.inputs:
            raise GraphError(f"{dx.name}.{name} is a wired input — inputs cannot be assigned")
        object.__setattr__(self, name, value)

    def __getattr__(self, name: str) -> Any:
        # Fires only when normal attribute lookup fails, i.e. for declared
        # inputs and outputs (which are never real instance attributes).
        dx = self.__dict__.get("_dx")
        if dx is not None:
            if name in dx.slots:
                return dx.graph._read_output(self, name)
            if name in dx.inputs:
                return dx.graph._read_input(self, name)
        raise AttributeError(f"{type(self).__name__} object has no attribute {name!r}")

    @property
    def info(self) -> Any:
        """Construction context passed to build(info=...) — num_envs, device."""
        return self._dx.graph.info

    @property
    def profile(self) -> Any:
        """The ambient robot profile passed to build(profile=...)."""
        return self._dx.graph.profile

    def __repr__(self) -> str:
        dx = self.__dict__.get("_dx")
        name = dx.name if dx is not None else "?"
        return f"<{type(self).__name__} {name}>"


class Node(_NodeBase):
    """Stateless: a pure function of its inputs, pulled on demand."""

    _dx_kind = "stateless"


class IdempotentStatefulNode(_NodeBase):
    """Owns state some other system maintains. ``reset()`` seeds it;
    optional ``refresh()`` re-syncs it (idempotent — extra calls harmless),
    lazily, when a read finds it dirty.

    ``refresh_after_reset`` — the clean-after-seed rule, stated ONCE here
    and applied by the engine to EVERY seeding stage: ``reset()``,
    ``bind_scene()``, ``adopt()`` and ``set_state()``. By default a
    completed seeding stage cancels any pending refresh — the seed IS the
    current value and must survive reads. Set True on nodes whose seeding
    hooks do NOT write the refresh-fed outputs (e.g. a camera: reset moves
    the sensor, adopt/set_state restore the pose; only refresh() reads
    frames) so a refresh scheduled before the seed stays pending instead of
    being silently cancelled — otherwise readers get pre-seed data.

    The flag is one bit for all four stages, so the hooks must agree with
    each other: every seeding hook a node defines seeds the SAME outputs
    its ``reset()`` does. A True-flag node whose ``set_state()`` restored a
    refresh-fed output would have that value overwritten by the pending
    refresh on the next resolving read; a False-flag node whose
    ``set_state()`` restores only private attributes would have its pending
    refresh cancelled with nothing seeded. Neither is detectable by the
    engine — keep the hooks' output sets identical."""

    _dx_kind = "idempotent"
    refresh_after_reset = False


class ProgressiveStatefulNode(_NodeBase):
    """Owns state whose ``step()`` IS the progression — explicit,
    non-idempotent, audited exactly-once per cycle by the Program."""

    _dx_kind = "progressive"


class InertNode(_NodeBase):
    """Deploy-build stand-in for a non-member node.

    Registered like any node (name, refs, pins all work) but the real
    class is never constructed. During the build block, reading any
    attribute lazily declares an output slot and yields the wiring ref.
    Live, a pinned attr resolves to the pinned cut buffer; everything
    else — method lookups (``step()``, sim writes) and un-pinned data
    reads at entry level — yields the absorbing ``InertValue`` sentinel,
    so the deployed tick can run EVERY training hook and let non-member
    slices execute as dead code. Python evaluates call arguments before
    the call, which is load-bearing: ``set_joint_targets(member.x)`` on
    an inert articulation still performs the REAL member pull at exactly
    the point in the cycle training reads it. A MEMBER consuming an
    un-pinned inert input still raises (see Graph._resolve).
    """

    _dx_kind = "inert"

    def __getattr__(self, name: str) -> Any:
        dx = self.__dict__.get("_dx")
        if dx is None:
            raise AttributeError(name)
        graph = dx.graph
        if name in dx.slots:
            return graph._read_output(self, name)
        if graph._phase == "capture":
            graph._declare_output(self, name, OutTensor())
            return TensorRef(self, name)
        return InertValue(f"{dx.name}.{name}: dead attribute of an inert node")


class Tick(ProgressiveStatefulNode):
    """The clock, as a graph citizen. Owning a counter makes the tick's
    FIRING auditable: a forgotten ``sim_tick.step()`` trips
    ``Program.assert_cycle_complete()`` instead of leaving N sources
    silently stale. Idempotent nodes subscribe via ``refresh_on=tick.tick``;
    the step's WRITE is what cascades refresh-needed to them. ``name=``
    overrides the auto-derived node name, as ``NodeCfg.make(name=)`` does."""

    def __init__(self, *, name: str | None = None) -> None:
        if name is not None:
            self._dx.graph._rename(self, name)
        self.tick = OutTensor()  # shape comes from reset()'s assignment

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self.tick = torch.zeros(1)

    def step(self) -> None:
        self.tick = self.tick + 1


@dataclasses.dataclass(kw_only=True)
class NodeCfg:
    """Minimal cfg base: behavior fields on the subclass, ``class_type``
    names the node class, ``make()`` constructs and wires::

        @dataclass(kw_only=True)
        class SomeNodeCfg(NodeCfg):
            class_type = SomeNode
            alpha: float               # no default: required
            gain: float = 1.0

        handle = SomeNodeCfg(alpha=0.2).make(env, signal=other.out)

    Every subclass is itself ``@dataclass(kw_only=True)``. A field without a
    default is required; a missing field or an unknown kwarg raises at
    construction, naming the class and the field. ``__post_init__`` then
    checks every field's value against its annotation (``_cfgcheck``: bool
    is not int, a list is not a tuple, ...) and raises
    ``TypeError: Cls.field: expected <hint>, got <type> <value>``. A
    subclass's own ``__post_init__`` calls ``super().__post_init__()``
    first and keeps only value checks (ranges, lengths, quaternions).

    ``env`` is REQUIRED when the node class sets ``requires_env = True``
    (scene/privileged nodes) and REJECTED otherwise — the deployable
    boundary stays greppable. ``refresh_on=`` registers the dirty-only
    edge for idempotent nodes; ``name=`` overrides the auto-derived name.
    """

    class_type: ClassVar[type[_NodeBase] | None] = None

    def __post_init__(self) -> None:
        _cfgcheck.validate(self)

    def make(
        self,
        env: Any = None,
        *,
        name: str | None = None,
        refresh_on: TensorRef | None = None,
        **wiring: Ref | Sequence[Ref] | None,
    ) -> _NodeBase:
        cls = self.class_type
        if cls is None or not issubclass(cls, _NodeBase):
            raise GraphError(f"{type(self).__name__}.class_type must name a node class")
        graph = _context.current_graph()
        assert graph is not None  # current_graph() raises without a build context
        for k, v in wiring.items():
            if isinstance(v, (list, tuple)) and len(v) == 0:
                raise GraphError(
                    f"{cls.__name__}: wiring kwarg {k}=[] — an empty "
                    f"sequence is not a binding (it would silently "
                    f"become a plain attribute); pass None or omit it"
                )
        derived = name if name is not None else _assignment_name(skip=1)
        deploy = graph._deploy
        scope = graph._stand_in
        if scope is not None and derived is None and cls.__name__ in graph._names:
            # an unnamed scope member is named after its class in every build; a suffixed
            # class name would be matched against deploy membership by its bare class name
            raise GraphError(
                f"{cls.__name__} in the stand-in scope for {scope.served}: unnamed, and its "
                f"class name is already a node's — name it (assign it, or pass name=)"
            )
        if deploy is not None and (derived or cls.__name__) not in deploy.members:
            # Non-member in a deploy build: register an inert stand-in.
            # Membership alone decides — a privileged (requires_env) node
            # CAN be a member when the deploy build carries a real env
            # (the sim process); robot-process plans never list privileged
            # members (validate_deployment rejects the absorption).
            # Wiring kwargs were already evaluated to refs by the caller;
            # they are dropped — nothing pulls an inert node.
            node = InertNode()
            node.cfg = self
            if name is not None:
                graph._rename(node, name)
            elif derived is not None:
                graph._rename(node, graph._unique_name(derived))
            elif scope is not None:
                # every build names an unnamed scope member after its class, so a cut at it
                # keeps one key across processes
                graph._rename(node, graph._unique_name(cls.__name__))
            if scope is not None:
                graph._add_stand_in_member(scope, node, cls)
            return node
        if getattr(cls, "requires_env", False):
            if env is None:
                raise GraphError(
                    f"{cls.__name__} requires env (scene/privileged node) — "
                    f"pass it as the first argument to make()"
                )
        elif env is not None:
            raise GraphError(f"{cls.__name__} is deployable — it must not receive env")
        if scope is not None and deploy is None:
            # Training registers a stand-in scope's node unconstructed, keeping its wiring
            # for the deployment view (StandIn).
            node = InertNode()
            graph._wire_shell(node, cls, env, wiring, refresh_on)
        elif env is not None:
            node = cls(self, env, **wiring)
        else:
            node = cls(self, **wiring)
        node.cfg = self  # plain attribute; harmless if __init__ already set it
        if name is not None:
            graph._rename(node, name)
        elif derived is not None:
            graph._rename(node, graph._unique_name(derived))
        elif scope is not None and deploy is None:
            # a shell is registered as an InertNode; a deploy build names the real node after
            # its class, and membership matches on that name
            graph._rename(node, graph._unique_name(cls.__name__))
        if scope is not None:
            graph._add_stand_in_member(scope, node, cls)
            if deploy is None:
                return node
        if refresh_on is not None:
            graph._add_refresh_edge(node, refresh_on)
        return node
