"""The graph: capture, wiring, finalize checks, and the execution semantics.

The model in four rules:

1. TRANSITIONS are stepped, never scheduled — only an explicit ``step()``
   line runs a ProgressiveStatefulNode.
2. SYNCS are refreshed, lazily — an IdempotentStatefulNode marked dirty
   (``refresh_on=`` or an upstream write) refreshes on the first read that
   finds it dirty. Value-identical to an eager call, by idempotence.
3. Reads never TRANSITION state.
4. ``dirty`` is cache invalidation only: a write propagates through
   stateless memos and INTO idempotent state, and STOPS at progressive
   state.

Wiring is static (call-site bindings), so reader edges are known at
finalize — there is no run-time edge inference.
"""

from __future__ import annotations

import contextlib
import inspect
from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, Any
from weakref import WeakSet

import torch

from . import _context
from ._capture import CapturedTick, capture_in_progress, record_owner
from ._core import (
    CycleError,
    DeployBuild,
    ExternalInput,
    Feedback,
    GraphError,
    HasWired,
    InertValue,
    OutTensor,
    Ref,
    TensorRef,
    is_binding,
)

if TYPE_CHECKING:
    from ._node import _NodeBase
    from ._program import Program

_BindingItem = TensorRef | Feedback | ExternalInput
_Binding = _BindingItem | list[_BindingItem] | tuple[_BindingItem, ...]


class _Slot:
    __slots__ = ("decl", "buffer")

    def __init__(self, decl: OutTensor, device: torch.device | str | None = None) -> None:
        self.decl = decl
        self.buffer = (
            torch.zeros(decl.shape, dtype=decl.dtype or torch.float32, device=device)
            if decl.shape is not None
            else None
        )


class _NodeState:
    """Engine-side record for one node; kept off the node's namespace."""

    __slots__ = (
        "graph",
        "node",
        "name",
        "kind",
        "inputs",
        "slots",
        "stale",
        "refresh_needed",
        "has_refresh",
        "step_count",
        "refresh_sources",
        "pins",
        "substitutes",
        "stand_in_kind",
    )

    def __init__(
        self, graph: Graph, node: _NodeBase, name: str, kind: str, has_refresh: bool
    ) -> None:
        self.graph = graph
        self.node = node
        self.name = name
        self.kind = kind
        self.inputs = {}  # attr -> binding (ref / feedback / external / list)
        self.slots = {}  # attr -> _Slot
        self.stale = True  # stateless memo validity
        self.refresh_needed = False
        self.has_refresh = has_refresh
        self.step_count = 0
        self.refresh_sources = []  # TensorRefs wired via refresh_on=
        self.pins = {}  # attr -> tensor override (graph.pin)
        self.substitutes = None  # (StandIn, attr): this node's output is a scope's substitute
        self.stand_in_kind = kind  # a training shell's real class kind (its own kind is inert)


class StandIn:
    """One stand-in scope: deployable nodes that a training-only output serves in training.

    Opened by ``stand_in()``. The nodes made in the scope form a chain that ends in one
    ``substitute`` output. In training, the ``served`` output, made before the scope,
    takes the substitute's place; a deployment runs the chain and never the served node.
    The served producer must be outside every stand-in scope; scopes cannot serve each other.

    Two dependency views follow, both explicit:

    - Execution, in a build without ``deploy``: the scope's nodes are registered with their
      wiring but never constructed (inert shells, see ``InertNode``), and a read of
      ``substitute`` resolves ``served``, its per-env shape and dtype checked once against
      the scope's. A raw ``Graph.buffer`` read of ``substitute`` is ``served``'s buffer, and
      a ``pin``, ``touch`` or ``unpin`` of it invalidates ``served``'s readers. A pin of it
      carries the scope's per-env shape and dtype, and ``served``'s shape once that exists.
    - Deployment, ``Graph.reads``: every node's wiring as written, so a reader of
      ``substitute`` depends on the chain and never on ``served``. A deploy build constructs
      the scope's members as any build does and checks ``substitute`` against the same
      shape and dtype at its first resolve; ``served``'s node is never a member of one.
    """

    def __init__(
        self, graph: Graph, served: TensorRef, shape: tuple[int, ...], dtype: torch.dtype
    ) -> None:
        self._graph = graph
        self._served = served
        self.shape = shape
        self.dtype = dtype
        self._members: list[_NodeState] = []
        self._substitute: TensorRef | None = None
        self._checked = False

    def substitute(self, ref: TensorRef) -> None:
        """Name the scope's output that ``served`` stands in for while training.

        Raises:
            GraphError: called twice, ``ref`` is not an output of a node made in this scope,
                or that node is not stateless: a stand-in serves a pure function of its
                inputs, which owns no state the served output could not carry.
        """
        graph = self._graph
        if self._substitute is not None:
            raise GraphError(
                f"stand-in for {self.served}: substitute() already named "
                f"{graph.ref_key(self._substitute)}; a scope substitutes one output"
            )
        if not isinstance(ref, TensorRef):
            raise GraphError(f"substitute() expects a node output, got {type(ref).__name__}")
        state = graph._by_node[ref.node]
        if state not in self._members:
            raise GraphError(
                f"stand-in for {self.served}: {graph.ref_key(ref)} is not an output of a node "
                f"made in the scope"
            )
        if state.stand_in_kind != "stateless":
            raise GraphError(
                f"stand-in for {self.served}: {state.name} is {state.stand_in_kind}; the "
                f"substitute's producer must be stateless (a Node)"
            )
        state.substitutes = (self, ref.attr)
        self._substitute = ref

    @property
    def served(self) -> str:
        """The served output, ``'node.attr'``."""
        return self._graph.ref_key(self._served)

    @property
    def substitute_key(self) -> str:
        """The substitute output, ``'node.attr'``."""
        if self._substitute is None:
            raise GraphError(f"stand-in for {self.served}: no substitute() named yet")
        return self._graph.ref_key(self._substitute)

    @property
    def members(self) -> tuple[str, ...]:
        """The names of the nodes made in the scope, in build order."""
        return tuple(state.name for state in self._members)

    def _check(self, value: torch.Tensor, key: str) -> torch.Tensor:
        if not self._checked:
            self._require(value, key)
            self._checked = True
        return value

    def _require(self, value: torch.Tensor, key: str) -> None:
        if tuple(value.shape[1:]) != self.shape or value.dtype != self.dtype:
            raise GraphError(
                f"stand-in: {key} is per-env {tuple(value.shape[1:])}/{value.dtype}; "
                f"the scope declares {self.shape}/{self.dtype}, which {self.served} and "
                f"{self.substitute_key} must both carry"
            )


class Graph:
    def __init__(
        self, name: str, profile: Any = None, info: Any = None, deploy: DeployBuild | None = None
    ) -> None:
        self.name = name
        self.profile = profile
        self.info = info  # construction context (num_envs, device, ...)
        self.device = getattr(info, "device", None)
        self._deploy = deploy  # DeployBuild spec (None = full build)
        self.warnings = []
        self._phase = "capture"  # capture -> live
        self._nodes = []  # registration order
        self._by_node = {}  # node -> _NodeState
        self._names = set()
        self._externals = {}  # name -> ExternalInput
        self._readers = {}  # producer (_NodeState|ExternalInput) -> {consumer _NodeState}
        self._stage_stack = []  # (state, stage)
        self._resolving = set()  # gray set (stateless/idempotent runs)
        self._entry = None  # active Program entry name
        self._entry_reads = {}  # entry -> {"node.attr"}
        self._entry_steps = {}  # entry -> {node name: steps so far, every cycle}
        self._observed = set()  # (consumer, "node.attr", stage)
        self._consumed = set()  # "node.attr" / external names wired to anything
        self._released = False  # buffers dropped: stages, resets, reads refuse
        self._programs: WeakSet[Program] = WeakSet()
        self._captures: WeakSet[CapturedTick] = WeakSet()
        self._capture_devices: set[torch.device] = set()
        self._stand_in: StandIn | None = None  # the open stand_in() scope
        self._stand_ins: list[StandIn] = []

    # ── capture: registration & declarations ────────────────────────────

    def _register_node(self, node: _NodeBase, cls: type) -> _NodeState:
        if self._phase != "capture":
            raise GraphError(
                "graph is finalized — nodes are constructed inside the build() block only"
            )
        kind = cls._dx_kind
        if kind is None:
            raise GraphError(f"{cls.__name__} does not declare a node kind")
        self._check_kind_methods(cls, kind)
        if self._stand_in is not None and self._deploy is None and kind != "inert":
            raise GraphError(
                f"{cls.__name__} constructed directly inside a stand-in scope: the scope's "
                f"nodes are made with NodeCfg.make(), which training registers unconstructed"
            )
        name = self._unique_name(cls.__name__)
        self._names.add(name)
        state = _NodeState(
            self, node, name, kind, has_refresh=getattr(cls, "refresh", None) is not None
        )
        self._nodes.append(state)
        self._by_node[node] = state
        return state

    @staticmethod
    def _check_kind_methods(cls: type, kind: str) -> None:
        has = {
            s: getattr(cls, s, None) is not None
            for s in (
                "compute",
                "refresh",
                "step",
                "reset",
                "adopt",
                "get_state",
                "set_state",
                "detach",
            )
        }

        def forbid(stage: str, why: str) -> None:
            if has[stage]:
                raise GraphError(f"{cls.__name__} ({kind}) must not define {stage}() — {why}")

        def require(stage: str, why: str) -> None:
            if not has[stage]:
                raise GraphError(f"{cls.__name__} ({kind}) must define {stage}() — {why}")

        if (
            kind != "inert"
            and getattr(cls, "bind_scene", None) is not None
            and getattr(cls, "setup_scene", None) is None
        ):
            # The scene-node set is keyed on setup_scene() alone
            # (Program._scene_states). A bind_scene() on a class outside
            # that set would never be called by Program.bind_scene(): dead
            # code that looks like swap support. Same shape as the
            # stage-method checks below — refuse at registration.
            raise GraphError(
                f"{cls.__name__} ({kind}) defines bind_scene() without "
                f"setup_scene() — only scene nodes (setup_scene) are bound "
                f"on a live-stage swap, so this hook could never run; "
                f"define setup_scene() or drop bind_scene()"
            )
        if kind == "stateless":
            require("compute", "a stateless node is a pure function of its inputs")
            forbid("reset", "it owns no state to seed")
            forbid("refresh", "nothing maintains its outputs but compute()")
            forbid("step", "step() is for progressive state")
            forbid("adopt", "it owns no state to seed from the world")
            forbid(
                "get_state", "hidden carryable state on a pure function breaks the memo contract"
            )
            forbid(
                "set_state", "hidden carryable state on a pure function breaks the memo contract"
            )
        elif kind == "idempotent":
            require("reset", "owned state must be seedable")
            forbid("compute", "its outputs ARE its state; derived values live in a Node")
            forbid("step", "an idempotent sync is refresh(), not a transition")
        elif kind == "progressive":
            require("reset", "owned state must be seedable")
            require("step", "step() IS the progression")
            forbid("compute", "its outputs ARE its state; derived values live in a Node")
            forbid("refresh", "a transition is step(), not an idempotent sync")
        elif kind == "inert":
            pass  # deploy-build stand-in: no stage contract
        else:
            raise GraphError(f"{cls.__name__}: unknown node kind {kind!r}")

    def _declare_output(self, node: _NodeBase, attr: str, decl: OutTensor) -> None:
        state = self._by_node[node]
        if self._phase != "capture":
            raise GraphError(f"{state.name}.{attr}: outputs are declared in __init__")
        if attr in state.inputs:
            raise GraphError(f"{state.name}.{attr} is already a wired input")
        if attr in state.slots:
            raise GraphError(f"{state.name}.{attr} declared twice")
        state.slots[attr] = _Slot(decl, device=self.device)

    def _declare_input(self, node: _NodeBase, attr: str, binding: _Binding) -> None:
        state = self._by_node[node]
        if self._phase != "capture":
            raise GraphError(f"{state.name}.{attr}: inputs are wired in __init__")
        if attr in state.slots:
            raise GraphError(f"{state.name}.{attr} is already a declared output")
        state.inputs[attr] = binding

    def _unique_name(self, base: str) -> str:
        if base not in self._names:
            return base
        i = 2
        while f"{base}#{i}" in self._names:
            i += 1
        return f"{base}#{i}"

    def _rename(self, node: _NodeBase, name: str) -> None:
        state = self._by_node[node]
        if not isinstance(name, str) or not name:
            raise GraphError(f"{state.name}: node name must be a non-empty str, got {name!r}")
        if name == state.name:
            return  # an explicit name equal to the auto-derived one is not a collision
        if name in self._names:
            raise GraphError(f"node name {name!r} already in use")
        self._names.discard(state.name)
        self._names.add(name)
        state.name = name

    def _add_refresh_edge(self, node: _NodeBase, ref: TensorRef, cls: type | None = None) -> None:
        """``cls``: the real class of a stand-in's training shell, whose kind is checked."""
        state = self._by_node[node]
        kind = state.kind if cls is None else cls._dx_kind
        has_refresh = (
            state.has_refresh if cls is None else getattr(cls, "refresh", None) is not None
        )
        if kind != "idempotent" or not has_refresh:
            raise GraphError(
                f"refresh_on= is only for an IdempotentStatefulNode that "
                f"defines refresh(); {state.name} is {kind}"
                + ("" if kind != "idempotent" else " without refresh()")
            )
        if not isinstance(ref, TensorRef):
            raise GraphError(
                f"refresh_on= expects a node output reference, got {type(ref).__name__}"
            )
        state.refresh_sources.append(ref)

    def _served_for(self, state: _NodeState, attr: str) -> TensorRef | None:
        """The served output that ``state.attr`` is in training, when it is a substitute."""
        substitutes = state.substitutes
        if self._deploy is None and substitutes is not None and attr == substitutes[1]:
            return substitutes[0]._served
        return None

    def _executes(self, state: _NodeState, attr: str) -> _NodeState:
        """The node whose readers depend on ``state.attr`` at run time: a substitute's readers
        in training are its served node's, so its pins and touches invalidate from there."""
        served = self._served_for(state, attr)
        return state if served is None else self._by_node[served.node]

    def _open_stand_in(
        self, served: TensorRef, shape: Sequence[int], dtype: torch.dtype
    ) -> StandIn:
        if self._phase != "capture":
            raise GraphError("stand_in() opens inside the build() block")
        if self._stand_in is not None:
            raise GraphError(
                f"stand_in() inside the stand-in scope for {self._stand_in.served}: scopes "
                f"do not nest"
            )
        if not isinstance(served, TensorRef) or served.node not in self._by_node:
            raise GraphError(
                f"stand_in(serves=...) expects an output of a node of this graph, got "
                f"{type(served).__name__}"
            )
        state = self._by_node[served.node]
        if served.attr not in state.slots:
            raise GraphError(f"stand_in(serves=...): {state.name} has no output {served.attr!r}")
        if any(state.name in scope.members for scope in self._stand_ins):
            raise GraphError(
                f"stand_in(serves={state.name}.{served.attr}): {state.name} belongs to an "
                "earlier stand-in scope; the served producer must be outside every scope"
            )
        if self._deploy is not None and state.kind != "inert":
            raise GraphError(
                f"stand_in(serves={state.name}.{served.attr}): {state.name} is a member of "
                f"deploy build {self._deploy.process!r}; a served node runs only in training"
            )
        if not all(isinstance(n, int) and not isinstance(n, bool) for n in shape):
            raise GraphError(f"stand_in(shape=...) expects ints, got {tuple(shape)!r}")
        if not isinstance(dtype, torch.dtype):
            raise GraphError(f"stand_in(dtype=...) expects a torch.dtype, got {dtype!r}")
        scope = StandIn(self, served, tuple(shape), dtype)
        self._stand_in = scope
        self._stand_ins.append(scope)
        return scope

    def _close_stand_in(self, scope: StandIn) -> None:
        self._stand_in = None
        if scope._substitute is None:
            raise GraphError(
                f"stand-in scope for {scope.served} closed without substitute(): name the "
                f"output {scope.served} stands in for"
            )

    def _add_stand_in_member(self, scope: StandIn, node: _NodeBase, cls: type) -> None:
        """Record a node made in the open scope; its kind is the real class's."""
        state = self._by_node[node]
        state.stand_in_kind = cls._dx_kind
        scope._members.append(state)

    def _wire_shell(
        self,
        node: _NodeBase,
        cls: type,
        env: Any,
        wiring: dict[str, Any],
        refresh_on: TensorRef | None,
    ) -> None:
        """Keep a training shell's wiring as written: the deployment view reads it. A plain
        (non-wiring) argument has no edge and is dropped with the class it was for. The
        class's kind contract and its constructor's arguments are checked as its
        construction would, which only a deploy build performs."""
        kind = cls._dx_kind
        if kind is None:
            raise GraphError(f"{cls.__name__} does not declare a node kind")
        self._check_kind_methods(cls, kind)
        scope = self._stand_in
        assert scope is not None  # make() wires a shell only inside an open scope
        leading = (None,) if env is None else (None, env)  # the cfg, and env when given
        try:
            inspect.signature(cls).bind(*leading, **wiring)
        except TypeError as error:
            raise GraphError(
                f"{cls.__name__} in the stand-in scope for {scope.served}: its constructor "
                f"refuses this wiring ({error})"
            ) from None
        for attr, value in wiring.items():
            if is_binding(value):
                self._declare_input(node, attr, value)
        if refresh_on is not None:
            self._add_refresh_edge(node, refresh_on, cls)

    def stand_ins(self) -> list[StandIn]:
        """The stand-in scopes of this build, in build order."""
        return list(self._stand_ins)

    def _add_external(
        self, name: str, shape: Sequence[int] | None = None, dtype: torch.dtype | None = None
    ) -> ExternalInput:
        if self._phase != "capture":
            raise GraphError("externals are declared inside the build() block")
        if name in self._externals:
            raise GraphError(f"external {name!r} already declared")
        ext = ExternalInput(self, name, shape, dtype)
        self._externals[name] = ext
        return ext

    # ── finalize ─────────────────────────────────────────────────────────

    def finalize(self) -> None:
        if self._phase != "capture":
            raise GraphError("finalize() already ran")

        def each_ref(binding: _Binding) -> Iterator[TensorRef | ExternalInput]:
            items = binding if isinstance(binding, (list, tuple)) else [binding]
            for item in items:
                if isinstance(item, Feedback):
                    if item.target is None:
                        raise GraphError(
                            "unconnected Feedback() — every connector must "
                            "close with fb.connect(producer.output) before "
                            "the build block ends"
                        )
                    target_state = self._by_node[item.target.node]
                    if target_state.kind == "stateless" and not item.allow_stateless:
                        raise GraphError(
                            f"feedback => owned: Feedback connected to "
                            f"{target_state.name}.{item.target.attr}, which is "
                            f"a stateless output — nothing seeds it on cycle 0. "
                            f"Target owned state, or declare the exception with "
                            f"Feedback(allow_stateless=True)"
                        )
                    yield item.target
                elif isinstance(item, (TensorRef, ExternalInput)):
                    yield item
                else:  # pragma: no cover — is_binding() gates this
                    raise GraphError(f"bad binding {item!r}")

        consumed_key = self.ref_key

        def execution_key(ref: TensorRef | ExternalInput) -> _NodeState | ExternalInput:
            if isinstance(ref, ExternalInput):
                return ref
            return self._executes(self._by_node[ref.node], ref.attr)

        for state in self._nodes:
            # A shell (only training builds give an inert node wiring) never runs: its
            # wiring is the deployment view alone, with no execution edge.
            shell = state.kind == "inert"
            for binding in state.inputs.values():
                for ref in each_ref(binding):
                    if not shell:
                        self._readers.setdefault(execution_key(ref), set()).add(state)
                    self._consumed.add(consumed_key(ref))
            for ref in state.refresh_sources:
                if not shell:
                    self._readers.setdefault(execution_key(ref), set()).add(state)
                self._consumed.add(consumed_key(ref))
            if state.kind == "idempotent" and state.has_refresh and not state.refresh_sources:
                incoming = any(state in readers for readers in self._readers.values())
                if not incoming:
                    self.warnings.append(
                        f"{state.name} defines refresh() but nothing can ever "
                        f"dirty it (no refresh_on=, no wired inputs) — it will "
                        f"never refresh"
                    )
        self._phase = "live"

    # ── reads, writes, resolution ────────────────────────────────────────

    def _current_state(self) -> _NodeState | None:
        return self._stage_stack[-1][0] if self._stage_stack else None

    def _read_output(self, node: _NodeBase, attr: str) -> torch.Tensor | TensorRef | InertValue:
        state = self._by_node[node]
        if self._phase == "capture":
            return TensorRef(node, attr)
        current = self._current_state()
        if current is state:
            # own-state read inside the node's own stage: current (pre-write)
            # value, no resolution — the Gauss-Seidel rule (prev_q semantics).
            return self._buffer_of(state, attr)
        if current is not None:
            raise GraphError(
                f"inside a stage, read inputs through self.<name> — "
                f"{current.name}.{self._stage_stack[-1][1]}() tried to read "
                f"{state.name}.{attr} through a handle"
            )
        return self._resolve(state, attr)

    def _read_input(self, node: _NodeBase, attr: str) -> Any:
        state = self._by_node[node]
        if self._phase == "capture":
            raise GraphError(
                f"{state.name}.{attr} resolves only after finalize — inputs "
                f"are not readable during capture"
            )
        current = self._current_state()
        if current is not state:
            raise GraphError(
                f"{state.name}.{attr} is an input — it resolves inside "
                f"{state.name}'s stage methods; from outside, read the "
                f"producer's output"
            )
        stage = self._stage_stack[-1][1]
        return self._resolve_binding(state.inputs[attr], state, stage)

    def _resolve_binding(self, binding: _Binding, consumer: _NodeState, stage: str) -> Any:
        if isinstance(binding, (list, tuple)):
            return [self._resolve_binding(b, consumer, stage) for b in binding]
        if isinstance(binding, Feedback):
            binding = binding.target
        if isinstance(binding, ExternalInput):
            self._record(consumer, binding.name, stage)
            return binding._read()
        producer = self._by_node[binding.node]
        self._record(consumer, f"{producer.name}.{binding.attr}", stage)
        return self._resolve(producer, binding.attr)

    def _record(self, consumer: _NodeState | None, key: str, stage: str) -> None:
        self._observed.add((consumer.name if consumer else None, key, stage))
        if self._entry is not None:
            self._entry_reads.setdefault(self._entry, set()).add(key)

    def _resolve(self, state: _NodeState, attr: str) -> torch.Tensor | InertValue:
        """The pull. Progressive: return the buffer, always. Idempotent:
        lazily refresh if dirty. Stateless: compute if stale. A pinned attr
        short-circuits everything: consumers get the pinned tensor itself
        (object identity preserved) and the producer never runs."""
        pin = state.pins.get(attr)
        if pin is not None:
            self.track_capture()
            if self._entry is not None and self._current_state() is None:
                self._record(None, f"{state.name}.{attr}", "entry")
            return pin
        if state.kind == "inert":
            if self._deploy is None:
                # a stand-in's training shell: only its substitute output resolves, as the
                # output it stands in for
                substitutes = state.substitutes
                if substitutes is not None and attr == substitutes[1]:
                    scope = substitutes[0]
                    served = scope._served
                    value = self._resolve(self._by_node[served.node], served.attr)
                    return scope._check(value, scope.served)
                msg = (
                    f"{state.name}.{attr} belongs to a stand-in scope, which training "
                    f"registers unconstructed; only its substitute output resolves there"
                )
            else:
                msg = (
                    f"{state.name}.{attr} is inert (non-member of deploy build "
                    f"{self._deploy.process!r}) and not pinned — every cross-boundary read "
                    f"must be a declared cut, supplied with pin() before running"
                )
            if self._current_state() is None:
                # entry-level read: dead by construction when it only flows
                # into inert calls; the sentinel raises on any real use
                return InertValue(msg)
            raise GraphError(msg)  # a member consumed an undeclared cut
        if state.kind == "idempotent":
            if state.refresh_needed and state.has_refresh:
                state.node.refresh()
        elif state.kind == "stateless":
            if state.stale:
                state.node.compute()
        if self._entry is not None and self._current_state() is None:
            self._record(None, f"{state.name}.{attr}", "entry")
        substitutes = state.substitutes
        if substitutes is not None and attr == substitutes[1]:
            return substitutes[0]._check(self._buffer_of(state, attr), f"{state.name}.{attr}")
        return self._buffer_of(state, attr)

    def _buffer_of(self, state: _NodeState, attr: str) -> torch.Tensor:
        self.track_capture()
        if self._released:
            raise self._released_error(f"reading {state.name}.{attr}")
        buf = state.slots[attr].buffer
        if buf is None:
            hint = (
                "compute() did not assign it"
                if state.kind == "stateless"
                else "reset() has not seeded it — call graph.reset() first, "
                "or declare OutTensor(shape=...)"
            )
            raise GraphError(f"{state.name}.{attr} has no value: {hint}")
        return buf

    def _write_output(self, node: _NodeBase, attr: str, value: torch.Tensor) -> None:
        state = self._by_node[node]
        current = self._current_state()
        if current is not state:
            raise GraphError(
                f"{state.name}.{attr} can only be assigned inside {state.name}'s own stage methods"
            )
        if not isinstance(value, torch.Tensor):
            raise GraphError(f"{state.name}.{attr} expects a tensor, got {type(value).__name__}")
        slot = state.slots[attr]
        if slot.buffer is None:
            slot.buffer = value.detach().clone()
        else:
            if slot.buffer.shape != value.shape or slot.buffer.dtype != value.dtype:
                raise GraphError(
                    f"strict-copy: {state.name}.{attr} is "
                    f"{tuple(slot.buffer.shape)}/{slot.buffer.dtype}, got "
                    f"{tuple(value.shape)}/{value.dtype}"
                )
            if value.device != slot.buffer.device:
                # buffers exist for capture/address identity — a silent
                # cross-device copy_ every write defeats that and hides
                # a placement bug
                raise GraphError(
                    f"strict-copy: {state.name}.{attr} lives on "
                    f"{slot.buffer.device}, got a {value.device} tensor "
                    f"— move the value (or build the graph on that "
                    f"device)"
                )
            slot.buffer.copy_(value)

    # ── stages & write propagation ───────────────────────────────────────

    def _run_stage(
        self,
        node: _NodeBase,
        stage: str,
        impl: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        self.track_capture()
        state = self._by_node[node]
        if self._phase == "capture":
            raise GraphError(f"{state.name}.{stage}() cannot run during capture")
        if self._released:
            raise self._released_error(f"{state.name}.{stage}()")
        if stage in ("compute", "refresh"):
            if state in self._resolving:
                raise CycleError(
                    f"dependency cycle through {state.name}.{stage}() — break "
                    f"a stateless cycle with owned state and a Feedback()"
                )
            self._resolving.add(state)
        self._stage_stack.append((state, stage))
        try:
            result = impl(node, *args, **kwargs)
        finally:
            self._stage_stack.pop()
            self._resolving.discard(state)
        if stage == "compute":
            state.stale = False
        elif stage == "refresh":
            state.refresh_needed = False
            self._propagate(state)
        elif stage == "step":
            state.step_count += 1
            if self._entry is not None:
                counts = self._entry_steps.setdefault(self._entry, {})
                counts[state.name] = counts.get(state.name, 0) + 1
            self._propagate(state)
        elif stage == "reset":
            # Clean after seed — the rule and its one escape are defined on
            # IdempotentStatefulNode.refresh_after_reset; this is the
            # reset() application of it.
            if not getattr(node, "refresh_after_reset", False):
                state.refresh_needed = False
            self._propagate(state)
        elif stage == "bind_scene":
            # Binding to a live stage may seed owned state recovered from
            # the stage (e.g. the table pose read-back) — the same write
            # semantics as a reset seed, INCLUDING the clean-after-seed
            # rule (IdempotentStatefulNode.refresh_after_reset governs all
            # four seeding stages): a pending refresh would overwrite the
            # bind seed on the next resolving read, so cancel it unless the
            # node declares its seeds do not cover the refresh-fed outputs.
            if not getattr(node, "refresh_after_reset", False):
                state.refresh_needed = False
            self._propagate(state)
        elif stage in ("adopt", "set_state"):
            # Swap-continuity seeds: adopt reads the live world into owned
            # buffers; set_state applies carried logical state. Both are
            # reset-shaped writes — readers must see the new values — and
            # both fall under the clean-after-seed rule and its escape
            # (IdempotentStatefulNode.refresh_after_reset).
            if not getattr(node, "refresh_after_reset", False):
                state.refresh_needed = False
            self._propagate(state)
        elif stage in ("get_state", "detach"):
            pass  # pure reads: no dirty semantics
        else:
            raise GraphError(f"{state.name}: unknown stage {stage!r}")
        return result

    def _propagate(self, origin: _NodeState | ExternalInput) -> None:
        """Rule 4. A write at `origin` invalidates downstream: through
        stateless memos, INTO idempotent state, stops at progressive state.
        Held nodes (no refresh()) cannot change, so nothing propagates
        through them either."""
        frontier = list(self._readers.get(origin, ()))
        seen = set()
        while frontier:
            state = frontier.pop()
            if state in seen:
                continue
            seen.add(state)
            if state.kind == "stateless":
                state.stale = True
                frontier.extend(self._readers.get(state, ()))
            elif state.kind == "idempotent" and state.has_refresh:
                state.refresh_needed = True
                frontier.extend(self._readers.get(state, ()))
            # held idempotent and progressive: stop.

    # ── driver surface ───────────────────────────────────────────────────

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if self._phase != "live":
            raise GraphError("reset() runs after the build block finalizes")
        if self._released:
            raise self._released_error("reset()")
        for state in self._nodes:
            if state.kind in ("idempotent", "progressive"):
                state.node.reset(env_ids)

    # ── release ──────────────────────────────────────────────────────────

    def register_program(self, program: Program) -> None:
        """Track sharing Programs without extending their lifetime."""
        self._programs.add(program)

    def track_capture(self) -> None:
        """Record this graph's buffer access during CUDA capture."""
        record_owner(self)

    def register_capture(self, capture: CapturedTick) -> None:
        """Associate a recording with its buffers and pending device work."""
        if self._released:
            raise self._released_error("capture registration")
        self._captures.add(capture)
        self._capture_devices.add(capture.stream.device)

    @property
    def released(self) -> bool:
        """True once the buffers were released (``Program.release_buffers()``
        or ``Program.detach()``)."""
        return self._released

    def _release_buffers(self) -> None:
        """Drop every engine-allocated buffer and latch the graph released.

        The latch is what keeps the release honest: a stage, a resolving
        read, ``reset()``, ``buffer()`` or an external's ``set()`` would
        otherwise re-allocate on the first touch and quietly grow the memory
        back under a ``released`` flag that still says True. Pins are the
        caller's objects and stay. A second call is a no-op.
        """
        if self._released:
            return
        if capture_in_progress():
            raise GraphError("release_buffers() cannot run during CUDA capture")
        # Replay launches on the caller's current stream, which need not be
        # the recording stream. Keep device history even for dropped captures
        # so their already-submitted work also finishes before buffers go away.
        for device in self._capture_devices:
            torch.cuda.synchronize(device)
        for capture in self._captures:
            capture.graph.reset()
        for state in self._nodes:
            for slot in state.slots.values():
                slot.buffer = None
        for ext in self._externals.values():
            ext._buffer = None
        for program in self._programs:
            program.warmup_returns.clear()
        self._released = True

    def _released_error(self, op: str) -> GraphError:
        return GraphError(
            f"graph {self.name!r} is released — release_buffers() or detach() "
            f"dropped its buffers, so {op} cannot run; introspection (wiring, trace, refs) "
            f"still works, build a new graph to compute again"
        )

    def program(
        self,
        *,
        expected_steps: dict[Any, int] | None = None,
        deployment: Any = None,
        regions: dict[str, set[str]] | None = None,
        **entries: Callable[..., Any] | None,
    ) -> Program:
        from ._program import Program

        get_observations = entries.get("get_observations")
        # Not plain truthiness (review 65208549): an EMPTY plan sequence
        # is an authoring error and must be loud, while a falsy NON-sequence
        # marker (dextrah's NO_DEPLOY) is the documented "deliberately does
        # not deploy" contract and skips.
        if (
            deployment is not None
            and self._deploy is None
            and isinstance(deployment, (list, tuple))
            and len(deployment) == 0
        ):
            raise GraphError(
                "program(deployment=[]) — an empty deployment plan declares "
                "nothing; declare processes, or pass None / an explicit "
                "no-deploy marker"
            )
        if deployment and self._deploy is None:
            if get_observations is None:
                # legitimate for attribute carriage (a program that
                # only ships the plan), but never SILENT: the policy-
                # obs deployability check cannot run without it.
                import warnings as _warnings

                _warnings.warn(
                    "program(deployment=...) without a "
                    "get_observations entry — policy-obs "
                    "deployability is NOT validated for this program",
                    RuntimeWarning,
                    stacklevel=2,
                )
            else:
                self._validate_policy_obs(deployment, regions, get_observations)
        return Program(
            self, entries, expected_steps=expected_steps, deployment=deployment, regions=regions
        )

    @contextlib.contextmanager
    def _ref_mode(self) -> Iterator[None]:
        """Scoped build-mode reads with attribution suppressed.

        Inside the scope, handle attribute reads return wiring refs
        (capture semantics) instead of resolving, stages cannot run, and
        nothing is recorded into entry-read/entry-step attribution — the
        policy-obs validation's window into get_observations' per-key
        provenance, guaranteed not to pollute the deployment plan's
        entry derivation."""
        phase, entry = self._phase, self._entry
        self._phase = "capture"
        self._entry = None
        try:
            yield
        finally:
            self._phase = phase
            self._entry = entry

    def _observation_refs(
        self,
        get_observations: Callable[..., Any],
    ) -> dict[str, Any]:
        return self._observation_result_refs(get_observations)[0]

    def _observation_result_refs(
        self,
        get_observations: Callable[..., Any],
    ) -> tuple[dict[str, Any], dict[str, TensorRef]]:
        """Invoke ``get_observations`` once under ``_ref_mode`` and return
        the role-keyed obs structure (attribute reads come back as refs).

        The shared invocation behind ``_validate_policy_obs`` and
        ``Program.observation_refs()``. Works on deploy builds too — reads
        on inert stand-ins return refs like any other capture-mode read.

        Enforced rule: ``get_observations`` is pure attribute reads —
        tensor math belongs in a node whose output the hook reads.
        It returns observations alone or a pair of observations and an auxiliary
        mapping of names to node-output refs.
        """
        with self._ref_mode():
            try:
                returned = get_observations()
            except Exception as exc:
                raise GraphError(
                    "get_observations failed under build-mode reads — the "
                    "hook must be pure attribute reads (no tensor math, no "
                    "step()); move computation into a node and read its "
                    f"output. Underlying error: {exc}"
                ) from exc
        if isinstance(returned, tuple) and len(returned) != 2:
            raise GraphError(
                "get_observations must return observations or (observations, auxiliary)"
            )
        obs = returned[0] if isinstance(returned, tuple) else returned
        if not isinstance(obs, dict) or "policy" not in obs:
            raise GraphError(
                "get_observations must return a role-keyed dict with a "
                f"'policy' entry, got {type(obs).__name__}"
            )
        aux = returned[1] if isinstance(returned, tuple) else {}
        if not isinstance(aux, dict) or any(not isinstance(ref, TensorRef) for ref in aux.values()):
            raise GraphError("auxiliary outputs must be a dict of node-output references")
        return obs, aux

    def _validate_policy_obs(
        self,
        deployment: Any,
        regions: dict[str, set[str]] | None,
        get_observations: Callable[..., Any],
    ) -> None:
        """Deployability check on the 'policy' obs role (training builds).

        Invokes ``get_observations`` once under ``_ref_mode`` — attribute
        reads return refs, so every policy channel carries its producing
        node — and asserts each policy ref is produced inside a robot-side
        (non-privileged) deployment region OR is a declared input of one:
        a privileged observation in the policy role would train a policy
        the robot cannot feed, while a declared input is a boundary
        crossing by definition (deploy supplies it — a stream, or a
        pinned frozen constant like the trained goal). ``deployment`` is
        the declared plan (processes exposing ``name``, ``privileged``
        and ``inputs``); ``regions`` maps process name to its validated
        node set.
        """
        if regions is None:
            raise GraphError(
                "program(deployment=...) on a training build requires "
                "regions= (the plan's validated process regions) so the "
                "policy obs can be checked for privileged leaks"
            )
        robot_side = set()
        declared_inputs = set()
        for process in deployment:
            if process.privileged:
                continue
            # regions are NAME-keyed sets (names are the export currency);
            # resolve to states here, at the engine boundary.
            robot_side |= {self._state_by_name(n) for n in regions[process.name]}
            for value in process.inputs.values():
                # only plain wiring refs can name a policy channel's
                # producer; multi-source/topic port values aren't refs.
                # NOTE: Sourced port values are skipped here (they carry
                # .wired, not ref identity) — if a goal ever moves from
                # Frozen to Sourced, admit Sourced.wired too or this
                # validation will reject the goal channel.
                if isinstance(value, TensorRef):
                    declared_inputs.add((self._by_node[value.node], value.attr))
        obs = self._observation_refs(get_observations)
        payload = obs["policy"]
        channels = payload if isinstance(payload, dict) else {"policy": payload}
        for key, ref in channels.items():
            if not isinstance(ref, TensorRef):
                raise GraphError(
                    f"policy observation {key!r} is not a node-output read "
                    f"(got {type(ref).__name__}) — get_observations must be "
                    f"pure attribute reads"
                )
            state = self._by_node[ref.node]
            if state in robot_side or (state, ref.attr) in declared_inputs:
                continue
            raise GraphError(
                f"policy observation {key!r} is produced by "
                f"'{state.name}.{ref.attr}', outside every robot-side "
                f"deployment region and not a declared input of one — a "
                f"deployed policy cannot compute or receive it. Privileged "
                f"signals belong in the critic/teacher roles; trained "
                f"constants must be declared (frozen) inputs of a "
                f"robot-side process"
            )

    def pin(self, ref: TensorRef | ExternalInput, tensor: torch.Tensor) -> None:
        """Capture-mode override: make ``ref`` resolve to ``tensor``.

        Zero-copy — consumers receive the pinned OBJECT (no strict-copy),
        which is what lets a tracer's wrapped tensors flow through
        member-node reads. While pinned, the producer never runs for that
        attr (an unseeded / never-computed producer is fine), and readers
        are invalidated like a write so memos recompute from the pinned
        value. The slot's real buffer is untouched underneath — own-stage
        writes still land there — and ``unpin()`` restores it.

        ``ref`` is a build-time reference: a ``TensorRef`` captured inside
        the build block (the deployment plan's currency) or an
        ``ExternalInput``. After ``release_buffers()``, new pins and pin
        replacements are refused. Existing pins stay readable and may
        still be removed with ``unpin()``.
        """
        if self._phase != "live":
            raise GraphError("pin() runs after the build block finalizes")
        if self._released:
            raise self._released_error("pin()")
        if not isinstance(tensor, torch.Tensor):
            raise GraphError(f"pin() expects a tensor, got {type(tensor).__name__}")
        if isinstance(ref, ExternalInput):
            base = ref._buffer
            if base is not None and (base.shape != tensor.shape or base.dtype != tensor.dtype):
                raise GraphError(
                    f"pin: external '{ref.name}' is "
                    f"{tuple(base.shape)}/{base.dtype}, got "
                    f"{tuple(tensor.shape)}/{tensor.dtype}"
                )
            ref._pin = tensor
            self._propagate(ref)
            return
        if not isinstance(ref, TensorRef):
            raise GraphError(
                f"pin() expects a TensorRef (captured during build) or an "
                f"ExternalInput, got {type(ref).__name__}"
            )
        state = self._by_node[ref.node]
        if ref.attr not in state.slots:
            raise GraphError(f"{state.name} has no output {ref.attr!r}")
        base = state.slots[ref.attr].buffer
        served = self._served_for(state, ref.attr)
        if served is not None:
            # a training shell holds no buffer: its substitute is the served output
            base = self._by_node[served.node].slots[served.attr].buffer
        if base is not None and (base.shape != tensor.shape or base.dtype != tensor.dtype):
            raise GraphError(
                f"pin: {state.name}.{ref.attr} is "
                f"{tuple(base.shape)}/{base.dtype}, got "
                f"{tuple(tensor.shape)}/{tensor.dtype}"
            )
        substitutes = state.substitutes
        if substitutes is not None and ref.attr == substitutes[1]:
            substitutes[0]._require(tensor, f"the pin of {state.name}.{ref.attr}")
        state.pins[ref.attr] = tensor
        self._propagate(self._executes(state, ref.attr))

    def touch(self, ref: TensorRef | ExternalInput) -> None:
        """Propagate invalidation for an in-place update.

        The deploy runtime feeds live inputs by ``copy_`` into the pinned
        cut buffers (static addresses — the CUDA-capture contract), which
        bypasses ``set()``'s dirty cascade. ``touch(ref)`` is that cascade,
        issued by the writer after the copy so eager memos recompute from
        the new value. Under whole-region capture this is unnecessary
        (replay reruns everything); it is load-bearing for eager ticks.
        """
        if self._phase != "live":
            raise GraphError("touch() runs after the build block finalizes")
        if isinstance(ref, ExternalInput):
            self._propagate(ref)
            return
        if not isinstance(ref, TensorRef):
            raise GraphError(
                f"touch() expects a TensorRef or an ExternalInput, got {type(ref).__name__}"
            )
        self._propagate(self._executes(self._by_node[ref.node], ref.attr))

    def unpin(self, ref: TensorRef | ExternalInput) -> None:
        """Remove a ``pin()`` override; readers are invalidated again and
        resolution returns to the producer's real buffer."""
        if isinstance(ref, ExternalInput):
            if ref._pin is None:
                raise GraphError(f"external '{ref.name}' is not pinned")
            ref._pin = None
            self._propagate(ref)
            return
        if not isinstance(ref, TensorRef):
            raise GraphError(
                f"unpin() expects a TensorRef or an ExternalInput, got {type(ref).__name__}"
            )
        state = self._by_node[ref.node]
        if ref.attr not in state.pins:
            raise GraphError(f"{state.name}.{ref.attr} is not pinned")
        del state.pins[ref.attr]
        self._propagate(self._executes(state, ref.attr))

    # ── introspection ────────────────────────────────────────────────────

    @property
    def nodes(self) -> dict[str, Any]:
        return {state.name: state.node for state in self._nodes}

    def observed_reads(self) -> set[tuple[str | None, str, str]]:
        return set(self._observed)

    @property
    def is_deploy_build(self) -> bool:
        """True when this graph was built under ``deploy=DeployBuild(...)``
        (non-member nodes are InertNode stand-ins)."""
        return self._deploy is not None

    def owner_of(self, ref: Ref | HasWired) -> str:
        """The producing node's NAME for a wiring ref — ``ref_key`` minus
        the attr. ExternalInputs have no owner and raise."""
        key = self.ref_key(ref)
        name, _, attr = key.rpartition(".")
        if not name:
            raise GraphError(f"owner_of(): {key!r} is an external input — no owning node")
        return name

    def reads(self, name: str) -> set[str]:
        """Every name-form key node ``name`` depends on — the closure
        traversal edges, ready for region derivation without touching
        engine internals: wiring bindings (lists flattened, Feedback edges
        resolved to their producing ref) plus ``refresh_on=`` sources.
        TensorRefs come back as ``'node.attr'``; ExternalInputs as their
        bare name (no dot — that is the discriminator)."""
        state = self._state_by_name(name)
        keys: set[str] = set()
        bindings = list(state.inputs.values())
        bindings.extend(state.refresh_sources)
        for binding in bindings:
            for b in binding if isinstance(binding, (list, tuple)) else [binding]:
                if isinstance(b, Feedback):
                    b = b.target
                if b is None:
                    continue
                keys.add(self.ref_key(b))
        return keys

    def readers_of(self, name: str) -> set[str]:
        """Names of the nodes that read any output of node ``name``."""
        state = self._state_by_name(name)
        return {s.name for s in self._readers.get(state, ())}

    def ref_key(self, ref: Ref | HasWired) -> str:
        """The canonical name-form key for a wiring ref — the inverse of
        ``ref()``: ``'node.attr'`` for a TensorRef (node name resolved via
        this graph), the bare name for an ExternalInput. Wrapper objects
        exposing the in-graph ref as ``.wired`` (a plan's Sourced port)
        are unwrapped first. Node names are the export currency, so this
        is how plan artifacts, sidecars, and port maps derive their keys."""
        ref = getattr(ref, "wired", ref)
        if isinstance(ref, ExternalInput):
            return ref.name
        if not isinstance(ref, TensorRef):
            raise GraphError(
                f"ref_key() expects a TensorRef or an ExternalInput, got {type(ref).__name__}"
            )
        state = self._by_node.get(ref.node)
        if state is None:
            raise GraphError(f"ref_key: {ref!r} is not a node of this graph")
        return f"{state.name}.{ref.attr}"

    def ref(self, key: str) -> TensorRef | ExternalInput:
        """Wiring ref by name: ``'node.attr'`` → TensorRef, a bare external
        name → the ExternalInput. The name-form deployment artifact's
        bridge back to wiring currency after finalize (pin/touch targets);
        a handle read would resolve instead."""
        if "." not in key:
            ext = self._externals.get(key)
            if ext is None:
                raise GraphError(f"no external named {key!r}")
            return ext
        node_name, _, attr = key.rpartition(".")
        state = self._state_by_name(node_name)
        if attr not in state.slots:
            raise GraphError(f"{node_name} has no output {attr!r}")
        return TensorRef(state.node, attr)

    def buffer(self, key: str) -> torch.Tensor:
        """Raw slot/external buffer by name — NO resolution. The capture
        runtime's output read: a replay has already rewritten every
        buffer, and resolving would eagerly re-run any member a reset
        left flagged stale. Prefer handle reads everywhere else."""
        if "." not in key:
            ext = self._externals.get(key)
            if ext is None:
                raise GraphError(f"no external named {key!r}")
            return ext._read()
        node_name, _, attr = key.rpartition(".")
        state = self._state_by_name(node_name)
        pinned = state.pins.get(attr)
        if pinned is not None:
            self.track_capture()
            return pinned
        if attr not in state.slots:
            raise GraphError(f"{node_name} has no output {attr!r}")
        served = self._served_for(state, attr)
        if served is not None:
            return self.buffer(self.ref_key(served))
        return self._buffer_of(state, attr)

    def entry_reads(self) -> dict[str, set[str]]:
        return {k: set(v) for k, v in self._entry_reads.items()}

    def entry_steps(self) -> dict[str, set[str]]:
        """Per-entry step attribution: which progressive nodes each Program
        entry stepped (recorded whenever entries run — the dry cycle
        populates it). The deployment plan derives each process's entry
        list from this: an entry belongs to a process's tick iff it steps
        a member node."""
        return {k: set(v) for k, v in self._entry_steps.items()}  # names only; counts stay internal

    def _binding_str(self, binding: _Binding) -> str:
        if isinstance(binding, (list, tuple)):
            return "[" + ", ".join(self._binding_str(b) for b in binding) + "]"
        if isinstance(binding, Feedback):
            target = binding.target
            producer = self._by_node[target.node]
            return f"feedback -> {producer.name}.{target.attr}"
        if isinstance(binding, ExternalInput):
            return f"external {binding.name}"
        producer = self._by_node[binding.node]
        return f"{producer.name}.{binding.attr}"

    def wiring(self) -> str:
        """Human-readable wiring dump, one block per node in build order."""
        lines = []
        for state in self._nodes:
            lines.append(f"{state.name}  [{state.kind}] {type(state.node).__name__}")
            for attr, binding in state.inputs.items():
                lines.append(f"    {attr} <- {self._binding_str(binding)}")
            for ref in state.refresh_sources:
                lines.append(f"    refresh_on <- {self._binding_str(ref)}")
            outs = ", ".join(state.slots) or "(none)"
            lines.append(f"    outputs: {outs}")
        if self._externals:
            lines.append("externals: " + ", ".join(self._externals))
        return "\n".join(lines)

    def _state_by_name(self, name: str) -> _NodeState:
        for state in self._nodes:
            if state.name == name:
                return state
        raise GraphError(f"no node named {name!r}")

    def trace(self, key: str) -> str:
        """Backward dependency trace from '<node>.<attr>'. Feedback edges are
        shown but not descended (they are the cycle breakers)."""
        node_name, _, attr = key.rpartition(".")
        state = self._state_by_name(node_name)
        if attr not in state.slots:
            raise GraphError(f"{node_name} has no output {attr!r}")
        lines = []

        def walk(state: _NodeState, attr: str, depth: int, visited: frozenset[str]) -> None:
            pad = "    " * depth
            lines.append(f"{pad}{state.name}.{attr}  [{state.kind}]")
            if state.name in visited:
                lines.append(f"{pad}    (revisited — not descended)")
                return
            visited = visited | {state.name}
            for in_attr, binding in state.inputs.items():
                items = binding if isinstance(binding, (list, tuple)) else [binding]
                for item in items:
                    if isinstance(item, Feedback):
                        lines.append(
                            f"{pad}    {in_attr} <- {self._binding_str(item)} "
                            f"(feedback — not descended)"
                        )
                    elif isinstance(item, ExternalInput):
                        lines.append(f"{pad}    {in_attr} <- external {item.name}")
                    else:
                        producer = self._by_node[item.node]
                        lines.append(f"{pad}    {in_attr} <-")
                        walk(producer, item.attr, depth + 2, visited)

        walk(state, attr, 0, frozenset())
        return "\n".join(lines)

    def check_wiring(self) -> str:
        """The dead-output scan + finalize warnings. An output is dead when
        no wiring consumes it AND no read has ever been observed (run the
        Program's dry cycle first so entry reads are recorded)."""
        warnings = list(self.warnings)
        observed = {key for (_consumer, key, _stage) in self._observed}
        for state in self._nodes:
            for attr in state.slots:
                key = f"{state.name}.{attr}"
                if key not in self._consumed and key not in observed:
                    warnings.append(f"dead output: {key} — no wired consumer and never read")
        for name in self._externals:
            if name not in self._consumed and name not in observed:
                warnings.append(f"external {name!r} is wired to nothing")
        header = f"check_wiring: {len(warnings)} warning(s)"
        return header if not warnings else header + "\n  " + "\n  ".join(warnings)


@contextlib.contextmanager
def build(
    name: str, profile: Any = None, info: Any = None, deploy: DeployBuild | None = None
) -> Iterator[Graph]:
    """Capture context: nodes constructed inside register to this graph;
    exit finalizes (Feedback + wiring checks). An exception inside the block
    unwinds the ambient context without finalizing, so a half-built graph
    cannot poison the next build.

    ``deploy``: a ``DeployBuild`` spec — the same builder code then
    constructs only the member nodes for real; everything else registers
    as an ``InertNode`` (see ``DeployBuild``)."""
    graph = Graph(name, profile=profile, info=info, deploy=deploy)
    _context.push(graph)
    try:
        yield graph
    except BaseException:
        _context.pop()
        raise
    else:
        _context.pop()
        graph.finalize()


@contextlib.contextmanager
def stand_in(serves: TensorRef, *, shape: Sequence[int], dtype: torch.dtype) -> Iterator[StandIn]:
    """Open a stand-in scope on the ambient graph (see ``StandIn``)::

        with engine.stand_in(serves=served.value, shape=(size,), dtype=torch.float32) as scope:
            source = SourceNodeCfg(...).make(env)
            substitute = SubstituteNodeCfg(...).make(value=source.value)
            scope.substitute(substitute.value)

    ``shape`` is the per-env shape, the env batch dimension left out. Nodes made inside
    are the scope's; the scope must name its ``substitute()`` before it closes.
    """
    graph = _context.current_graph()
    assert graph is not None  # current_graph() raises without a build context
    scope = graph._open_stand_in(serves, shape, dtype)
    try:
        yield scope
    except BaseException:
        graph._stand_in = None
        raise
    graph._close_stand_in(scope)


def external(
    name: str, shape: Sequence[int] | None = None, dtype: torch.dtype | None = None
) -> ExternalInput:
    """Declare a driver-set input on the ambient graph."""
    return _context.current_graph()._add_external(name, shape, dtype)


def _graph_of(ref: TensorRef | ExternalInput) -> Graph:
    if isinstance(ref, ExternalInput):
        return ref._graph
    if isinstance(ref, TensorRef):
        return ref.node._dx.graph
    raise GraphError(f"expected a TensorRef or an ExternalInput, got {type(ref).__name__}")


def pin(ref: TensorRef | ExternalInput, tensor: torch.Tensor) -> None:
    """Module-level ``Graph.pin`` — the graph is found from the ref, so
    plan-driven capture code needs no graph handle."""
    _graph_of(ref).pin(ref, tensor)


def unpin(ref: TensorRef | ExternalInput) -> None:
    """Module-level ``Graph.unpin``."""
    _graph_of(ref).unpin(ref)


def touch(ref: TensorRef | ExternalInput) -> None:
    """Module-level ``Graph.touch`` — invalidate after an in-place update
    of a pinned buffer (the deploy runtime's per-tick input apply)."""
    _graph_of(ref).touch(ref)
