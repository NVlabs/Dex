"""Core value types and errors for the env-program engine.

The execution rules are in the ``_graph.py`` module docstring.
This module is dependency-free within the package so the node and graph
modules can both import it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any, NoReturn, Protocol

import torch

if TYPE_CHECKING:
    from ._graph import Graph


class GraphError(RuntimeError):
    """Misuse of the graph/authoring API (wiring, phases, declarations)."""


class CycleError(GraphError):
    """A stateless dependency cycle — break it with owned state + Feedback()."""


class AuditError(GraphError):
    """A runtime invariant violation (step counts, idempotence)."""


class DeployBuild:
    """Deploy-mode build spec, passed to ``engine.build(deploy=...)``.

    ``process`` names the deployed subgraph (a Process of the task's deployment plan);
    ``members`` is the set of node names that construct for real; every
    other cfg-made node constructs as an ``InertNode``: it still
    registers, names, and emits wiring refs during the build (so member
    bindings and the Process declarations wire identically to the full
    build), but it has no real class, costs nothing, and never runs. Its
    declared-cut outputs are supplied by ``pin()``. Membership alone
    decides: a ``requires_env`` node CAN be a member when the build
    carries a real env — that is the sim process, whose members are the
    privileged/scene region while the robotic-system regions go inert.
    Robot-process plans never list privileged members
    (validate_deployment rejects the absorption at training time).

    Direct-constructed nodes (a bare ``Tick()``) stay real — they are
    cheap by convention — and the Program audit is membership-filtered so
    their unstepped counters cannot trip it.
    """

    __slots__ = ("process", "members")

    def __init__(self, process: str, members: Iterable[str]) -> None:
        self.process = process
        self.members = frozenset(members)


class InertValue:
    """The ABSORBING dead-value sentinel of a deploy build.

    Yielded by any entry-level read of an un-pinned inert output (and by
    method lookups on inert nodes). The deployed tick calls EVERY training
    hook — non-member slices execute as dead code — so host-side Python on
    dead values (``.mean()``, arithmetic, dict packing, torch ops via
    ``__torch_function__``) must flow, not raise: every such operation
    yields the sentinel back, and the result dies in a discarded return.

    Absorption is for DATA flow only. The graph boundary still rejects
    sentinels loudly (strict-copy writes and ``external.set()`` demand
    real tensors; a member node reading an un-pinned inert input raises
    at resolve), and HOST CONTROL FLOW on a dead value is a real bug, so
    ``bool()``/``iter()``/``len()`` raise with the original cut message —
    a branch taken on garbage can never pass silently.
    """

    __slots__ = ("_msg",)

    def __init__(self, msg: str) -> None:
        object.__setattr__(self, "_msg", msg)

    def _absorb(self, *args: Any, **kwargs: Any) -> InertValue:
        return self

    def _raise(self, *args: Any, **kwargs: Any) -> NoReturn:
        raise GraphError(object.__getattribute__(self, "_msg"))

    def __getattr__(self, name: str) -> InertValue:
        return self  # attributes and method lookups absorb

    def __setattr__(self, name: str, value: Any) -> None:
        pass  # dead-value mutation is dead too

    __call__ = __getitem__ = _absorb
    __setitem__ = _absorb
    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = _absorb
    __truediv__ = __rtruediv__ = __floordiv__ = __rfloordiv__ = _absorb
    __matmul__ = __rmatmul__ = __pow__ = __rpow__ = __mod__ = _absorb
    __neg__ = __pos__ = __abs__ = _absorb
    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = _absorb
    # control flow on a dead value is a bug — loud, with the cut message
    __bool__ = __iter__ = __len__ = __index__ = __int__ = __float__ = _raise

    def __hash__(self) -> int:
        return object.__hash__(self)

    @classmethod
    def __torch_function__(
        cls,
        func: Callable[..., Any],
        types: Iterable[type],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> InertValue:
        for a in args:
            if isinstance(a, InertValue):
                return a
        return InertValue("inert value in a torch op")

    def __repr__(self) -> str:
        return f"<InertValue: {object.__getattribute__(self, '_msg')}>"


class OutTensor:
    """Declares an output (on a stateless ``Node``) or owned state (on the
    stateful kinds). Assign it to an attribute in ``__init__``::

        self.out = OutTensor()

    ``shape``/``dtype`` are optional: when given, the buffer is pre-allocated
    at declaration (which supports indexed seeding, ``self.x[env_ids] = v``,
    on the very first reset); when omitted, the first *full* assignment
    allocates and later assignments strict-copy into the same buffer.
    """

    __slots__ = ("shape", "dtype")

    def __init__(
        self, shape: Sequence[int] | None = None, dtype: torch.dtype | None = None
    ) -> None:
        self.shape = tuple(shape) if shape is not None else None
        self.dtype = dtype


class TensorRef:
    """A reference to ``<node>.<attr>``, produced by reading a handle
    attribute during capture. Used as a wiring value; resolves to the live
    tensor after finalize."""

    __slots__ = ("node", "attr")

    def __init__(self, node: Any, attr: str) -> None:
        self.node = node
        self.attr = attr

    def __repr__(self) -> str:
        state = getattr(self.node, "_dx", None)
        name = state.name if state is not None else type(self.node).__name__
        return f"<ref {name}.{self.attr}>"


class Feedback:
    """The only way to reference a node defined further down the build
    function. Wire it as an ordinary input, then close it at the producer::

        fabric_q_fb = Feedback()
        obs = ObsCfg().make(fabric_q=fabric_q_fb, ...)
        ...
        fabric = FabricCfg(...).make(...)
        fabric_q_fb.connect(fabric.fabric_q)

    finalize() checks every Feedback is connected exactly once and that the
    target is OWNED state (feedback => owned — a backward reference is read
    before its producer runs, so only reset()-seeded state can carry it).
    ``allow_stateless=True`` is the declared escape hatch that lets a Feedback
    target stateless state.
    """

    __slots__ = ("target", "allow_stateless")

    def __init__(self, allow_stateless: bool = False) -> None:
        self.target = None
        self.allow_stateless = allow_stateless

    def connect(self, ref: TensorRef) -> None:
        if self.target is not None:
            raise GraphError(
                f"Feedback already connected to {self.target!r} — each "
                f"connector closes exactly once"
            )
        if not isinstance(ref, TensorRef):
            raise GraphError(
                f"Feedback.connect() expects a node output reference "
                f"(<handle>.<attr> during capture), got {type(ref).__name__}"
            )
        self.target = ref

    def __repr__(self) -> str:
        return f"<Feedback -> {self.target!r}>" if self.target else "<Feedback (unconnected)>"


class ExternalInput:
    """An input the driver sets (``policy_actions``). Created via
    ``engine.external(name)`` inside the build block; wired like any handle
    attribute; written with ``.set(value)`` (a true write origin — it
    propagates cache invalidation downstream)."""

    __slots__ = ("_graph", "name", "_buffer", "_shape", "_dtype", "_pin")

    def __init__(
        self,
        graph: Graph,
        name: str,
        shape: Sequence[int] | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        self._graph = graph
        self.name = name
        self._shape = tuple(shape) if shape is not None else None
        self._dtype = dtype
        self._pin = None
        device = getattr(graph, "device", None)
        self._buffer = (
            torch.zeros(self._shape, dtype=dtype, device=device)
            if self._shape is not None
            else None
        )

    def set(self, value: torch.Tensor) -> None:
        self._graph.track_capture()
        if self._graph._phase != "live":
            raise GraphError(
                f"external '{self.name}'.set() is a driver operation — call it "
                f"after the build block finalizes"
            )
        if self._graph._released:
            raise self._graph._released_error(f"external '{self.name}'.set()")
        if self._pin is not None:
            raise GraphError(
                f"external '{self.name}' is pinned — the pin owns the value; unpin() before set()"
            )
        if not isinstance(value, torch.Tensor):
            raise GraphError(f"external '{self.name}' expects a tensor, got {type(value).__name__}")
        if self._buffer is None:
            self._buffer = value.detach().clone()
        else:
            if self._buffer.shape != value.shape or self._buffer.dtype != value.dtype:
                raise GraphError(
                    f"strict-copy: external '{self.name}' is "
                    f"{tuple(self._buffer.shape)}/{self._buffer.dtype}, got "
                    f"{tuple(value.shape)}/{value.dtype}"
                )
            self._buffer.copy_(value)
        self._graph._propagate(self)

    def write_(self, value: torch.Tensor) -> None:
        """In-place copy into the live buffer WITHOUT the dirty cascade.

        The captured-replay write: a recorded tick replays every kernel
        from fixed addresses, so the input apply must land in the exact
        buffer the capture read — never rebind — and must not trigger
        eager recomputes (the replay reruns everything). Writes into the
        pin when pinned (that is the address the capture read). For a
        normal driver write use ``set()``."""
        self._graph.track_capture()
        if self._graph._released:
            raise self._graph._released_error(f"external '{self.name}'.write_()")
        if not isinstance(value, torch.Tensor):
            raise GraphError(f"external '{self.name}' expects a tensor, got {type(value).__name__}")
        target = self._pin if self._pin is not None else self._buffer
        if target is None:
            raise GraphError(
                f"external '{self.name}'.write_() before any value exists — "
                f"set() it or declare a shape (external({self.name!r}, "
                f"shape=...))"
            )
        if target.shape != value.shape or target.dtype != value.dtype:
            raise GraphError(
                f"strict-copy: external '{self.name}' is "
                f"{tuple(target.shape)}/{target.dtype}, got "
                f"{tuple(value.shape)}/{value.dtype}"
            )
        target.copy_(value)

    def read(self) -> torch.Tensor:
        """The live value: the pin when pinned, else the buffer. No
        resolution and no side effects — an external has no producer."""
        return self._read()

    def _read(self) -> torch.Tensor:
        self._graph.track_capture()
        if self._pin is not None:
            return self._pin
        if self._graph._released:
            raise self._graph._released_error(f"reading external '{self.name}'")
        if self._buffer is None:
            raise GraphError(f"external '{self.name}' read before set() and has no declared shape")
        return self._buffer

    def __repr__(self) -> str:
        return f"<external {self.name}>"


# The wiring currency: what a node input can be bound to (single form).
# Sequences of Refs are also accepted by make() — see is_binding().
Ref = TensorRef | Feedback | ExternalInput


class HasWired(Protocol):
    """A wrapper exposing its in-graph ref as ``.wired`` (a plan's
    Sourced/Frozen port) — accepted anywhere a bare ref is."""

    wired: Ref


def is_binding(value: object) -> bool:
    """A wiring value: something a node input can be bound to."""
    if isinstance(value, (TensorRef, Feedback, ExternalInput)):
        return True
    if (
        isinstance(value, (list, tuple))
        and len(value) > 0
        and all(isinstance(v, (TensorRef, Feedback, ExternalInput)) for v in value)
    ):
        return True
    return False
