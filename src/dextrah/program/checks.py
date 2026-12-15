"""Pure audit over a built program: the reset order.

It reads the engine's public surface only (``program.graph.nodes``,
``graph.reads``, ``graph.observed_reads``). The env runs it after its dry cycle, and the
CPU suite runs it on every registered case.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from dex_tensors.engine import (
    AuditError,
    Graph,
    IdempotentStatefulNode,
    Node,
    Program,
    ProgressiveStatefulNode,
)

STATEFUL_NODE_TYPES = (IdempotentStatefulNode, ProgressiveStatefulNode)


@dataclass(frozen=True)
class HeldBinding:
    """Owned state wired across the reset order: stateful ``consumer`` reads
    ``key`` (``node.attr``) whose owner is registered, and so reset, after it.
    Only a ``Feedback`` wires this, and the engine's contract for a Feedback
    is the held value — at reset, the end-of-episode value."""

    consumer: str
    key: str


class ResetOrderError(AuditError):
    """A reset read re-derived onto owned state whose owner resets later: directly from
    a refreshing owner, or through a re-deriving chain."""


def _owner(key: str) -> str:
    """The producing node's name of a ``node.attr`` key; empty for an external input."""
    return key.rpartition(".")[0]


def _refreshes(node: object) -> bool:
    """An idempotent node with a ``refresh()``: the engine re-syncs it on the next
    read while a refresh is pending, instead of returning what it holds."""
    return (
        isinstance(node, IdempotentStatefulNode)
        and getattr(type(node), "refresh", None) is not None
    )


class _ResetWave:
    """The reset order of one graph: which reads re-derive during a consumer's reset.

    ``graph.reset()`` resets stateful nodes in registration order; each reset
    clears the node's own pending refresh (unless it sets ``refresh_after_reset``)
    and then propagates — through stateless memos and into every idempotent node
    with a ``refresh()`` downstream, which it marks pending. So at a consumer's
    reset, a read of a node yields a value derived from the node's inputs when the
    node is stateless, or refreshing with a refresh pending: still pending from the
    cycle (registered after the consumer, or keeping it across its reset), or
    re-armed in this wave by a source resetting between it and the consumer.
    """

    def __init__(self, graph: Graph) -> None:
        self.graph = graph
        self.nodes = graph.nodes
        self.order = {name: index for index, name in enumerate(self.nodes)}

    def owner_of(self, key: str) -> str | None:
        """The producing node's name of a ``node.attr`` key; ``None`` for an external
        input, which nothing resets."""
        return _owner(key) or None

    def sources(self, name: str, seen: frozenset[str] = frozenset()) -> Iterator[str]:
        """Every stateful node whose write reaches ``name`` by propagation: directly,
        or through the stateless and refreshing nodes propagation passes through."""
        for key in sorted(self.graph.reads(name)):
            owner = self.owner_of(key)
            if owner is None or owner in seen:
                continue
            node = self.nodes[owner]
            if isinstance(node, STATEFUL_NODE_TYPES):
                yield owner
            if isinstance(node, Node) or _refreshes(node):
                yield from self.sources(owner, seen | {owner})

    def rederives(self, name: str, consumer: str) -> bool:
        """Whether ``consumer``'s reset reads ``name`` re-derived rather than held."""
        node = self.nodes[name]
        if isinstance(node, Node):
            return True
        if not _refreshes(node):
            return False  # held idempotent, progressive, or an inert stand-in
        start, end = self.order[name], self.order[consumer]
        if start > end or node.refresh_after_reset:
            return True
        return any(start < self.order[source] < end for source in self.sources(name))

    def roots(
        self, key: str, chain: tuple[str, ...], consumer: str
    ) -> Iterator[tuple[tuple[str, ...], str]]:
        """``(chain, key)`` of every owned tensor a read of ``key`` resolves onto
        during ``consumer``'s reset; ``chain`` names the re-deriving nodes passed.
        A stateful owner's key is a root whether it holds or re-derives: a
        refreshing owner re-derives from its own inputs and from what it owns
        outside the graph (a simulator source re-reads the sim its own reset has
        yet to write). A re-deriving owner's own reads are followed in turn, so
        the key read directly and the keys reached through it are judged alike."""
        owner = self.owner_of(key)
        if owner is None:
            return  # an external input: nothing resets it
        if isinstance(self.nodes[owner], STATEFUL_NODE_TYPES):
            yield chain, key
        if self.rederives(owner, consumer) and owner not in chain:
            for read in sorted(self.graph.reads(owner)):
                yield from self.roots(read, (*chain, owner), consumer)
        # an inert stand-in (deploy build) ends the chain: it never computes


def held_bindings(graph: Graph) -> tuple[HeldBinding, ...]:
    """Every stateful node's wired reads of held state registered after it, in
    registration order — the pairs a task relies on reading held. A later
    owner that re-derives on read (``_ResetWave.rederives``) is not listed."""
    wave = _ResetWave(graph)
    held = []
    for consumer, node in wave.nodes.items():
        if not isinstance(node, STATEFUL_NODE_TYPES):
            continue
        for key in sorted(graph.reads(consumer)):
            owner = wave.owner_of(key)
            if (
                owner is not None
                and isinstance(wave.nodes[owner], STATEFUL_NODE_TYPES)
                and wave.order[owner] > wave.order[consumer]
                and not wave.rederives(owner, consumer)
            ):
                held.append(HeldBinding(consumer, key))
    return tuple(held)


def check_reset_order(program: Program) -> tuple[HeldBinding, ...]:
    """Audit the recorded reset-stage reads against the reset order.

    Call after the dry cycle (``Program.setup()``), which records every read.
    ``graph.reset()`` resets nodes in registration order, so a reset-stage read
    reaching owned state registered after the consumer sees held state. Through
    the consumer's own binding onto a node that holds, that is the designed read
    (a ``Feedback`` holds by contract); onto or through a node that re-derives on
    read (``_ResetWave``: a stateless node, or a refreshing idempotent node whose
    refresh is pending when the consumer reads it) the consumer cannot know the
    value is held or unseeded: the pitfall this check exists for. A refreshing
    simulator source registered later is such a node whether read directly or
    through a chain — its refresh re-reads the sim its own reset has yet to write.

    Returns:
        The graph's held bindings (``held_bindings``), for pinning per task.

    Raises:
        AuditError: no reset-stage read was recorded at all — the dry cycle has
            not run, or every reset that reads is stubbed — so nothing was audited.
        ResetOrderError: a reset-stage read resolved onto owned state whose owner
            resets later, directly from a refreshing owner or through a
            re-deriving chain — held state, or a refreshing simulator source's own
            reading of the unreset sim; one line per consumer → chain → root.
    """
    graph = program.graph
    wave = _ResetWave(graph)
    reset_reads = sorted(
        (consumer, key)
        for consumer, key, stage in graph.observed_reads()
        if stage == "reset" and consumer is not None
    )
    if not reset_reads:
        raise AuditError(
            "check_reset_order: no reset-stage read was recorded, so nothing was audited "
            "— run Program.setup() (the dry cycle) first, on a build whose resets run"
        )
    problems = []
    for consumer, key in reset_reads:
        owner = wave.owner_of(key)
        if owner is None or not wave.rederives(owner, consumer):
            continue  # an external, or the consumer's own binding onto held state
        for chain, root_key in wave.roots(key, (), consumer):
            root = _owner(root_key)
            if wave.order[root] > wave.order[consumer]:
                problems.append(
                    " -> ".join((f"{consumer}.reset()", *chain, root_key))
                    + f" ({root}.reset() runs after {consumer}.reset())"
                )
    if problems:
        raise ResetOrderError(
            "reset order — "
            + "; ".join(problems)
            + ". A reset read that re-derives onto later-registered owned state — directly "
            "from a refreshing owner or through a chain — reads it held or unseeded: seed "
            "from info, read it in step(), or register the owner first."
        )
    return held_bindings(graph)
