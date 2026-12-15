"""Ambient capture context: the graph currently being built.

Node construction registers to the graph on top of this stack, which is what
lets ``Cfg().make(...)`` and bare ``Tick()`` work with no graph argument. The
stack is pushed/popped by ``engine.build()``; an exception inside the build
block unwinds it, so a half-built graph cannot poison the next build.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._core import GraphError

if TYPE_CHECKING:
    from ._graph import Graph

# Module-global build stack: build()/make() are SINGLE-THREADED by
# design — one process constructs one graph at a time. Concurrent
# builds from multiple threads would interleave registrations.
_STACK = []


def push(graph: Graph) -> None:
    _STACK.append(graph)


def pop() -> None:
    _STACK.pop()


def current_graph(required: bool = True) -> Graph | None:
    if _STACK:
        return _STACK[-1]
    if required:
        raise GraphError(
            "no active build() context — construct nodes inside "
            "`with dex_tensors.engine.build(...) as g:`"
        )
    return None
