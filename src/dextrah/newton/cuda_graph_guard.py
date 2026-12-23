"""Require CUDA graph replay for qualified Newton solvers.

Every native step component must hold a replayable graph after physics advances.
Fail if capture was disabled or a component executed eagerly.
"""

from __future__ import annotations


def require_cuda_graph_captured(
    solver_name: str,
    *,
    graph_captured: bool,
    replay_enabled: bool = True,
    details: str = "",
) -> None:
    """Raise once the runtime has decided against, or silently skipped, a CUDA graph.

    Args:
        solver_name: Newton solver configuration class name, for the message.
        graph_captured: Whether the runtime holds a replayable CUDA graph.
        replay_enabled: Whether ``step()`` will actually replay a captured graph (the
            runtime re-checks ``use_cuda_graph`` and the device every step).
        details: Runtime predicates to include in the message.

    Raises:
        RuntimeError: The solver is running eagerly.
    """
    if graph_captured and replay_enabled:
        return
    if graph_captured:
        why = "a graph was captured but step() will not replay it"
    else:
        why = "one or more physics step components have no captured graph"
    suffix = f" [{details}]" if details else ""
    raise RuntimeError(
        f"Newton solver {solver_name!r} requires CUDA graph capture, but the solver is running "
        f"eagerly: {why}.{suffix} Eager execution is not a qualified mode."
    )
