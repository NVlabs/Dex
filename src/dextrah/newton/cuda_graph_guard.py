"""Require CUDA graph replay for qualified Newton solvers.

The runtime can fall back to eager execution after a failed or skipped deferred
capture, even with ``use_cuda_graph=True``. Fail before that goes unnoticed.
"""

from __future__ import annotations


def require_cuda_graph_captured(
    solver_name: str,
    *,
    graph_captured: bool,
    capture_pending: bool,
    computes_seen: int,
    replay_enabled: bool = True,
    details: str = "",
) -> None:
    """Raise once the runtime has decided against, or silently skipped, a CUDA graph.

    Newton attempts a deferred capture inside the first physics step, so a pending capture on
    the first compute is expected. Pending on any later compute means the attempt never ran.

    Args:
        solver_name: Newton solver configuration class name, for the message.
        graph_captured: Whether the runtime holds a replayable CUDA graph.
        capture_pending: Whether capture has not been attempted yet.
        computes_seen: How many times the guard has run, including this call.
        replay_enabled: Whether ``step()`` will actually replay a captured graph (the
            runtime re-checks ``use_cuda_graph`` and the device every step).
        details: Runtime predicates to include in the message.

    Raises:
        RuntimeError: The solver is running eagerly.
    """
    if graph_captured and replay_enabled:
        return
    if capture_pending and computes_seen <= 1:
        return
    if graph_captured:
        why = "a graph was captured but step() will not replay it"
    elif capture_pending:
        why = "capture was deferred at setup and never attempted on the first step"
    else:
        why = "capture was attempted and failed; see 'Newton deferred CUDA graph capture failed'"
    suffix = f" [{details}]" if details else ""
    raise RuntimeError(
        f"Newton solver {solver_name!r} requires CUDA graph capture, but the solver is running "
        f"eagerly: {why}.{suffix} Eager execution is not a qualified mode."
    )
