"""The qualified Newton solvers must fail loud when the solver runs eagerly."""

from __future__ import annotations

import pytest

from dextrah.newton.cuda_graph_guard import require_cuda_graph_captured


def test_captured_graph_passes_at_any_step() -> None:
    for computes_seen in (1, 2, 500):
        require_cuda_graph_captured(
            "MJWarpSolverCfg",
            graph_captured=True,
            capture_pending=False,
            computes_seen=computes_seen,
        )


def test_pending_on_the_first_compute_is_expected() -> None:
    require_cuda_graph_captured(
        "MJWarpSolverCfg", graph_captured=False, capture_pending=True, computes_seen=1
    )


def test_pending_after_the_first_compute_means_capture_was_never_attempted() -> None:
    with pytest.raises(RuntimeError, match="never attempted.*\\[device='cuda:1'"):
        require_cuda_graph_captured(
            "MJWarpSolverCfg",
            graph_captured=False,
            capture_pending=True,
            computes_seen=2,
            details="device='cuda:1' use_cuda_graph=True",
        )


def test_captured_but_not_replayed_raises() -> None:
    with pytest.raises(RuntimeError, match="captured but step\\(\\) will not replay"):
        require_cuda_graph_captured(
            "MJWarpSolverCfg",
            graph_captured=True,
            capture_pending=False,
            computes_seen=3,
            replay_enabled=False,
        )


def test_failed_capture_raises_with_the_solver_name() -> None:
    with pytest.raises(RuntimeError, match="MJWarpSolverCfg.*attempted and failed"):
        require_cuda_graph_captured(
            "MJWarpSolverCfg", graph_captured=False, capture_pending=False, computes_seen=1
        )
