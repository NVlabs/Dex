"""The qualified Newton solvers must fail loud when the solver runs eagerly."""

import pytest

from dextrah.newton.cuda_graph_guard import require_cuda_graph_captured


def test_captured_graph_passes() -> None:
    require_cuda_graph_captured("MJWarpSolverCfg", graph_captured=True)


def test_missing_graph_raises_with_solver_and_runtime_details() -> None:
    with pytest.raises(RuntimeError, match="MJWarpSolverCfg.*no captured graph.*device='cuda:1'"):
        require_cuda_graph_captured(
            "MJWarpSolverCfg",
            graph_captured=False,
            details="device='cuda:1' use_cuda_graph=True",
        )


def test_captured_but_not_replayed_raises() -> None:
    with pytest.raises(RuntimeError, match=r"captured but step\(\) will not replay"):
        require_cuda_graph_captured("MJWarpSolverCfg", graph_captured=True, replay_enabled=False)
