"""Success chain: out-of-bounds, the success region, dwell time, the success metric, success
truncation and the termination aggregate.

Registers (in order): ``out_of_bounds``, ``in_success``, ``dwell``, ``success_metric``,
``success_trunc``, ``terminations``. Connects the curriculum's ``mean_success``
Feedback to the metric. ``tolerance`` is the goal tolerance: a number is held in the
region node's cfg (the lift), a ``Ref`` is wired to the node and read per env (a goal
owner publishing ``goal_tolerance (N,)``, the insertion task's seam). The out-of-bounds
box comes from a ``TableWorkspace`` (``table_workspace.py``), never typed by hand.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from dex_tensors.engine import Ref

from .nodes.episode import SuccessMetricNodeCfg, TimeInSuccessNodeCfg
from .nodes.success import (
    InSuccessRegionNodeCfg,
    OutOfBoundsNodeCfg,
    SuccessTruncatedNodeCfg,
    TerminationAggregatorNodeCfg,
)
from .table_workspace import TableWorkspace

if TYPE_CHECKING:
    from dex_tensors.engine import Feedback


class SuccessChain:
    """Goal error → success region → dwell / metric / truncation → terminations.

    Args:
        error: the object-to-goal error the region test reads.
        tolerance: the goal tolerance in metres — a number, held in the region node's
            cfg, or a ``Ref`` (0-d, ``(1,)`` or per-env ``(N,)``) wired to it.
        object_pos: the object position the bounds check reads.
        workspace: the ``TableWorkspace`` the out-of-bounds box is derived from.
        step_dt: the env step in seconds (the dwell integrator's dt).
        success_timeout: seconds in the region before a success truncation.
        truncate_on_success: whether a success truncation ends the episode.
        episode_timeout: the episode-state node's timeout signal.
        mean_success: the curriculum's Feedback onto the success metric.
        non_finite: a ``NonFiniteStateNode``'s flag ``(N,)``, which terminates its envs
            beside the bounds check; None for a task that builds no such guard.
    """

    def __init__(
        self,
        *,
        error: Ref,
        tolerance: float | int | Ref,
        object_pos: Ref,
        workspace: TableWorkspace,
        step_dt: float,
        success_timeout: float,
        truncate_on_success: bool,
        episode_timeout: Ref,
        mean_success: Feedback,
        non_finite: Ref | None = None,
    ) -> None:
        if not isinstance(workspace, TableWorkspace):
            raise TypeError(
                "SuccessChain: workspace must be a TableWorkspace (the out-of-bounds box is derived "
                "from the table and the spawn box, never typed by hand); got "
                f"{type(workspace).__name__}: {workspace!r}"
            )
        self.out_of_bounds = OutOfBoundsNodeCfg(**workspace.out_of_bounds()).make(
            object_pos=object_pos
        )
        if isinstance(tolerance, Ref):
            self.in_success = InSuccessRegionNodeCfg().make(error=error, goal_tolerance=tolerance)
        elif isinstance(tolerance, (int, float)) and not isinstance(tolerance, bool):
            self.in_success = InSuccessRegionNodeCfg(goal_tolerance=float(tolerance)).make(
                error=error
            )
        else:
            raise TypeError(
                "SuccessChain: tolerance is a number (held in the region node's cfg) or a Ref "
                f"(wired to it, read per env); got {type(tolerance).__name__}: {tolerance!r}"
            )
        self.dwell = TimeInSuccessNodeCfg(dt=step_dt).make(
            in_region=self.in_success.in_success_region
        )
        self.success_metric = SuccessMetricNodeCfg().make(
            in_region=self.in_success.in_success_region
        )
        mean_success.connect(self.success_metric.mean_success)
        self.success_trunc = SuccessTruncatedNodeCfg(success_timeout=success_timeout).make(
            time_in_success=self.dwell.time_in_success
        )
        self.terminations = TerminationAggregatorNodeCfg(
            truncate_on_success=truncate_on_success
        ).make(
            out_of_bounds=self.out_of_bounds.out_of_bounds,
            episode_timeout=episode_timeout,
            success_truncated=self.success_trunc.success_truncated,
            non_finite=non_finite,
        )

    def step(self) -> None:
        """The post-physics progression (``get_dones``): dwell, then the metric."""
        self.dwell.step()
        self.success_metric.step()
