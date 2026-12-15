"""``SuccessChain``'s goal tolerance: a number is held in the region node's cfg (today's path,
byte for byte — the lift pins it, ``n["in_success"].cfg.goal_tolerance == 0.1``); a ``Ref`` is
wired to the region node and read per env, so a goal owner that publishes ``goal_tolerance (N,)``
decides success env by env; anything else is refused by name.
"""

import pytest
import torch
from dex_tensors.engine import Feedback, build, external

from dextrah.program.bases import Info
from dextrah.tasks.nodes.success import InSuccessRegionNodeCfg
from dextrah.tasks.success_chain import SuccessChain
from dextrah.tasks.table_workspace import IDENTITY_XYZW, TableWorkspace

N = 4
STEP_DT = 1 / 30
# The KA table at its nominal pose; every object position below lies inside the derived box, so the
# chain's terminations and dwell come from the success inputs alone.
WORKSPACE = TableWorkspace(
    table_center=(-0.5725, 0.088, 0.235),
    table_half_extents=(0.3625, 0.58, 0.015),
    table_rotation_xyzw=IDENTITY_XYZW,
    table_max_trans=0.05,
    table_max_z_rotation=0.0,
    spawn_centers_xy=((-0.55, 0.1),),
    spawn_widths_xy=(0.5, 0.7),
)
ERROR = torch.tensor([0.1, 0.1, 0.1, 0.1])


def _chain(tolerance, *, wired: bool = False):
    """A SuccessChain on external inputs; ``wired`` wires a per-env tolerance external instead."""
    with build("success", info=Info(N, "cpu")) as graph:
        object_pos = external("object_pos", shape=(N, 3))
        error = external("error", shape=(N,))
        timeout = external("timeout", shape=(N,), dtype=torch.bool)
        tol = external("tolerance", shape=(N,)) if wired else None
        chain = SuccessChain(
            error=error,
            tolerance=tol if wired else tolerance,
            object_pos=object_pos,
            workspace=WORKSPACE,
            step_dt=STEP_DT,
            success_timeout=2.0,
            truncate_on_success=False,
            episode_timeout=timeout,
            mean_success=Feedback(),
        )
    object_pos.set(torch.tensor([[-0.55, 0.1, 0.5]] * N))
    timeout.set(torch.zeros(N, dtype=torch.bool))
    error.set(ERROR.clone())
    return graph, chain, tol


def test_wired_per_env_tolerance_reaches_the_region_node_and_decides_success_per_env() -> None:
    graph, chain, tol = _chain(None, wired=True)
    assert chain.in_success.cfg.goal_tolerance is None
    assert graph.reads("in_success") == {"error", "tolerance"}
    tol.set(torch.tensor([0.05, 0.5, 0.05, 0.5]))
    graph.reset()
    assert torch.equal(chain.in_success.in_success_region, torch.tensor([False, True, False, True]))
    # Downstream of the region node, the dwell integrates the per-env verdict.
    chain.step()
    assert torch.allclose(chain.dwell.time_in_success, torch.tensor([0.0, STEP_DT, 0.0, STEP_DT]))
    # The wire is live: a new per-env tolerance flips the verdict without a rebuild.
    tol.set(torch.tensor([0.5, 0.05, 0.5, 0.05]))
    assert torch.equal(chain.in_success.in_success_region, torch.tensor([True, False, True, False]))
    assert not chain.terminations.terminated.any()


@pytest.mark.parametrize("tolerance", [0.1, 1], ids=["float", "int"])
def test_number_tolerance_is_held_in_the_region_cfg_as_today(tolerance) -> None:
    graph, chain, _ = _chain(tolerance)
    assert chain.in_success.cfg.goal_tolerance == float(tolerance)
    assert type(chain.in_success.cfg.goal_tolerance) is float
    assert graph.reads("in_success") == {"error"}
    graph.reset()
    # Byte for byte the bare node's verdict on the same error.
    with build("bare", info=Info(N, "cpu")) as bare:
        error = external("error", shape=(N,))
        region = InSuccessRegionNodeCfg(goal_tolerance=float(tolerance)).make(error=error)
    error.set(ERROR.clone())
    bare.reset()
    assert torch.equal(chain.in_success.in_success_region, region.in_success_region)
    assert torch.equal(chain.in_success.in_success_region, ERROR < float(tolerance))


@pytest.mark.parametrize("tolerance", ["0.1", None, True], ids=["str", "none", "bool"])
def test_tolerance_that_is_neither_number_nor_ref_is_refused(tolerance) -> None:
    with pytest.raises(TypeError, match="SuccessChain: tolerance") as err:
        _chain(tolerance)
    assert repr(tolerance) in str(err.value)
