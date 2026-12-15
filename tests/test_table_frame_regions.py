"""Table-frame regions: the helpers that map between the
env frame and the env's own randomized table, and the out-of-bounds node
on the table (off the table = out, whatever the table's shift and yaw)."""

import math

import pytest
import torch
from dex_tensors.engine import build, external

from dextrah.program.table_frame import env_to_table_xy, table_pose_local, table_to_env_xy
from dextrah.tasks.nodes.success import OutOfBoundsNodeCfg

N = 6


class Info:
    num_envs = N
    device = "cpu"


def _tables(shift_y: float, yaw: float) -> torch.Tensor:
    """(N, 7) world poses: center (-0.5725, 0.088 + shift_y, 0.235), yaw about z (XYZW)."""
    t = torch.zeros(N, 7)
    t[:, 0] = -0.5725
    t[:, 1] = 0.088 + shift_y
    t[:, 2] = 0.235
    t[:, 5] = math.sin(0.5 * yaw)
    t[:, 6] = math.cos(0.5 * yaw)
    return t


def test_frame_round_trip_with_env_origins():
    origins = torch.zeros(N, 3)
    origins[:, 0] = torch.arange(N) * 10.0
    tt = _tables(0.03, 0.2) + torch.cat((origins, torch.zeros(N, 4)), -1)
    center, yaw = table_pose_local(tt, origins)
    assert torch.allclose(center[:, 0], torch.full((N,), -0.5725))
    assert torch.allclose(center[:, 1], torch.full((N,), 0.118))
    assert torch.allclose(yaw, torch.full((N,), 0.2), atol=1e-6)
    local = torch.randn(N, 2)
    back = env_to_table_xy(table_to_env_xy(local, center, yaw), center, yaw)
    assert torch.allclose(back, local, atol=1e-6)
    # a subset of envs
    sub = torch.tensor([1, 4])
    c2, y2 = table_pose_local(tt, origins, sub)
    assert torch.allclose(c2, center[sub]) and torch.allclose(y2, yaw[sub])


def test_bad_table_shape_is_refused():
    with pytest.raises(ValueError, match="table_transforms"):
        table_pose_local(torch.zeros(N, 6), torch.zeros(N, 3))


class TestOutOfBoundsOnTheTable:
    def _node(self, tables: torch.Tensor):
        with build("g", info=Info()):
            pos = external("pos", shape=(N, 3))
            tt = external("tt", shape=(N, 7))
            org = external("org", shape=(N, 3))
            node = OutOfBoundsNodeCfg(table_half_extents=(0.25, 0.5), z_min=0.15).make(
                object_pos=pos, table_transforms=tt, env_origins=org, name="oob"
            )
        tt.set(tables)
        org.set(torch.zeros(N, 3))
        return node, pos

    def test_edges_follow_the_shifted_yawed_table(self):
        yaw = math.radians(5.0)
        node, pos = self._node(_tables(0.05, yaw))
        center = torch.tensor([-0.5725, 0.138])
        c, s = math.cos(yaw), math.sin(yaw)

        def env_xy(lx, ly):
            return torch.tensor([center[0] + c * lx - s * ly, center[1] + s * lx + c * ly])

        p = torch.zeros(N, 3)
        p[:, 2] = 0.3
        p[0, :2] = env_xy(0.24, 0.49)  # just inside the far corner, table-local
        p[1, :2] = env_xy(0.26, 0.0)  # 1 cm past the near edge
        p[2, :2] = env_xy(0.0, 0.51)  # 1 cm past the +y side
        p[3, :2] = env_xy(-0.26, -0.49)  # past the far edge
        p[4, :2] = env_xy(0.0, 0.0)
        p[4, 2] = 0.1  # on the table but fallen below z_min
        p[5, :2] = env_xy(-0.2, 0.45)  # inside
        pos.set(p)
        assert node.out_of_bounds.tolist() == [False, True, True, True, True, False]

    def test_env_frame_box_would_have_disagreed(self):
        # a point on the shifted table but outside the old fixed box
        # (y 0.40): the table-relative test keeps it in
        node, pos = self._node(_tables(0.05, 0.0))
        p = torch.zeros(N, 3)
        p[:, 2] = 0.3
        p[:, 0] = -0.5725
        p[:, 1] = 0.138 + 0.45  # table-local y 0.45 < 0.5
        pos.set(p)
        assert not node.out_of_bounds.any()

    def test_validation(self):
        with build("g", info=Info()):
            pos = external("pos", shape=(N, 3))
            with pytest.raises(ValueError, match="table_transforms"):
                OutOfBoundsNodeCfg(table_half_extents=(0.25, 0.5), z_min=0.1).make(
                    object_pos=pos, name="a"
                )
            tt = external("tt", shape=(N, 7))
            org = external("org", shape=(N, 3))
            with pytest.raises(ValueError, match="positive"):
                OutOfBoundsNodeCfg(table_half_extents=(0.25, 0.0), z_min=0.1).make(
                    object_pos=pos, table_transforms=tt, env_origins=org, name="b"
                )
