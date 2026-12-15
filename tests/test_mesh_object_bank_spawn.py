"""Mesh directory and rest-pose bank resets on a mocked scene: nonzero env
origins, per-env scales, partial resets and untouched unselected rows.
This checks plumbing, not USD/physics geometry."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp
from dex_tensors.engine import build

from dextrah.assets.rest_pose_bank import RestPoseBank
from dextrah.nodes.scene import mesh_object
from dextrah.nodes.scene.mesh_object import (
    MeshObjectSourceNode,
    MeshObjectSourceNodeCfg,
    _library_signature,
)
from dextrah.nodes.scene.object_geometry import draw_object_scales
from tests import test_mesh_asset_catalog as helpers

# The shipped catalog's peg93 resolves in the fmb_objects tree.
pytestmark = pytest.mark.asset_trees("fmb_objects")

N = helpers.N
# Exercise the per-env object spawn path.
PER_ENV_INPUTS = {**helpers.MESH_LIFT_INPUTS, "spawn_objects_per_env": True}


def test_directory_bind_and_bank_reset_seam(tmp_path, monkeypatch):
    env = helpers._mesh_env()
    env.cfg.x_center = -0.6
    env.cfg.y_center = 0.1
    env.cfg.left_right_offset = 0.0
    env.cfg.height_above_table = 0.4
    origins = torch.tensor(
        [[10.0, 20.0, 1.0], [20.0, 30.0, 2.0], [30.0, 40.0, 3.0], [40.0, 50.0, 4.0]]
    )
    env.scene.env_origins = origins
    table_pos = origins + torch.tensor([0.2, 0.3, 0.5])
    env.table = SimpleNamespace(data=SimpleNamespace(root_pos_w=table_pos))
    env.multi_object_idx_onehot = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    env.object_scale = torch.tensor([[1.0], [0.5], [0.75], [1.0]])
    env._mesh_object_asset_signature = _library_signature(("mock_peg", "mock_cup"), (None, None))
    rigid = helpers._FakeRigidObject()
    env.scene.rigid_objects["object"] = rigid

    table_tf = torch.cat([table_pos, torch.tensor([[0.0, 0.0, 0.0, 1.0]] * N)], dim=-1)
    path = str(tmp_path / "bank.npz")
    RestPoseBank(
        ["mock_peg", "mock_cup"],
        np.array([0, 1]),
        np.array([[0.0, 0.0, 0.0, 1.0]] * 2),
        np.array([0.04, 0.06]),
    ).save(path)
    monkeypatch.setitem(
        sys.modules,
        "dextrah.geometry.point_cloud",
        SimpleNamespace(sample_object_point_cloud=lambda **kw: torch.ones(N, 64, 3)),
    )
    monkeypatch.setattr(wp, "to_torch", lambda value: value)
    monkeypatch.setattr(mesh_object, "_usd_half_extents_m", lambda path: (0.02, 0.03, 0.04))
    monkeypatch.setattr(mesh_object, "_usd_bounding_radius_m", lambda path: 0.06)
    monkeypatch.setattr(
        MeshObjectSourceNode,
        "_resolve_objects_dir_library",
        lambda self: (("mock_peg", "mock_cup"), ("/mock/peg.usd", "/mock/cup.usd")),
    )
    with build(
        "mixed-bank-cpu", profile=SimpleNamespace(active_arms=[0]), info=helpers.Info()
    ) as graph:
        node = MeshObjectSourceNodeCfg(
            **PER_ENV_INPUTS,
            rest_pose_bank_paths=(path,),
            spawn_table_half_extents_m=(0.5, 0.5),
            table_half_extents=(0.5, 0.5, 0.0127),
        ).make(
            env,
            name="obj",
            spawn_x_width=torch.tensor(0.0),
            spawn_y_width=torch.tensor(0.0),
            spawn_rotation=torch.tensor(0.0),
            table_transforms=table_tf,
        )
    program = graph.program()
    node.bind_scene()  # directory signature accepted on rebind
    program.reset()
    assert node._object_names == ("mock_peg", "mock_cup")
    h = torch.tensor([0.04, 0.06, 0.04, 0.06])
    expected_z = origins[:, 2] + 0.5 + 0.0127 + h * env.object_scale[:, 0] + 0.001
    assert torch.allclose(rigid.data.root_pos_w[:, 2], expected_z)
    # bank quats are identity here, the sampler applies a yaw: still unit, still upright
    q = rigid.data.root_quat_w
    assert torch.allclose(q.norm(dim=-1), torch.ones(N)) and torch.allclose(
        q[:, :2], torch.zeros(N, 2), atol=1e-6
    )
    before = rigid.data.root_pos_w.clone()
    before_q = rigid.data.root_quat_w.clone()
    node.reset(torch.tensor([1, 2]))
    assert torch.equal(rigid.data.root_pos_w[[0, 3]], before[[0, 3]])
    assert torch.equal(rigid.data.root_quat_w[[0, 3]], before_q[[0, 3]])
    assert torch.allclose(rigid.data.root_pos_w[[1, 2], 2], expected_z[[1, 2]])
    # the bank spawn footprint under a bank is the origin-relative radius
    assert torch.allclose(node._spawn_half_xy[1], torch.tensor(0.06 * 0.5))


def test_bank_missing_library_object_fails_loud(tmp_path, monkeypatch):
    env = helpers._mesh_env()
    env.cfg.x_center = -0.6
    env.cfg.y_center = 0.1
    env.cfg.left_right_offset = 0.0
    env.cfg.height_above_table = 0.4
    env.scene.env_origins = torch.zeros(N, 3)
    env.table = SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.zeros(N, 3)))
    env.multi_object_idx_onehot = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    env.object_scale = torch.ones(N, 1)
    env.scene.rigid_objects["object"] = helpers._FakeRigidObject()
    env._mesh_object_asset_signature = _library_signature(("mock_peg", "mock_cup"), (None, None))
    path = str(tmp_path / "bank.npz")
    RestPoseBank(
        ["mock_peg"], np.array([0]), np.array([[0.0, 0.0, 0.0, 1.0]]), np.array([0.04])
    ).save(path)
    monkeypatch.setitem(
        sys.modules,
        "dextrah.geometry.point_cloud",
        SimpleNamespace(sample_object_point_cloud=lambda **kw: torch.ones(N, 64, 3)),
    )
    monkeypatch.setattr(wp, "to_torch", lambda value: value)
    monkeypatch.setattr(mesh_object, "_usd_half_extents_m", lambda path: (0.02, 0.03, 0.04))
    monkeypatch.setattr(mesh_object, "_usd_bounding_radius_m", lambda path: 0.06)
    monkeypatch.setattr(
        MeshObjectSourceNode,
        "_resolve_objects_dir_library",
        lambda self: (("mock_peg", "mock_cup"), ("/mock/peg.usd", "/mock/cup.usd")),
    )
    with build(
        "mixed-bank-missing", profile=SimpleNamespace(active_arms=[0]), info=helpers.Info()
    ) as graph:
        node = MeshObjectSourceNodeCfg(
            **PER_ENV_INPUTS,
            rest_pose_bank_paths=(path,),
            spawn_table_half_extents_m=(0.5, 0.5),
            table_half_extents=(0.5, 0.5, 0.0127),
        ).make(
            env,
            name="obj",
            spawn_x_width=torch.tensor(0.0),
            spawn_y_width=torch.tensor(0.0),
            spawn_rotation=torch.tensor(0.0),
            table_transforms=torch.zeros(N, 7),
        )
    program = graph.program()
    node.bind_scene()
    with pytest.raises(ValueError, match="no poses for library objects"):
        program.reset()


def test_per_env_scale_draw_leaves_the_global_rng_alone(monkeypatch):
    """The per-env author path draws heterogeneous scales from a dedicated
    generator: the global torch stream (CPU and every CUDA generator) is the
    training run's randomization stream and must come out untouched."""
    import types

    class _Cfg:
        def __init__(self, **kw) -> None:
            self.__dict__.update(kw)

    class _RigidObjectCfg(_Cfg):
        InitialStateCfg = _Cfg

    class _RigidObject:
        def __init__(self, cfg) -> None:
            self.cfg = cfg

    isaaclab = types.ModuleType("isaaclab")
    isaaclab.sim = types.ModuleType("isaaclab.sim")
    isaaclab.sim.UsdFileCfg = _Cfg
    isaaclab.sim.MassPropertiesCfg = _Cfg
    isaaclab.assets = types.ModuleType("isaaclab.assets")
    isaaclab.assets.RigidObject = _RigidObject
    isaaclab.assets.RigidObjectCfg = _RigidObjectCfg
    monkeypatch.setitem(sys.modules, "isaaclab", isaaclab)
    monkeypatch.setitem(sys.modules, "isaaclab.sim", isaaclab.sim)
    monkeypatch.setitem(sys.modules, "isaaclab.assets", isaaclab.assets)
    monkeypatch.setitem(
        sys.modules,
        "dextrah.geometry.point_cloud",
        SimpleNamespace(sample_object_point_cloud=lambda **kw: torch.ones(N, 64, 3)),
    )
    monkeypatch.setattr(wp, "to_torch", lambda value: value)
    monkeypatch.setattr(MeshObjectSourceNode, "_ensure_env_wrapper_xform", lambda self: None)

    def forbidden_global_seed(seed):
        raise AssertionError(f"torch.manual_seed({seed}) reached from the scale draw")

    monkeypatch.setattr(torch, "manual_seed", forbidden_global_seed)

    env = helpers._mesh_env()
    with build("per-env-scale-cpu", info=helpers.Info()):
        node = MeshObjectSourceNodeCfg(
            **helpers.MESH_LIFT_INPUTS | {"spawn_objects_per_env": True},
            object_catalog_path=str(helpers.FMB_CATALOG_PATH),
            object_names=("peg93",),
            object_scale_min=0.5,
            object_scale_max=1.1,
        ).make(
            env,
            spawn_x_width=torch.tensor(0.0),
            spawn_y_width=torch.tensor(0.0),
            spawn_rotation=torch.tensor(0.0),
        )
    torch.random.manual_seed(7)
    rng_before = torch.get_rng_state()
    node.setup_scene()
    assert torch.equal(torch.get_rng_state(), rng_before)
    scales = env.object_scale
    assert scales.shape == (N, 1) and scales.min() >= 0.5 and scales.max() <= 1.1
    assert scales.unique().numel() > 1
    assert torch.equal(scales, draw_object_scales(node.cfg, N, "cpu"))
