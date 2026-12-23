"""The table's collision-box check and the surface-query mesh table read Isaac
Lab's current stage, so both run in a Kit-free process where ``omni.usd`` does
not import (a headless Newton build)."""

import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("pxr")
sim_utils = pytest.importorskip("isaaclab.sim")
wp = pytest.importorskip("warp")
from pxr import Gf, UsdGeom, UsdPhysics  # noqa: E402

from dextrah.geometry.stage_meshes import collect_stage_meshes  # noqa: E402
from dextrah.nodes.scene.table import TableSourceNode  # noqa: E402


@pytest.fixture
def kit_free_stage(monkeypatch):
    """Isaac Lab's current in-memory stage, with ``omni.usd`` unimportable."""
    monkeypatch.setitem(sys.modules, "omni", None)
    monkeypatch.setitem(sys.modules, "omni.usd", None)
    stage = sim_utils.create_new_stage(set_current=False)
    with sim_utils.use_stage(stage):
        yield stage


def _collision_cube(stage, path: str, size: float, scale: tuple[float, float, float]) -> None:
    cube = UsdGeom.Cube.Define(stage, path)
    cube.GetSizeAttr().Set(size)
    cube.AddScaleOp().Set(Gf.Vec3d(*scale))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def test_table_collision_box_check_reads_the_current_stage(kit_free_stage):
    _collision_cube(kit_free_stage, "/World/Table/collision", 2.0, (0.5, 0.75, 0.1))
    node = SimpleNamespace(
        cfg=SimpleNamespace(collision_half_extents_m=(0.5, 0.75, 0.1), table_usd="table.usd")
    )
    TableSourceNode._check_collision_box(node, "/World/Table")
    node.cfg.collision_half_extents_m = (0.5, 0.75, 0.2)
    with pytest.raises(RuntimeError, match="does not match the table asset's collision box"):
        TableSourceNode._check_collision_box(node, "/World/Table")


def test_stage_meshes_default_to_the_current_stage(kit_free_stage):
    wp.init()
    for i, scale in enumerate((1.0, 2.0)):
        root = UsdGeom.Xform.Define(kit_free_stage, f"/World/envs/env_{i}/object")
        root.AddScaleOp().Set(Gf.Vec3d(scale, scale, scale))
        UsdGeom.Cube.Define(kit_free_stage, f"/World/envs/env_{i}/object/geometry")
    index, scale, meshes = collect_stage_meshes("/World/envs/env_.*/object", 2, "cpu")
    assert index.tolist() == [0, 0] and scale.tolist() == [1.0, 2.0] and len(meshes) == 1
