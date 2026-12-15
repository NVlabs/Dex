"""The USD geometry measures scene nodes take from a library asset — the AABB half
extents and the origin-relative bounding radius — read the default prim's OWN frame.
The root prim's transform is the spawner's to author per env (pose, scale); the
measures describe the asset's geometry independently of whatever the file authors on
its root, so a root rotation or scale cannot size the keypoint box, the spawn footprint
or the standing height."""

import math

import pytest

pxr = pytest.importorskip("pxr")
from pxr import Gf, Usd, UsdGeom  # noqa: E402

from dextrah.nodes.scene.mesh_object import (  # noqa: E402
    _usd_bounding_radius_m,
    _usd_half_extents_m,
)

# a 0.10 x 0.20 x 0.30 box, authored as a unit cube under a scaled child xform,
# with the body origin at the box's base: centre 0.15 above the origin
HALF = (0.05, 0.10, 0.15)
CENTRE = (0.0, 0.0, 0.15)


def _asset(path, root_rotate_z_deg: float, root_scale: float) -> str:
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/asset")
    stage.SetDefaultPrim(root.GetPrim())
    root.AddRotateZOp().Set(root_rotate_z_deg)
    root.AddScaleOp().Set(Gf.Vec3f(root_scale, root_scale, root_scale))
    body = UsdGeom.Xform.Define(stage, "/asset/baseLink")
    body.AddTranslateOp().Set(Gf.Vec3d(*CENTRE))
    body.AddScaleOp().Set(Gf.Vec3f(*(2.0 * h for h in HALF)))
    UsdGeom.Cube.Define(stage, "/asset/baseLink/geom").GetSizeAttr().Set(1.0)
    stage.GetRootLayer().Save()
    return str(path)


@pytest.mark.parametrize("root_rotate_z_deg,root_scale", [(0.0, 1.0), (90.0, 1.0), (90.0, 100.0)])
def test_half_extents_and_radius_read_the_assets_own_frame(tmp_path, root_rotate_z_deg, root_scale):
    """A root rotation would swap the x/y extents and a root scale would multiply every measure
    in the world frame; both helpers give the authored geometry regardless."""
    usd = _asset(tmp_path / "asset.usda", root_rotate_z_deg, root_scale)
    assert _usd_half_extents_m(usd) == pytest.approx(HALF)
    corner = math.sqrt(sum((abs(c) + h) ** 2 for c, h in zip(CENTRE, HALF)))
    assert _usd_bounding_radius_m(usd) == pytest.approx(corner)
