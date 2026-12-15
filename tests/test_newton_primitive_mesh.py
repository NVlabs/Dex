"""Newton's shared collider type preserves each primitive's physical bounds."""

import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdPhysics


@pytest.mark.parametrize("kind", ["Cube", "Sphere", "Capsule", "Cone"])
def test_convex_mesh_preserves_bounds_center_and_collision(kind: str) -> None:
    from dextrah.newton.primitive_mesh import _convert_primitive_to_mesh

    stage = Usd.Stage.CreateInMemory()
    primitive = getattr(UsdGeom, kind).Define(stage, "/object")
    if kind == "Cube":
        primitive.CreateSizeAttr(0.05)
        UsdGeom.Xformable(primitive).AddScaleOp().Set((1.0, 2.0, 3.0))
        expected = [0.05, 0.10, 0.15]
    else:
        primitive.CreateRadiusAttr(0.04)
        expected = [0.08, 0.08, 0.08]
        if kind in ("Capsule", "Cone"):
            primitive.CreateHeightAttr(0.1)
            primitive.CreateAxisAttr("Z")
            expected[2] = 0.18 if kind == "Capsule" else 0.1
    prim = primitive.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    _convert_primitive_to_mesh(prim)
    mesh = UsdGeom.Mesh(prim)
    assert mesh
    assert UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
    assert UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == "convexHull"
    points = np.asarray(mesh.GetPointsAttr().Get())
    # Pointcloud sampling reads mesh points in meters without applying scale.
    for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeScale:
            np.testing.assert_allclose(op.Get(), [1.0, 1.0, 1.0])
    np.testing.assert_allclose(points.max(0) - points.min(0), expected, rtol=0.003)
    np.testing.assert_allclose(points.max(0) + points.min(0), 0, atol=1e-6)
    assert prim.GetAttribute("newton:maxHullVertices").Get() == -1


@pytest.mark.parametrize("kind", ["Cylinder", "Plane"])
def test_conversion_rejects_unsupported_geometry(kind: str) -> None:
    from dextrah.newton.primitive_mesh import _convert_primitive_to_mesh

    stage = Usd.Stage.CreateInMemory()
    prim = stage.DefinePrim("/object", kind)
    with pytest.raises(ValueError, match=f"Unsupported reposing primitive: {kind}"):
        _convert_primitive_to_mesh(prim)

    assert prim.GetTypeName() == kind
