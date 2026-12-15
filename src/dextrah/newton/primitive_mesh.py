"""Convert a reposing USD primitive into the mesh collider MJWarp shares across worlds."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pxr import Usd


def _convert_primitive_to_mesh(prim: "Usd.Prim") -> None:
    """Retain authored transforms and material while giving MJWarp one collider type."""
    import trimesh
    from pxr import Sdf, UsdGeom, UsdPhysics

    kind = prim.GetTypeName()
    if kind == "Cube":
        size = UsdGeom.Cube(prim).GetSizeAttr().Get()
        geometry = trimesh.creation.box(extents=(size, size, size))
        # The pointcloud sampler expects mesh vertices in physical meters.
        for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                geometry.apply_scale(tuple(op.Get()))
                op.Set((1.0, 1.0, 1.0))
    elif kind == "Sphere":
        radius = UsdGeom.Sphere(prim).GetRadiusAttr().Get()
        geometry = trimesh.creation.icosphere(subdivisions=3, radius=radius)
    elif kind in ("Capsule", "Cone"):
        primitive = getattr(UsdGeom, kind)(prim)
        if primitive.GetAxisAttr().Get() != "Z":
            raise ValueError("Reposing primitive meshes require the Z axis")
        factory = trimesh.creation.capsule if kind == "Capsule" else trimesh.creation.cone
        geometry = factory(
            radius=primitive.GetRadiusAttr().Get(), height=primitive.GetHeightAttr().Get()
        )
        # USD centers both primitives; trimesh's cone starts at its base.
        geometry.apply_translation(-geometry.bounds.mean(axis=0))
    else:
        raise ValueError(f"Unsupported reposing primitive: {kind}")

    prim.SetTypeName("Mesh")
    mesh = UsdGeom.Mesh(prim)
    mesh.CreatePointsAttr(geometry.vertices.tolist())
    mesh.CreateFaceVertexIndicesAttr(geometry.faces.flatten().tolist())
    mesh.CreateFaceVertexCountsAttr([3] * len(geometry.faces))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr(geometry.bounds.tolist())
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    prim.AddAppliedSchema("NewtonMeshCollisionAPI")
    prim.CreateAttribute("newton:maxHullVertices", Sdf.ValueTypeNames.Int).Set(-1)
