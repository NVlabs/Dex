"""Triangle geometry of one USD prim (Mesh or primitive), as trimesh / numpy.

pxr only: shared by the point-cloud sampler and the surface-query mesh
builder, so the latter can run against a composed ``Usd.Stage`` without
Isaac Sim.
"""

from __future__ import annotations

import numpy as np
import trimesh
from pxr import Usd, UsdGeom

NEWTON_CONVEX_PARTS_PRIM = "newton_convex_parts"
"""The prim Newton's committed convex parts of an object's collision mesh are authored under
(``dextrah.program.mesh_colliders``). Object geometry readers skip its subtree: the parts
are the simulator's collision representation of the authored mesh, not more surface."""


def in_newton_convex_parts(prim: Usd.Prim) -> bool:
    """Whether ``prim`` is in a ``NEWTON_CONVEX_PARTS_PRIM`` subtree."""
    return any(path.name == NEWTON_CONVEX_PARTS_PRIM for path in prim.GetPath().GetPrefixes())


def triangulate_faces(prim) -> np.ndarray:
    """Fan-triangulated face indices (F, 3) of a UsdGeom.Mesh prim."""
    mesh = UsdGeom.Mesh(prim)
    counts = mesh.GetFaceVertexCountsAttr().Get()
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    faces = []
    it = iter(indices)
    for cnt in counts:
        poly = [next(it) for _ in range(cnt)]
        for k in range(1, cnt - 1):
            faces.append([poly[0], poly[k], poly[k + 1]])
    return np.asarray(faces, dtype=np.int64)


def create_primitive_mesh(prim, apply_local_scale: bool) -> trimesh.Trimesh:
    """Create a trimesh mesh from a USD primitive.

    Isaac Lab's spawn_cuboid encodes CuboidCfg(size=(sx,sy,sz)) as a
    USD Cube with SizeAttr=min(sx,sy,sz) and xformOp:scale =
    (sx/min, sy/min, sz/min). With ``apply_local_scale`` the Cube's
    scalar size is multiplied by that local scale, for a caller that
    places the mesh with a rigid (scale-free) transform; a caller that
    applies the prim's full local transform must build it unscaled, or
    the scale lands twice.
    """
    prim_type = prim.GetTypeName()
    if prim_type == "Cube":
        size = UsdGeom.Cube(prim).GetSizeAttr().Get()
        sx, sy, sz = 1.0, 1.0, 1.0
        if apply_local_scale:
            xformable = UsdGeom.Xformable(prim)
            for op in xformable.GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                    v = op.Get()
                    if v is not None:
                        sx *= float(v[0])
                        sy *= float(v[1])
                        sz *= float(v[2])
        return trimesh.creation.box(extents=(size * sx, size * sy, size * sz))
    elif prim_type == "Sphere":
        r = UsdGeom.Sphere(prim).GetRadiusAttr().Get()
        return trimesh.creation.icosphere(subdivisions=3, radius=r)
    elif prim_type == "Cylinder":
        c = UsdGeom.Cylinder(prim)
        return trimesh.creation.cylinder(
            radius=c.GetRadiusAttr().Get(), height=c.GetHeightAttr().Get()
        )
    elif prim_type == "Capsule":
        c = UsdGeom.Capsule(prim)
        return trimesh.creation.capsule(
            radius=c.GetRadiusAttr().Get(), height=c.GetHeightAttr().Get()
        )
    elif prim_type == "Cone":
        c = UsdGeom.Cone(prim)
        return trimesh.creation.cone(radius=c.GetRadiusAttr().Get(), height=c.GetHeightAttr().Get())
    else:
        raise KeyError(f"{prim_type} is not a valid primitive mesh type")
