"""Newton's side of a mesh object's committed convex parts (``dextrah.program.mesh_colliders``).

``author_convex_parts`` makes the parts a spawned object's Newton collider: it references the
parts layer beside the authored collision mesh, turns that mesh's own collision off, gives each
part the mesh's PhysX collision settings, and authors the body's hull-build center of mass and
inertia, so the parts change what the body collides with and nothing else. ``check_convex_parts``
is the build-boundary gate: it refuses a built model whose object bodies do not hold exactly that.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import newton
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt

from dextrah.geometry.prim_mesh import NEWTON_CONVEX_PARTS_PRIM
from dextrah.program.mesh_colliders import ConvexParts

_COLLIDES = int(newton.ShapeFlags.COLLIDE_SHAPES) | int(newton.ShapeFlags.COLLIDE_PARTICLES)
_IDENTITY_TRANSFORM = np.array((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0), dtype=np.float32)
# The authored center of mass is float32 and Newton multiplies it by the body's scale: at a
# non-unit scale the round trip is exact to a few float32 ulps of the COM, not bitwise.
_COM_ULPS = 4.0


@dataclass(frozen=True)
class BodyMass:
    """A Newton body's mass properties as its model holds them (float32): ``mass`` (kg),
    ``com`` (3,) and ``inertia`` (3, 3) about the COM, in the body frame (m, kg m^2)."""

    mass: np.float32
    com: np.ndarray
    inertia: np.ndarray


def importer_body_mass(stage: Usd.Stage, body_path: str) -> BodyMass:
    """The mass properties Newton's USD importer gives the rigid body at ``body_path`` as the
    stage authors it now. With the object's authored collision mesh as its collider these are
    its hull build's: the importer takes a mesh collider's mass from the authored triangles,
    whatever approximation it collides with, so the approximation is skipped here.

    Raises:
        ValueError: The importer builds no body at ``body_path``.
    """
    builder = newton.ModelBuilder()
    builder.add_usd(
        stage, root_path=body_path, skip_mesh_approximation=True, load_visual_shapes=False
    )
    if body_path not in builder.body_label:
        raise ValueError(f"Newton's importer builds no body at {body_path}")
    body = builder.body_label.index(body_path)
    return BodyMass(
        mass=np.float32(builder.body_mass[body]),
        com=np.asarray(builder.body_com[body], dtype=np.float32),
        inertia=np.asarray(builder.body_inertia[body], dtype=np.float32).reshape(3, 3),
    )


def author_convex_parts(
    stage: Usd.Stage, body_path: str, parts: ConvexParts, hull_mass: BodyMass
) -> None:
    """Make ``parts`` the Newton collider of the object spawned at ``body_path`` (its root
    references ``parts``'s source USD), keeping the body's mass properties at ``hull_mass``
    (``importer_body_mass`` of the spawn before this call).

    Raises:
        ValueError: The spawned object has no collision mesh at ``parts.mesh_in_body``.
    """
    mesh = stage.GetPrimAtPath(f"{body_path}/{parts.mesh_in_body}")
    if not mesh.IsValid() or not mesh.HasAPI(UsdPhysics.CollisionAPI):
        raise ValueError(
            f"{body_path}/{parts.mesh_in_body} is not a collision mesh; {parts.manifest_path} "
            f"decomposes {parts.source_prim}"
        )
    root = UsdGeom.Xform.Define(
        stage, mesh.GetPath().GetParentPath().AppendChild(NEWTON_CONVEX_PARTS_PRIM)
    ).GetPrim()
    root.GetReferences().AddReference(parts.parts_usd_path)
    UsdPhysics.CollisionAPI(mesh).GetCollisionEnabledAttr().Set(False)
    # The spawn's collision settings (contact and rest offsets) are on the authored mesh.
    settings = [
        attr for attr in mesh.GetAuthoredAttributes() if attr.GetNamespace() == "physxCollision"
    ]
    for name in parts.part_names:
        part = root.GetChild(name)
        if mesh.HasAPI("PhysxCollisionAPI"):
            part.AddAppliedSchema("PhysxCollisionAPI")
        for attr in settings:
            part.CreateAttribute(attr.GetName(), attr.GetTypeName()).Set(attr.Get())

    body = stage.GetPrimAtPath(body_path)
    # Newton scales an authored COM by the body's scale and takes newton:inertia as given.
    scale = Gf.Transform(
        UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    ).GetScale()
    UsdPhysics.MassAPI.Apply(body).CreateCenterOfMassAttr().Set(
        Gf.Vec3f(*(hull_mass.com / np.asarray(scale, dtype=np.float32)).tolist())
    )
    inertia = hull_mass.inertia
    body.AddAppliedSchema("NewtonMassAPI")
    body.CreateAttribute("newton:inertia", Sdf.ValueTypeNames.FloatArray).Set(
        Vt.FloatArray(
            [float(inertia[i, j]) for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
        )
    )


def check_convex_parts(
    model: newton.Model,
    body_paths: Sequence[str],
    parts: ConvexParts,
    hull_masses: Sequence[BodyMass],
) -> None:
    """Refuse a built model in which a body of ``body_paths`` does not collide as exactly
    ``parts`` with its hull build's mass properties (``hull_masses``, one per body).

    Per body: the colliding shapes are the parts, by label, each a convex mesh that collides
    with shapes, whose vertices are its committed points, at the body frame's identity
    transform, the authored mesh's scale and the body's world; the authored mesh is a shape
    that collides with nothing; mass, inertia and center of mass equal ``hull_masses``'s.
    (Collision settings are the authored mesh's attributes, copied by ``author_convex_parts``;
    the built disabled mesh is a visual shape and does not carry them.)

    Raises:
        ValueError: The first body that differs, naming it and what differs.
    """
    body_index = {label: i for i, label in enumerate(model.body_label)}
    shape_index = {label: i for i, label in enumerate(model.shape_label)}
    shape_body = model.shape_body.numpy()
    shapes_of = defaultdict(list)
    for shape, body in enumerate(shape_body):
        shapes_of[int(body)].append(shape)
    flags = model.shape_flags.numpy()
    shape_type = model.shape_type.numpy()
    transform = model.shape_transform.numpy()
    shape_scale = model.shape_scale.numpy()
    shape_world = model.shape_world.numpy()
    body_world = model.body_world.numpy()
    body_mass = model.body_mass.numpy()
    body_com = model.body_com.numpy()
    body_inertia = model.body_inertia.numpy()
    committed = [np.unique(points.astype(np.float32), axis=0) for points in parts.points]
    checked_sources: set[tuple[int, int]] = set()  # (id(Mesh), part): replicas share a Mesh

    mesh_parent, _, _ = parts.mesh_in_body.rpartition("/")
    for body_path, hull in zip(body_paths, hull_masses, strict=True):
        where = f"Newton body {body_path} ({parts.manifest_path})"
        if body_path not in body_index:
            raise ValueError(f"{where}: the model has no body with that label")
        body = body_index[body_path]
        mesh = shape_index.get(f"{body_path}/{parts.mesh_in_body}")
        if mesh is None or shape_body[mesh] != body:
            raise ValueError(f"{where}: no shape for the authored mesh {parts.mesh_in_body}")
        if flags[mesh] & _COLLIDES:
            raise ValueError(f"{where}: the authored mesh {parts.mesh_in_body} still collides")
        prefix = f"{body_path}/{mesh_parent}/{NEWTON_CONVEX_PARTS_PRIM}/"
        expected = [prefix + name for name in parts.part_names]
        colliders = sorted(model.shape_label[s] for s in shapes_of[body] if flags[s] & _COLLIDES)
        if colliders != sorted(expected):
            raise ValueError(
                f"{where}: collides as {colliders}, not the {len(expected)} committed parts"
            )
        for part, (label, points) in enumerate(zip(expected, committed, strict=True)):
            shape = shape_index[label]
            if shape_type[shape] != int(newton.GeoType.CONVEX_MESH):
                raise ValueError(
                    f"{where}: {label} is a {newton.GeoType(shape_type[shape]).name}, "
                    "not a convex mesh"
                )
            if not flags[shape] & int(newton.ShapeFlags.COLLIDE_SHAPES):
                raise ValueError(f"{where}: {label} does not collide with shapes")
            source = model.shape_source[shape]
            if (id(source), part) not in checked_sources:
                vertices = np.unique(np.asarray(source.vertices, dtype=np.float32), axis=0)
                if not np.array_equal(vertices, points):
                    raise ValueError(
                        f"{where}: {label}'s convex mesh is not its committed points "
                        f"({len(vertices)} vertices, committed {len(points)})"
                    )
                checked_sources.add((id(source), part))
            if not np.array_equal(transform[shape], _IDENTITY_TRANSFORM):
                raise ValueError(
                    f"{where}: {label} sits at {transform[shape].tolist()}, not the body frame"
                )
            if not np.array_equal(shape_scale[shape], shape_scale[mesh]):
                raise ValueError(
                    f"{where}: {label} scale {shape_scale[shape].tolist()} differs from the "
                    f"authored mesh's {shape_scale[mesh].tolist()}"
                )
            if shape_world[shape] != body_world[body]:
                raise ValueError(
                    f"{where}: {label} is in world {shape_world[shape]}, its body in "
                    f"{body_world[body]}"
                )
        com_tolerance = _COM_ULPS * np.finfo(np.float32).eps * float(np.abs(hull.com).max())
        # Written as "not within" so that a NaN on either side refuses.
        if (
            body_mass[body] != hull.mass
            or not np.array_equal(body_inertia[body], hull.inertia)
            or not np.all(np.abs(body_com[body] - hull.com) <= com_tolerance)
        ):
            raise ValueError(
                f"{where}: mass {body_mass[body]}, COM {body_com[body].tolist()}, inertia "
                f"{body_inertia[body].tolist()} differ from the hull build's {hull.mass}, "
                f"{hull.com.tolist()}, {hull.inertia.tolist()}"
            )
