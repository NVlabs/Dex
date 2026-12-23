"""USD layout and authoring helpers for a clutter's objects."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pxr import Usd


def clutter_object_origin_to_bottom_m(asset_path: str | Path) -> float:
    """The height of a clutter object's rigid-body origin above its upright collision bottom.

    The object's USD holds one rigid body, the default prim's ``baseLink`` child, with the
    collision meshes under ``baseLink/collisions``.

    Args:
        asset_path: The object's USD file.

    Returns:
        The height [m].

    Raises:
        ValueError: The USD does not open or does not use that layout.
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(asset_path))
    if stage is None:
        raise ValueError(f"Could not open clutter object USD: {asset_path}")
    default_prim = stage.GetDefaultPrim()
    if not default_prim.IsValid():
        raise ValueError(f"Clutter object USD has no default prim: {asset_path}")
    rigid_prims = [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    if len(rigid_prims) != 1:
        raise ValueError(
            f"Clutter object USD must contain exactly one rigid body, got "
            f"{len(rigid_prims)} in {asset_path}."
        )
    rigid_prim = rigid_prims[0]
    base_link_path = default_prim.GetPath().AppendChild("baseLink")
    collision_prim = stage.GetPrimAtPath(base_link_path.AppendChild("collisions"))
    if not collision_prim.IsValid():
        raise ValueError(
            f"Clutter object USD must contain baseLink/collisions under its default prim: "
            f"{asset_path}."
        )
    if rigid_prim.GetPath() != base_link_path:
        raise ValueError(
            "Clutter object rigid body must be the default prim's baseLink child, "
            f"got {rigid_prim.GetPath()} in {asset_path}."
        )
    bounds = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy],
        useExtentsHint=False,
    ).ComputeRelativeBound(collision_prim, rigid_prim)
    collision_range = bounds.ComputeAlignedRange()
    minimum_z = float(collision_range.GetMin()[2])
    maximum_z = float(collision_range.GetMax()[2])
    if not math.isfinite(minimum_z) or not math.isfinite(maximum_z) or maximum_z <= minimum_z:
        raise ValueError(
            f"Clutter object USD has invalid collision Z bounds "
            f"({minimum_z}, {maximum_z}): {asset_path}"
        )
    return -minimum_z * UsdGeom.GetStageMetersPerUnit(stage)


def apply_clutter_object_color(
    asset_prim: Usd.Prim, color: tuple[float, float, float], roughness: float
) -> None:
    """Bind the object's assigned solid color, for a USD spawner that runs without Kit and
    so authors no material itself."""
    from pxr import Gf, Sdf, UsdShade

    path = asset_prim.GetPath().AppendPath("AssignedColor")
    material = UsdShade.Material.Define(asset_prim.GetStage(), path)
    shader = UsdShade.Shader.Define(asset_prim.GetStage(), path.AppendChild("Shader"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(asset_prim).Bind(
        material, bindingStrength=UsdShade.Tokens.strongerThanDescendants
    )


def apply_clutter_object_material_binding_schemas(asset_prim: Usd.Prim) -> None:
    """Apply the material-binding schema to every prim that authors a binding without it,
    as the older assets do, changing no target or inheritance."""
    from pxr import Usd, UsdShade

    for prim in Usd.PrimRange(asset_prim):
        if prim.HasAPI(UsdShade.MaterialBindingAPI):
            continue
        if any(
            relationship.GetName() == "material:binding"
            or relationship.GetName().startswith("material:binding:")
            for relationship in prim.GetAuthoredRelationships()
        ):
            UsdShade.MaterialBindingAPI.Apply(prim)


def use_convex_hulls_for_clutter_object_collisions(asset_prim: Usd.Prim) -> None:
    """Collide a spawned clutter object as the convex hull of each of its collision meshes.

    The source assets use SDF or convex-decomposition approximations, both of which invoke
    GPU SDF cooking for every independently authored environment. Lifting an object needs
    only its exterior shape, so a convex hull avoids that cooking without changing the
    source USD.

    Args:
        asset_prim: Root prim of the spawned clutter object.

    Raises:
        ValueError: The spawned asset contains no collision mesh.
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    collision_mesh_count = 0
    for prim in Usd.PrimRange(asset_prim):
        if not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        mesh_collision_api = UsdPhysics.MeshCollisionAPI.Apply(prim)
        mesh_collision_api.GetApproximationAttr().Set("convexHull")
        collision_mesh_count += 1
    if collision_mesh_count == 0:
        raise ValueError(f"Clutter object contains no collision mesh: {asset_prim.GetPath()}")
