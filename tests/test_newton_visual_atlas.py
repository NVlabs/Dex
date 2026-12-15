"""A renderer-only texture conversion must leave physical geometry untouched."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

from dextrah.assets.newton_visuals import (
    _atlas,
    bake_udim_visual_asset,
    binds_udim_albedo,
    cached_newton_visual_asset,
)


@pytest.mark.parametrize("snapshot_links", [False, True])
def test_atlas_preserves_texels_uv_interpolation_and_physics(
    tmp_path: Path, snapshot_links: bool
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    textures = source / "textures"
    textures.mkdir()
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    for tile, color in enumerate(colors, start=1001):
        Image.new("RGB", (4, 4), color).save(textures / f"albedo.{tile}.png")
    stage = Usd.Stage.CreateNew(str(source / "robot.usda"))
    root = UsdGeom.Xform.Define(stage, "/Robot").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(2.5)
    material = UsdShade.Material.Define(stage, "/Robot/Material")
    shader = UsdShade.Shader.Define(stage, "/Robot/Material/Shader")
    shader.CreateIdAttr("OmniPBR")
    shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath("./textures/albedo.<UDIM>.png")
    )
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    mesh = UsdGeom.Mesh.Define(stage, "/Robot/visuals/Mesh")
    points = Vt.Vec3fArray([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    )
    uv.Set(Vt.Vec2fArray([Gf.Vec2f(0.5, 0.5), Gf.Vec2f(1.5, 0.5), Gf.Vec2f(2.5, 0.5)]))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    stage.GetRootLayer().Save()

    if snapshot_links:
        blobs = tmp_path / "blobs"
        blobs.mkdir()
        for index, path in enumerate(sorted(source.rglob("*"))):
            if path.is_file():
                blob = blobs / str(index)
                path.rename(blob)
                path.symlink_to(blob)

    assert binds_udim_albedo(source / "robot.usda")
    result = bake_udim_visual_asset(source / "robot.usda", tmp_path / "derived")
    derived = Usd.Stage.Open(str(result))
    assert derived.GetDefaultPrim().GetPath() == root.GetPath()
    assert UsdPhysics.MassAPI(derived.GetDefaultPrim()).GetMassAttr().Get() == 2.5
    out_mesh = UsdGeom.Mesh(derived.GetPrimAtPath(mesh.GetPath()))
    assert out_mesh.GetPointsAttr().Get() == points
    assert out_mesh.GetFaceVertexIndicesAttr().Get() == [0, 1, 2]
    out_uv = UsdGeom.PrimvarsAPI(out_mesh).GetPrimvar("st")
    assert out_uv.GetInterpolation() == "faceVarying"
    np.testing.assert_allclose(np.asarray(out_uv.Get()), [[1 / 6, 0.5], [0.5, 0.5], [5 / 6, 0.5]])
    texture = (
        UsdShade.Shader(derived.GetPrimAtPath(shader.GetPath())).GetInput("diffuse_texture").Get()
    )
    assert not Path(texture.path).is_absolute()
    with Image.open(texture.resolvedPath) as atlas:
        assert atlas.size == (12, 4)
        assert [atlas.getpixel((x, 2)) for x in (2, 6, 10)] == colors
    assert "<UDIM>" in str(shader.GetInput("diffuse_texture").Get())

    # Runtime cache is reused, but a source texture change invalidates it.
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
        first = cached_newton_visual_asset(str(source / "robot.usda"))
        assert cached_newton_visual_asset(str(source / "robot.usda")) == first
        Image.new("RGB", (4, 4), (100, 100, 100)).save(textures / "albedo.1001.png")
        assert cached_newton_visual_asset(str(source / "robot.usda")) != first


def test_atlas_rows_follow_usd_v_direction(tmp_path):
    Image.new("RGB", (4, 4), (255, 0, 0)).save(tmp_path / "albedo.1001.png")
    Image.new("RGB", (4, 4), (0, 255, 0)).save(tmp_path / "albedo.1011.png")
    output = tmp_path / "atlas.png"
    assert _atlas(tmp_path / "albedo.<UDIM>.png", output) == (0, 0, 1, 2)
    with Image.open(output) as atlas:
        assert atlas.getpixel((2, 2)) == (0, 255, 0)
        assert atlas.getpixel((2, 6)) == (255, 0, 0)


def test_instanceable_visuals_remap_the_rendered_prototype_once(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    textures = source / "textures"
    textures.mkdir()
    for tile in (1001, 1002, 1003):
        Image.new("RGB", (4, 4), (tile - 1000, 0, 0)).save(textures / f"albedo.{tile}.png")

    stage = Usd.Stage.CreateNew(str(source / "robot.usda"))
    robot = UsdGeom.Xform.Define(stage, "/Robot").GetPrim()
    stage.SetDefaultPrim(robot)
    UsdPhysics.MassAPI.Apply(robot).CreateMassAttr(2.5)
    material = UsdShade.Material.Define(stage, "/Robot/Looks/Arm")
    shader = UsdShade.Shader.Define(stage, "/Robot/Looks/Arm/Shader")
    shader.CreateIdAttr("OmniPBR")
    shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath("./textures/albedo.<UDIM>.png")
    )
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    unused_shader = UsdShade.Shader.Define(stage, "/UnusedShader")
    unused_shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath("./textures/missing.<UDIM>.png")
    )
    stage.GetRootLayer().GetPrimAtPath("/UnusedShader").specifier = Sdf.SpecifierClass
    assert unused_shader.GetPrim().IsAbstract()
    library_path = "/_VisualGeometry/base_link/shell/shell"
    library_mesh = UsdGeom.Mesh.Define(stage, library_path)
    library_mesh.CreatePointsAttr(
        Vt.Vec3fArray([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
    )
    library_mesh.CreateFaceVertexCountsAttr([3])
    library_mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    library_uv = UsdGeom.PrimvarsAPI(library_mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    )
    original_uvs = [[0.5, 0.5], [1.5, 0.5], [2.5, 0.5]]
    library_uv.Set(Vt.Vec2fArray([Gf.Vec2f(*uv) for uv in original_uvs]))
    UsdShade.MaterialBindingAPI.Apply(library_mesh.GetPrim()).Bind(material)
    instance = UsdGeom.Xform.Define(stage, "/Robot/base_link/shell").GetPrim()
    instance.GetReferences().AddInternalReference(Sdf.Path("/_VisualGeometry/base_link/shell"))
    instance.SetInstanceable(True)
    stage.GetRootLayer().Save()
    assert instance.IsInstance()

    result = bake_udim_visual_asset(source / "robot.usda", tmp_path / "derived")
    derived = Usd.Stage.Open(str(result))
    visible_instance = derived.GetPrimAtPath(instance.GetPath())
    assert visible_instance.IsInstance()
    rendered_mesh = next(
        prim for prim in Usd.PrimRange(visible_instance.GetPrototype()) if prim.IsA(UsdGeom.Mesh)
    )
    rendered_uv = UsdGeom.PrimvarsAPI(rendered_mesh).GetPrimvar("st")
    expected = [[1 / 6, 0.5], [0.5, 0.5], [5 / 6, 0.5]]
    np.testing.assert_allclose(np.asarray(rendered_uv.Get()), expected)
    np.testing.assert_allclose(
        np.asarray(UsdGeom.PrimvarsAPI(derived.GetPrimAtPath(library_path)).GetPrimvar("st").Get()),
        expected,
    )
    np.testing.assert_allclose(np.asarray(library_uv.Get()), original_uvs)
    assert UsdPhysics.MassAPI(derived.GetDefaultPrim()).GetMassAttr().Get() == 2.5
    manifest = json.loads((result.parent / "manifest.json").read_text())
    remapped = manifest["uv_remapped_meshes"]
    assert library_path in remapped
    assert any(path.startswith("/Flattened_Prototype_") for path in remapped)
    assert len(remapped) == 2


def test_failed_bake_removes_partial_cache_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "robot.usda"
    stage = Usd.Stage.CreateNew(str(source))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Robot").GetPrim())
    stage.GetRootLayer().Save()
    original = source.read_bytes()
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    # This USD reaches the bake before failing because it has no UDIM meshes.
    with pytest.raises(ValueError, match="No UDIM-bound meshes"):
        cached_newton_visual_asset(str(source))

    cache = tmp_path / "cache" / "dextrah" / "newton_visuals"
    assert not any(path.is_dir() for path in cache.iterdir())
    assert source.read_bytes() == original


@pytest.mark.parametrize(
    "tiles, message",
    [
        ([], "No UDIM tiles"),
        ([(1001, 4), (1003, 4)], "Sparse UDIM"),
        ([(1001, 4), (1002, 8)], "Inconsistent UDIM"),
    ],
)
def test_invalid_atlas_fails_loudly(tmp_path, tiles, message):
    for tile, width in tiles:
        Image.new("RGB", (width, 4)).save(tmp_path / f"albedo.{tile}.png")
    with pytest.raises((ValueError, FileNotFoundError), match=message):
        _atlas(tmp_path / "albedo.<UDIM>.png", tmp_path / "atlas.png")
