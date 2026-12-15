"""Derived albedo atlases for Newton Warp's single-texture mesh renderer.

Only rendering attributes change. Normal/ORM/emissive texture inputs are removed
from the derivative because Newton Warp does not implement those texture maps.
Canonical USD and texture assets are never edited.
Source paths retain snapshot symlinks so USD sees file extensions and sibling textures.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt


def _texture_path(source: Path, value: Sdf.AssetPath) -> Path:
    # Generated source USD can retain the artist/exporter's absolute workspace
    # paths. The owning package's sibling textures are the portable authority.
    packaged = source.parent / "textures" / Path(value.path).name
    if packaged.exists() or "<UDIM>" in packaged.name:
        return packaged
    resolved = Path(value.resolvedPath) if value.resolvedPath else source.parent / value.path
    if not resolved.is_file():
        raise FileNotFoundError(f"Cannot resolve visual texture {value.path!r} for {source}")
    return resolved


def _active_source_prims(stage: Usd.Stage):
    # Flatten() preserves instances as references to authorable prototype
    # source prims. Those sources are `over` specs, omitted by Traverse() even
    # though their meshes are rendered through instance prototypes.
    return (
        prim
        for prim in stage.TraverseAll()
        if prim.IsActive() and prim.IsLoaded() and not prim.IsAbstract()
    )


def _albedo_inputs(stage: Usd.Stage) -> list[UsdShade.Input]:
    return [
        inp
        for prim in _active_source_prims(stage)
        if prim.IsA(UsdShade.Shader)
        for inp in UsdShade.Shader(prim).GetInputs()
        if inp.GetBaseName() == "diffuse_texture" and inp.Get()
    ]


def _material_of(inp: UsdShade.Input) -> Usd.Prim:
    material = inp.GetPrim().GetParent()
    while material and not material.IsA(UsdShade.Material):
        material = material.GetParent()
    if not material:
        raise ValueError(f"No material ancestor for {inp.GetAttr().GetPath()}")
    return material


def binds_udim_albedo(source_usd: str | Path) -> bool:
    """Whether a mesh of the asset binds a material with a UDIM albedo texture: the assets
    ``bake_udim_visual_asset`` bakes, which Newton Warp renders only through their atlas.

    Reads the asset as the bake does (flattened, instance sources included); an unresolvable
    texture raises as it does there.
    """
    source = Path(os.path.abspath(source_usd))
    stage = Usd.Stage.Open(Usd.Stage.Open(str(source)).Flatten())
    udim_materials = {
        _material_of(inp).GetPath()
        for inp in _albedo_inputs(stage)
        if "<UDIM>" in _texture_path(source, inp.Get()).name
    }
    for prim in _active_source_prims(stage):
        if prim.IsA(UsdGeom.Mesh):
            material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            if material and material.GetPath() in udim_materials:
                return True
    return False


def _input_hashes(source: Path, stage: Usd.Stage) -> dict[str, str]:
    inputs = {Path(__file__).resolve(), source}
    inputs.update(Path(layer.realPath) for layer in stage.GetUsedLayers() if layer.realPath)
    for inp in _albedo_inputs(stage):
        path = _texture_path(source, inp.Get())
        if "<UDIM>" in path.name:
            tiles = list(path.parent.glob(path.name.replace("<UDIM>", "[0-9][0-9][0-9][0-9]")))
            if not tiles:
                raise FileNotFoundError(f"No UDIM tiles for {path}")
            inputs.update(tiles)
        else:
            inputs.add(path)
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(inputs)}


def _atlas(pattern: Path, destination: Path) -> tuple[int, int, int, int]:
    prefix, suffix = pattern.name.split("<UDIM>")
    tiles = sorted(pattern.parent.glob(pattern.name.replace("<UDIM>", "[0-9][0-9][0-9][0-9]")))
    if not tiles:
        raise FileNotFoundError(f"No UDIM tiles for {pattern}")
    coords = []
    for tile in tiles:
        tile_id = int(tile.name[len(prefix) : len(tile.name) - len(suffix)]) - 1001
        coords.append((tile_id % 10, tile_id // 10))
    x0, y0 = np.min(coords, axis=0).tolist()
    x1, y1 = np.max(coords, axis=0).tolist()
    columns, rows = x1 - x0 + 1, y1 - y0 + 1
    if len(tiles) != columns * rows:
        raise ValueError(f"Sparse UDIM layout is not supported: {pattern}")
    with Image.open(tiles[0]) as first:
        width, height = first.size
    image = Image.new("RGB", (columns * width, rows * height))
    for tile, (x, y) in zip(tiles, coords, strict=True):
        with Image.open(tile) as part:
            if part.size != (width, height):
                raise ValueError(f"Inconsistent UDIM tile dimensions: {tile}")
            # USD v points up, image row coordinates point down.
            image.paste(part.convert("RGB"), ((x - x0) * width, (y1 - y) * height))
    image.save(destination)
    return x0, y0, columns, rows


def bake_udim_visual_asset(source_usd: Path, output_dir: Path) -> Path:
    """Bake a standalone derivative, retaining all non-rendering scene data.

    Albedo texels are copied without resizing or color-space conversion. UVs
    undergo the corresponding affine mapping, retaining indices/interpolation.
    The destination must be new so existing generated assets cannot be clobbered.
    """
    source = Path(os.path.abspath(source_usd))
    output_dir.mkdir(parents=True, exist_ok=False)
    textures = output_dir / "textures"
    textures.mkdir()
    original = Usd.Stage.Open(str(source))
    stage = Usd.Stage.Open(original.Flatten())
    layouts: dict[str, tuple[int, int, int, int]] = {}
    converted = {}
    for inp in _albedo_inputs(stage):
        path = _texture_path(source, inp.Get())
        if "<UDIM>" in path.name:
            target = textures / path.name.replace("<UDIM>", "atlas")
            if path not in converted:
                converted[path] = _atlas(path, target)
            # Material binding identifies exactly the meshes whose UVs use
            # this atlas; hand meshes using their own texture stay untouched.
            layouts[str(_material_of(inp).GetPath())] = converted[path]
        else:
            target = textures / path.name
            if not target.exists():
                shutil.copyfile(path, target)
        inp.Set(Sdf.AssetPath(f"./textures/{target.name}"))

    changed_meshes = []
    for prim in list(_active_source_prims(stage)):
        if prim.IsA(UsdShade.Shader):
            for name in ("normalmap_texture", "ORM_texture", "emissive_mask_texture"):
                inp = UsdShade.Shader(prim).GetInput(name)
                if inp:
                    inp.Set(Sdf.AssetPath(""))
        if not prim.IsA(UsdGeom.Mesh):
            continue
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        layout = layouts.get(str(material.GetPath())) if material else None
        if layout is None:
            continue
        uv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
        if not uv or uv.Get() is None:
            raise ValueError(f"Textured mesh lacks st UVs: {prim.GetPath()}")
        values = np.asarray(uv.Get(), dtype=np.float32).copy()
        x0, y0, columns, rows = layout
        values[:, 0] = (values[:, 0] - x0) / columns
        values[:, 1] = (values[:, 1] - y0) / rows
        uv.Set(Vt.Vec2fArray.FromNumpy(values))
        changed_meshes.append(str(prim.GetPath()))
    if not changed_meshes:
        raise ValueError(f"No UDIM-bound meshes found in {source}")
    result = output_dir / "robot.usdc"
    stage.GetRootLayer().Export(str(result))
    manifest = {
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "input_sha256": _input_hashes(source, original),
        "atlas_materials": layouts,
        "uv_remapped_meshes": changed_meshes,
        "limitations": ["albedo only; normal/ORM/emissive maps not implemented by Newton Warp"],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return result


def cached_newton_visual_asset(source_usd: str) -> str:
    """Prepare a content-addressed derivative once, safely across local ranks."""
    source = Path(os.path.abspath(source_usd))
    stage = Usd.Stage.Open(str(source))
    digest = hashlib.sha256()
    # Include source locations as well as contents: the manifest must describe
    # the exact package inputs used by this workspace, not another checkout.
    digest.update(json.dumps(_input_hashes(source, stage), sort_keys=True).encode())
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "dextrah/newton_visuals"
    root.mkdir(parents=True, exist_ok=True)
    target = root / digest.hexdigest()
    with (root / f"{target.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (target / "robot.usdc").is_file():
            with tempfile.TemporaryDirectory(prefix="atlas-", dir=root) as temporary:
                # Bake into a new child; promote only the complete bundle.
                asset = Path(temporary) / "asset"
                bake_udim_visual_asset(source, asset)
                asset.rename(target)
    return str(target / "robot.usdc")
