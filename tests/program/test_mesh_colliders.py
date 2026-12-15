"""The Newton collider records and the committed convex parts loader: each refusal of an asset
that does not match its manifest or its source mesh, on copies of the published peg93 parts.
An edited source mesh is published as a unit tree, the manifest naming it as ``<tree>/<path>``."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from pxr import Gf, Sdf, Usd, UsdGeom

from dextrah.assets.tree_paths import TREE_REFERENCE_PREFIX, local_path, tree_path
from dextrah.assets.trees import AssetPinError
from dextrah.envs.kuka_allegro.insertion.fmb.spec import KUKA_ALLEGRO_FMB_INSERTION
from dextrah.program.mesh_colliders import (
    CommittedConvexParts,
    file_sha256,
    load_convex_parts,
    usd_mesh_sha256,
)
from tests.conftest import bind_fixture_tree

PEG_USD = KUKA_ALLEGRO_FMB_INSERTION.object.usd_path
PEG_PARTS = KUKA_ALLEGRO_FMB_INSERTION.object.newton_collider
SOURCE_PRIM = "/peg93/baseLink/collisions"
UNIT_TREE = "unit_tree"


def _parts_dir() -> Path:
    return tree_path(PEG_PARTS.manifest_path).parent


def _copy_asset(tmp_path: Path) -> Path:
    """The published parts and manifest copied (writable) to ``tmp_path``; returns the manifest."""
    shutil.copyfile(_parts_dir() / "parts.usda", tmp_path / "parts.usda")
    path = tmp_path / "manifest.json"
    shutil.copyfile(_parts_dir() / "manifest.json", path)
    return path


def _edit_manifest(path: Path, **changes: object) -> None:
    manifest = json.loads(path.read_text())
    manifest.update(changes)
    path.write_text(json.dumps(manifest))


def _edit_parts(manifest_path: Path, edit: Callable[[Usd.Stage], None]) -> None:
    """Apply ``edit`` to the copied parts layer's stage and record the new file digest."""
    parts = manifest_path.parent / "parts.usda"
    stage = Usd.Stage.Open(str(parts))
    edit(stage)
    stage.GetRootLayer().Save()
    _edit_manifest(manifest_path, parts_sha256=file_sha256(str(parts)))


def _source_copy(tmp_path: Path, edit: Callable[[Usd.Stage], None]) -> Path:
    """``PEG_USD`` flattened to ``tmp_path/source`` with ``edit`` applied."""
    path = tmp_path / "source" / "peg_source.usda"
    path.parent.mkdir()
    stage = Usd.Stage.Open(Usd.Stage.Open(local_path(PEG_USD)).Flatten())
    edit(stage)
    stage.Export(str(path))
    return path


def _bind_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edit: Callable[[Usd.Stage], None]
) -> str:
    """``_source_copy`` exposed as the only file of a fixture snapshot and bound
    alone (the parts copied before stay readable); returns its tree reference."""
    source = _source_copy(tmp_path, edit)
    bind_fixture_tree(UNIT_TREE, source.parent, monkeypatch)
    return f"{TREE_REFERENCE_PREFIX}{UNIT_TREE}/{source.name}"


def test_record_names_a_manifest_file() -> None:
    with pytest.raises(ValueError, match="must name a manifest .json file"):
        CommittedConvexParts("peg93_convex_parts/parts.usda")


@pytest.mark.parametrize(
    "manifest_path", ["fmb_objects/colliders/manifest.json", "asset-tree://fmb_objects/../m.json"]
)
def test_record_names_a_tree_reference_or_an_absolute_path(manifest_path: str) -> None:
    with pytest.raises(
        ValueError, match="reference or an absolute path|invalid asset tree reference"
    ):
        CommittedConvexParts(manifest_path)


def test_unbound_tree_fails_naming_it() -> None:
    with pytest.raises(AssetPinError, match="tree fmb_objects is not bound"):
        load_convex_parts(PEG_PARTS, PEG_USD)


@pytest.mark.asset_trees("fmb_objects")
def test_committed_asset_reads_in_the_body_frame() -> None:
    parts = load_convex_parts(PEG_PARTS, PEG_USD)
    assert parts.mesh_in_body == "baseLink/collisions"
    assert parts.part_names == tuple(f"part_{i:02d}" for i in range(14))
    assert parts.parts_usd_path == str(_parts_dir() / "parts.usda")


@pytest.mark.asset_trees("fmb_objects")
def test_copy_reads_like_the_committed_asset(tmp_path: Path) -> None:
    committed = load_convex_parts(PEG_PARTS, PEG_USD)
    copy = load_convex_parts(CommittedConvexParts(str(_copy_asset(tmp_path))), PEG_USD)
    assert copy.part_names == committed.part_names
    assert all((a == b).all() for a, b in zip(copy.points, committed.points, strict=True))


def test_missing_manifest_fails(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="manifest .*manifest.json does not exist"):
        load_convex_parts(CommittedConvexParts(str(tmp_path / "manifest.json")), PEG_USD)


@pytest.mark.asset_trees("fmb_objects")
def test_missing_parts_layer_fails(tmp_path: Path) -> None:
    manifest = _copy_asset(tmp_path)
    (tmp_path / "parts.usda").unlink()
    with pytest.raises(FileNotFoundError, match="parts layer .*parts.usda does not exist"):
        load_convex_parts(CommittedConvexParts(str(manifest)), PEG_USD)


@pytest.mark.asset_trees("fmb_objects")
def test_corrupt_parts_layer_fails(tmp_path: Path) -> None:
    manifest = _copy_asset(tmp_path)
    parts = tmp_path / "parts.usda"
    parts.write_text(parts.read_text().replace("0.0012571425", "0.0012571426", 1))
    with pytest.raises(ValueError, match="parts.usda hashes to .*its manifest .* records"):
        load_convex_parts(CommittedConvexParts(str(manifest)), PEG_USD)


@pytest.mark.asset_trees("fmb_objects")
@pytest.mark.parametrize("parts_file", ["../parts.usda", "/abs/parts.usda", ".", ".."])
def test_parts_file_outside_the_manifest_directory_fails(tmp_path: Path, parts_file: str) -> None:
    manifest = _copy_asset(tmp_path)
    _edit_manifest(manifest, parts_file=parts_file)
    with pytest.raises(ValueError, match="must be a file name in the manifest's directory"):
        load_convex_parts(CommittedConvexParts(str(manifest)), PEG_USD)


@pytest.mark.asset_trees("fmb_objects")
def test_parts_layer_with_a_composition_arc_fails(tmp_path: Path) -> None:
    manifest = _copy_asset(tmp_path)
    Sdf.Layer.CreateNew(str(tmp_path / "extra.usda")).Save()
    _edit_parts(manifest, lambda stage: stage.GetRootLayer().subLayerPaths.append("extra.usda"))
    with pytest.raises(ValueError, match=r"composes other layers \['extra.usda'\]"):
        load_convex_parts(CommittedConvexParts(str(manifest)), PEG_USD)


@pytest.mark.asset_trees("fmb_objects")
@pytest.mark.parametrize("change", [{"unknown": 1}, {"schema": 2}])
def test_malformed_manifest_fails(tmp_path: Path, change: dict[str, int]) -> None:
    manifest = _copy_asset(tmp_path)
    _edit_manifest(manifest, **change)
    with pytest.raises(ValueError, match="manifest keys differ|schema 2, expected 1"):
        load_convex_parts(CommittedConvexParts(str(manifest)), PEG_USD)


@pytest.mark.asset_trees("fmb_objects")
def test_other_object_usd_fails(tmp_path: Path) -> None:
    manifest = _copy_asset(tmp_path)
    other = _source_copy(tmp_path, lambda stage: None)
    with pytest.raises(ValueError, match="decomposes .*peg93.usd, but the object spawns"):
        load_convex_parts(CommittedConvexParts(str(manifest)), str(other))


@pytest.mark.asset_trees("fmb_objects")
def test_changed_source_mesh_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def move_a_point(stage: Usd.Stage) -> None:
        points = UsdGeom.Mesh(stage.GetPrimAtPath(SOURCE_PRIM)).GetPointsAttr()
        moved = list(points.Get())
        moved[0] = moved[0] + Gf.Vec3f(1e-4, 0.0, 0.0)
        points.Set(moved)

    manifest = _copy_asset(tmp_path)  # the published source's digest
    source = _bind_source(tmp_path, monkeypatch, move_a_point)
    _edit_manifest(manifest, source_usd=source.removeprefix(TREE_REFERENCE_PREFIX))
    with pytest.raises(ValueError, match="the source mesh changed since the parts were generated"):
        load_convex_parts(CommittedConvexParts(str(manifest)), source)


@pytest.mark.asset_trees("fmb_objects")
@pytest.mark.parametrize("prim", ["/peg93/baseLink", SOURCE_PRIM])
def test_transformed_source_frame_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prim: str
) -> None:
    manifest = _copy_asset(tmp_path)
    source = _bind_source(
        tmp_path,
        monkeypatch,
        lambda stage: (
            UsdGeom.Xformable(stage.GetPrimAtPath(prim))
            .AddTranslateOp()
            .Set(Gf.Vec3d(0.0, 0.0, 0.01))
        ),
    )
    _edit_manifest(
        manifest,
        source_usd=source.removeprefix(TREE_REFERENCE_PREFIX),
        source_mesh_sha256=usd_mesh_sha256(local_path(source), SOURCE_PRIM),
    )
    with pytest.raises(ValueError, match=f"{prim} is transformed; the parts must share"):
        load_convex_parts(CommittedConvexParts(str(manifest)), source)


@pytest.mark.asset_trees("fmb_objects")
def test_part_count_mismatch_fails(tmp_path: Path) -> None:
    manifest = _copy_asset(tmp_path)
    _edit_parts(manifest, lambda stage: stage.RemovePrim("/convex_parts/part_13"))
    with pytest.raises(ValueError, match="holds 13 parts, its manifest .* records 14"):
        load_convex_parts(CommittedConvexParts(str(manifest)), PEG_USD)


@pytest.mark.asset_trees("fmb_objects")
def test_transformed_part_fails(tmp_path: Path) -> None:
    manifest = _copy_asset(tmp_path)
    _edit_parts(
        manifest,
        lambda stage: (
            UsdGeom.Xformable(stage.GetPrimAtPath("/convex_parts/part_03"))
            .AddTranslateOp()
            .Set(Gf.Vec3d(0, 0, 0.01))
        ),
    )
    with pytest.raises(ValueError, match="part_03 is not an untransformed Mesh"):
        load_convex_parts(CommittedConvexParts(str(manifest)), PEG_USD)
