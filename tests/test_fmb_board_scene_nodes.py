import hashlib
import json
from pathlib import Path

import pytest

from dextrah.assets.fmb_objects import FMB_CATALOG_ASSET_PATH, FMB_CATALOG_PATH
from dextrah.assets.mesh_catalog import (
    MeshAssetCatalogError,
    load_mesh_asset_catalog,
    resolve_catalog_path,
)
from tests.test_mesh_asset_catalog import (
    UNIT_TREE,
    UNIT_USDA,
)


def _write_insertion_catalog(tmp_path: Path) -> Path:
    """A one-relation catalog whose two assets name one file of the unit tree; no file is
    written (``_bind_unit_tree`` publishes it)."""
    digest = hashlib.sha256(UNIT_USDA).hexdigest()
    manifest = {
        "schema_version": 6,
        "catalog_name": "test",
        "provenance": {"source": "unit test"},
        "assets": [
            {
                "name": "peg",
                "role": "manipulated_object",
                "tree": UNIT_TREE,
                "usd_path": "asset.usda",
                "sha256": digest,
                "default_prim": "/peg",
                "canonical_quat_xyzw": [1.0, 0.0, 0.0, 0.0],
                "physical_half_extents_m": [0.01, 0.02, 0.03],
                "keypoint_half_extents_m": [0.01, 0.02, 0.03],
                "yaw_symmetry_order": 1,
                "insertion_axis_local": [0.0, 0.0, 1.0],
                "end_flip_symmetric": True,
                "end_flip_axis_local": [1.0, 0.0, 0.0],
                "grasp_offset_m": 0.0,
                "base_offset_m": 0.03,
            },
            {
                "name": "board",
                "role": "fixture",
                "tree": UNIT_TREE,
                "usd_path": "asset.usda",
                "sha256": digest,
                "default_prim": "/board",
                "canonical_quat_xyzw": [0.0, 0.0, 0.0, 1.0],
                "physical_half_extents_m": [0.1, 0.1, 0.02],
                "footprint_xy_m": [0.2, 0.2],
                "base_offset_m": 0.02,
            },
        ],
        "insertions": [
            {
                "name": "peg_board",
                "manipulated_object": "peg",
                "fixture": "board",
                "object_position_in_fixture_m": [0.01, 0.02, 0.03],
                "object_quat_in_fixture_xyzw": [1.0, 0.0, 0.0, 0.0],
                "insertion_depth_m": 0.02,
                "insertion_clearance_m": 0.001,
            }
        ],
    }
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_shipped_catalog_has_validated_insertion_relation() -> None:
    catalog = load_mesh_asset_catalog(FMB_CATALOG_PATH)
    board_relations = tuple(
        relation for relation in catalog.insertions if relation.fixture == "board571"
    )
    assert len(board_relations) == 18
    insertion = catalog.insertion("peg93_board571")
    assets = {asset.name: asset for asset in catalog.assets}

    assert insertion.manipulated_object == "peg93"
    assert insertion.fixture == "board571"
    assert insertion.object_position_in_fixture_m == pytest.approx((-0.07268, 0.07098, 0.05))
    assert insertion.object_quat_in_fixture_xyzw == (1.0, 0.0, 0.0, 0.0)
    assert insertion.insertion_depth_m == pytest.approx(0.05)
    assert insertion.insertion_clearance_m == pytest.approx(0.0015)
    geometric_depth = (
        assets["board571"].physical_half_extents_m[2]
        + assets["peg93"].physical_half_extents_m[2]
        - insertion.object_position_in_fixture_m[2]
    )
    assert insertion.insertion_depth_m == pytest.approx(geometric_depth)

    star = catalog.insertion("star_peg_body18_board571")
    assert star.manipulated_object == "star_peg_body18"
    assert star.fixture == "board571"
    assert star.object_position_in_fixture_m == pytest.approx((-0.0737, 0.001852663, 0.025))
    assert star.object_quat_in_fixture_xyzw == (0.0, 1.0, 0.0, 0.0)
    assert star.insertion_depth_m == pytest.approx(0.05)
    assert star.insertion_clearance_m == pytest.approx(0.0015)
    star_geometric_depth = (
        assets["board571"].physical_half_extents_m[2]
        + assets["star_peg_body18"].physical_half_extents_m[2]
        - star.object_position_in_fixture_m[2]
    )
    assert star.insertion_depth_m == pytest.approx(star_geometric_depth)

    design_seed_xy = {
        "rectangle_peg_body24": (0.066255862, 0.070310317),
        "rectangle_peg_body45": (0.066255862, 0.070310317),
        "round_peg_body16": (-0.0078, 0.0042),
        "round_peg_body46": (-0.0078, 0.0042),
        "oval_peg_body27": (-0.004903323, 0.070406589),
        "oval_peg_body42": (-0.004903323, 0.070406589),
        "hexagon_peg_body17": (-0.073286868, -0.068145545),
        "hexagon_peg_body53": (-0.073286868, -0.068145545),
        "arch_peg_body25": (0.067148324, -0.073191072),
        "arch_peg_body48": (0.067148324, -0.073191072),
        "square_circle_peg_body73": (-0.07265127, 0.071378873),
        "double_square_peg_body79": (0.064783964, 0.003171202),
        "double_square_peg_body94": (0.064783964, 0.003171202),
        "three_prong_peg_body80": (-0.006149638, -0.070022256),
        "three_prong_peg_body88": (-0.006149638, -0.070022256),
    }
    # the long star shares the short star's ADEPT-tested seat XY (one cross-section, one hole), not a CAD seed
    long_star = catalog.insertion("star_peg_body40_board571")
    assert long_star.object_position_in_fixture_m[:2] == pytest.approx(
        star.object_position_in_fixture_m[:2]
    )
    assert long_star.object_quat_in_fixture_xyzw == star.object_quat_in_fixture_xyzw
    for relation in board_relations:
        asset = assets[relation.manipulated_object]
        assert relation.fixture == "board571"
        assert relation.object_quat_in_fixture_xyzw == asset.canonical_quat_xyzw
        assert relation.insertion_depth_m == pytest.approx(0.05)
        assert relation.insertion_clearance_m == pytest.approx(0.0015)
        expected_z = (
            assets["board571"].physical_half_extents_m[2]
            + asset.physical_half_extents_m[2]
            - relation.insertion_depth_m
        )
        assert relation.object_position_in_fixture_m[2] == pytest.approx(expected_z)
        if relation.manipulated_object in design_seed_xy:
            assert relation.object_position_in_fixture_m[:2] == pytest.approx(
                design_seed_xy[relation.manipulated_object]
            )


def test_catalog_path_resolution_expands_home_and_package_relative_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    assert resolve_catalog_path("~/catalog.json") == tmp_path / "catalog.json"
    assert resolve_catalog_path("fmb_objects/catalog.json") == FMB_CATALOG_PATH
    # the asset-relative spelling and the resolved file are the same catalog (one definition)
    assert resolve_catalog_path(FMB_CATALOG_ASSET_PATH) == FMB_CATALOG_PATH


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("manipulated_object", "missing", "must reference a manipulated_object"),
        ("fixture", "peg", "must reference a fixture"),
        ("insertion_depth_m", -0.001, "must be non-negative and finite"),
        ("insertion_clearance_m", 0.0, "must be positive and finite"),
        ("object_quat_in_fixture_xyzw", [0.0, 0.0, 0.0, 2.0], "unit length"),
    ],
)
def test_catalog_rejects_invalid_insertion_relations(
    tmp_path: Path, field: str, value: object, error: str
) -> None:
    path = _write_insertion_catalog(tmp_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["insertions"][0][field] = value
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(MeshAssetCatalogError, match=error):
        load_mesh_asset_catalog(path)
