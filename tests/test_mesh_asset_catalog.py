import hashlib
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from dex_tensors.engine import TensorRef, build

from dextrah.assets.fmb_objects import FMB_CATALOG_PATH
from dextrah.assets.mesh_catalog import (
    MeshAssetCatalogError,
    MeshInsertionSpec,
    load_mesh_asset_catalog,
)
from dextrah.assets.trees import AssetPinError, tree_root
from dextrah.nodes.scene.mesh_object import MeshObjectSourceNode
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.mesh_colliders import AuthoredMeshHull
from tests.conftest import bind_fixture_tree

N = 4
# The lift-spawn inputs the mesh node takes as cfg: the spawn centre these tests' envs carry
# (no longer read off env.cfg), the whole USD file as the object prim, the clone-plan spawn.
MESH_LIFT_INPUTS = {
    "x_center": -0.6,
    "y_center": 0.1,
    "left_right_offset": 0.0,
    "height_above_table": 0.4,
    "usd_subprim_path": "",
    "spawn_objects_per_env": False,
    "newton_collider": AuthoredMeshHull(),
}
# The point cloud is opt-in: the sample size and seed the catalog tests read it at.
MESH_POINTCLOUD = {"pointcloud_num_points": 64, "pointcloud_seed": 42}
FMB_PEG_NAMES = (
    "peg93",
    "star_peg_body18",
    "rectangle_peg_body24",
    "rectangle_peg_body45",
    "round_peg_body16",
    "round_peg_body46",
    "oval_peg_body27",
    "oval_peg_body42",
    "hexagon_peg_body17",
    "hexagon_peg_body53",
    "arch_peg_body25",
    "arch_peg_body48",
    "square_circle_peg_body73",
    "double_square_peg_body79",
    "double_square_peg_body94",
    "three_prong_peg_body80",
    "three_prong_peg_body88",
    "star_peg_body40",
)
SUITE2_OBJECT_NAMES = (
    "lw_test_tube",
    "s09_shoe",
    "micro_motor_rotor",
    "power_plug",
)
CATALOG_MANIPULATED_OBJECT_NAMES = FMB_PEG_NAMES + SUITE2_OBJECT_NAMES
CATALOG_FIXTURE_NAMES = (
    "board571",
    "lw_test_tube_rack",
    "bookshelf_design12",
    "micro_motor_stator",
    "power_socket",
)
# The published trees the shipped catalog names (tests/asset_trees.yaml).
CATALOG_TREES = (
    "fmb_objects",
    "lw_test_tube_insertion_rl",
    "bookshelf_design12_s09_shoe_placement_rl",
    "micro_motor_rotor_stator_insertion_rl",
    "plug_socket_insertion_rl",
)
# A tree only these tests publish, into a per-test cache.
UNIT_TREE = "unit_tree"
# The smallest valid USD layer.
UNIT_USDA = b"#usda 1.0\n"


class Info:
    num_envs = N
    device = "cpu"


class _FakeRootView:
    def get_masses(self) -> torch.Tensor:
        return torch.full((N, 1), 0.1)


class _FakeRigidObject:
    def __init__(self) -> None:
        # The shape compat.isaaclab.read_rigid_body_masses holds the read to.
        self.num_instances, self.num_bodies = N, 1
        self.data = SimpleNamespace(
            root_pos_w=torch.zeros(N, 3),
            root_quat_w=torch.zeros(N, 4),
            root_vel_w=torch.zeros(N, 6),
        )
        self.root_view = _FakeRootView()
        self.written_pose = torch.empty(0)

    def write_root_pose_to_sim_index(self, root_pose: torch.Tensor, env_ids: torch.Tensor) -> None:
        self.written_pose = root_pose.clone()
        self.data.root_pos_w[env_ids] = root_pose[:, :3]
        self.data.root_quat_w[env_ids] = root_pose[:, 3:7]

    def write_root_velocity_to_sim_index(
        self, root_velocity: torch.Tensor, env_ids: torch.Tensor
    ) -> None:
        self.data.root_vel_w[env_ids] = root_velocity


def _bind_unit_tree(
    files: Mapping[str, bytes], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Expose the unit files through the snapshot fixture and normal run mapping."""
    source = tmp_path / "snapshot"
    for relative, data in files.items():
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    bind_fixture_tree(UNIT_TREE, source, monkeypatch)


def _write_catalog(
    tmp_path: Path,
    *,
    asset_path: str = "peg.usda",
    asset_sha256: str = hashlib.sha256(UNIT_USDA).hexdigest(),
) -> Path:
    """A one-asset catalog naming ``asset_path`` in the unit tree; no asset file is written."""
    manifest = {
        "schema_version": 6,
        "catalog_name": "test",
        "provenance": {"source": "unit test"},
        "assets": [
            {
                "name": "peg",
                "role": "manipulated_object",
                "tree": UNIT_TREE,
                "usd_path": asset_path,
                "sha256": asset_sha256,
                "default_prim": "/peg",
                "canonical_quat_xyzw": [1.0, 0.0, 0.0, 0.0],
                "physical_half_extents_m": [0.1, 0.2, 0.3],
                "keypoint_half_extents_m": [0.4, 0.5, 0.6],
                "yaw_symmetry_order": 1,
                "insertion_axis_local": [0.0, 0.0, 1.0],
                "end_flip_symmetric": True,
                "end_flip_axis_local": [1.0, 0.0, 0.0],
                "grasp_offset_m": 0.25,
                "base_offset_m": 0.3,
            }
        ],
    }
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def _add_fixture_and_insertion(path: Path, *, insertion_depth_m: float) -> None:
    document = json.loads(path.read_text(encoding="utf-8"))
    document["assets"].append(
        {
            "name": "fixture",
            "role": "fixture",
            "tree": "fixture_tree",
            "usd_path": "fixture.usda",
            "sha256": hashlib.sha256(UNIT_USDA).hexdigest(),
            "default_prim": "/fixture",
            "canonical_quat_xyzw": [0.0, 0.0, 0.0, 1.0],
            "physical_half_extents_m": [0.4, 0.5, 0.6],
            "footprint_xy_m": [0.8, 1.0],
            "base_offset_m": 0.0,
        }
    )
    document["insertions"] = [
        {
            "name": "peg_fixture",
            "manipulated_object": "peg",
            "fixture": "fixture",
            "object_position_in_fixture_m": [0.0, 0.0, 0.0],
            "object_quat_in_fixture_xyzw": [0.0, 0.0, 0.0, 1.0],
            "insertion_depth_m": insertion_depth_m,
            "insertion_clearance_m": 0.001,
        }
    ]
    path.write_text(json.dumps(document), encoding="utf-8")


@pytest.mark.asset_trees("fmb_objects")
def test_shipped_fmb_catalog_matches_asset_records() -> None:
    catalog = load_mesh_asset_catalog(FMB_CATALOG_PATH)
    document = json.loads(FMB_CATALOG_PATH.read_text(encoding="utf-8"))
    fmb_root = tree_root("fmb_objects")

    assert document["schema_version"] == 6
    assert catalog.name == "fmb_objects"
    assert tuple(asset.name for asset in catalog.manipulated_objects()) == (
        CATALOG_MANIPULATED_OBJECT_NAMES
    )
    assert tuple(asset.name for asset in catalog.fixtures()) == CATALOG_FIXTURE_NAMES
    # The FMB parts live in fmb_objects; each internally sourced pair, at its dataset tree's root.
    assert {asset.name: (asset.tree, asset.tree_usd_path) for asset in catalog.assets} == {
        **{name: ("fmb_objects", f"USD/{name}.usda") for name in FMB_PEG_NAMES},
        "peg93": ("fmb_objects", "USD/peg93.usd"),
        "board571": ("fmb_objects", "USD/board571.usd"),
        "lw_test_tube": ("lw_test_tube_insertion_rl", "lw_test_tube_flat_cap.usda"),
        "lw_test_tube_rack": ("lw_test_tube_insertion_rl", "lw_test_tube_rack.usda"),
        "s09_shoe": ("bookshelf_design12_s09_shoe_placement_rl", "bookshelf_shoe.usda"),
        "bookshelf_design12": (
            "bookshelf_design12_s09_shoe_placement_rl",
            "bookshelf_design12.usda",
        ),
        "micro_motor_rotor": ("micro_motor_rotor_stator_insertion_rl", "micro_motor_rotor.usda"),
        "micro_motor_stator": ("micro_motor_rotor_stator_insertion_rl", "micro_motor_stator.usda"),
        "power_plug": ("plug_socket_insertion_rl", "power_plug.usda"),
        "power_socket": ("plug_socket_insertion_rl", "power_socket.usda"),
    }

    peg = catalog.manipulated_objects()[: len(FMB_PEG_NAMES)]
    assert len(peg) == 18
    assert peg[0].canonical_quat_xyzw == (1.0, 0.0, 0.0, 0.0)
    assert peg[0].physical_half_extents_m == pytest.approx((0.0264, 0.0099, 0.0750))
    assert peg[0].keypoint_half_extents_m == pytest.approx(peg[0].physical_half_extents_m)
    assert peg[0].yaw_symmetry_order == 1
    assert peg[0].insertion_axis_local == (0.0, 0.0, 1.0)
    assert peg[0].end_flip_symmetric is False
    assert peg[0].end_flip_axis_local is None
    assert peg[1].canonical_quat_xyzw == (0.0, 1.0, 0.0, 0.0)
    assert peg[1].physical_half_extents_m == pytest.approx((0.021975844, 0.022957742, 0.05))
    assert peg[1].keypoint_half_extents_m == pytest.approx(peg[1].physical_half_extents_m)
    assert peg[1].yaw_symmetry_order == 5
    assert peg[1].insertion_axis_local == (0.0, 0.0, 1.0)
    assert peg[1].end_flip_axis_local == (0.0, 1.0, 0.0)
    expected_symmetry = {
        "peg93": 1,
        "star_peg_body18": 5,
        "rectangle_peg_body24": 2,
        "rectangle_peg_body45": 2,
        "round_peg_body16": 0,
        "round_peg_body46": 0,
        "oval_peg_body27": 2,
        "oval_peg_body42": 2,
        "hexagon_peg_body17": 6,
        "hexagon_peg_body53": 6,
        "arch_peg_body25": 1,
        "arch_peg_body48": 1,
        "square_circle_peg_body73": 1,
        "double_square_peg_body79": 2,
        "double_square_peg_body94": 2,
        "three_prong_peg_body80": 3,
        "three_prong_peg_body88": 3,
        "star_peg_body40": 5,
    }
    assert {asset.name: asset.yaw_symmetry_order for asset in peg} == expected_symmetry
    assert all(asset.insertion_axis_local == (0.0, 0.0, 1.0) for asset in peg)
    end_flip_asymmetric = {
        "peg93",
        "square_circle_peg_body73",
        "double_square_peg_body79",
        "double_square_peg_body94",
        "three_prong_peg_body80",
        "three_prong_peg_body88",
    }
    assert {asset.name for asset in peg if not asset.end_flip_symmetric} == end_flip_asymmetric
    expected_flip_axes = {
        "star_peg_body18": (0.0, 1.0, 0.0),
        "rectangle_peg_body24": (1.0, 0.0, 0.0),
        "rectangle_peg_body45": (1.0, 0.0, 0.0),
        "round_peg_body16": (1.0, 0.0, 0.0),
        "round_peg_body46": (1.0, 0.0, 0.0),
        "oval_peg_body27": (1.0, 0.0, 0.0),
        "oval_peg_body42": (1.0, 0.0, 0.0),
        "hexagon_peg_body17": (1.0, 0.0, 0.0),
        "hexagon_peg_body53": (1.0, 0.0, 0.0),
        "arch_peg_body25": (0.0, 1.0, 0.0),
        "arch_peg_body48": (0.0, 1.0, 0.0),
        "star_peg_body40": (0.0, 1.0, 0.0),
    }
    assert {
        asset.name: asset.end_flip_axis_local for asset in peg if asset.end_flip_symmetric
    } == expected_flip_axes
    assert all(asset.end_flip_axis_local is None for asset in peg if not asset.end_flip_symmetric)
    assert all(asset.grasp_offset_m == pytest.approx(0.025) for asset in peg)
    assert all(
        asset.base_offset_m == pytest.approx(asset.physical_half_extents_m[2]) for asset in peg
    )

    suite2 = {asset.name: asset for asset in catalog.manipulated_objects()[len(peg) :]}
    assert set(suite2) == set(SUITE2_OBJECT_NAMES)
    assert {name: asset.yaw_symmetry_order for name, asset in suite2.items()} == {
        "lw_test_tube": 0,
        "s09_shoe": 1,
        "micro_motor_rotor": 3,
        "power_plug": 1,
    }
    assert all(asset.insertion_axis_local == (0.0, 0.0, -1.0) for asset in suite2.values())
    assert all(asset.end_flip_symmetric is False for asset in suite2.values())
    assert {name: asset.grasp_offset_m for name, asset in suite2.items()} == pytest.approx(
        {
            "lw_test_tube": 0.02,
            "s09_shoe": 0.0529,
            "micro_motor_rotor": 0.02,
            "power_plug": 0.02,
        }
    )
    assert {name: asset.base_offset_m for name, asset in suite2.items()} == pytest.approx(
        {
            "lw_test_tube": 0.05175,
            "s09_shoe": 0.0,
            "micro_motor_rotor": 0.011635239,
            "power_plug": 0.031225,
        }
    )
    assert document["provenance"]["historical_reward_geometry"] == {
        "peg93_half_extents_m": [0.05, 0.03, 0.2],
        "runtime_usage": "record only; runtime keypoints use per-asset keypoint geometry",
    }
    assert document["provenance"]["verified_public_cad_derivatives"]["star_peg_body18"] == {
        "source_file": "peg.step",
        "source_sha256": "b1ca6ec178920e87b0e1410aaa5a37f4d1e370ca1d6ab985630434ba5f45e8e7",
        "source_body": "Body18",
        "historical_asset_sha256": "9b1d59b2027dfe12bf0e93143e88a759aa331b5c9525cfec07c219cfca9cc042",
        "historical_repository_source_commit": "3af77ee9cee26de6c38503ea09abb9323df93d9c",
        "current_asset": "Regenerated on the insertion symmetry axis; see conversion_manifest.json",
    }
    conversion_manifest_path = fmb_root / "conversion_manifest.json"
    assert document["provenance"]["board571_public_cad_conversion"] == {
        "manifest": conversion_manifest_path.name,
        "manifest_sha256": hashlib.sha256(conversion_manifest_path.read_bytes()).hexdigest(),
        "generated_asset_count": 17,
        "relation_pose_status": "CAD design seeds; pending batched Isaac settle/contact validation",
    }
    assert document["provenance"]["suite2_internal_assets"] == {
        "manifest": "suite2_asset_manifest.json",
        "reference_repository_commit": "63bf2fd8fffc4ad4807bbc2f6aa5212a5126e07a",
        "asset_pair_count": 5,
        "license_status": "NVIDIA-internal lineage; not claimed as public FMB CC BY derivatives",
    }

    # The import receipt keeps the names the pairs were imported under.
    suite2_manifest = json.loads((fmb_root / "suite2_asset_manifest.json").read_text())
    assert suite2_manifest["verification"]["placement_contract"] == {
        "micro_motor_rotor_base_offset_m": 0.011635239,
        "micro_motor_rotor_support": "collision-safe nose contact, not the broad-ring projection",
        "fixture_footprint_frame": "asset-local XY before canonical rotation and sampled yaw",
        "fixture_relative_relations": {
            "micro_motor_rotor_stator": {
                "position_m": [0.0, 0.0, 0.0201352387098168],
                "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
            },
            "harman_eng_plug_socket": {
                "position_m": [-0.04785, -0.019, 0.034295],
                "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
            },
        },
    }

    fixtures = {asset.name: asset for asset in catalog.fixtures()}
    assert fixtures["board571"].physical_half_extents_m == pytest.approx((0.115, 0.115, 0.025))
    # One approx per footprint: pytest.approx refuses a mapping whose values are tuples.
    expected_footprints = {
        "board571": (0.23, 0.23),
        "lw_test_tube_rack": (0.2, 0.17),
        "bookshelf_design12": (0.24, 0.32),
        "micro_motor_stator": (0.1766, 0.146),
        "power_socket": (0.1507, 0.1),
    }
    assert fixtures.keys() == expected_footprints.keys()
    for name, footprint in expected_footprints.items():
        assert fixtures[name].footprint_xy_m == pytest.approx(footprint), name
    assert {name: asset.base_offset_m for name, asset in fixtures.items()} == pytest.approx(
        {
            "board571": 0.025,
            "lw_test_tube_rack": 0.026,
            "bookshelf_design12": 0.0,
            "micro_motor_stator": 0.0,
            "power_socket": 0.0175,
        }
    )


def test_shipped_catalog_holds_exactly_the_18_board571_relations_the_sweep_checks() -> None:
    """scripts/assets/smoketest_fmb_board571_catalog.py selects the board571 relations by fixture and
    requires 18 of them; the suite-2 fixtures share the catalog and stay out of that sweep."""
    catalog = load_mesh_asset_catalog(FMB_CATALOG_PATH)
    board571 = [relation for relation in catalog.insertions if relation.fixture == "board571"]
    assert len(board571) == 18
    assert {relation.fixture for relation in catalog.insertions} > {"board571"}


def test_suite2_relations_preserve_rack_wells_and_world_goals() -> None:
    catalog = load_mesh_asset_catalog(FMB_CATALOG_PATH)
    assets = {asset.name: asset for asset in catalog.assets}
    rack_relations = tuple(
        relation for relation in catalog.insertions if relation.manipulated_object == "lw_test_tube"
    )

    assert len(catalog.insertions) == 46
    assert len(rack_relations) == 25
    assert {relation.name for relation in rack_relations} == {
        f"lw_test_tube_rack_well_r{row}_c{column}" for row in range(5) for column in range(5)
    }
    expected_xy = {
        *((x, -0.064) for x in (-0.056, -0.024, 0.008, 0.04, 0.072)),
        *((x, -0.032) for x in (-0.072, -0.04, -0.008, 0.024, 0.056)),
        *((x, 0.0) for x in (-0.056, -0.024, 0.008, 0.04, 0.072)),
        *((x, 0.032) for x in (-0.072, -0.04, -0.008, 0.024, 0.056)),
        *((x, 0.064) for x in (-0.056, -0.024, 0.008, 0.04, 0.072)),
    }
    assert {relation.object_position_in_fixture_m[:2] for relation in rack_relations} == expected_xy
    assert all(
        relation.object_position_in_fixture_m[2] == pytest.approx(0.03225)
        and relation.object_quat_in_fixture_xyzw == (0.0, 0.0, 0.0, 1.0)
        and relation.insertion_depth_m == pytest.approx(0.0425)
        and relation.insertion_clearance_m == pytest.approx(0.00039)
        for relation in rack_relations
    )

    shoe = catalog.insertion("s09_shoe_bookshelf_design12")
    assert shoe.object_position_in_fixture_m == pytest.approx((0.000032, -0.0000395, 0.198511))
    assert shoe.insertion_depth_m == pytest.approx(0.0)
    assert shoe.insertion_clearance_m == pytest.approx(0.005)

    rotor = catalog.insertion("micro_motor_rotor_stator")
    assert rotor.object_position_in_fixture_m == pytest.approx((0.0, 0.0, 0.0201352387098168))
    assert rotor.object_quat_in_fixture_xyzw == (0.0, 0.0, 0.0, 1.0)
    assert assets[rotor.fixture].canonical_quat_xyzw == (0.0, 0.0, 1.0, 0.0)
    assert rotor.insertion_depth_m == pytest.approx(0.0115)
    assert rotor.insertion_clearance_m == pytest.approx(0.002)

    plug = catalog.insertion("power_plug_socket")
    assert plug.object_position_in_fixture_m == pytest.approx((-0.04785, -0.019, 0.034295))
    assert plug.object_quat_in_fixture_xyzw == (0.0, 0.0, 0.0, 1.0)
    # The socket's canonical -90-degree yaw maps the authored fixture-local
    # offset to the world-aligned goal offset exactly.
    x, y, z = plug.object_position_in_fixture_m
    fixture_qz, fixture_qw = assets[plug.fixture].canonical_quat_xyzw[2:]
    cosine = fixture_qw * fixture_qw - fixture_qz * fixture_qz
    sine = 2.0 * fixture_qw * fixture_qz
    canonical_position = (cosine * x - sine * y, sine * x + cosine * y, z)
    assert canonical_position == pytest.approx((-0.019, 0.04785, 0.034295))
    assert (
        assets[plug.fixture].canonical_quat_xyzw
        == assets[plug.manipulated_object].canonical_quat_xyzw
    )
    assert plug.insertion_depth_m == pytest.approx(0.01443)
    assert plug.insertion_clearance_m == pytest.approx(0.00096)


@pytest.mark.asset_trees(*CATALOG_TREES)
def test_shipped_fmb_usd_contracts_match_catalog() -> None:
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics

    catalog = load_mesh_asset_catalog(FMB_CATALOG_PATH)
    expected_masses = {
        **{name: 0.08 for name in FMB_PEG_NAMES},
        "peg93": 0.1,
        "lw_test_tube": 0.018,
        "s09_shoe": 0.28,
        "micro_motor_rotor": 0.32,
        "power_plug": 0.352,
    }

    for asset in catalog.assets:
        stage = Usd.Stage.Open(str(asset.usd_path))
        assert stage is not None, asset.name
        prim = stage.GetDefaultPrim()
        assert prim.GetPath().pathString == asset.default_prim
        assert UsdGeom.GetStageMetersPerUnit(stage) == pytest.approx(1.0)
        assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
        assert prim.HasAPI(UsdPhysics.RigidBodyAPI)
        if asset.role == "manipulated_object":
            assert prim.HasAPI(UsdPhysics.MassAPI)
            assert UsdPhysics.MassAPI(prim).GetMassAttr().Get() == pytest.approx(
                expected_masses[asset.name]
            )

        colliders = tuple(
            descendant
            for descendant in Usd.PrimRange(prim)
            if descendant.HasAPI(UsdPhysics.CollisionAPI) and descendant.IsA(UsdGeom.Boundable)
        )
        assert colliders, asset.name

        if asset.name in FMB_PEG_NAMES:
            collision = stage.GetPrimAtPath(f"{asset.default_prim}/baseLink/collisions")
            assert collision.IsValid()
            assert collision.HasAPI(UsdPhysics.CollisionAPI)
            assert collision.GetAttribute("physics:approximation").Get() == "sdf"
            assert collision.GetAttribute("physxSDFMeshCollision:sdfResolution").Get() == 256
            mesh = UsdGeom.Mesh(collision)
            points = mesh.GetPointsAttr().Get()
            face_counts = mesh.GetFaceVertexCountsAttr().Get()
            face_indices = mesh.GetFaceVertexIndicesAttr().Get()
            cursor = 0
            signed_volume = 0.0
            for count in face_counts:
                face = face_indices[cursor : cursor + count]
                cursor += count
                p0 = points[face[0]]
                for corner in range(1, count - 1):
                    p1 = points[face[corner]]
                    p2 = points[face[corner + 1]]
                    signed_volume += (
                        p0[0] * (p1[1] * p2[2] - p1[2] * p2[1])
                        + p0[1] * (p1[2] * p2[0] - p1[0] * p2[2])
                        + p0[2] * (p1[0] * p2[1] - p1[1] * p2[0])
                    ) / 6.0
            assert cursor == len(face_indices)
            assert signed_volume > 0.0, asset.name

        bbox_cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(),
            [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.guide],
        )
        ranges = tuple(
            bbox_cache.ComputeRelativeBound(collider, prim).ComputeAlignedRange()
            for collider in colliders
        )
        half_extents = tuple(
            max(
                abs(min(float(bounds.GetMin()[axis]) for bounds in ranges)),
                abs(max(float(bounds.GetMax()[axis]) for bounds in ranges)),
            )
            for axis in range(3)
        )
        assert half_extents == pytest.approx(asset.physical_half_extents_m, abs=1e-5), asset.name


@pytest.mark.asset_trees(*CATALOG_TREES)
def test_catalog_wrappers_resolve_every_dependency_inside_their_tree() -> None:
    pytest.importorskip("pxr")
    from pxr import UsdUtils

    for asset in load_mesh_asset_catalog(FMB_CATALOG_PATH).assets:
        layers, _assets, unresolved = UsdUtils.ComputeAllDependencies(str(asset.usd_path))
        # OmniPBR.mdl is Kit's built-in material, resolved by the simulator.
        assert set(unresolved) <= {"OmniPBR.mdl"}, asset.name
        # Snapshot files link to blobs outside the folder; USD must use snapshot paths.
        tree = Path(os.path.abspath(tree_root(asset.tree)))
        for layer in layers:
            assert Path(os.path.abspath(layer.realPath)).is_relative_to(tree), (
                asset.name,
                layer.realPath,
            )


@pytest.mark.asset_trees("fmb_objects")
def test_fmb_conversion_manifest_covers_exactly_generated_assets() -> None:
    manifest_path = tree_root("fmb_objects") / "conversion_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    catalog = load_mesh_asset_catalog(FMB_CATALOG_PATH)
    generated = {entry["asset_name"]: entry for entry in manifest["assets"]}

    assert manifest["source_sha256"] == (
        "b1ca6ec178920e87b0e1410aaa5a37f4d1e370ca1d6ab985630434ba5f45e8e7"
    )
    assert len(generated) == 17
    assert set(generated) == set(FMB_PEG_NAMES) - {"peg93"}
    for entry in generated.values():
        if entry["yaw_symmetry_order"] == 1:
            assert entry["origin_convention"] == "full source AABB center"
        else:
            assert entry["origin_convention"].startswith("insertion-end planar-cap")
    for asset in catalog.manipulated_objects():
        if asset.name not in generated:
            continue
        entry = generated[asset.name]
        assert f"USD/{entry['output_file']}" == asset.tree_usd_path
        assert entry["output_sha256"] == asset.sha256
        assert entry["end_flip_symmetric"] is asset.end_flip_symmetric
        assert entry["end_flip_axis_local"] == (
            list(asset.end_flip_axis_local) if asset.end_flip_axis_local is not None else None
        )
        if asset.end_flip_symmetric:
            assert entry["end_flip_axis_reflection_area_residual_mm2"] == pytest.approx(
                0.0, abs=1e-6
            )
        else:
            assert entry["end_flip_axis_reflection_area_residual_mm2"] is None
        assert entry["triangle_count"] > 0
        assert entry["vertex_count"] > 0

    reorigined_odd_symmetry = {
        "star_peg_body18",
        "star_peg_body40",
        "three_prong_peg_body80",
        "three_prong_peg_body88",
    }
    for name in reorigined_odd_symmetry:
        entry = generated[name]
        assert entry["origin_offset_from_yaw_symmetry_axis_mm"] == pytest.approx(0.0, abs=1e-12)
        assert entry["yaw_symmetry_area_residual_mm2"] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize(
    ("field", "value", "cause"),
    [
        ("usd_path", "../outside.usda", "invalid asset tree reference"),
        ("usd_path", "nested/../peg.usda", "invalid asset tree reference"),
        ("usd_path", "/abs/peg.usda", "invalid asset tree reference"),
        ("usd_path", "./peg.usda", "invalid asset tree reference"),
        ("tree", "a/b", "tree name 'a/b' holds a '/'"),
    ],
)
def test_catalog_rejects_a_path_outside_its_tree_at_load(
    tmp_path: Path, field: str, value: str, cause: str
) -> None:
    path = _write_catalog(tmp_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["assets"][0][field] = value
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(MeshAssetCatalogError, match=rf"assets\[0\] tree .*: {cause}"):
        load_mesh_asset_catalog(path)


def test_catalog_loads_without_binding_the_trees_it_names(tmp_path: Path) -> None:
    _add_fixture_and_insertion(_write_catalog(tmp_path), insertion_depth_m=0.0)

    catalog = load_mesh_asset_catalog(tmp_path / "catalog.json")

    assert [(asset.tree, asset.tree_usd_path) for asset in catalog.assets] == [
        (UNIT_TREE, "peg.usda"),
        ("fixture_tree", "fixture.usda"),
    ]
    with pytest.raises(AssetPinError):
        catalog.fixtures()[0].usd_path


def test_selected_asset_resolves_beside_an_unbound_unselected_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _add_fixture_and_insertion(
        _write_catalog(tmp_path, asset_path="USD/peg.usda"), insertion_depth_m=0.0
    )
    _bind_unit_tree({"USD/peg.usda": UNIT_USDA}, tmp_path, monkeypatch)

    peg, fixture = load_mesh_asset_catalog(tmp_path / "catalog.json").assets

    assert peg.usd_path == tree_root(UNIT_TREE) / "USD/peg.usda"
    assert peg.usd_path.read_bytes() == UNIT_USDA
    with pytest.raises(AssetPinError, match="fixture_tree"):
        fixture.usd_path


def test_selected_asset_rejects_a_digest_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _bind_unit_tree({"peg.usda": UNIT_USDA}, tmp_path, monkeypatch)
    (peg,) = load_mesh_asset_catalog(_write_catalog(tmp_path, asset_sha256="0" * 64)).assets

    with pytest.raises(MeshAssetCatalogError, match="SHA-256 mismatch"):
        peg.usd_path


def test_selected_asset_rejects_a_file_its_tree_lacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _bind_unit_tree({"other.usda": UNIT_USDA}, tmp_path, monkeypatch)
    (peg,) = load_mesh_asset_catalog(_write_catalog(tmp_path)).assets

    with pytest.raises(MeshAssetCatalogError, match="is not in tree unit_tree"):
        peg.usd_path


@pytest.mark.parametrize("schema_version", [4, 5, 7])
def test_catalog_accepts_only_schema_6(tmp_path: Path, schema_version: int) -> None:
    path = _write_catalog(tmp_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["schema_version"] = schema_version
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(MeshAssetCatalogError, match="unsupported mesh catalog schema_version"):
        load_mesh_asset_catalog(path)


@pytest.mark.asset_trees("rest_poses", "fmb_objects", "lw_test_tube_insertion_rl")
def test_catalog_digests_are_the_ones_the_peg_rest_pose_bank_records() -> None:
    """The peg bank records the digest of every asset it dropped; the lw_test_tube wrapper moved
    to its dataset tree's root holds those bytes again, so the bank describes every entry."""
    import numpy as np

    bank = np.load(tree_root("rest_poses") / "peg_rest_poses_v2.npz")
    recorded = json.loads(str(bank["sources"][0]))["asset_sha256"]
    assets = {asset.name: asset for asset in load_mesh_asset_catalog(FMB_CATALOG_PATH).assets}

    assert recorded["lw_test_tube"] == (
        "5f36777a6521ec25831a2a3a440b872a425e7f91b5bfe673d823296edb62d614"
    )
    assert set(recorded) == set(FMB_PEG_NAMES) | {"lw_test_tube"}
    for name, sha256 in recorded.items():
        assert assets[name].sha256 == sha256, name
        assert hashlib.sha256(assets[name].usd_path.read_bytes()).hexdigest() == sha256, name


def test_catalog_rejects_missing_reposing_geometry(tmp_path: Path) -> None:
    path = _write_catalog(tmp_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    del document["assets"][0]["keypoint_half_extents_m"]
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(MeshAssetCatalogError, match="keypoint_half_extents_m"):
        load_mesh_asset_catalog(path)


def test_catalog_loads_explicit_role_metadata_and_zero_depth(tmp_path: Path) -> None:
    path = _write_catalog(tmp_path)
    _add_fixture_and_insertion(path, insertion_depth_m=0.0)

    catalog = load_mesh_asset_catalog(path)
    manipulated = catalog.manipulated_objects()[0]
    fixture = catalog.fixtures()[0]

    assert manipulated.grasp_offset_m == pytest.approx(0.25)
    assert manipulated.footprint_xy_m is None
    assert manipulated.base_offset_m == pytest.approx(0.3)
    assert fixture.grasp_offset_m is None
    assert fixture.footprint_xy_m == pytest.approx((0.8, 1.0))
    assert fixture.base_offset_m == pytest.approx(0.0)
    assert catalog.insertions[0].insertion_depth_m == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("role", "field", "error"),
    [
        ("manipulated_object", "grasp_offset_m", "required for manipulated objects"),
        ("manipulated_object", "base_offset_m", "missing required field"),
        ("fixture", "footprint_xy_m", "required for fixture assets"),
        ("fixture", "base_offset_m", "missing required field"),
    ],
)
def test_catalog_requires_role_metadata(tmp_path: Path, role: str, field: str, error: str) -> None:
    path = _write_catalog(tmp_path)
    _add_fixture_and_insertion(path, insertion_depth_m=0.0)
    document = json.loads(path.read_text(encoding="utf-8"))
    asset = next(item for item in document["assets"] if item["role"] == role)
    del asset[field]
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(MeshAssetCatalogError, match=error):
        load_mesh_asset_catalog(path)


@pytest.mark.parametrize(
    ("role", "field", "value", "error"),
    [
        ("manipulated_object", "grasp_offset_m", -0.01, "non-negative"),
        ("manipulated_object", "grasp_offset_m", True, "must be a number"),
        ("manipulated_object", "base_offset_m", -0.01, "non-negative"),
        ("fixture", "footprint_xy_m", [0.0, 1.0], "values must be positive"),
        ("fixture", "footprint_xy_m", [True, 1.0], "must contain 2 numbers"),
        ("fixture", "base_offset_m", False, "must be a number"),
    ],
)
def test_catalog_rejects_invalid_role_metadata(
    tmp_path: Path, role: str, field: str, value: object, error: str
) -> None:
    path = _write_catalog(tmp_path)
    _add_fixture_and_insertion(path, insertion_depth_m=0.0)
    document = json.loads(path.read_text(encoding="utf-8"))
    asset = next(item for item in document["assets"] if item["role"] == role)
    asset[field] = value
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(MeshAssetCatalogError, match=error):
        load_mesh_asset_catalog(path)


@pytest.mark.parametrize(
    ("role", "field", "value", "error"),
    [
        ("manipulated_object", "footprint_xy_m", [1.0, 1.0], "only for fixture"),
        ("fixture", "grasp_offset_m", 0.1, "only for manipulated"),
    ],
)
def test_catalog_rejects_metadata_on_wrong_role(
    tmp_path: Path, role: str, field: str, value: object, error: str
) -> None:
    path = _write_catalog(tmp_path)
    _add_fixture_and_insertion(path, insertion_depth_m=0.0)
    document = json.loads(path.read_text(encoding="utf-8"))
    asset = next(item for item in document["assets"] if item["role"] == role)
    asset[field] = value
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(MeshAssetCatalogError, match=error):
        load_mesh_asset_catalog(path)


@pytest.mark.parametrize(
    "field",
    [
        "yaw_symmetry_order",
        "insertion_axis_local",
        "end_flip_symmetric",
        "end_flip_axis_local",
    ],
)
def test_catalog_rejects_missing_manipulation_convention(tmp_path: Path, field: str) -> None:
    path = _write_catalog(tmp_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    del document["assets"][0][field]
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(MeshAssetCatalogError, match=field):
        load_mesh_asset_catalog(path)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("yaw_symmetry_order", -1, ">= 0"),
        ("yaw_symmetry_order", 1.5, "must be an integer"),
        ("yaw_symmetry_order", True, "must be an integer"),
        ("insertion_axis_local", [0.0, 0.0, 0.0], "unit length"),
        ("insertion_axis_local", [0.0, 0.0, 2.0], "unit length"),
        ("insertion_axis_local", [0.0, False, 1.0], "must contain 3 numbers"),
        ("end_flip_symmetric", 1, "must be a boolean"),
        ("end_flip_symmetric", "yes", "must be a boolean"),
        ("end_flip_axis_local", None, "must be a unit vector"),
        ("end_flip_axis_local", [2.0, 0.0, 0.0], "must be unit length"),
        (
            "end_flip_axis_local",
            [0.0, 0.0, 1.0],
            "must be perpendicular to insertion_axis_local",
        ),
    ],
)
def test_catalog_rejects_invalid_manipulation_convention(
    tmp_path: Path, field: str, value: object, error: str
) -> None:
    path = _write_catalog(tmp_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["assets"][0][field] = value
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(MeshAssetCatalogError, match=error):
        load_mesh_asset_catalog(path)


def test_catalog_accepts_continuous_yaw_symmetry_sentinel(tmp_path: Path) -> None:
    path = _write_catalog(tmp_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["assets"][0]["yaw_symmetry_order"] = 0
    path.write_text(json.dumps(document), encoding="utf-8")

    asset = load_mesh_asset_catalog(path).manipulated_objects()[0]

    assert asset.yaw_symmetry_order == 0


def test_catalog_requires_null_flip_axis_when_end_flip_is_asymmetric(
    tmp_path: Path,
) -> None:
    path = _write_catalog(tmp_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["assets"][0]["end_flip_symmetric"] = False
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(MeshAssetCatalogError, match="must be null"):
        load_mesh_asset_catalog(path)


@pytest.mark.parametrize(
    ("extents", "accepted"),
    [
        ([0.0, 0.0, 0.3], True),
        ([0.0, 0.0, 0.0], False),
        ([-0.1, 0.2, 0.3], False),
    ],
)
def test_catalog_keypoint_extents_allow_collapsed_axes(
    tmp_path: Path, extents: list[float], accepted: bool
) -> None:
    path = _write_catalog(tmp_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["assets"][0]["keypoint_half_extents_m"] = extents
    path.write_text(json.dumps(document), encoding="utf-8")

    if accepted:
        asset = load_mesh_asset_catalog(path).manipulated_objects()[0]
        assert asset.keypoint_half_extents_m == tuple(extents)
    else:
        with pytest.raises(MeshAssetCatalogError, match="non-negative"):
            load_mesh_asset_catalog(path)


def test_catalog_rejects_canonical_quat_that_does_not_point_insertion_down(
    tmp_path: Path,
) -> None:
    path = _write_catalog(tmp_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["assets"][0]["insertion_axis_local"] = [0.0, 0.0, -1.0]
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(MeshAssetCatalogError, match="rotate insertion_axis_local"):
        load_mesh_asset_catalog(path)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("schema_version", True, "schema_version must be an integer"),
        ("canonical_quat_xyzw", [True, 0.0, 0.0, 0.0], "must contain 4 numbers"),
    ],
)
def test_catalog_rejects_boolean_numbers(
    tmp_path: Path, field: str, value: object, error: str
) -> None:
    path = _write_catalog(tmp_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    if field == "schema_version":
        document[field] = value
    else:
        document["assets"][0][field] = value
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(MeshAssetCatalogError, match=error):
        load_mesh_asset_catalog(path)


def test_mesh_catalog_constants_preserve_corner_order_and_scale(tmp_path: Path) -> None:
    catalog = load_mesh_asset_catalog(_write_catalog(tmp_path))
    assets = catalog.manipulated_objects()
    asset_idx = torch.zeros(2, dtype=torch.long)
    scale = torch.tensor([[1.0], [2.0]])

    base_quat, keypoints = MeshObjectSourceNode._catalog_geometry_constants(
        assets, asset_idx, scale, "cpu"
    )

    assert base_quat.shape == (2, 4)
    assert torch.equal(base_quat, torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2))
    expected_first = torch.tensor(
        [
            [-0.4, -0.5, -0.6],
            [0.4, -0.5, -0.6],
            [0.4, 0.5, -0.6],
            [-0.4, 0.5, -0.6],
            [-0.4, -0.5, 0.6],
            [0.4, -0.5, 0.6],
            [0.4, 0.5, 0.6],
            [-0.4, 0.5, 0.6],
        ]
    )
    assert keypoints.shape == (2, 8, 3)
    assert torch.allclose(keypoints[0], expected_first)
    assert torch.allclose(keypoints[1], 2.0 * expected_first)


def test_star_catalog_constants_use_adept_frame_and_physical_geometry() -> None:
    catalog = load_mesh_asset_catalog(FMB_CATALOG_PATH)
    assets = catalog.manipulated_objects()

    base_quat, keypoints = MeshObjectSourceNode._catalog_geometry_constants(
        assets,
        asset_idx=torch.ones(1, dtype=torch.long),
        object_scale=torch.ones(1, 1),
        device="cpu",
    )

    assert torch.equal(base_quat, torch.tensor([[0.0, 1.0, 0.0, 0.0]]))
    assert keypoints[0].abs().amax(dim=0).tolist() == pytest.approx(
        [0.021975844, 0.022957742, 0.05]
    )


def test_round_catalog_keypoints_collapse_to_two_axis_endpoints() -> None:
    catalog = load_mesh_asset_catalog(FMB_CATALOG_PATH)
    assets = catalog.manipulated_objects()
    round_index = next(
        index for index, asset in enumerate(assets) if asset.name == "round_peg_body16"
    )

    _base_quat, keypoints = MeshObjectSourceNode._catalog_geometry_constants(
        assets,
        asset_idx=torch.tensor([round_index]),
        object_scale=torch.ones(1, 1),
        device="cpu",
    )

    assert keypoints[0].abs().amax(dim=0).tolist() == pytest.approx([0.0, 0.0, 0.05])
    unique_keypoints = torch.unique(keypoints[0], dim=0)
    assert unique_keypoints.shape == (2, 3)
    assert torch.allclose(
        unique_keypoints,
        torch.tensor([[0.0, 0.0, -0.05], [0.0, 0.0, 0.05]]),
    )


def _mesh_env() -> SimpleNamespace:
    catalog = load_mesh_asset_catalog(FMB_CATALOG_PATH)
    signature = tuple((asset.name, asset.sha256) for asset in catalog.manipulated_objects())
    object_onehot = torch.zeros(N, len(catalog.manipulated_objects()))
    object_onehot[:, 0] = 1.0
    return SimpleNamespace(
        num_envs=N,
        device="cpu",
        physics_backend=PhysicsBackend.PHYSX,
        cfg=SimpleNamespace(),
        scene=SimpleNamespace(rigid_objects={"object": object()}),
        _object_prim_paths=[[f"/World/envs/env_{i}/object/grasp_object" for i in range(N)]],
        multi_object_idx_onehot=object_onehot,
        object_scale=torch.ones(N, 1),
        _mesh_object_newton_collider=AuthoredMeshHull(),
        _mesh_object_asset_signature=signature,
    )


def _catalog_node(env: SimpleNamespace) -> MeshObjectSourceNode:
    from dextrah.nodes.scene.mesh_object import MeshObjectSourceNodeCfg

    with build("mesh-catalog", info=Info()):
        node = MeshObjectSourceNodeCfg(
            **MESH_LIFT_INPUTS, object_catalog_path=str(FMB_CATALOG_PATH)
        ).make(
            env,
            spawn_x_width=torch.tensor(0.0),
            spawn_y_width=torch.tensor(0.0),
            spawn_rotation=torch.tensor(0.0),
        )
    return node


def test_catalog_mode_declares_reposing_outputs() -> None:
    env = _mesh_env()
    from dextrah.nodes.scene.mesh_object import MeshObjectSourceNodeCfg

    with build("mesh-catalog", info=Info()):
        node = MeshObjectSourceNodeCfg(
            **MESH_LIFT_INPUTS, **MESH_POINTCLOUD, object_catalog_path=str(FMB_CATALOG_PATH)
        ).make(
            env,
            spawn_x_width=torch.tensor(0.0),
            spawn_y_width=torch.tensor(0.0),
            spawn_rotation=torch.tensor(0.0),
        )
        for name in (
            "object_root_pos",
            "object_root_quat",
            "object_root_vel",
            "object_mass",
            "multi_object_idx_onehot",
            "object_scale",
            "object_keypoint_offsets_local",
            "object_pc_local",
        ):
            assert isinstance(getattr(node, name), TensorRef), name


@pytest.mark.asset_trees(*CATALOG_TREES)
def test_catalog_relative_path_resolves_from_assets_root() -> None:
    env = _mesh_env()
    from dextrah.nodes.scene.mesh_object import MeshObjectSourceNodeCfg

    with build("mesh-catalog", info=Info()):
        node = MeshObjectSourceNodeCfg(
            **MESH_LIFT_INPUTS, object_catalog_path="fmb_objects/catalog.json"
        ).make(
            env,
            spawn_x_width=torch.tensor(0.0),
            spawn_y_width=torch.tensor(0.0),
            spawn_rotation=torch.tensor(0.0),
        )

    names, usd_paths, assets = node._resolve_object_library()

    assert names == CATALOG_MANIPULATED_OBJECT_NAMES
    assert usd_paths == tuple(str(asset.usd_path) for asset in assets)
    assert assets is not None
    assert tuple(asset.name for asset in assets) == CATALOG_MANIPULATED_OBJECT_NAMES


@pytest.mark.asset_trees("fmb_objects")
def test_catalog_object_names_selects_explicit_ordered_subset() -> None:
    env = _mesh_env()
    from dextrah.nodes.scene.mesh_object import MeshObjectSourceNodeCfg

    requested = ("star_peg_body18", "peg93")
    with build("mesh-catalog-filter", info=Info()):
        node = MeshObjectSourceNodeCfg(
            **MESH_LIFT_INPUTS,
            object_catalog_path=str(FMB_CATALOG_PATH),
            object_names=requested,
        ).make(
            env,
            spawn_x_width=torch.tensor(0.0),
            spawn_y_width=torch.tensor(0.0),
            spawn_rotation=torch.tensor(0.0),
        )

    names, usd_paths, assets = node._resolve_object_library()

    assert names == requested
    assert tuple(Path(path).name for path in usd_paths) == (
        "star_peg_body18.usda",
        "peg93.usd",
    )
    assert assets is not None
    assert tuple(asset.name for asset in assets) == requested


@pytest.mark.parametrize(
    ("object_names", "error"),
    [((), "must not be empty"), (("peg93", "peg93"), "must be unique")],
)
def test_catalog_object_names_rejects_invalid_filter(
    object_names: tuple[str, ...], error: str
) -> None:
    from dextrah.nodes.scene.mesh_object import MeshObjectSourceNodeCfg

    with pytest.raises(ValueError, match=error):
        MeshObjectSourceNodeCfg(
            **MESH_LIFT_INPUTS,
            object_catalog_path=str(FMB_CATALOG_PATH),
            object_names=object_names,
        )


def test_catalog_object_names_rejects_a_name_the_catalog_lacks() -> None:
    env = _mesh_env()
    from dextrah.nodes.scene.mesh_object import MeshObjectSourceNodeCfg

    with build("mesh-catalog-filter-error", info=Info()):
        node = MeshObjectSourceNodeCfg(
            **MESH_LIFT_INPUTS,
            object_catalog_path=str(FMB_CATALOG_PATH),
            object_names=("not-an-asset",),
        ).make(
            env,
            spawn_x_width=torch.tensor(0.0),
            spawn_y_width=torch.tensor(0.0),
            spawn_rotation=torch.tensor(0.0),
        )

    with pytest.raises(ValueError, match="not found in catalog"):
        node._resolve_object_library()


def test_object_names_requires_catalog_mode() -> None:
    from dextrah.nodes.scene.mesh_object import MeshObjectSourceNodeCfg

    with pytest.raises(ValueError, match="requires object_catalog_path"):
        MeshObjectSourceNodeCfg(**MESH_LIFT_INPUTS, object_names=("peg93",))


@pytest.mark.asset_trees(*CATALOG_TREES)
def test_catalog_bind_recovers_matching_live_library() -> None:
    env = _mesh_env()
    node = _catalog_node(env)

    node.bind_scene()

    assert node._object is env.scene.rigid_objects["object"]
    assert tuple(asset.name for asset in node._catalog_assets) == (CATALOG_MANIPULATED_OBJECT_NAMES)
    assert torch.equal(node._multi_object_idx, torch.zeros(N, dtype=torch.long))


@pytest.mark.asset_trees(*CATALOG_TREES)
def test_catalog_bind_rejects_asset_signature_mismatch() -> None:
    env = _mesh_env()
    env._mesh_object_asset_signature = (("peg93", "0" * 64),)
    node = _catalog_node(env)

    with pytest.raises(RuntimeError, match="catalog signature"):
        node.bind_scene()


@pytest.mark.asset_trees(*CATALOG_TREES)
def test_catalog_reset_seeds_reposing_constants(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _mesh_env()
    env.cfg.x_center = -0.6
    env.cfg.y_center = 0.1
    env.cfg.left_right_offset = 0.0
    env.cfg.height_above_table = 0.4
    profile = SimpleNamespace(active_arms=[0])
    from dextrah.nodes.scene.mesh_object import MeshObjectSourceNodeCfg

    monkeypatch.setitem(
        sys.modules,
        "dextrah.geometry.point_cloud",
        SimpleNamespace(sample_object_point_cloud=lambda **_kwargs: torch.ones(N, 64, 3)),
    )
    with build("mesh-catalog", profile=profile, info=Info()) as graph:
        node = MeshObjectSourceNodeCfg(
            **MESH_LIFT_INPUTS, **MESH_POINTCLOUD, object_catalog_path=str(FMB_CATALOG_PATH)
        ).make(
            env,
            name="obj",
            spawn_x_width=torch.tensor(0.0),
            spawn_y_width=torch.tensor(0.0),
            spawn_rotation=torch.tensor(0.0),
        )
    program = graph.program()
    node.bind_scene()
    monkeypatch.setattr(node, "_spawn", lambda _env_ids: None)

    program.reset()

    assert program.buffer("obj.object_pc_local").shape == (N, 64, 3)
    assert torch.equal(program.buffer("obj.object_pc_local"), torch.ones(N, 64, 3))
    assert program.buffer("obj.object_keypoint_offsets_local").shape == (N, 8, 3)
    expected_onehot = torch.zeros(N, len(CATALOG_MANIPULATED_OBJECT_NAMES))
    expected_onehot[:, 0] = 1.0
    assert torch.equal(program.buffer("obj.multi_object_idx_onehot"), expected_onehot)
    assert torch.equal(program.buffer("obj.object_scale"), torch.ones(N, 1))
    assert torch.equal(
        node._object_base_quat_xyzw,
        torch.tensor([[1.0, 0.0, 0.0, 0.0]] * N),
    )


@pytest.mark.asset_trees(*CATALOG_TREES)
def test_catalog_base_orientation_is_applied_at_spawn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import isaaclab.utils.math as isaac_math
    import warp as wp

    env = _mesh_env()
    env.cfg.x_center = -0.6
    env.cfg.y_center = 0.1
    env.cfg.left_right_offset = 0.0
    env.cfg.height_above_table = 0.4
    env.scene.env_origins = torch.zeros(N, 3)
    env.table = SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.zeros(N, 3)))
    rigid_object = _FakeRigidObject()
    env.scene.rigid_objects["object"] = rigid_object
    profile = SimpleNamespace(active_arms=[0])
    from dextrah.nodes.scene.mesh_object import MeshObjectSourceNodeCfg

    monkeypatch.setitem(
        sys.modules,
        "dextrah.geometry.point_cloud",
        SimpleNamespace(sample_object_point_cloud=lambda **_kwargs: torch.ones(N, 64, 3)),
    )
    monkeypatch.setattr(wp, "to_torch", lambda value: value)
    monkeypatch.setattr(
        isaac_math,
        "sample_uniform",
        lambda _lower, _upper, shape, device: torch.zeros(shape, device=device),
    )
    with build("mesh-catalog", profile=profile, info=Info()) as graph:
        node = MeshObjectSourceNodeCfg(
            **MESH_LIFT_INPUTS, object_catalog_path=str(FMB_CATALOG_PATH)
        ).make(
            env,
            name="obj",
            spawn_x_width=torch.tensor(0.0),
            spawn_y_width=torch.tensor(0.0),
            spawn_rotation=torch.tensor(0.0),
        )
    program = graph.program()
    node.bind_scene()

    program.reset()

    assert torch.equal(
        rigid_object.written_pose[:, 3:7],
        torch.tensor([[1.0, 0.0, 0.0, 0.0]] * N),
    )


@pytest.mark.asset_trees("fmb_objects")
def test_board571_short_and_long_pegs_share_their_seat_xy() -> None:
    """A short and a long peg of one cross-section sit in ONE board hole, so
    their seat XY in the board frame is the same value; only Z (half the
    body length) differs. Pins the relation so a hand-carried value cannot
    drift from its twin again (the stars once disagreed by
    0.41 mm). The star pair carries the ADEPT-tested physical placement
    rather than the CAD seed (README, 'star_peg_body18_board571')."""
    catalog = load_mesh_asset_catalog(FMB_CATALOG_PATH)
    manifest = json.loads((tree_root("fmb_objects") / "conversion_manifest.json").read_text())
    shape_of = {a["asset_name"]: (a["shape"], a["length"]) for a in manifest["assets"]}
    by_shape: dict[str, dict[str, MeshInsertionSpec]] = {}
    for relation in catalog.insertions:
        if relation.fixture != "board571" or relation.manipulated_object not in shape_of:
            continue
        shape, length = shape_of[relation.manipulated_object]
        by_shape.setdefault(shape, {})[length] = relation
    pairs = {shape: rel for shape, rel in by_shape.items() if {"short", "long"} <= set(rel)}
    assert set(pairs) == {
        "rectangle",
        "round",
        "oval",
        "hexagon",
        "arch",
        "double_square",
        "three_prong",
        "star",
    }
    for shape, rel in pairs.items():
        short, long = rel["short"], rel["long"]
        assert short.object_position_in_fixture_m[:2] == long.object_position_in_fixture_m[:2], (
            shape
        )
        assert (
            short.object_position_in_fixture_m[2] == 0.025
            and long.object_position_in_fixture_m[2] == 0.05
        ), shape
        assert short.object_quat_in_fixture_xyzw == long.object_quat_in_fixture_xyzw, shape
    star = pairs["star"]
    assert star["short"].object_position_in_fixture_m[:2] == (-0.0737, 0.001852663)
    assert star["long"].object_position_in_fixture_m == (-0.0737, 0.001852663, 0.05)
