"""Validated metadata for the mesh assets that published asset trees hold."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Literal, cast

from dextrah.assets.tree_paths import tree_file, tree_reference

MeshAssetRole = Literal["manipulated_object", "fixture"]
Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]
QuatXyzw = tuple[float, float, float, float]

CATALOG_SCHEMA_VERSION = 6


class MeshAssetCatalogError(ValueError):
    """A mesh catalog is malformed or disagrees with its asset files."""


def resolve_catalog_path(path: str | Path) -> Path:
    """Resolve a catalog path, interpreting relative paths under package assets."""
    catalog_path = Path(path).expanduser()
    if not catalog_path.is_absolute():
        catalog_path = Path(__file__).resolve().parent / catalog_path
    return catalog_path.resolve()


@dataclass(frozen=True)
class MeshAssetSpec:
    """One USD asset of a published tree and its frame/geometry contract.

    ``usd_path`` resolves ``tree_usd_path`` in the bound ``tree`` and verifies ``sha256`` on first
    read: a catalog names assets in trees a run need not bind, so only the assets a task selects
    are resolved.
    """

    name: str
    role: MeshAssetRole
    tree: str
    tree_usd_path: str
    sha256: str
    default_prim: str
    canonical_quat_xyzw: QuatXyzw
    physical_half_extents_m: Vec3
    keypoint_half_extents_m: Vec3 | None
    grasp_offset_m: float | None
    footprint_xy_m: Vec2 | None
    base_offset_m: float
    yaw_symmetry_order: int | None
    insertion_axis_local: Vec3 | None
    end_flip_symmetric: bool | None
    end_flip_axis_local: Vec3 | None

    @cached_property
    def usd_path(self) -> Path:
        """The verified local file of this asset.

        Raises:
            AssetPinError: The entry point did not bind ``tree``.
            MeshAssetCatalogError: The bound tree lacks the file, or its digest differs.
        """
        path = tree_file(self.tree, self.tree_usd_path)
        if not path.is_file():
            raise MeshAssetCatalogError(
                f"catalog asset {self.name!r}: {self.tree_usd_path} is not in tree {self.tree} ({path})"
            )
        actual_sha256 = _sha256(path)
        if actual_sha256 != self.sha256:
            raise MeshAssetCatalogError(
                f"catalog asset {self.name!r} SHA-256 mismatch for {path}: "
                f"expected {self.sha256}, got {actual_sha256}"
            )
        return path


@dataclass(frozen=True)
class MeshInsertionSpec:
    """A manipulated-object seat pose expressed in a fixture frame."""

    name: str
    manipulated_object: str
    fixture: str
    object_position_in_fixture_m: Vec3
    object_quat_in_fixture_xyzw: QuatXyzw
    insertion_depth_m: float
    insertion_clearance_m: float


@dataclass(frozen=True)
class MeshAssetCatalog:
    """A versioned, ordered collection of mesh assets."""

    name: str
    manifest_path: Path
    assets: tuple[MeshAssetSpec, ...]
    insertions: tuple[MeshInsertionSpec, ...]

    def manipulated_objects(self) -> tuple[MeshAssetSpec, ...]:
        """Return assets eligible to be spawned as the manipulated object."""
        return tuple(asset for asset in self.assets if asset.role == "manipulated_object")

    def fixtures(self) -> tuple[MeshAssetSpec, ...]:
        """Return assets eligible to be spawned as fixtures."""
        return tuple(asset for asset in self.assets if asset.role == "fixture")

    def insertion(self, name: str) -> MeshInsertionSpec:
        """Return one named object/fixture insertion relation."""
        matches = tuple(spec for spec in self.insertions if spec.name == name)
        if not matches:
            raise MeshAssetCatalogError(f"catalog has no insertion named {name!r}")
        return matches[0]


def _mapping(value: object, field: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise MeshAssetCatalogError(f"{field} must be an object")
    return cast(dict[str, object], value)


def _string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise MeshAssetCatalogError(f"{field} must be a non-empty string")
    return value


def _float_tuple(value: object, length: int, field: str) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != length:
        raise MeshAssetCatalogError(f"{field} must contain {length} numbers")
    if any(isinstance(item, bool) or not isinstance(item, int | float) for item in value):
        raise MeshAssetCatalogError(f"{field} must contain {length} numbers")
    result = tuple(float(item) for item in value)
    if any(not math.isfinite(item) for item in result):
        raise MeshAssetCatalogError(f"{field} values must be finite")
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _finite_length(value: object, field: str, *, allow_zero: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise MeshAssetCatalogError(f"{field} must be a number")
    result = float(value)
    valid = result >= 0.0 if allow_zero else result > 0.0
    condition = "non-negative" if allow_zero else "positive"
    if not math.isfinite(result) or not valid:
        raise MeshAssetCatalogError(f"{field} must be {condition} and finite")
    return result


def _asset_spec(raw: object, index: int) -> MeshAssetSpec:
    data = _mapping(raw, f"assets[{index}]")
    required = {
        "name",
        "role",
        "tree",
        "usd_path",
        "sha256",
        "default_prim",
        "canonical_quat_xyzw",
        "physical_half_extents_m",
        "base_offset_m",
    }
    optional = {
        "end_flip_axis_local",
        "end_flip_symmetric",
        "footprint_xy_m",
        "grasp_offset_m",
        "keypoint_half_extents_m",
        "insertion_axis_local",
        "yaw_symmetry_order",
    }
    missing = sorted(required - data.keys())
    unknown = sorted(data.keys() - required - optional)
    if missing:
        raise MeshAssetCatalogError(
            f"assets[{index}] missing required field(s): {', '.join(missing)}"
        )
    if unknown:
        raise MeshAssetCatalogError(f"assets[{index}] has unknown field(s): {', '.join(unknown)}")

    name = _string(data["name"], f"assets[{index}].name")
    role_value = _string(data["role"], f"assets[{index}].role")
    if role_value not in ("manipulated_object", "fixture"):
        raise MeshAssetCatalogError(
            f"assets[{index}].role must be 'manipulated_object' or 'fixture'"
        )
    role = cast(MeshAssetRole, role_value)

    tree = _string(data["tree"], f"assets[{index}].tree")
    tree_usd_path = _string(data["usd_path"], f"assets[{index}].usd_path")
    try:
        tree_reference(tree, tree_usd_path)
    except ValueError as exc:
        raise MeshAssetCatalogError(
            f"assets[{index}] tree {tree!r}, usd_path {tree_usd_path!r}: {exc}"
        ) from exc

    expected_sha256 = _string(data["sha256"], f"assets[{index}].sha256").lower()
    if len(expected_sha256) != 64 or any(
        char not in "0123456789abcdef" for char in expected_sha256
    ):
        raise MeshAssetCatalogError(
            f"assets[{index}].sha256 must be a 64-character hexadecimal digest"
        )

    default_prim = _string(data["default_prim"], f"assets[{index}].default_prim")
    if not default_prim.startswith("/"):
        raise MeshAssetCatalogError(f"assets[{index}].default_prim must be an absolute path")

    quat_values = _float_tuple(
        data["canonical_quat_xyzw"], 4, f"assets[{index}].canonical_quat_xyzw"
    )
    quat_norm = math.sqrt(sum(value * value for value in quat_values))
    if not math.isclose(quat_norm, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise MeshAssetCatalogError(
            f"assets[{index}].canonical_quat_xyzw must be unit length, got {quat_norm}"
        )
    canonical_quat_xyzw = cast(QuatXyzw, quat_values)

    physical_values = _float_tuple(
        data["physical_half_extents_m"], 3, f"assets[{index}].physical_half_extents_m"
    )
    if any(value <= 0.0 for value in physical_values):
        raise MeshAssetCatalogError(
            f"assets[{index}].physical_half_extents_m values must be positive"
        )
    physical_half_extents_m = cast(Vec3, physical_values)

    base_offset_m = _finite_length(
        data["base_offset_m"],
        f"assets[{index}].base_offset_m",
        allow_zero=True,
    )

    keypoint_value = data.get("keypoint_half_extents_m")
    if role == "manipulated_object" and keypoint_value is None:
        raise MeshAssetCatalogError(
            f"assets[{index}].keypoint_half_extents_m is required for manipulated objects"
        )
    keypoint_half_extents_m = None
    if keypoint_value is not None:
        keypoint_values = _float_tuple(
            keypoint_value, 3, f"assets[{index}].keypoint_half_extents_m"
        )
        if any(value < 0.0 for value in keypoint_values) or not any(
            value > 0.0 for value in keypoint_values
        ):
            raise MeshAssetCatalogError(
                f"assets[{index}].keypoint_half_extents_m values must be "
                "non-negative with at least one positive value"
            )
        keypoint_half_extents_m = cast(Vec3, keypoint_values)

    grasp_offset_m = None
    footprint_xy_m = None
    if role == "manipulated_object":
        if "grasp_offset_m" not in data:
            raise MeshAssetCatalogError(
                f"assets[{index}].grasp_offset_m is required for manipulated objects"
            )
        if "footprint_xy_m" in data:
            raise MeshAssetCatalogError(
                f"assets[{index}].footprint_xy_m is valid only for fixture assets"
            )
        grasp_offset_m = _finite_length(
            data["grasp_offset_m"],
            f"assets[{index}].grasp_offset_m",
            allow_zero=True,
        )
    else:
        if "footprint_xy_m" not in data:
            raise MeshAssetCatalogError(
                f"assets[{index}].footprint_xy_m is required for fixture assets"
            )
        if "grasp_offset_m" in data:
            raise MeshAssetCatalogError(
                f"assets[{index}].grasp_offset_m is valid only for manipulated objects"
            )
        footprint_values = _float_tuple(
            data["footprint_xy_m"], 2, f"assets[{index}].footprint_xy_m"
        )
        if any(value <= 0.0 for value in footprint_values):
            raise MeshAssetCatalogError(f"assets[{index}].footprint_xy_m values must be positive")
        footprint_xy_m = cast(Vec2, footprint_values)

    yaw_symmetry_value = data.get("yaw_symmetry_order")
    insertion_axis_value = data.get("insertion_axis_local")
    end_flip_value = data.get("end_flip_symmetric")
    end_flip_axis_value = data.get("end_flip_axis_local")
    if role == "manipulated_object":
        if yaw_symmetry_value is None:
            raise MeshAssetCatalogError(
                f"assets[{index}].yaw_symmetry_order is required for manipulated objects"
            )
        if insertion_axis_value is None:
            raise MeshAssetCatalogError(
                f"assets[{index}].insertion_axis_local is required for manipulated objects"
            )
        if end_flip_value is None:
            raise MeshAssetCatalogError(
                f"assets[{index}].end_flip_symmetric is required for manipulated objects"
            )
        if "end_flip_axis_local" not in data:
            raise MeshAssetCatalogError(
                f"assets[{index}].end_flip_axis_local is required for manipulated objects"
            )
    elif (
        yaw_symmetry_value is not None
        or insertion_axis_value is not None
        or end_flip_value is not None
        or "end_flip_axis_local" in data
    ):
        raise MeshAssetCatalogError(
            f"assets[{index}].yaw_symmetry_order, insertion_axis_local, and "
            "end_flip_symmetric/end_flip_axis_local are valid only for manipulated objects"
        )

    yaw_symmetry_order = None
    if yaw_symmetry_value is not None:
        if not isinstance(yaw_symmetry_value, int) or isinstance(yaw_symmetry_value, bool):
            raise MeshAssetCatalogError(f"assets[{index}].yaw_symmetry_order must be an integer")
        if yaw_symmetry_value < 0:
            raise MeshAssetCatalogError(f"assets[{index}].yaw_symmetry_order must be >= 0")
        yaw_symmetry_order = yaw_symmetry_value

    insertion_axis_local = None
    if insertion_axis_value is not None:
        insertion_axis_values = _float_tuple(
            insertion_axis_value, 3, f"assets[{index}].insertion_axis_local"
        )
        insertion_axis_norm = math.sqrt(sum(value * value for value in insertion_axis_values))
        if not math.isclose(insertion_axis_norm, 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise MeshAssetCatalogError(
                f"assets[{index}].insertion_axis_local must be unit length, "
                f"got {insertion_axis_norm}"
            )
        insertion_axis_local = cast(Vec3, insertion_axis_values)
        x, y, z, w = canonical_quat_xyzw
        axis_x, axis_y, axis_z = insertion_axis_local
        cross_x = y * axis_z - z * axis_y
        cross_y = z * axis_x - x * axis_z
        cross_z = x * axis_y - y * axis_x
        rotated_axis = (
            axis_x + 2.0 * (w * cross_x + y * cross_z - z * cross_y),
            axis_y + 2.0 * (w * cross_y + z * cross_x - x * cross_z),
            axis_z + 2.0 * (w * cross_z + x * cross_y - y * cross_x),
        )
        if any(
            not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-6)
            for actual, expected in zip(rotated_axis, (0.0, 0.0, -1.0), strict=True)
        ):
            raise MeshAssetCatalogError(
                f"assets[{index}].canonical_quat_xyzw must rotate insertion_axis_local to world -Z"
            )

    end_flip_symmetric = None
    if end_flip_value is not None:
        if not isinstance(end_flip_value, bool):
            raise MeshAssetCatalogError(f"assets[{index}].end_flip_symmetric must be a boolean")
        end_flip_symmetric = end_flip_value

    end_flip_axis_local = None
    if end_flip_symmetric:
        if end_flip_axis_value is None:
            raise MeshAssetCatalogError(
                f"assets[{index}].end_flip_axis_local must be a unit vector when "
                "end_flip_symmetric is true"
            )
        end_flip_axis_values = _float_tuple(
            end_flip_axis_value, 3, f"assets[{index}].end_flip_axis_local"
        )
        end_flip_axis_norm = math.sqrt(sum(value * value for value in end_flip_axis_values))
        if not math.isclose(end_flip_axis_norm, 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise MeshAssetCatalogError(
                f"assets[{index}].end_flip_axis_local must be unit length, got {end_flip_axis_norm}"
            )
        assert insertion_axis_local is not None
        axis_dot = sum(
            flip_value * insertion_value
            for flip_value, insertion_value in zip(
                end_flip_axis_values, insertion_axis_local, strict=True
            )
        )
        if not math.isclose(axis_dot, 0.0, rel_tol=0.0, abs_tol=1e-6):
            raise MeshAssetCatalogError(
                f"assets[{index}].end_flip_axis_local must be perpendicular to insertion_axis_local"
            )
        end_flip_axis_local = cast(Vec3, end_flip_axis_values)
    elif end_flip_symmetric is False and end_flip_axis_value is not None:
        raise MeshAssetCatalogError(
            f"assets[{index}].end_flip_axis_local must be null when end_flip_symmetric is false"
        )

    return MeshAssetSpec(
        name=name,
        role=role,
        tree=tree,
        tree_usd_path=tree_usd_path,
        sha256=expected_sha256,
        default_prim=default_prim,
        canonical_quat_xyzw=canonical_quat_xyzw,
        physical_half_extents_m=physical_half_extents_m,
        keypoint_half_extents_m=keypoint_half_extents_m,
        grasp_offset_m=grasp_offset_m,
        footprint_xy_m=footprint_xy_m,
        base_offset_m=base_offset_m,
        yaw_symmetry_order=yaw_symmetry_order,
        insertion_axis_local=insertion_axis_local,
        end_flip_symmetric=end_flip_symmetric,
        end_flip_axis_local=end_flip_axis_local,
    )


def _insertion_spec(raw: object, index: int) -> MeshInsertionSpec:
    data = _mapping(raw, f"insertions[{index}]")
    required = {
        "name",
        "manipulated_object",
        "fixture",
        "object_position_in_fixture_m",
        "object_quat_in_fixture_xyzw",
        "insertion_depth_m",
        "insertion_clearance_m",
    }
    missing = sorted(required - data.keys())
    unknown = sorted(data.keys() - required)
    if missing:
        raise MeshAssetCatalogError(
            f"insertions[{index}] missing required field(s): {', '.join(missing)}"
        )
    if unknown:
        raise MeshAssetCatalogError(
            f"insertions[{index}] has unknown field(s): {', '.join(unknown)}"
        )

    position = cast(
        Vec3,
        _float_tuple(
            data["object_position_in_fixture_m"],
            3,
            f"insertions[{index}].object_position_in_fixture_m",
        ),
    )
    quat_values = _float_tuple(
        data["object_quat_in_fixture_xyzw"],
        4,
        f"insertions[{index}].object_quat_in_fixture_xyzw",
    )
    quat_norm = math.sqrt(sum(value * value for value in quat_values))
    if not math.isclose(quat_norm, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise MeshAssetCatalogError(
            f"insertions[{index}].object_quat_in_fixture_xyzw must be unit length, got {quat_norm}"
        )
    insertion_depth_m = _finite_length(
        data["insertion_depth_m"],
        f"insertions[{index}].insertion_depth_m",
        allow_zero=True,
    )
    insertion_clearance_m = _finite_length(
        data["insertion_clearance_m"],
        f"insertions[{index}].insertion_clearance_m",
        allow_zero=False,
    )

    return MeshInsertionSpec(
        name=_string(data["name"], f"insertions[{index}].name"),
        manipulated_object=_string(
            data["manipulated_object"], f"insertions[{index}].manipulated_object"
        ),
        fixture=_string(data["fixture"], f"insertions[{index}].fixture"),
        object_position_in_fixture_m=position,
        object_quat_in_fixture_xyzw=cast(QuatXyzw, quat_values),
        insertion_depth_m=insertion_depth_m,
        insertion_clearance_m=insertion_clearance_m,
    )


def load_mesh_asset_catalog(path: str | Path) -> MeshAssetCatalog:
    """Load and validate a mesh asset catalog without reading any asset file.

    Each asset names its tree and a path inside it; ``MeshAssetSpec.usd_path`` resolves and
    verifies the file when a task selects the asset.

    Args:
        path: JSON manifest path.

    Returns:
        The ordered, validated catalog.

    Raises:
        MeshAssetCatalogError: If the schema, metadata or a tree path is invalid.
    """
    manifest_path = Path(path).resolve()
    try:
        document = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MeshAssetCatalogError(f"cannot read mesh catalog {manifest_path}: {exc}") from exc

    root = _mapping(document, "catalog")
    required = {"schema_version", "catalog_name", "provenance", "assets"}
    optional = {"insertions"}
    missing = sorted(required - root.keys())
    unknown = sorted(root.keys() - required - optional)
    if missing:
        raise MeshAssetCatalogError(f"catalog missing required field(s): {', '.join(missing)}")
    if unknown:
        raise MeshAssetCatalogError(f"catalog has unknown field(s): {', '.join(unknown)}")
    if not isinstance(root["schema_version"], int) or isinstance(root["schema_version"], bool):
        raise MeshAssetCatalogError("catalog schema_version must be an integer")
    schema_version = root["schema_version"]
    if schema_version != CATALOG_SCHEMA_VERSION:
        raise MeshAssetCatalogError(f"unsupported mesh catalog schema_version: {schema_version!r}")
    name = _string(root["catalog_name"], "catalog_name")
    _mapping(root["provenance"], "provenance")
    raw_assets = root["assets"]
    if not isinstance(raw_assets, list) or not raw_assets:
        raise MeshAssetCatalogError("assets must be a non-empty list")
    assets = tuple(_asset_spec(raw, index) for index, raw in enumerate(raw_assets))
    names = [asset.name for asset in assets]
    if len(names) != len(set(names)):
        raise MeshAssetCatalogError("asset names must be unique")

    raw_insertions = root.get("insertions", [])  # optional: a library without fixtures has none
    if not isinstance(raw_insertions, list):
        raise MeshAssetCatalogError("insertions must be a list")
    insertions = tuple(_insertion_spec(raw, index) for index, raw in enumerate(raw_insertions))
    insertion_names = [spec.name for spec in insertions]
    if len(insertion_names) != len(set(insertion_names)):
        raise MeshAssetCatalogError("insertion names must be unique")
    assets_by_name = {asset.name: asset for asset in assets}
    for index, spec in enumerate(insertions):
        manipulated_object = assets_by_name.get(spec.manipulated_object)
        if manipulated_object is None or manipulated_object.role != "manipulated_object":
            raise MeshAssetCatalogError(
                f"insertions[{index}].manipulated_object must reference a manipulated_object asset"
            )
        fixture = assets_by_name.get(spec.fixture)
        if fixture is None or fixture.role != "fixture":
            raise MeshAssetCatalogError(
                f"insertions[{index}].fixture must reference a fixture asset"
            )

    return MeshAssetCatalog(
        name=name,
        manifest_path=manifest_path,
        assets=assets,
        insertions=insertions,
    )
