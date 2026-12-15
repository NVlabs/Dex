"""The Newton collider a mesh object's record states, and the committed convex parts it can name.

Newton collides a program mesh object either as the convex hull of its authored collision mesh
(``AuthoredMeshHull``) or as a convex decomposition committed beside the asset
(``CommittedConvexParts``), one record type per variant. PhysX ignores the record: it keeps
the collider the asset authors. The decomposition is generated once offline
(``scripts/assets/generate_convex_parts.py``), because CoACD does not return the same parts
from run to run at a fixed seed; a build reads the committed parts and never decomposes.

A committed decomposition is a directory holding ``manifest.json`` (its identity) and the
parts layer it names: a USD layer whose default prim holds one triangle ``Mesh`` per part in
the source mesh's frame (metres), each a ``convexHull`` collider. The manifest names its
source USD as ``<tree>/<path>`` in the asset trees. ``load_convex_parts`` reads it through the
run's tree binding before anything is spawned, and refuses an asset that does not match its
manifest or its source mesh, naming the file. It returns ``ConvexParts``, plain data that
Newton's authoring and build gate (``dextrah.newton.convex_parts``) read too.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass

import numpy as np

from dextrah.assets.tree_paths import TREE_REFERENCE_PREFIX, local_path, split_tree_reference

CONVEX_PARTS_MANIFEST_SCHEMA = 1

_MANIFEST_KEYS = frozenset(
    {
        "schema",
        "source_usd",
        "source_prim",
        "source_mesh_sha256",
        "parts_file",
        "parts_sha256",
        "part_count",
        "frame",
        "units",
        "generator",
        "settings",
    }
)


@dataclass(frozen=True)
class AuthoredMeshHull:
    """Newton collides the convex hull of the object's authored collision mesh."""


@dataclass(frozen=True)
class CommittedConvexParts:
    """Newton collides the committed convex decomposition ``manifest_path`` names (a
    ``manifest.json``, an ``asset-tree://`` reference or an absolute path), with the authored
    collision mesh's own collision off."""

    manifest_path: str

    def __post_init__(self) -> None:
        if not isinstance(self.manifest_path, str) or not self.manifest_path.endswith(".json"):
            raise ValueError(
                f"CommittedConvexParts.manifest_path must name a manifest .json file; "
                f"received {self.manifest_path!r}"
            )

        if self.manifest_path.startswith(TREE_REFERENCE_PREFIX):
            split_tree_reference(self.manifest_path)
        elif not os.path.isabs(self.manifest_path):
            raise ValueError(
                f"CommittedConvexParts.manifest_path must be an {TREE_REFERENCE_PREFIX}<tree>/<path> "
                f"reference or an absolute path; received {self.manifest_path!r}"
            )


NewtonCollider = AuthoredMeshHull | CommittedConvexParts


@dataclass(frozen=True)
class ConvexParts:
    """A committed decomposition read and checked against its manifest.

    Attributes:
        manifest_path: The manifest, absolute.
        parts_usd_path: The parts layer, absolute.
        source_prim: The authored collision mesh's path in the source USD, which the parts
            replace on Newton (``/peg93/baseLink/collisions``).
        mesh_in_body: That mesh's path below the source's default prim, the prim a spawn
            references, so below the spawned body (``baseLink/collisions``).
        part_names: The parts' prim names under the layer's default prim, in layer order.
        points: Each part's vertices ``(V_i, 3)``, float64, in the source mesh's frame, metres.
    """

    manifest_path: str
    parts_usd_path: str
    source_prim: str
    mesh_in_body: str
    part_names: tuple[str, ...]
    points: tuple[np.ndarray, ...]


def mesh_sha256(
    points: np.ndarray, face_vertex_counts: np.ndarray, face_vertex_indices: np.ndarray
) -> str:
    """The identity of a mesh's geometry: sha256 over its points as little-endian float64,
    then its face vertex counts and indices as little-endian int64."""
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(points, dtype="<f8").tobytes())
    digest.update(np.ascontiguousarray(face_vertex_counts, dtype="<i8").tobytes())
    digest.update(np.ascontiguousarray(face_vertex_indices, dtype="<i8").tobytes())
    return digest.hexdigest()


def usd_mesh_sha256(usd_path: str, prim_path: str) -> str:
    """``mesh_sha256`` of the ``Mesh`` at ``prim_path`` in ``usd_path`` as authored.

    Raises:
        ValueError: ``prim_path`` is not a mesh of ``usd_path``.
    """
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(usd_path)  # held: a prim does not keep its stage alive
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid() or not prim.IsA(UsdGeom.Mesh):
        raise ValueError(f"{usd_path}: {prim_path} is not a Mesh")
    mesh = UsdGeom.Mesh(prim)
    return mesh_sha256(
        np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64).reshape(-1, 3),
        np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64),
        np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64),
    )


def file_sha256(path: str) -> str:
    """sha256 of the bytes of ``path``."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_convex_parts(record: CommittedConvexParts, object_usd_path: str) -> ConvexParts:
    """Read ``record``'s committed decomposition for the object spawned from ``object_usd_path``.

    Raises:
        AssetPinError: A tree the record or its manifest names is not bound in this run.
        FileNotFoundError: The manifest or the parts layer is missing.
        ValueError: The manifest is malformed, names another source USD or a parts file
            that is not a file name in its directory; the source mesh or the parts layer
            does not hash to the manifest's digest; or the layer composes other layers or
            does not hold the manifest's part count of triangle meshes with untransformed
            points.
    """
    manifest_path = local_path(record.manifest_path)
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"convex parts manifest {manifest_path} does not exist")
    with open(manifest_path) as f:
        manifest = json.load(f)
    keys = set(manifest)
    if keys != _MANIFEST_KEYS:
        raise ValueError(
            f"{manifest_path}: manifest keys differ from schema {CONVEX_PARTS_MANIFEST_SCHEMA}: "
            f"missing {sorted(_MANIFEST_KEYS - keys)}, unknown {sorted(keys - _MANIFEST_KEYS)}"
        )
    if manifest["schema"] != CONVEX_PARTS_MANIFEST_SCHEMA:
        raise ValueError(
            f"{manifest_path}: schema {manifest['schema']!r}, expected {CONVEX_PARTS_MANIFEST_SCHEMA}"
        )

    source_usd = local_path(f"{TREE_REFERENCE_PREFIX}{manifest['source_usd']}")
    # Compared as paths: tree files link to content-addressed cache blobs, so resolving them
    # would accept any byte-identical USD.
    if os.path.abspath(source_usd) != os.path.abspath(local_path(object_usd_path)):
        raise ValueError(
            f"{manifest_path}: decomposes {source_usd}, but the object spawns {object_usd_path}"
        )
    mesh_in_body = _check_body_frame(source_usd, manifest["source_prim"])
    source_sha = usd_mesh_sha256(source_usd, manifest["source_prim"])
    if source_sha != manifest["source_mesh_sha256"]:
        raise ValueError(
            f"{manifest_path}: {source_usd} {manifest['source_prim']} hashes to {source_sha}, "
            f"the manifest records {manifest['source_mesh_sha256']}: the source mesh changed "
            "since the parts were generated; regenerate them"
        )

    parts_file = manifest["parts_file"]
    if os.path.basename(parts_file) != parts_file or parts_file in (os.curdir, os.pardir):
        raise ValueError(
            f"{manifest_path}: parts_file {parts_file!r} must be a file name in the "
            "manifest's directory"
        )
    parts_usd_path = os.path.join(os.path.dirname(manifest_path), parts_file)
    if not os.path.isfile(parts_usd_path):
        raise FileNotFoundError(f"{manifest_path}: parts layer {parts_usd_path} does not exist")
    parts_sha = file_sha256(parts_usd_path)
    if parts_sha != manifest["parts_sha256"]:
        raise ValueError(
            f"{parts_usd_path} hashes to {parts_sha}, its manifest {manifest_path} records "
            f"{manifest['parts_sha256']}"
        )
    part_names, points = _read_parts(parts_usd_path)
    if len(part_names) != manifest["part_count"]:
        raise ValueError(
            f"{parts_usd_path} holds {len(part_names)} parts, its manifest {manifest_path} "
            f"records {manifest['part_count']}"
        )
    return ConvexParts(
        manifest_path=manifest_path,
        parts_usd_path=parts_usd_path,
        source_prim=manifest["source_prim"],
        mesh_in_body=mesh_in_body,
        part_names=part_names,
        points=points,
    )


def _check_body_frame(usd_path: str, prim_path: str) -> str:
    """``prim_path`` below ``usd_path``'s default prim; refuses a source mesh whose frame is
    not the default prim's: the parts are in the mesh's frame and are authored beside it, so
    every prim from the default prim down to the mesh must be untransformed."""
    from pxr import Sdf, Usd, UsdGeom

    stage = Usd.Stage.Open(usd_path)  # held: a prim does not keep its stage alive
    root = stage.GetDefaultPrim()
    path = Sdf.Path(prim_path)
    if not root.IsValid() or not path.HasPrefix(root.GetPath()) or path == root.GetPath():
        raise ValueError(f"{usd_path}: {prim_path} is not below the default prim")
    mesh_in_body = path.MakeRelativePath(root.GetPath()).pathString
    while path != root.GetPath():
        if UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps():
            raise ValueError(
                f"{usd_path}: {path} is transformed; the parts must share the body's frame"
            )
        path = path.GetParentPath()
    return mesh_in_body


def _read_parts(parts_usd_path: str) -> tuple[tuple[str, ...], tuple[np.ndarray, ...]]:
    """The parts layer's mesh names and points ``(V_i, 3)`` float64, in layer order."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(parts_usd_path)  # held: a prim does not keep its stage alive
    # The manifest's digest covers this one file: a composition arc would bring in bytes it
    # does not hash.
    arcs = stage.GetRootLayer().GetCompositionAssetDependencies()
    if arcs:
        raise ValueError(
            f"{parts_usd_path} composes other layers {list(arcs)}; the parts must be self-contained"
        )
    root = stage.GetDefaultPrim()
    if not root.IsValid():
        raise ValueError(f"{parts_usd_path} has no default prim")
    if UsdGeom.Xformable(root).GetOrderedXformOps():
        raise ValueError(f"{parts_usd_path}: {root.GetPath()} is transformed")
    names, points = [], []
    for prim in root.GetChildren():
        mesh = UsdGeom.Mesh(prim)
        if not prim.IsA(UsdGeom.Mesh) or mesh.GetOrderedXformOps():
            raise ValueError(f"{parts_usd_path}: {prim.GetPath()} is not an untransformed Mesh")
        if not (np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3).all():
            raise ValueError(f"{parts_usd_path}: {prim.GetPath()} has non-triangle faces")
        names.append(prim.GetName())
        points.append(np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64).reshape(-1, 3))
    return tuple(names), tuple(points)
