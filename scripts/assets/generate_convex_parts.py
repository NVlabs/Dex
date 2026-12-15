"""Freeze the insertion peg's Newton colliders; regeneration requires asset review.

Run from the repository root with CoACD, trimesh, NumPy, SciPy and OpenUSD installed, naming
the immutable HF root of the tree the source USD is in (fetched on a cache miss)::

    python scripts/assets/generate_convex_parts.py --output-dir <new-directory> \
        --source-root hf://datasets/nvidia/dex-assets@<40-hex-commit>/objects/fmb_objects

CoACD is not deterministic even at a fixed seed. Review the resulting geometry and
manifest together; never regenerate in a test or during environment construction.
The output directory must not exist, so a failed/new bake cannot replace a qualified one.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path

import coacd
import numpy as np
import trimesh
from pxr import Usd, UsdGeom, UsdPhysics

from dextrah.assets.tree_paths import tree_file
from dextrah.assets.trees import bind_trees
from dextrah.program.mesh_colliders import file_sha256, mesh_sha256

ROOT = Path(__file__).resolve().parents[2]
# <tree>/<path>, as the manifest records it and the runtime loader resolves it
SOURCE_USD = "fmb_objects/USD/peg93.usd"
SOURCE_PRIM = "/peg93/baseLink/collisions"
COACD_SETTINGS = {
    "threshold": 0.03,
    "max_convex_hull": -1,
    "preprocess_mode": "auto",
    "preprocess_resolution": 50,
    "resolution": 2000,
    "mcts_nodes": 20,
    "mcts_iterations": 5,
    "mcts_max_depth": 1,
    "pca": False,
    "merge": False,
    "decimate": False,
    "max_ch_vertex": 256,
    "extrude": False,
    "extrude_margin": 0.01,
    "apx_mode": "ch",
    "seed": 0,
}
# Reject rather than simplify: importer simplification would change the qualified geometry.
IMPORTER_VERTEX_CAP = 64


def generate(output_dir: Path, source_root: str) -> None:
    """Write a new USD layer and its generation identity for the authored peg mesh.

    Args:
        output_dir: New directory for parts.usda and manifest.json.
        source_root: Commit-pinned hf:// root of the tree ``SOURCE_USD`` names.

    Raises:
        ValueError: The source frame or a generated convex part violates the contract.
        FileExistsError: The output directory already exists.
    """
    if output_dir.exists():
        raise FileExistsError(output_dir)
    tree, _, relative = SOURCE_USD.partition("/")
    bind_trees({tree: source_root}, pinned_by="--source-root")
    source_path = tree_file(tree, relative)
    source = Usd.Stage.Open(str(source_path))
    mesh = UsdGeom.Mesh(source.GetPrimAtPath(SOURCE_PRIM))
    if not mesh:
        raise ValueError(f"{source_path}:{SOURCE_PRIM}: missing mesh")
    if UsdGeom.GetStageMetersPerUnit(source) != 1 or UsdGeom.GetStageUpAxis(source) != "Z":
        raise ValueError(f"{source_path}: expected metres, Z up")
    prim = mesh.GetPrim()
    while not prim.IsPseudoRoot():
        if UsdGeom.Xformable(prim).GetOrderedXformOps():
            raise ValueError(f"{source_path}:{prim.GetPath()}: expected untransformed body frame")
        prim = prim.GetParent()
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    if not np.all(counts == 3):
        raise ValueError(f"{source_path}:{SOURCE_PRIM}: expected triangle faces")
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype="<f8")
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype="<i8")
    source_hash = mesh_sha256(points, counts, indices)
    welded = trimesh.Trimesh(points, indices.reshape(-1, 3), process=True, validate=False)
    parts = []
    for vertices, faces in coacd.run_coacd(
        coacd.Mesh(welded.vertices, welded.faces), **COACD_SETTINGS
    ):
        part = trimesh.Trimesh(vertices, faces, process=True, validate=False).convex_hull
        if not np.isfinite(part.vertices).all() or not part.is_volume or part.volume <= 0:
            raise ValueError(f"CoACD part {len(parts)}: non-finite or degenerate convex hull")
        if len(part.vertices) > IMPORTER_VERTEX_CAP:
            raise ValueError(
                f"CoACD part {len(parts)}: {len(part.vertices)} vertices exceeds {IMPORTER_VERTEX_CAP}"
            )
        parts.append(part)
    if not parts:
        raise ValueError("CoACD returned no convex parts")

    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/convex_parts")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    for index, part in enumerate(parts):
        collider = UsdGeom.Mesh.Define(stage, f"/convex_parts/part_{index:02d}")
        collider.CreatePointsAttr(part.vertices.astype(np.float32).tolist())
        collider.CreateFaceVertexIndicesAttr(part.faces.reshape(-1).tolist())
        collider.CreateFaceVertexCountsAttr([3] * len(part.faces))
        collider.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        collider.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(collider.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(collider.GetPrim()).CreateApproximationAttr("convexHull")
    parts_text = stage.GetRootLayer().ExportToString()
    manifest = {
        "schema": 1,
        "source_usd": SOURCE_USD,
        "source_prim": SOURCE_PRIM,
        "source_mesh_sha256": source_hash,
        "parts_file": "parts.usda",
        "parts_sha256": hashlib.sha256(parts_text.encode("utf-8")).hexdigest(),
        "part_count": len(parts),
        "frame": "source mesh prim local = body frame",
        "units": "m",
        "generator": {
            "script": str(Path(__file__).resolve().relative_to(ROOT)),
            "script_sha256": file_sha256(__file__),
            "coacd": importlib.metadata.version("coacd"),
            "trimesh": trimesh.__version__,
            "numpy": np.__version__,
            "scipy": importlib.metadata.version("scipy"),
            "usd": ".".join(map(str, Usd.GetVersion())),
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "settings": {
            "coacd": COACD_SETTINGS,
            "input_mesh": {"process": True, "validate": False},
            "output_mesh": {"process": True, "validate": False, "convex_hull": True},
            "points_dtype": "float32",
            "importer_vertex_cap": IMPORTER_VERTEX_CAP,
            "thread_environment": {
                key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
            },
        },
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "parts.usda").write_text(parts_text, encoding="utf-8")
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "part_count": len(parts),
                "parts_sha256": manifest["parts_sha256"],
            }
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-root", required=True)
    args = parser.parse_args()
    generate(args.output_dir, args.source_root)


if __name__ == "__main__":
    main()
