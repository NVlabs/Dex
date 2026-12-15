"""Functional Manipulation Benchmark asset catalog.

One definition of where the catalog lives. ``FMB_CATALOG_ASSET_PATH`` is the
asset-relative spelling (relative to ``src/dextrah/assets``, resolved by
``dextrah.assets.mesh_catalog.resolve_catalog_path``, so a pickled cfg carries
no machine path); ``FMB_CATALOG_PATH`` is the same file resolved on this
checkout, for callers that open it directly.
"""

from pathlib import Path

FMB_CATALOG_ASSET_PATH = "fmb_objects/catalog.json"
FMB_CATALOG_PATH = Path(__file__).with_name("catalog.json")
