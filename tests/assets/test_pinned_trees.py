"""Every tree a training recipe or the suite pins is a commit and folder of an asset dataset.

Recipes and ``tests/asset_trees.yaml`` name each tree by an immutable root: a commit of
``nvidia/dex-assets`` or ``nvidia/dex-assets-internal`` and a folder. Asset records
retained under ``licenses/assets/`` and the known internal record gaps are checked by
``tests/test_asset_provenance.py``.
"""

from pathlib import Path

import yaml
from fabrics_sim.utils.robot_trees import parse_pin

from dextrah.training.launch import RECIPE_DIR, load_recipe

REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPES = sorted(RECIPE_DIR.rglob("*.yaml"))
SUITE_TREES = REPO_ROOT / "tests" / "asset_trees.yaml"
ASSET_STORES = ("hf://datasets/nvidia/dex-assets@", "hf://datasets/nvidia/dex-assets-internal@")


def pinned_roots() -> frozenset[tuple[str, str]]:
    """Every ``(tree, root)`` a recipe or ``asset_trees.yaml`` pins."""
    # The suite's own pins keep the set non-empty, so an emptied recipe glob would pass silently.
    assert RECIPES, f"no recipe under {RECIPE_DIR}"
    pinned = {
        (tree, root)
        for path in RECIPES
        for tree, root in load_recipe(str(path)).assets_of(None).items()
    }
    pinned |= set(yaml.safe_load(SUITE_TREES.read_text()).items())
    return frozenset(pinned)


def test_pinned_roots_are_asset_store_commits() -> None:
    """Every root is a commit of one of the two asset datasets."""
    outside = [
        f"{tree}: {root}"
        for tree, root in sorted(pinned_roots())
        if not (root.startswith(ASSET_STORES) and parse_pin(root))
    ]
    assert not outside, f"not in {ASSET_STORES}:\n" + "\n".join(outside)
