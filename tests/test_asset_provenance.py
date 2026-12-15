"""Every asset root the repo pins has a licence and attribution record, or is a named gap.

`licenses/assets/PROVENANCE.json` records each separately fetched folder by its immutable root,
with exact copies of its attribution, licence and notice files beside it. A record names the
dataset commit and folder the repo pins, and the pages it cites derive from that root. Roots read
only by tasks outside the released robot set have no record yet; they stay listed in ``KNOWN_GAPS``
until one is added.
"""

import hashlib
import json
import re
from pathlib import Path
from typing import TypedDict

import yaml

from dextrah.assets.trees import pins_from_state
from dextrah.training.launch import RECIPE_DIR, load_recipe

REPO = Path(__file__).resolve().parents[1]
RECORDS = REPO / "licenses" / "assets"
PROVENANCE = RECORDS / "PROVENANCE.json"
SUITE_TREES = REPO / "tests" / "asset_trees.yaml"
HF_ROOT = re.compile(r"hf://(?P<repo>[^@]+)@(?P<revision>[0-9a-f]{40})/(?P<tree>.+)")

# Pinned roots with no record, each with the reason.
KNOWN_GAPS: dict[str, str] = {}


class RetainedNotice(TypedDict):
    path: str
    source: str
    retained_copy: str
    size: int
    sha256: str


class Export(TypedDict):
    root: str
    provenance_record: str
    retained_notices: list[RetainedNotice]


def _exports() -> list[Export]:
    return json.loads(PROVENANCE.read_text(encoding="utf-8"))["exports"]


def _pinned_roots() -> set[str]:
    """Every recipe's tree roots and mount sources, and the suite's tree pins."""
    roots = set(_suite_pins().values())
    for path in sorted(RECIPE_DIR.rglob("*.yaml")):
        recipe = load_recipe(str(path))
        roots |= set(recipe.assets_of(None).values())
        # A mount is URL:PATH with a colon-free PATH (launch.validate_mount).
        roots |= {mount.rpartition(":")[0] for mount in recipe.mounts}
    return roots


def _suite_pins() -> dict[str, str]:
    return pins_from_state(yaml.safe_load(SUITE_TREES.read_text()), source=str(SUITE_TREES))


def test_every_pinned_root_is_recorded_or_a_known_gap() -> None:
    pinned = _pinned_roots()
    roots = [export["root"] for export in _exports()]
    recorded = set(roots)

    assert len(roots) == len(recorded), "two records for one root"

    assert sorted(pinned - recorded - KNOWN_GAPS.keys()) == [], "a pin with no record or gap"
    assert sorted(recorded - pinned) == [], "a record for a root the repo does not pin"
    assert sorted(KNOWN_GAPS.keys() - pinned) == [], "a known gap the repo no longer pins"
    assert sorted(KNOWN_GAPS.keys() & recorded) == [], "a recorded root still listed as a gap"


def test_retained_copies_are_the_recorded_bytes() -> None:
    # Recorded names are compared as relative strings, so an absolute or unnormalised retained_copy
    # cannot match a file in the tree.
    files = {path.relative_to(RECORDS).as_posix() for path in RECORDS.rglob("*") if path.is_file()}
    copies: set[str] = set()
    for export in _exports():
        assert export["retained_notices"], f"no legal files for {export['root']}"
        for notice in export["retained_notices"]:
            name = notice["retained_copy"]
            assert name in files, f"{name} is not a file under {RECORDS}"
            assert name not in copies, f"{name} retained by two records"
            copies.add(name)
            data = (RECORDS / name).read_bytes()
            assert len(data) == notice["size"], name
            assert hashlib.sha256(data).hexdigest() == notice["sha256"], name

    assert sorted(files - copies - {PROVENANCE.name}) == [], "a file no record retains"


def test_records_cite_their_own_revision() -> None:
    # Cited pages are derived from the root, so a re-pin cannot leave them naming the old revision.
    for export in _exports():
        root = HF_ROOT.fullmatch(export["root"])
        assert root, f"{export['root']} is not an hf:// export at a commit revision"
        page = f"https://huggingface.co/{root['repo']}/blob/{root['revision']}/{root['tree']}"
        assert export["provenance_record"] == f"{page}/ATTRIBUTION.md", export["root"]
        for notice in export["retained_notices"]:
            # `path` names the file in the upstream export; `retained_copy` is its local copy, kept
            # under a per-export directory because exports share file names.
            assert notice["path"] == Path(notice["retained_copy"]).name, notice["retained_copy"]
            assert notice["source"] == f"{page}/{notice['path']}", notice["retained_copy"]
