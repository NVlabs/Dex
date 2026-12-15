"""Portable cfg paths may read only the trees bound by the current entry point."""

import pytest

from dextrah.assets.tree_paths import tree_path, tree_reference
from dextrah.assets.trees import AssetPinError, bind_trees

from .conftest import ROBOT_TREE, Publish


def test_tree_reference_reads_bound_generation(published: Publish) -> None:
    pin = published(ROBOT_TREE, {"urdf/robot.urdf": b"<robot/>"})
    bind_trees({"robot": pin}, pinned_by="policy.pth")
    assert tree_path("asset-tree://robot/urdf/robot.urdf").read_bytes() == b"<robot/>"


def test_unbound_tree_names_the_missing_binding() -> None:
    with pytest.raises(AssetPinError, match="robot is not bound"):
        tree_path("asset-tree://robot/urdf/robot.urdf")


@pytest.mark.parametrize(
    "reference",
    [
        "robot/file",
        "asset-tree://robot",
        "asset-tree://./file",
        "asset-tree://robot/.",
        "asset-tree://robot/a/",
        "asset-tree:///file",
        "asset-tree://robot/",
        "asset-tree://robot//file",
        "asset-tree://robot/../other",
        "asset-tree://robot/a/../../other",
        "asset-tree://robot/a/./file",
        "asset-tree://robot/a//file",
        "asset-tree://robot/a?query",
        "asset-tree://robot/a#fragment",
        "asset-tree://robot/a\\file",
    ],
)
def test_invalid_reference_is_refused(reference: str) -> None:
    with pytest.raises(ValueError, match="reference|expected"):
        tree_path(reference)


def test_tree_reference_spells_the_scheme_that_tree_path_resolves(published: Publish) -> None:
    pin = published(ROBOT_TREE, {"urdf/robot.urdf": b"<robot/>"})
    bind_trees({"robot": pin}, pinned_by="policy.pth")
    reference = tree_reference("robot", "urdf/robot.urdf")
    assert reference == "asset-tree://robot/urdf/robot.urdf"
    assert tree_path(reference).read_bytes() == b"<robot/>"


@pytest.mark.parametrize(
    ("tree", "relative", "cause"),
    [
        ("robot/urdf", "robot.urdf", "holds a '/'"),
        ("", "file", "invalid asset tree reference"),
        ("robot", "", "invalid asset tree reference"),
        ("robot", "/abs/file", "invalid asset tree reference"),
        ("robot", "../other", "invalid asset tree reference"),
        ("robot", "a/./file", "invalid asset tree reference"),
    ],
)
def test_tree_reference_refuses_what_it_cannot_spell(tree: str, relative: str, cause: str) -> None:
    with pytest.raises(ValueError, match=cause):
        tree_reference(tree, relative)
