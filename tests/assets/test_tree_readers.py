"""The program's scene and sensor readers open store-held files only through the run's binding.

A cfg holds portable values — an ``asset-tree://`` reference or a tree name — so registering a
task and constructing its cfg need no binding, and the recorded cfg keeps them. A reader resolves
its tree when the node first reads it, and names that tree when the entry point did not bind it.
"""

from pathlib import Path

import pytest
from dex_tensors.engine import build, external
from pxr import Usd

from dextrah.assets.kuka_allegro.kuka_allegro import (
    KUKA_ALLEGRO_CFG,
    kuka_allegro_biotac_usd_path,
)
from dextrah.assets.tree_paths import (
    DISTILLATION_TEXTURES_TREE,
    KUKA_ALLEGRO_USD_TREE,
    TREE_REFERENCE_PREFIX,
    check_file_reference,
    local_path,
)
from dextrah.assets.trees import AssetPinError, bind_trees
from dextrah.nodes.scene.visual_randomization import VisualRandomizationNode
from tests.program.conftest import CASES
from tests.program.test_nodes import _lift_mesh_source
from tests.program.test_visual_randomization_board_prims import (
    INFO,
    _camera,
    _env,
    _randomizer_cfg,
    kit_stage,  # noqa: F401 - the in-memory stage fixture the first reset reads
)

from .conftest import ROBOT_TREE, SCENE_TREE, Publish


def _layer(doc: str) -> bytes:
    """A USD layer publishing accepts (it opens every layer), told apart by its doc string."""
    return f'#usda 1.0\n(\n    doc = "{doc}"\n)\n'.encode()


def test_local_path_resolves_a_reference_and_keeps_a_filesystem_path(
    published: Publish, tmp_path: Path
) -> None:
    pin = published(ROBOT_TREE, {"usd/robot.usd": _layer("robot")})
    bind_trees({"robot": pin}, pinned_by="policy.pth")
    assert Path(local_path("asset-tree://robot/usd/robot.usd")).read_bytes() == _layer("robot")
    # A package or user path (a Rizon-Sharpa fabrics USD, an override) is opened as it is.
    assert local_path(str(tmp_path / "robot.usd")) == str(tmp_path / "robot.usd")


@pytest.mark.parametrize("reference", ["asset-tree:/robot/model.usd", "asset-tree:robot/model.usd"])
def test_checking_and_resolving_refuse_a_malformed_tree_scheme(reference: str) -> None:
    with pytest.raises(ValueError, match="usd_path: expected asset-tree://"):
        check_file_reference(reference, "usd_path")
    with pytest.raises(ValueError, match="expected asset-tree://"):
        local_path(reference)


def test_local_path_preserves_a_simulator_uri() -> None:
    uri = "omniverse://assets.example/robots/model.usd"
    assert local_path(uri) == uri


def test_ka_articulation_usds_are_kuka_allegro_usd_tree_references(published: Publish) -> None:
    """The cfg records the reference; the node's copy opens the bound tree's file."""
    with pytest.raises(AssetPinError, match=f"{KUKA_ALLEGRO_USD_TREE} is not bound"):
        local_path(KUKA_ALLEGRO_CFG.spawn.usd_path)
    pin = published(
        ROBOT_TREE,
        {
            "kuka_allegro_colored.usd": _layer("colored"),
            "kuka_allegro_convexdecomp_fingertip_biotac.usd": _layer("biotac"),
        },
    )
    bind_trees({KUKA_ALLEGRO_USD_TREE: pin}, pinned_by="policy.pth")
    assert Path(local_path(KUKA_ALLEGRO_CFG.spawn.usd_path)).read_bytes() == _layer("colored")
    assert Path(local_path(kuka_allegro_biotac_usd_path)).read_bytes() == _layer("biotac")
    assert KUKA_ALLEGRO_CFG.spawn.usd_path.startswith(TREE_REFERENCE_PREFIX)


def test_every_task_registers_and_constructs_its_cfg_with_nothing_bound() -> None:
    """Registration imports every task module and the hosts construct a cfg before binding the
    run's trees: neither may open a tree. Each KA articulation keeps its portable reference."""
    bind_trees({}, pinned_by="nothing bound")
    for case in CASES:
        usd_path = case.cfg_factory().robot_cfg.spawn.usd_path
        if case.cell.profile_cfg.name.startswith("kuka_allegro"):
            assert usd_path.startswith(f"{TREE_REFERENCE_PREFIX}{KUKA_ALLEGRO_USD_TREE}/"), case.id


def test_mesh_library_is_the_objects_dir_trees_usd_directory(published: Publish) -> None:
    files = {f"USD/{name}/{name}.usd": _layer(name) for name in ("b_peg", "a_peg")}
    files["USD/README"] = b"not an object"
    _, node = _lift_mesh_source(objects_dir="visdex_objects")
    with pytest.raises(AssetPinError, match="visdex_objects is not bound"):
        node._resolve_object_library()
    bind_trees({"visdex_objects": published(SCENE_TREE, files)}, pinned_by="policy.pth")
    names, usd_paths, catalog = node._resolve_object_library()
    assert names == ("a_peg", "b_peg") and catalog is None
    assert [Path(path).read_bytes() for path in usd_paths] == [_layer("a_peg"), _layer("b_peg")]


@pytest.mark.parametrize("objects_dir", ["/data/visdex_objects", "assets/visdex_objects", ".."])
def test_an_objects_dir_that_is_not_a_tree_name_is_refused_at_construction(
    objects_dir: str,
) -> None:
    with pytest.raises(ValueError, match=r"objects_dir=.*must name an asset tree"):
        _lift_mesh_source(objects_dir=objects_dir)


def _randomizer(**overrides: bool | str) -> VisualRandomizationNode:
    with build("textures", info=INFO):
        node = _randomizer_cfg(**overrides).make(
            _env(), adr_increments=external("adr_increments", shape=()), camera=_camera()
        )
    assert isinstance(node, VisualRandomizationNode)
    return node


def test_default_texture_directories_are_the_distillation_textures_tree(
    kit_stage: Usd.Stage,  # noqa: F811
    published: Publish,
) -> None:
    files = {
        "dome_light_textures/sky.exr": b"",
        "object_textures/wood/oak.png": b"",
        "curated_table_textures/slate.png": b"",
    }
    with pytest.raises(AssetPinError, match=f"{DISTILLATION_TEXTURES_TREE} is not bound"):
        _randomizer().reset()
    pin = published(SCENE_TREE, files)
    bind_trees({DISTILLATION_TEXTURES_TREE: pin}, pinned_by="policy.pth")
    node = _randomizer()
    node.reset()  # the first reset scans the directories
    found = [node._dome_textures, node._object_textures, node._table_textures]
    assert [[Path(path).name for path in paths] for paths in found] == [
        ["sky.exr"],
        ["oak.png"],
        ["slate.png"],
    ]


def test_configured_texture_directories_need_no_tree(
    kit_stage: Usd.Stage,  # noqa: F811
    tmp_path: Path,
) -> None:
    for name in ("dome", "objects", "tables"):
        (tmp_path / name).mkdir()
    (tmp_path / "tables" / "slate.png").write_bytes(b"")
    node = _randomizer(
        dome_light_textures_dir=str(tmp_path / "dome"),
        object_textures_dir=str(tmp_path / "objects"),
        table_textures_dir=str(tmp_path / "tables"),
    )
    node.reset()
    assert [Path(path).name for path in node._table_textures] == ["slate.png"]
