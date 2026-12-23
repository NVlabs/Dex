"""Declarations, ``--asset_tree`` flags, cached pins, binding and checkpoint asset state."""

from pathlib import Path

import pytest
import torch
from huggingface_hub.errors import RepositoryNotFoundError

from dextrah.assets import trees
from dextrah.assets.trees import (
    AssetPinError,
    TreeUse,
    agent_trees,
    bind_trees,
    check_declared,
    check_lineage,
    checkpoint_assets,
    parse_asset_tree_flags,
    pinned_file,
    pins_from_state,
    pins_state,
    run_trees,
    task_trees,
    tree_root,
)

from .conftest import (
    BC_TASK,
    NOT_REPEATED,
    PLAIN_TASK,
    ROBOT_TREE,
    ROBOT_V1,
    ROBOT_V2,
    SCENE_TREE,
    SCENE_V3,
    Publish,
)


def test_task_trees_reads_the_registration() -> None:
    assert task_trees(BC_TASK) == {"robot": TreeUse(robot=True), "scene": TreeUse(robot=False)}
    assert task_trees(PLAIN_TASK) == {}


def test_task_trees_refuses_a_declaration_that_is_not_tree_uses() -> None:
    import gymnasium as gym

    gym.register(
        id="Assets-Test-Malformed-v0",
        entry_point="unused:Env",
        kwargs={"asset_trees": {"robot": True}},
    )
    try:
        with pytest.raises(TypeError, match="must map tree names to TreeUse"):
            task_trees("Assets-Test-Malformed-v0")
    finally:
        del gym.registry["Assets-Test-Malformed-v0"]


def test_tree_use_robot_is_a_bool() -> None:
    with pytest.raises(TypeError, match="must be a bool"):
        TreeUse(robot=1)  # type: ignore[arg-type]


def test_agent_trees_reads_the_top_level_list() -> None:
    assert agent_trees({"asset_trees": ["teacher_scene"], "policy": {}}) == ["teacher_scene"]
    assert agent_trees({"policy": {}}) == []


@pytest.mark.parametrize(
    "declared", [{"teacher_scene": {}}, ["teacher_scene", "teacher_scene"], ["", "x"], "x"]
)
def test_agent_trees_refuses_anything_but_distinct_names(declared: object) -> None:
    with pytest.raises(TypeError, match="must be a list of distinct tree names"):
        agent_trees({"asset_trees": declared})


def test_run_trees_unions_task_and_agent_declarations() -> None:
    assert run_trees(BC_TASK, {"asset_trees": ["teacher_scene"]}) == {
        "robot": TreeUse(robot=True),
        "scene": TreeUse(robot=False),
        "teacher_scene": TreeUse(robot=False),
    }
    assert run_trees(PLAIN_TASK, {}) == {}


def test_a_tree_both_declare_is_one_tree_marked_by_the_task() -> None:
    # The agent reads it too (assembly), but a robot host binds it because the task marks it.
    assert run_trees(BC_TASK, {"asset_trees": ["robot", "scene"]}) == {
        "robot": TreeUse(robot=True),
        "scene": TreeUse(robot=False),
    }


def test_flags_parse_to_roots() -> None:
    roots = parse_asset_tree_flags([f"robot={ROBOT_V1}", f"scene={SCENE_V3}"])
    assert roots == {"robot": ROBOT_V1, "scene": SCENE_V3}


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ([f"robot{ROBOT_V1}"], "takes <tree>=<root>"),
        ([f"={ROBOT_V1}"], "takes <tree>=<root>"),
        (["hf://u:SECRET@h/a/v1"], "takes <tree>=<root>, .*; the value is not repeated"),
        (["hf://u:SECRET@h/a/v1?x=y"], "takes <tree>=<root>, .*; the value is not repeated"),
        (["robot=hf://u:SECRET@h/a/v1"], NOT_REPEATED),
        (["API_KEY=sk-SECRET"], f"--asset_tree API_KEY: {NOT_REPEATED}"),
        ([f".={ROBOT_V1}"], "takes <tree>=<root>"),
        ([f"..={ROBOT_V1}"], "takes <tree>=<root>"),
        ([f"robot={ROBOT_V1}", f"robot={ROBOT_V2}"], "names tree robot twice"),
        (
            [f"robot={ROBOT_TREE}"],
            NOT_REPEATED,
        ),
        (["robot=ngc://org/robots/fixture/v1"], f"--asset_tree robot: {NOT_REPEATED}"),
        (["robot=foo://sk-SECRET"], f"--asset_tree robot: {NOT_REPEATED}"),
        (["robot=hf://sk-SECRET"], f"--asset_tree robot: {NOT_REPEATED}"),
        (["robot=hf://datasets/test/SECRET//v1"], f"--asset_tree robot: {NOT_REPEATED}"),
        (
            ["robot=hf://datasets/org/repo/robots/fixture"],
            NOT_REPEATED,
        ),
        (
            ["robot=hf://datasets/org/repo/robots/fixture/v1"],
            NOT_REPEATED,
        ),
    ],
)
def test_flags_refuse(values: list[str], message: str) -> None:
    with pytest.raises(AssetPinError, match=message) as refusal:
        parse_asset_tree_flags(values)
    assert "SECRET" not in str(refusal.value)


def test_check_declared_names_every_missing_and_extra_tree() -> None:
    check_declared({"robot", "scene"}, ["scene", "robot"], what="--asset_tree", missing_hint="x")
    with pytest.raises(AssetPinError) as refusal:
        check_declared(
            {"robot", "scene"}, ["scene", "extra"], what="--asset_tree", missing_hint="pass it"
        )
    assert str(refusal.value) == (
        "--asset_tree names no robot (declared); pass it; "
        "--asset_tree names extra, which the run does not declare"
    )


def test_bind_trees_fetches_a_missing_snapshot(
    published: Publish, downloads: dict[str, Path]
) -> None:
    pin = published(ROBOT_TREE, cached=False)
    assert pin not in downloads
    bind_trees({"robot": pin}, pinned_by="recipe")
    assert tree_root("robot") == downloads[pin]
    assert (tree_root("robot") / "data/readme.txt").read_bytes() == ROBOT_TREE.encode()


def test_bind_trees_binds_exactly_the_pins(published: Publish) -> None:
    robot, scene = published(ROBOT_TREE), published(SCENE_TREE)
    bind_trees({"robot": robot, "scene": scene}, pinned_by="recipe.yaml")
    assert (tree_root("robot") / "data/readme.txt").read_bytes() == ROBOT_TREE.encode()
    bind_trees({"robot": robot}, pinned_by="ckpt.pth")
    with pytest.raises(AssetPinError, match=r"tree scene is not bound"):
        tree_root("scene")


def test_bind_trees_refuses_fabrics_mismatch_before_fetch_and_keeps_previous_mapping(
    published: Publish, downloads: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    pin = published(ROBOT_TREE)
    bind_trees({"robot": pin}, pinned_by="previous run")
    previous = tree_root("robot")
    other = published(ROBOT_TREE, {"data/readme.txt": b"changed"}, cached=False)
    monkeypatch.setattr(trees, "robot_tree_pins", lambda: {"robot": pin})
    with pytest.raises(AssetPinError, match="resume on a checkout of its training commit"):
        bind_trees({"robot": other}, pinned_by="ckpt.pth")
    assert other not in downloads
    assert tree_root("robot") == previous


def test_failed_download_keeps_previous_mapping(
    published: Publish, monkeypatch: pytest.MonkeyPatch
) -> None:
    pin = published(ROBOT_TREE)
    bind_trees({"robot": pin}, pinned_by="previous run")
    previous = tree_root("robot")
    other = published(ROBOT_TREE, {"data/readme.txt": b"changed"}, cached=False)
    original = trees.tree_dir

    def unavailable(root: str) -> Path:
        if root == other:
            raise OSError("download failed")
        return original(root)

    monkeypatch.setattr(trees, "tree_dir", unavailable)
    with pytest.raises(OSError, match="download failed"):
        bind_trees({"robot": other}, pinned_by="ckpt.pth")
    assert tree_root("robot") == previous


def test_pinned_file_fetches_its_folder_without_a_bound_tree(
    published: Publish, downloads: dict[str, Path]
) -> None:
    pin = published(SCENE_TREE, {"sky.png": b"panorama"}, cached=False)
    assert pinned_file(f"{pin}/sky.png") == downloads[pin] / "sky.png"
    assert pinned_file(f"{pin}/sky.png").read_bytes() == b"panorama"
    with pytest.raises(AssetPinError, match=r"holds no file floor\.png"):
        pinned_file(f"{pin}/floor.png")


def test_pinned_file_refuses_a_root_that_is_not_an_immutable_pin() -> None:
    with pytest.raises(AssetPinError, match=NOT_REPEATED):
        pinned_file("/assets/lab/sky.png")
    with pytest.raises(AssetPinError, match=NOT_REPEATED):
        pinned_file(f"{SCENE_TREE}/sky.png")


def test_pinned_file_names_the_login_when_the_dataset_is_not_readable(
    published: Publish, monkeypatch: pytest.MonkeyPatch
) -> None:
    pin = published(SCENE_TREE, {"sky.png": b"panorama"}, cached=False)

    class Unauthorized(RepositoryNotFoundError):
        """The hub's refusal of a private dataset, without the HTTP response it carries."""

        def __init__(self) -> None:
            OSError.__init__(self, "401 Client Error")

    def private(root: str) -> Path:
        raise Unauthorized

    monkeypatch.setattr(trees, "tree_dir", private)
    with pytest.raises(AssetPinError, match="not readable with this Hugging Face login"):
        pinned_file(f"{pin}/sky.png")


def test_old_hf_record_preserves_commit_and_folder() -> None:
    historical = {"robot": {"root": ROBOT_V1 + "/v3", "manifest_sha256": "b" * 64}}
    assert pins_from_state(historical, source="old checkpoint") == {"robot": ROBOT_V1 + "/v3"}


@pytest.mark.parametrize("scheme", ["swift", "s3"])
def test_retired_storage_names_current_pin_and_recovery(
    scheme: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(trees, "robot_tree_pins", lambda: {"robot": ROBOT_V1})
    with pytest.raises(AssetPinError) as refusal:
        pins_from_state({"robot": f"{scheme}://SECRET/path/v1"}, source="old checkpoint")
    assert ROBOT_V1 in str(refusal.value)
    assert "retrain, or resume on the training commit" in str(refusal.value)
    assert "SECRET" not in str(refusal.value)


@pytest.mark.parametrize("scheme", ["swift", "s3"])
def test_a_retired_bundle_in_lineage_names_the_recovery(scheme: str) -> None:
    identity = {"ref": "teacher", "file": "nn/t.pth", "sha256": "a" * 64}
    lineage = {
        "teacher": {
            "checkpoint": {**identity, "bundle": f"{scheme}://SECRET/teachers/t"},
            "asset_pins": {},
            "asset_lineage": {},
        }
    }
    with pytest.raises(AssetPinError) as refusal:
        check_lineage(lineage, source="ckpt", key="asset_lineage")
    assert "asset_lineage.teacher.checkpoint.bundle uses retired storage" in str(refusal.value)
    assert "retrain, or resume on the training commit" in str(refusal.value)
    assert "SECRET" not in str(refusal.value)


def test_pins_state_round_trips(published: Publish) -> None:
    pins = {"robot": published(ROBOT_TREE)}
    assert pins_from_state(pins_state(pins), source="ckpt") == pins


@pytest.mark.parametrize(
    "state",
    [
        ["robot"],
        {"robot": {"root": ROBOT_V1}},
        {"robot": {"root": ROBOT_V1, "manifest_sha256": "0" * 64, "file": "x"}},
        {"robot": {"root": ROBOT_TREE, "manifest_sha256": "0" * 64}},
    ],
)
def test_pins_from_state_refuses_malformed_state(state: object) -> None:
    with pytest.raises(AssetPinError, match="ckpt"):
        pins_from_state(state, source="ckpt")


def _save(path: Path, state: dict) -> str:
    torch.save(state, path)
    return str(path)


def test_checkpoint_assets_reads_pins_and_lineage(tmp_path: Path, published: Publish) -> None:
    pin = published(ROBOT_TREE)
    lineage = {
        "teacher": {
            "checkpoint": {"ref": "a", "file": "a.pth", "sha256": "1" * 64},
            "asset_pins": pins_state({"robot": pin}),
            "asset_lineage": {},
        }
    }
    path = _save(
        tmp_path / "ckpt.pth",
        {
            "update": 3,
            "extra_state": {"asset_pins": pins_state({"robot": pin}), "asset_lineage": lineage},
        },
    )
    assert checkpoint_assets(path) == trees.CheckpointAssets(pins={"robot": pin}, lineage=lineage)


@pytest.mark.parametrize(
    "state", [{"update": 3}, {"update": 3, "extra_state": {"env_state": {}, "pbt": {}}}]
)
def test_checkpoint_assets_reads_a_checkpoint_without_pins_as_none(
    tmp_path: Path, state: dict
) -> None:
    assert checkpoint_assets(_save(tmp_path / "ckpt.pth", state)) is None


def test_checkpoint_assets_refuses_pins_without_lineage(tmp_path: Path) -> None:
    path = _save(tmp_path / "ckpt.pth", {"extra_state": {"asset_pins": {}}})
    with pytest.raises(AssetPinError, match="has asset_pins but no asset_lineage"):
        checkpoint_assets(path)
