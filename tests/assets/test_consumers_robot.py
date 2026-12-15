"""Robot readers require their mark, but never fetch simulator or agent assets."""

from pathlib import Path

import pytest
import torch

from dextrah.assets.tree_paths import tree_path
from dextrah.assets.trees import AssetPinError, pins_state
from dextrah.deployment.artifacts import bind_checkpoint_trees

from .conftest import BC_TASK, ROBOT_TREE, SCENE_TREE, TEACHER_ONLY_TREE, Publish


def test_robot_reads_its_tree_without_sim_or_agent_generations(
    published: Publish, tmp_path: Path
) -> None:
    pins = {
        "robot": published(ROBOT_TREE, {"urdf/robot.urdf": b"<robot/>"}),
        "scene": published(SCENE_TREE, cached=False),
        "backgrounds": published(TEACHER_ONLY_TREE, cached=False),
    }
    checkpoint = tmp_path / "policy.pth"
    torch.save({"extra_state": {"asset_pins": pins_state(pins), "asset_lineage": {}}}, checkpoint)
    bind_checkpoint_trees(BC_TASK, {"asset_trees": ["backgrounds"]}, str(checkpoint), robot=True)
    assert tree_path("asset-tree://robot/urdf/robot.urdf").read_bytes() == b"<robot/>"
    for name in ("scene", "backgrounds"):
        with pytest.raises(AssetPinError, match=f"{name} is not bound"):
            tree_path(f"asset-tree://{name}/data/readme.txt")


def test_robot_reader_without_robot_mark_stops_even_if_cached(
    published: Publish, tmp_path: Path
) -> None:
    pins = {"robot": published(ROBOT_TREE), "scene": published(SCENE_TREE)}
    checkpoint = tmp_path / "policy.pth"
    torch.save({"extra_state": {"asset_pins": pins_state(pins), "asset_lineage": {}}}, checkpoint)
    bind_checkpoint_trees(BC_TASK, {}, str(checkpoint), robot=True)
    with pytest.raises(AssetPinError, match="scene is not bound"):
        tree_path("asset-tree://scene/data/readme.txt")
