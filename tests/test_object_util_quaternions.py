"""Regression tests for IL3 object-state quaternion ordering."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch
import warp as wp

_MODULE_PATH = Path(__file__).parents[1] / "src/dextrah/geometry/object_meshes.py"
_SPEC = importlib.util.spec_from_file_location("object_util_under_test", _MODULE_PATH)
_OBJECT_UTIL = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_OBJECT_UTIL)
get_object_transforms = _OBJECT_UTIL.get_object_transforms


def _objects_with_state(state: torch.Tensor):
    return SimpleNamespace(
        data=SimpleNamespace(
            root_link_pose_w=wp.from_torch(state[:, :7]),
        )
    )


def test_object_state_is_xyzw_by_default():
    state = torch.tensor([[2.0, 4.0, 8.0, 0.1, 0.2, 0.3, 0.9]])
    objects = _objects_with_state(state)

    transforms = get_object_transforms(
        objects,
        env_origins=torch.tensor([[1.0, 2.0, 3.0]]),
        robot_height=0.5,
    )

    torch.testing.assert_close(
        transforms,
        torch.tensor([[1.0, 2.0, 4.5, 0.1, 0.2, 0.3, 0.9]]),
    )


def test_object_state_can_be_explicitly_converted_to_wxyz():
    state = torch.tensor([[0.0, 0.0, 0.0, 0.1, 0.2, 0.3, 0.9]])

    transforms = get_object_transforms(
        _objects_with_state(state),
        env_origins=torch.zeros((1, 3)),
        robot_height=0.0,
        quat_ordering="wxyz",
    )

    torch.testing.assert_close(
        transforms,
        torch.tensor([[0.0, 0.0, 0.0, 0.9, 0.1, 0.2, 0.3]]),
    )
