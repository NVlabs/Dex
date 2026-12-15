import numpy as np
import pytest

import dextrah.geometry.transforms as _transforms
import dextrah.nodes.scene.camera as _program_cam


@pytest.mark.parametrize(
    "compose, pose_from",
    [
        (_transforms.compose_transforms, _transforms.pose_xyzw_from_transform),
    ],
    ids=["core"],
)
def test_right_camera_transform_is_left_world_composed_with_right_in_left(compose, pose_from):
    left_world = np.eye(4)
    left_world[:3, 3] = (1.0, 2.0, 3.0)
    right_in_left = np.eye(4)
    right_in_left[:3, 3] = (0.1, -0.2, 0.3)

    right_world = compose(left_world, right_in_left)
    right_pos, right_quat = pose_from(right_world)

    assert right_pos == pytest.approx((1.1, 1.8, 3.3))
    assert right_quat == pytest.approx((0.0, 0.0, 0.0, 1.0))


def test_program_camera_keeps_pending_refresh_through_reset():
    """The stale-frame fix's task-side contract: CameraSourceNode declares
    refresh_after_reset (its reset repositions sensors, never seeds
    frames), so the engine preserves a tick-scheduled refresh through
    mid-trace resets. Semantics are pinned by the engine suite; this pins
    the OPT-IN, which a refactor could silently drop."""
    assert _program_cam.CameraSourceNode.refresh_after_reset is True
