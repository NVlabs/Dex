"""The shared mounted camera: its cfg selects the sensor, which writes local poses in USD's frame."""

from types import SimpleNamespace, TracebackType

import numpy as np
import pytest
import torch
import warp as wp
from scipy.spatial.transform import Rotation as R

from dextrah.sensors.mounted_camera import (
    LOCAL_POSE_WRITER_ISAACLAB_COMMIT,
    MountedCamera,
    MountedCameraCfg,
)


def test_mounted_camera_cfg_selects_the_shared_sensor() -> None:
    assert MountedCameraCfg.class_type is MountedCamera


class _LocalPoseCamera(MountedCamera):
    """Exercise the real pose setter without a simulator-owned sensor lifecycle."""

    def __init__(self, view: SimpleNamespace) -> None:
        self._device = "cpu"
        self._view = view
        self._ALL_INDICES = wp.from_torch(torch.arange(2, dtype=torch.int32))

    def __del__(self) -> None:
        # This probe registers no simulation callbacks to tear down.
        pass


def test_mounted_camera_sensor_names_the_isaac_lab_floor_when_the_writer_is_missing() -> None:
    """An Isaac Lab older than the pinned one fails loud on the first pose write."""
    sensor = _LocalPoseCamera(SimpleNamespace(set_local_poses=lambda *args: None))

    with pytest.raises(RuntimeError, match=LOCAL_POSE_WRITER_ISAACLAB_COMMIT[:8]):
        MountedCamera.set_local_poses(
            sensor, torch.zeros(1, 3), torch.tensor([[0.0, 0.0, 0.0, 1.0]]), convention="ros"
        )


def test_mounted_camera_sensor_writes_local_poses_in_the_usd_frame() -> None:
    written: dict[str, torch.Tensor] = {}

    class FakeWriter:
        def __enter__(self) -> "FakeWriter":
            return self

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc_value: BaseException | None,
            traceback: TracebackType | None,
        ) -> bool:
            return False

        def set_poses(self, positions: wp.array, orientations: wp.array, indices: wp.array) -> None:
            written["pos"] = wp.to_torch(positions).clone()
            written["quat"] = wp.to_torch(orientations).clone()
            written["ids"] = wp.to_torch(indices).clone()

    sensor = _LocalPoseCamera(SimpleNamespace(xform_local_space_writer=lambda: FakeWriter()))

    quat_ros = torch.tensor([[0.1, 0.2, 0.3, 0.9]])
    quat_ros = quat_ros / quat_ros.norm()
    MountedCamera.set_local_poses(
        sensor,
        torch.tensor([[0.1, 0.2, 0.3]]),
        quat_ros,
        env_ids=torch.tensor([1]),
        convention="ros",
    )

    assert written["ids"].tolist() == [1]
    assert written["pos"][0].tolist() == pytest.approx([0.1, 0.2, 0.3])
    # USD cameras look down -Z with +Y up; the ROS optical frame looks down +Z
    # with +Y down: the two differ by a half turn about the camera X axis.
    expected = R.from_quat(quat_ros[0].numpy()) * R.from_euler("x", 180.0, degrees=True)
    assert np.allclose(
        R.from_quat(written["quat"][0].numpy()).as_matrix(), expected.as_matrix(), atol=1e-5
    )
