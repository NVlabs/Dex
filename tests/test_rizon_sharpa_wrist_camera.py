"""Rizon-Sharpa wrist camera calibration, mount link and pose composition."""

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation as R

from dextrah.robots.base import RobotProfile
from dextrah.robots.rizon_sharpa import RIZON_SHARPA_PROFILE_CFG
from dextrah.robots.rizon_sharpa import camera_calibration as cal
from dextrah.robots.rizon_sharpa import camera_intrinsics as intr
from dextrah.sensors.camera import (
    MOUNTED_CAMERA_SIDE,
    checked_camera_intrinsics,
    compose_mounted_camera_transform,
    require_intrinsics_renderer,
)


def _optical_T_cam() -> np.ndarray:
    return np.asarray(cal.WRIST_CAMERA_OPTICAL_T_CAM, dtype=np.float64).reshape(4, 4)


def test_optical_T_cam_is_a_small_rigid_correction() -> None:
    """The copied matrix is a proper SE(3) transform and a calibration-sized correction."""
    transform = _optical_T_cam()
    rotation = transform[:3, :3]
    assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-6)
    assert np.allclose(transform[3], (0.0, 0.0, 0.0, 1.0))
    # A CAD-frame correction, not a re-mount: a few centimetres, about a degree.
    assert np.linalg.norm(transform[:3, 3]) < 0.05
    assert np.degrees(np.linalg.norm(R.from_matrix(rotation).as_rotvec())) < 5.0


def test_wrist_intrinsics_match_the_rectified_published_stream() -> None:
    """The rectified SHM K is copied verbatim and resizes to the render like the stereo pair."""
    assert intr.RIZON_WRIST_INTRINSICS_SOURCE_RESOLUTION == (640, 400)
    assert intr.RIZON_WRIST_INTRINSICS_SERIAL == "41923853"
    matrix = np.asarray(intr.RIZON_WRIST_INTRINSIC_MATRICES["wrist"])
    assert matrix[0].tolist() == [318.04302978515625, 0.0, 318.7823486328125]
    assert matrix[1].tolist() == [0.0, 318.461669921875, 203.8243408203125]
    assert matrix[2].tolist() == [0.0, 0.0, 1.0]

    resized = checked_camera_intrinsics(
        intr.RIZON_WRIST_INTRINSIC_MATRICES,
        intr.RIZON_WRIST_INTRINSICS_SOURCE_RESOLUTION,
        (160, 100),
        sides=(MOUNTED_CAMERA_SIDE,),
    )
    assert set(resized) == {MOUNTED_CAMERA_SIDE}
    k = resized[MOUNTED_CAMERA_SIDE]
    # Same horizontal and vertical field of view at the render size.
    assert k[0, 0] / 160 == pytest.approx(318.04302978515625 / 640)
    assert k[1, 1] / 100 == pytest.approx(318.461669921875 / 400)
    # Principal point in integer-centre pixels, OpenCV half-pixel convention.
    scale = 160 / 640
    assert k[0, 2] == pytest.approx((318.7823486328125 + 0.5) * scale - 0.5)
    assert k[1, 2] == pytest.approx((203.8243408203125 + 0.5) * scale - 0.5)


def test_resolver_rejects_the_wrong_side_or_renderer_for_the_mounted_camera() -> None:
    with pytest.raises(ValueError, match="keyed by camera sides wrist"):
        checked_camera_intrinsics(
            {"left": intr.RIZON_WRIST_INTRINSIC_MATRICES["wrist"]},
            intr.RIZON_WRIST_INTRINSICS_SOURCE_RESOLUTION,
            (160, 100),
            sides=(MOUNTED_CAMERA_SIDE,),
        )
    with pytest.raises(ValueError, match="require renderer_type='isaac_rtx', not 'newton_warp'"):
        require_intrinsics_renderer(True, "newton_warp")
    assert set(
        checked_camera_intrinsics(
            {"left": intr.RIZON_FMB_INTRINSIC_MATRICES["left"]},
            intr.RIZON_FMB_INTRINSICS_SOURCE_RESOLUTION,
            (160, 120),
            sides=("left",),
        )
    ) == {"left"}


def test_wrist_camera_link_is_a_fixed_child_in_the_fabrics_sim_urdf() -> None:
    """The mount link the node spawns under must exist in the robot the profile loads."""
    profile = RobotProfile(RIZON_SHARPA_PROFILE_CFG)
    profile.load_urdf()
    links = {link.name for link in profile.urdf.links}
    assert cal.WRIST_CAMERA_LINK in links, (
        f"{cal.WRIST_CAMERA_LINK!r} missing from the fabrics-sim Rizon-Sharpa URDF; "
        "the wrist-camera asset is required"
    )
    mount_joints = [joint for joint in profile.urdf.joints if joint.child == cal.WRIST_CAMERA_LINK]
    assert len(mount_joints) == 1
    assert mount_joints[0].joint_type == "fixed"


def test_compose_mounted_camera_transform_matches_scipy() -> None:
    torch.manual_seed(3)
    body_quat = torch.tensor(R.random(2, random_state=1).as_quat(), dtype=torch.float32)
    body_pos = torch.randn(2, 3)
    mount_quat = torch.tensor(R.random(2, random_state=2).as_quat(), dtype=torch.float32)
    mount_pos = torch.randn(2, 3)
    env_origins = torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])

    out = compose_mounted_camera_transform(
        torch.cat((body_pos, body_quat), dim=-1), mount_pos, mount_quat, env_origins
    )

    for i in range(2):
        body = np.eye(4)
        body[:3, :3] = R.from_quat(body_quat[i].numpy()).as_matrix()
        body[:3, 3] = body_pos[i].numpy()
        mount = np.eye(4)
        mount[:3, :3] = R.from_quat(mount_quat[i].numpy()).as_matrix()
        mount[:3, 3] = mount_pos[i].numpy()
        expected = body @ mount
        assert out[i, :3].numpy() == pytest.approx(
            expected[:3, 3] - env_origins[i].numpy(), abs=1e-5
        )
        assert np.allclose(R.from_quat(out[i, 3:].numpy()).as_matrix(), expected[:3, :3], atol=1e-5)


def test_compose_with_identity_mount_returns_the_link_pose() -> None:
    body = torch.tensor([[1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]])
    out = compose_mounted_camera_transform(
        body,
        torch.zeros(1, 3),
        torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
        torch.zeros(1, 3),
    )
    torch.testing.assert_close(out, body)
