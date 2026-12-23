"""Frozen calibration records and the program rigs that consume them."""

import dataclasses

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from dextrah.nodes.camera_rig import (
    CameraStreamCfg,
    CameraStreamParentCfg,
    DepthCameraMaskCfg,
    NoCameraMaskCfg,
    ResolvedCameraRig,
    RobotBaseCameraParentCfg,
    RobotLinkCameraParentCfg,
    resolve_camera_rig,
)
from dextrah.robots.cell import FixedCameraCfg
from dextrah.robots.kuka_allegro.cell import KUKA_ALLEGRO_CELL
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from dextrah.sensors import camera as sensors_camera
from dextrah.sensors.camera_params import (
    FixedCameraParams,
    MountedCameraParams,
    fixed_camera_params,
    mounted_camera_params,
)

KA = KUKA_ALLEGRO_CELL.cameras
RS = RIZON_SHARPA_CELL.cameras


@pytest.mark.parametrize("mounted", [False, True])
@pytest.mark.parametrize("renderer_type", ["", "ovrtxx"])
def test_camera_pose_refresh_rejects_unknown_renderer(renderer_type: str, mounted: bool) -> None:
    with pytest.raises(ValueError, match=r"renderer_cfg\.renderer_type"):
        sensors_camera.camera_refreshes_pose(renderer_type, mounted=mounted)


def _pose(transform: tuple[float, ...]) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Position and XYZW quaternion of a flat 4x4 transform."""
    matrix = np.asarray(transform, dtype=np.float64).reshape(4, 4)
    return tuple(matrix[:3, 3].tolist()), tuple(R.from_matrix(matrix[:3, :3]).as_quat().tolist())


def _stream(camera: str, **kwargs: object) -> CameraStreamCfg:
    fields = {
        "fabric_obstacle": False,
        "parent": RobotBaseCameraParentCfg(),
        "pair_with": None,
        "img_width": 160,
        "img_height": 120,
        "data_types": ("rgb",),
        "flip": "none",
        "depth_clip_far": 2.0,
        "mask": NoCameraMaskCfg(),
        "rand_rot_range_deg": 0.0,
        "rand_pos_range_m": 0.0,
        "mount_jitter": "parent_euler",
        "delay_steps": (0, 0),
        "delay_fraction": (0.0, 0.0),
        "pair_skew_fraction": (0.0, 0.0),
    }
    return CameraStreamCfg(camera=camera, **{**fields, **kwargs})


@pytest.mark.parametrize("camera", [KA["left"], KA["right"], RS["left"], RS["center"]])
def test_fixed_record_is_the_calibration_formula(camera: FixedCameraCfg) -> None:
    record = fixed_camera_params(camera)
    assert (record.pos, record.quat_xyzw) == _pose(camera.robot_T_cam)
    assert (record.focal_length_mm, record.horizontal_aperture_mm) == (
        camera.focal_length_mm,
        camera.horizontal_aperture_mm,
    )
    assert record.intrinsic_matrix == camera.intrinsic_matrix
    assert record.intrinsics_source_resolution == camera.intrinsics_source_resolution


def test_wrist_record_is_the_calibration_formula() -> None:
    wrist = RS["wrist"]
    record = mounted_camera_params(wrist)
    assert (record.mount_pos, record.mount_quat) == _pose(wrist.parent_T_cam)
    assert record.parent_body == wrist.parent_body
    assert record.intrinsic_matrices() == {
        sensors_camera.MOUNTED_CAMERA_SIDE: wrist.intrinsic_matrix
    }
    assert record.intrinsics_source_resolution == wrist.intrinsics_source_resolution


def test_records_are_frozen_and_checked() -> None:
    left = RS["left"]
    assert isinstance(left, FixedCameraCfg)
    fixed = fixed_camera_params(left)
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(fixed, "pos", (0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="pos must be a 3-tuple"):
        dataclasses.replace(fixed, pos=[0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="focal_length_mm must be positive"):
        dataclasses.replace(fixed, focal_length_mm=0.0)
    with pytest.raises(ValueError, match="supplied together"):
        dataclasses.replace(fixed, intrinsic_matrix=None)
    with pytest.raises(ValueError, match="intrinsic_matrix must be a tuple of row tuples"):
        dataclasses.replace(fixed, intrinsic_matrix=[list(row) for row in fixed.intrinsic_matrix])
    record = mounted_camera_params(RS["wrist"])
    with pytest.raises(ValueError, match="parent_body must name a link"):
        dataclasses.replace(record, parent_body="")
    assert isinstance(fixed, FixedCameraParams) and isinstance(record, MountedCameraParams)


def test_rigs_read_the_cell_of_the_task_robot() -> None:
    # a base-parented stream is posed at its cell camera's record, a mounted one at its link's
    for profile, cell in (("kuka_allegro", KA), ("rizon4s_sharpa", RS)):
        left = resolve_camera_rig(
            profile, {"left": _stream("left")}, fabric_camera_mounts=(), renderer_cfg=None
        ).source_cfgs["left"]
        camera = cell["left"]
        assert isinstance(camera, FixedCameraCfg)
        record = fixed_camera_params(camera)
        assert (left.parent_link, left.pos, left.quat_xyzw) == (None, record.pos, record.quat_xyzw)
    wrist = resolve_camera_rig(
        "rizon4s_sharpa",
        {"wrist": _stream("wrist", parent=RobotLinkCameraParentCfg(), img_height=100)},
        fabric_camera_mounts=(),
        renderer_cfg=None,
    ).source_cfgs
    mount = mounted_camera_params(RS["wrist"])
    assert (wrist["wrist"].parent_link, wrist["wrist"].pos, wrist["wrist"].quat_xyzw) == (
        mount.parent_body,
        mount.mount_pos,
        mount.mount_quat,
    )
    # a stream naming a camera the robot's cell lacks fails in words
    with pytest.raises(ValueError, match="names cell camera 'right'; the 'rizon4s_sharpa' cell"):
        resolve_camera_rig(
            "rizon4s_sharpa",
            {"right": _stream("right")},
            fabric_camera_mounts=(),
            renderer_cfg=None,
        ).source_cfgs
    with pytest.raises(ValueError, match="names cell camera 'wrist'; the 'kuka_allegro' cell"):
        resolve_camera_rig(
            "kuka_allegro", {"wrist": _stream("wrist")}, fabric_camera_mounts=(), renderer_cfg=None
        ).source_cfgs


def _rs_rig(cameras: dict[str, CameraStreamCfg]) -> ResolvedCameraRig:
    return resolve_camera_rig("rizon4s_sharpa", cameras, fabric_camera_mounts=(), renderer_cfg=None)


def test_mounted_sensor_aspect_is_checked_independently_of_stream_name() -> None:
    stream = _stream("wrist", parent=RobotLinkCameraParentCfg(), img_width=320, img_height=200)
    rig = _rs_rig({"hand_view": stream})
    assert (rig.source_cfgs["hand_view"].img_width, rig.source_cfgs["hand_view"].img_height) == (
        320,
        200,
    )
    stream.img_height = 240
    with pytest.raises(ValueError, match="320x240 does not keep the sensor aspect ratio 640x400"):
        _rs_rig({"hand_view": stream})


def test_a_fisheye_locks_its_render_aspect_and_a_fixed_pinhole_does_not() -> None:
    """A fisheye renders only its measured K, so its render size keeps the sensor aspect; a
    fixed pinhole eye's render size stays the task's, off its 4:3 sensor aspect too."""
    fisheye = _stream("basler_center", img_width=160, img_height=100)
    _rs_rig({"fisheye": fisheye})
    fisheye.img_height = 120
    with pytest.raises(ValueError, match="160x120 does not keep the sensor aspect ratio 1920x1200"):
        _rs_rig({"fisheye": fisheye})
    _rs_rig({"left": _stream("left", img_width=160, img_height=100)})


@pytest.mark.parametrize(
    ("img_width", "img_height"), [(160, 0), (0, 100), (-160, -100), (160.0, 100), (True, 100)]
)
def test_a_locked_aspect_refuses_a_size_that_is_not_two_positive_integers(
    img_width: int, img_height: int
) -> None:
    stream = _stream(
        "wrist", parent=RobotLinkCameraParentCfg(), img_width=img_width, img_height=img_height
    )
    with pytest.raises((TypeError, ValueError), match="positive integer|expected int"):
        _rs_rig({"wrist": stream})


@pytest.mark.parametrize(
    "parent",
    [RobotBaseCameraParentCfg(), RobotLinkCameraParentCfg(), CameraStreamParentCfg(stream="left")],
)
@pytest.mark.parametrize("mask", [NoCameraMaskCfg(), DepthCameraMaskCfg(threshold_m=1.5)])
def test_stream_round_trips_through_the_hydra_dict(
    parent: RobotBaseCameraParentCfg | RobotLinkCameraParentCfg | CameraStreamParentCfg,
    mask: NoCameraMaskCfg | DepthCameraMaskCfg,
) -> None:
    stream = _stream("left", parent=parent, mask=mask)
    # the target differs in every scalar the record holds, the nested parent's and mask's included
    if isinstance(parent, CameraStreamParentCfg):
        parent = CameraStreamParentCfg(stream="right")
    if isinstance(mask, DepthCameraMaskCfg):
        mask = DepthCameraMaskCfg(threshold_m=0.5)
    target = stream.replace(camera="center", flip="rotate180", parent=parent, mask=mask)
    target.from_dict(stream.to_dict())
    assert target == stream
    assert stream.replace(img_width=320).img_width == 320
