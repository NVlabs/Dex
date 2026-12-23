"""Program-native fisheye rendering and artifact contracts, without opening Kit."""

import dataclasses

import pytest
import torch

from dextrah.compat.isaaclab_cfg import RendererCfg
from dextrah.envs.renderer_cfg import DextrahRendererCfg
from dextrah.envs.rizon_sharpa.clutter_lift.program_env_cfg import (
    DextrahRizonSharpaFixedCameraClutterLiftProgramEnvCfg,
)
from dextrah.nodes.camera_rig import (
    CameraStreamCfg,
    NoCameraMaskCfg,
    ResolvedCameraRig,
    resolve_camera_rig,
)
from dextrah.robots.rizon_sharpa import camera_calibration as calibration
from dextrah.sensors.camera import (
    OpenCvFisheyeLens,
    resize_camera_intrinsics,
)
from dextrah.sensors.rtx_camera import fisheye_render_padding
from tests.program.test_camera_sources import (
    PROFILE,
    RS_LEFT_CAMERA,
    _env,
    _make_with_sensors,
    _still,
)


def _fisheye() -> CameraStreamCfg:
    """The shipped fisheye stream: the fixed-camera clutter lift's centre Basler."""
    return DextrahRizonSharpaFixedCameraClutterLiftProgramEnvCfg().cameras["left"]


def _rig(
    cameras: dict[str, CameraStreamCfg], renderer_cfg: DextrahRendererCfg
) -> ResolvedCameraRig:
    return resolve_camera_rig(PROFILE, cameras, fabric_camera_mounts=(), renderer_cfg=renderer_cfg)


def test_program_fisheye_crop_preserves_pixels_and_owned_output_after_swap() -> None:
    stream = _fisheye()
    width, height = stream.img_width, stream.img_height
    rig = _still({"left": stream})
    env = _env()
    graph, nodes, sensors = _make_with_sensors(env, rig)
    sensor = sensors["left"]
    matrix = resize_camera_intrinsics(
        calibration.BASLER_CENTER_INTRINSIC_MATRIX,
        calibration.BASLER_CENTER_SOURCE_RESOLUTION,
        (width, height),
    )
    pad = fisheye_render_padding(matrix, (width, height))
    rgb = sensor.data.output["rgb"]
    assert rgb.shape[1:3] == (height, width + 2 * pad)
    rgb.copy_(torch.arange(rgb.shape[2], dtype=torch.uint8)[None, None, :, None])
    graph.reset()
    expected = rgb[:, :, pad : pad + width, :3].clone()
    torch.testing.assert_close(nodes["left"].img_left_raw, expected)
    rgb.zero_()
    torch.testing.assert_close(nodes["left"].img_left_raw, expected)
    prim = sensor.stage.GetPrimAtPath("/World/envs/env_0/Camera_left")
    assert prim.GetAttribute("omni:lensdistortion:model").Get() == "opencvFisheye"
    assert prim.GetAttribute("omni:lensdistortion:opencvFisheye:cx").Get() == pytest.approx(
        matrix[0, 2] + pad + 0.5
    )
    # A replacement program binds the live padded sensor instead of authoring a new one.
    from dex_tensors.engine import Tick, build

    from dextrah.program.bases import Info

    with build("replacement", info=Info(4, "cpu")) as replacement:
        swapped = _rig(rig, DextrahRendererCfg().default).make_cameras(
            env, tick=Tick(), articulation=None
        )
    swapped["left"].bind_scene()
    rgb.fill_(37)
    replacement.reset()
    assert swapped["left"].img_left_raw.shape == (4, height, width, 3)
    assert torch.all(swapped["left"].img_left_raw == 37)


@pytest.mark.parametrize("lens", ["fisheye", "pinhole"])
def test_a_replacement_narrower_than_the_live_sensor_fails_on_first_read(lens: str) -> None:
    """The crop removes only the guard columns, so a live sensor wider than the binding
    cfg's canvas fails the cfg-sized frame copy on the first read instead of publishing
    its leftmost columns as the narrower calibration."""
    if lens == "fisheye":
        stream = _fisheye()
    else:
        # no mask: its depth frame of the wrong width would fail its own copy first
        stream = RS_LEFT_CAMERA.replace(mask=NoCameraMaskCfg())
    env = _env()
    _make_with_sensors(env, _still({"left": stream}))
    from dex_tensors.engine import Tick, build

    from dextrah.program.bases import Info

    # a tenth smaller on both sides keeps the fisheye's locked sensor aspect
    narrower = _still(
        {
            "left": stream.replace(
                img_width=stream.img_width * 9 // 10, img_height=stream.img_height * 9 // 10
            )
        }
    )
    with build("replacement", info=Info(4, "cpu")) as replacement:
        swapped = _rig(narrower, DextrahRendererCfg().default).make_cameras(
            env, tick=Tick(), articulation=None
        )
    swapped["left"].bind_scene()
    replacement.reset()
    with pytest.raises(RuntimeError, match="size"):
        swapped["left"].img_left_raw  # noqa: B018 - the read renders the frame


def test_fisheye_rig_records_physical_calibration() -> None:
    source = _rig({"left": _fisheye()}, DextrahRendererCfg().default).source_cfgs["left"]
    assert source.lens == OpenCvFisheyeLens(
        calibration.BASLER_CENTER_DISTORTION_COEFFICIENTS, calibration.BASLER_CENTER_MAX_FOV_DEG
    )
    assert source.mask_depth_threshold is None


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"mask_depth_threshold": 1.9}, "renders RGB only, without masks"),
        ({"data_types": ("rgb", "depth")}, "renders RGB only, without masks"),
        (
            {"intrinsic_matrix": None, "intrinsics_source_resolution": None},
            "OpenCvFisheyeLens requires the camera's measured intrinsic_matrix",
        ),
        (
            {
                "parent_link": "right_hand_base_link",
                "renderer_cfg": DextrahRendererCfg().newton_warp,
            },
            "newton_warp fisheye camera is fixed in the cell",
        ),
        (
            {"parent_link": "right_hand_base_link", "renderer_cfg": DextrahRendererCfg().ovrtx},
            "ovrtx fisheye camera is fixed in the cell",
        ),
    ],
)
def test_invalid_fisheye_node_fails_before_scene(changes: dict[str, object], message: str) -> None:
    source = _rig({"left": _fisheye()}, DextrahRendererCfg().default).source_cfgs["left"]
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(source, **changes)


def test_a_fisheye_render_size_off_the_sensor_aspect_is_refused() -> None:
    """A hydra override of the fisheye stream's size lands after the cfg is built; its
    source cfg refuses it when the build resolves the rig, as it refuses the wrist's."""
    stream = _fisheye()
    with pytest.raises(
        ValueError, match=r"480x360 does not keep the sensor aspect ratio 1920x1200"
    ):
        _rig({"left": stream.replace(img_height=360)}, DextrahRendererCfg().default)


def test_a_mode_string_is_not_a_lens() -> None:
    source = _rig({"left": _fisheye()}, DextrahRendererCfg().default).source_cfgs["left"]
    with pytest.raises(TypeError, match="CameraSourceNodeCfg.lens: expected"):
        dataclasses.replace(source, lens="opencv_fisheye")


def test_fisheye_never_drops_calibration_for_ovrtx() -> None:
    """OVRTX renders a fixed pinhole's centred projection, dropping its K; a fisheye's K is
    its lens, so it stays."""
    source = _rig({"left": _fisheye()}, DextrahRendererCfg().ovrtx).source_cfgs["left"]
    assert source.intrinsic_matrix == calibration.BASLER_CENTER_INTRINSIC_MATRIX
    assert source.intrinsics_source_resolution == calibration.BASLER_CENTER_SOURCE_RESOLUTION


def test_a_renderer_without_a_fisheye_lens_is_refused() -> None:
    source = _rig({"left": _fisheye()}, DextrahRendererCfg().default).source_cfgs["left"]
    with pytest.raises(ValueError, match="isaac_rtx, newton_warp or ovrtx, not 'default'"):
        dataclasses.replace(source, renderer_cfg=RendererCfg())


@pytest.mark.parametrize("renderer", ["newton_warp", "ovrtx"])
def test_fixed_program_camera_receives_measured_kb4_without_padding(renderer: str) -> None:
    """Newton reads the lens from the sensor cfg; OVRTX reads it from the camera's prim,
    where Isaac Lab authors that cfg."""
    from dex_tensors.engine import Tick, build
    from isaaclab.sensors import CameraCfg

    from dextrah.nodes.scene.camera import CameraSourceNode
    from dextrah.program.bases import Info
    from tests.program.test_camera_sources import _CameraSim, _Sensor

    configured = []

    class RecordingSim(_CameraSim):
        def make_sensor(self, node: CameraSourceNode, camera_cfg: CameraCfg) -> _Sensor:
            configured.append(camera_cfg)
            return super().make_sensor(node, camera_cfg)

    stream = _fisheye()
    rig = _still({"left": stream})
    with build("fixed_fisheye", info=Info(4, "cpu")):
        nodes = _rig(rig, getattr(DextrahRendererCfg(), renderer)).make_cameras(
            _env(), tick=Tick(), articulation=None, sim_io=RecordingSim()
        )
    nodes["left"].setup_scene()
    (sensor_cfg,) = configured
    size = (stream.img_width, stream.img_height)
    assert (sensor_cfg.width, sensor_cfg.height) == size
    lens = sensor_cfg.spawn.distortion
    matrix = resize_camera_intrinsics(
        calibration.BASLER_CENTER_INTRINSIC_MATRIX,
        calibration.BASLER_CENTER_SOURCE_RESOLUTION,
        size,
    )
    assert lens.fx == matrix[0, 0]
    assert lens.cx == matrix[0, 2] + 0.5
    assert (lens.k1, lens.k2, lens.k3, lens.k4) == calibration.BASLER_CENTER_DISTORTION_COEFFICIENTS
