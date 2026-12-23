"""Tests for the foveated camera source: the lens it takes from a cell camera, its mount
jitter, its cfg and its reset / refresh against a recording sensor."""

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from dex_tensors.engine import Graph, Ref, Tick, build, external
from isaaclab.envs import DirectRLEnv

from dextrah.compat.isaaclab_cfg import RendererCfg
from dextrah.envs.dex_program_env import DexProgramEnv
from dextrah.envs.renderer_cfg import DextrahRendererCfg
from dextrah.geometry.transforms import base_to_env_pose_xyzw, quat_angle_xyzw, quat_apply_xyzw
from dextrah.nodes.scene.foveated_camera import (
    FoveatedCameraSourceNode,
    FoveatedCameraSourceNodeCfg,
    jittered_mount_poses,
    read_foveated_image,
)
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.bases import Info
from dextrah.robots.rizon_sharpa import camera_calibration as calibration
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from dextrah.sensors.camera_params import fixed_camera_params
from dextrah.sensors.foveated import fovi_camera_calibration, retina_field_radius_deg

BASLER_CENTER = fixed_camera_params(RIZON_SHARPA_CELL.cameras["basler_center"])
N, RES = 4, 8


def test_cell_fisheye_becomes_the_calibration_fovi_takes() -> None:
    model = fovi_camera_calibration(BASLER_CENTER)

    matrix = calibration.BASLER_CENTER_INTRINSIC_MATRIX
    assert model == {
        "model": "fisheye",
        # (height, width): the cell states the calibrated image as (width, height).
        "image_size": (1200, 1920),
        "intrinsics": (matrix[0][0], matrix[1][1], matrix[0][2], matrix[1][2]),
        "distortion": calibration.BASLER_CENTER_DISTORTION_COEFFICIENTS,
        # The lens sees to half its full field of view from the optical axis.
        "max_angle_deg": 95.0,
    }


def test_a_pinhole_cell_camera_is_refused() -> None:
    left = fixed_camera_params(RIZON_SHARPA_CELL.cameras["left"])

    with pytest.raises(ValueError, match="looks through an OpenCvFisheyeLens, got PinholeLens"):
        fovi_camera_calibration(left)


def test_basler_retina_spans_the_short_image_side() -> None:
    """The retina's field radius is the angle from the optical axis to the edge of the
    1200-pixel side: about 600 px over a 712 px focal length through an equidistant lens."""
    pytest.importorskip("fovi")

    radius = retina_field_radius_deg(fovi_camera_calibration(BASLER_CENTER))

    assert radius == pytest.approx(48.35, abs=0.02)


def test_jittered_mounts_stay_within_their_ranges_of_the_nominal_pose() -> None:
    torch.manual_seed(0)
    nominal_pos = torch.tensor([[1.0, 2.0, 3.0]]).repeat(4096, 1)
    nominal_quat = torch.tensor(BASLER_CENTER.quat_xyzw, dtype=torch.float32)

    position, quat_xyzw = jittered_mount_poses(nominal_pos, nominal_quat, 0.03, 2.0)

    shift = position - nominal_pos
    assert shift.abs().max() <= 0.03
    # Every axis uses its whole range, in both directions.
    assert shift.amin(dim=0).max() < -0.029 and shift.amax(dim=0).min() > 0.029
    torch.testing.assert_close(quat_xyzw.norm(dim=-1), torch.ones(4096), rtol=0.0, atol=1e-5)
    # The turn off the nominal mount is at most the three axis turns' combined angle and
    # reaches past any single axis's bound.
    angle = torch.rad2deg(quat_angle_xyzw(quat_xyzw, nominal_quat.expand(4096, 4)))
    assert angle.max() <= 2.0 * 3.0**0.5 + 1e-3
    assert angle.max() > 2.0
    # The optical axis moves, so the jitter is not a roll about it alone.
    forward = torch.tensor([0.0, 0.0, 1.0])
    axes = quat_apply_xyzw(quat_xyzw, forward.expand(4096, 3))
    nominal_axis = quat_apply_xyzw(nominal_quat, forward)
    assert torch.rad2deg(torch.acos((axes @ nominal_axis).clamp(max=1.0))).max() > 1.5


def test_zero_jitter_keeps_the_nominal_mount() -> None:
    nominal_pos = torch.tensor([[0.5, -0.2, 0.7], [1.0, 2.0, 3.0]])
    nominal_quat = torch.tensor(BASLER_CENTER.quat_xyzw, dtype=torch.float32)

    position, quat_xyzw = jittered_mount_poses(nominal_pos, nominal_quat, 0.0, 0.0)

    torch.testing.assert_close(position, nominal_pos)
    torch.testing.assert_close(quat_xyzw, nominal_quat.expand(2, 4))


class _CountingCamera:
    """A camera whose every read of its data is a render."""

    def __init__(self) -> None:
        self.renders = 0

    @property
    def data(self) -> SimpleNamespace:
        self.renders += 1
        return SimpleNamespace(output={"rgb": torch.full((2, 4, 4, 4), 7, dtype=torch.uint8)})


def test_camera_holds_its_frame_on_a_step_that_asks_for_none() -> None:
    camera = _CountingCamera()
    foveated_image = torch.zeros(2, 4, 4, 3, dtype=torch.uint8)

    # Between a chunked policy's looks a reader of the foveated image gets the last frame,
    # unrendered.
    read_foveated_image(camera, foveated_image, frame_requested=False)
    assert camera.renders == 0
    assert not foveated_image.any()

    read_foveated_image(camera, foveated_image, frame_requested=True)
    assert camera.renders == 1
    assert (foveated_image == 7).all()


def _cfg(**overrides: object) -> FoveatedCameraSourceNodeCfg:
    fields = dict(
        name="center",
        pos=BASLER_CENTER.pos,
        quat_xyzw=BASLER_CENTER.quat_xyzw,
        camera_model=fovi_camera_calibration(BASLER_CENTER),
        cmf_a_deg=3.483,
        foveated_res=RES,
        pool_enabled=False,
        pool_res_mult=2,
        clipping_range=(0.01, 60.0),
        rand_pos_range_m=0.03,
        rand_rot_range_deg=2.0,
        renderer_cfg=RendererCfg(),
    )
    return FoveatedCameraSourceNodeCfg(**{**fields, **overrides})


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"cmf_a_deg": 0.0}, "cmf_a_deg must be positive"),
        ({"foveated_res": 0}, "foveated_res must be positive"),
        ({"pool_res_mult": 0}, "pool_res_mult must be an int of at least 1"),
        (
            {"pool_enabled": True, "pool_res_mult": 1},
            "pool_res_mult must be greater than 1 when pooling",
        ),
        ({"clipping_range": (0.0, 60.0)}, "clipping_range must be 0 < near < far"),
        ({"clipping_range": (2.0, 1.0)}, "clipping_range must be 0 < near < far"),
        ({"rand_pos_range_m": -0.01}, "rand_pos_range_m must not be negative"),
        ({"rand_rot_range_deg": -1.0}, "rand_rot_range_deg must not be negative"),
    ],
)
def test_camera_cfg_refuses_invalid_values(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _cfg(**overrides)


class _Sensor:
    """The camera: the cfg it was made from, a frame whose value the test sets, and its gaze
    and pose writes, recorded."""

    def __init__(self, camera_cfg: Any) -> None:
        self.cfg = camera_cfg
        self.gazes: list[torch.Tensor] = []
        self.world_poses: list[dict[str, torch.Tensor]] = []
        self.data = SimpleNamespace(output={"rgb": torch.zeros(N, RES, RES, 4, dtype=torch.uint8)})

    def set_gaze_angles(self, gaze_angles_deg: torch.Tensor) -> None:
        self.gazes.append(gaze_angles_deg.clone())

    def set_world_poses(
        self,
        *,
        positions: torch.Tensor,
        orientations: torch.Tensor,
        env_ids: torch.Tensor,
        convention: str,
    ) -> None:
        assert convention == "ros"
        self.world_poses.append(
            dict(positions=positions, orientations=orientations, env_ids=env_ids)
        )


class _CameraSim:
    """The camera's simulator side: one recording ``_Sensor``."""

    def make_sensor(self, node: FoveatedCameraSourceNode, camera_cfg: Any) -> _Sensor:
        self.sensor = _Sensor(camera_cfg)
        return self.sensor


def _env(origins: torch.Tensor) -> SimpleNamespace:
    """The env fields the camera node reads: the RS profile's base pose, the physics backend,
    the env origins and the scene's sensor registry."""
    return SimpleNamespace(
        device="cpu",
        physics_backend=PhysicsBackend.PHYSX,
        profile=SimpleNamespace(cfg=RIZON_SHARPA_CELL.profile_cfg),
        scene=SimpleNamespace(env_origins=origins, sensors={}),
    )


def _camera(
    env: SimpleNamespace | DexProgramEnv, **overrides: object
) -> tuple[Graph, Tick, Ref, FoveatedCameraSourceNode, _Sensor]:
    """A graph of one foveated camera on a recording sensor, set up as production sets it up."""
    pytest.importorskip("isaaclab_fovi.sensors")
    sim = _CameraSim()
    cfg = _cfg(**{"renderer_cfg": DextrahRendererCfg().newton_renderer, **overrides})
    with build("foveated_camera", info=Info(N, "cpu")) as graph:
        tick = Tick()
        gaze = external("gaze_angles_deg", shape=(N, 2))
        node = cfg.make(env, refresh_on=tick.tick, gaze_angles_deg=gaze, sim_io=sim)
    gaze.set(torch.zeros(N, 2))
    node.setup_scene()
    return graph, tick, gaze, node, sim.sensor


def test_setup_registers_a_foveated_camera_at_the_mount_in_the_env_frame() -> None:
    env = _env(torch.zeros(N, 3))
    _, _, _, node, sensor = _camera(env)

    assert env.scene.sensors == {"foveated_camera_center": sensor}
    cfg = sensor.cfg
    assert cfg.prim_path == "/World/envs/env_.*/Camera_center"
    assert cfg.spawn.spawn_path == "/World/envs/env_0/Camera_center"
    assert (cfg.foveated_res, cfg.cmf_a_deg, cfg.data_types) == (RES, 3.483, ["rgb"])
    # The retina spans the lens's short side, and samples the lens cannot see are masked.
    assert (cfg.retinal_window_reference_side, cfg.retinal_window_fraction) == ("short", 1.0)
    assert cfg.mask_to_sensor_fov is True
    # One ray per sample: the pooling is off, its density as stated.
    assert (cfg.pool_enabled, cfg.pool_res_mult) == (False, 2)
    assert cfg.offset.convention == "ros"
    profile = RIZON_SHARPA_CELL.profile_cfg
    position, quat_xyzw = base_to_env_pose_xyzw(
        torch.tensor(BASLER_CENTER.pos, dtype=torch.float64),
        torch.tensor(BASLER_CENTER.quat_xyzw, dtype=torch.float64),
        torch.tensor(profile.robot_base_pos, dtype=torch.float64),
        torch.tensor(profile.robot_base_rot, dtype=torch.float64),
    )
    assert cfg.offset.pos == pytest.approx(tuple(position.tolist()))
    assert cfg.offset.rot == pytest.approx(tuple(quat_xyzw.tolist()))
    assert node.clone_groups() == [
        (["/World/envs/env_0/Camera_center"], "/World/envs/env_{}/Camera_center")
    ]


def test_a_pooled_retina_traces_the_denser_one_and_averages_each_block() -> None:
    _, _, _, _, sensor = _camera(_env(torch.zeros(N, 3)), pool_enabled=True, pool_res_mult=3)

    cfg = sensor.cfg
    assert (cfg.pool_enabled, cfg.pool_res_mult, cfg.pool_k, cfg.pool_mode) == (
        True,
        3,
        None,
        "avg",
    )
    # The foveated image keeps its side.
    assert cfg.foveated_res == RES


def test_reset_turns_every_retina_and_remounts_only_the_reset_envs() -> None:
    torch.manual_seed(0)
    origins = torch.arange(N * 3, dtype=torch.float32).reshape(N, 3) * 2.5
    graph, _, gaze, node, sensor = _camera(_env(origins))
    graph.reset(None)
    before = node.camera_transform.clone()
    # Each env's mount is its own draw, within the position range of the nominal mount at
    # that env's origin.
    nominal = origins + torch.tensor(sensor.cfg.offset.pos, dtype=torch.float32)
    shift = before[:, :3] - nominal
    assert shift.abs().max() <= 0.03 + 1e-6
    assert shift.abs().min() > 0.0 and not torch.allclose(shift[0], shift[1])

    angles = torch.tensor([[10.0, -5.0], [0.0, 0.0], [-20.0, 30.0], [1.0, 2.0]])
    gaze.set(angles)
    ids = torch.tensor([0, 2])
    graph.reset(ids)

    # The gaze is every env's, written before the mount moves. The reset envs' rests on the
    # optical axis, though this gaze input (as a deployment's plant's) still holds their
    # last command.
    rested = angles.clone()
    rested[ids] = 0.0
    torch.testing.assert_close(sensor.gazes[-1], rested)
    written = sensor.world_poses[-1]
    torch.testing.assert_close(written["env_ids"], ids)
    transform = node.camera_transform
    torch.testing.assert_close(written["positions"], transform[ids, :3])
    torch.testing.assert_close(written["orientations"], transform[ids, 3:])
    torch.testing.assert_close(transform[[1, 3]], before[[1, 3]], rtol=0.0, atol=0.0)
    assert not torch.allclose(transform[ids, :3], before[ids, :3])


def test_a_still_mount_sits_on_the_nominal_pose() -> None:
    origins = torch.arange(N * 3, dtype=torch.float32).reshape(N, 3)
    graph, _, _, node, sensor = _camera(_env(origins), rand_pos_range_m=0.0, rand_rot_range_deg=0.0)

    graph.reset(None)

    offset = sensor.cfg.offset
    torch.testing.assert_close(
        node.camera_transform[:, :3], origins + torch.tensor(offset.pos, dtype=torch.float32)
    )
    torch.testing.assert_close(
        node.camera_transform[:, 3:], torch.tensor(offset.rot, dtype=torch.float32).expand(N, 4)
    )


def test_refresh_reads_the_frame_unless_image_capture_is_off() -> None:
    graph, tick, _, node, sensor = _camera(_env(torch.zeros(N, 3)))
    graph.reset(None)
    assert not node.img_foveated_raw.any()

    sensor.data.output["rgb"].fill_(5)
    tick.step()
    # The foveated image is the frame's colour channels.
    assert node.img_foveated_raw.shape == (N, RES, RES, 3)
    assert (node.img_foveated_raw == 5).all()

    node.set_image_capture(False)
    sensor.data.output["rgb"].fill_(9)
    tick.step()
    assert (node.img_foveated_raw == 5).all()

    node.set_image_capture(True)
    tick.step()
    assert (node.img_foveated_raw == 9).all()


def test_set_gaze_writes_the_cameras_one_gaze_buffer() -> None:
    graph, _, _, node, sensor = _camera(_env(torch.zeros(N, 3)))
    graph.reset(None)
    angles = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])

    node.set_gaze(angles)

    torch.testing.assert_close(sensor.gazes[-1], angles)


def test_bind_scene_reuses_the_live_sensor() -> None:
    env = _env(torch.zeros(N, 3))
    _, _, _, node, sensor = _camera(env)
    live = _Sensor(sensor.cfg)
    env.scene.sensors["foveated_camera_center"] = live

    node.bind_scene()

    assert node.sensor is live


def test_adopt_seeds_a_still_mount_and_refuses_a_jittered_one() -> None:
    origins = torch.arange(N * 3, dtype=torch.float32).reshape(N, 3)
    _, _, _, still, sensor = _camera(_env(origins), rand_pos_range_m=0.0, rand_rot_range_deg=0.0)

    still.adopt()

    # No reset ran: the transform is the nominal mount's, and no pose was written.
    offset = sensor.cfg.offset
    torch.testing.assert_close(
        still.camera_transform[:, :3], origins + torch.tensor(offset.pos, dtype=torch.float32)
    )
    torch.testing.assert_close(
        still.camera_transform[:, 3:], torch.tensor(offset.rot, dtype=torch.float32).expand(N, 4)
    )
    assert not sensor.world_poses

    _, _, _, jittered, _ = _camera(_env(origins))
    with pytest.raises(RuntimeError, match="jittered camera are not read back"):
        jittered.adopt()


def test_env_holds_the_foveated_image_on_the_controls_no_decision_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under decision-step observations the env renders the foveated image only on a control whose
    state the policy reads, as it does for every other camera."""
    monkeypatch.setattr("dextrah.envs.dex_program_env.wp.synchronize", lambda: None)
    env = object.__new__(DexProgramEnv)
    env._is_closed = True
    env.cfg = SimpleNamespace(policy_observations_at_decision_steps=True)
    env.extras = {}
    fields = _env(torch.zeros(N, 3))
    env.scene, env.profile, env.physics_backend = (
        fields.scene,
        fields.profile,
        fields.physics_backend,
    )
    graph, tick, _, node, sensor = _camera(env)

    def observations() -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, torch.Tensor]]:
        return {"policy": {"foveated_image": node.img_foveated_raw}}, {}

    env.program = graph.program(apply_action=tick.step, get_observations=observations)
    env.program.setup()
    env._configure_observation_cadence()
    env.render_enabled = True
    frame = 0

    def control_step(
        driver: DexProgramEnv, action: torch.Tensor
    ) -> dict[str, dict[str, torch.Tensor]]:
        nonlocal frame
        frame += 1
        sensor.data.output["rgb"].fill_(frame)
        tick.step()
        return {"policy": {"foveated_image": node.img_foveated_raw.clone()}}

    monkeypatch.setattr(DirectRLEnv, "step", control_step)
    seen = []
    for looks in (True, False, False, True):
        env.request_policy_observation(looks)
        seen.append(int(env.step(torch.zeros(N, 1))["policy"]["foveated_image"].max()))

    # The second and third controls keep the first control's frame.
    assert seen == [1, 1, 1, 4]
