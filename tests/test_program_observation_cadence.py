"""Selective program reads keep control state fresh while student work is held."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from dex_tensors.engine import Node, NodeCfg, OutTensor, Ref, Tick, build, external
from isaaclab.envs import DirectRLEnv

from dextrah.envs.dex_program_env import DexProgramEnv
from dextrah.nodes.delay import CameraDelayNodeCfg, delayed
from dextrah.nodes.scene.articulation import ArticulationSourceNode
from dextrah.nodes.scene.camera import CameraSourceNode, CameraSourceNodeCfg
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.bases import Info
from dextrah.sensors.camera import PinholeLens
from dextrah.tasks.observations.images import ImagePreprocNodeCfg


class Sensor:
    def __init__(self) -> None:
        self.reads = 0
        self.value = 1

    @property
    def data(self) -> SimpleNamespace:
        self.reads += 1
        return SimpleNamespace(
            output={
                "rgb": torch.full((2, 2, 2, 4), self.value, dtype=torch.uint8),
                "depth": torch.full((2, 2, 2, 1), float(self.value)),
            }
        )

    def set_world_poses(
        self,
        positions: torch.Tensor,
        orientations: torch.Tensor,
        env_ids: torch.Tensor,
        convention: str,
    ) -> None:
        pass

    def set_local_poses(
        self,
        positions: torch.Tensor,
        orientations: torch.Tensor,
        env_ids: torch.Tensor,
        convention: str,
    ) -> None:
        pass


class CountedFeature(Node):
    def __init__(self, cfg: NodeCfg, *, value: Ref) -> None:
        self.value = value
        self.out = OutTensor()
        self.calls = 0

    def compute(self) -> None:
        self.calls += 1
        self.out = self.value + 1


@dataclass(kw_only=True)
class CountedFeatureCfg(NodeCfg):
    class_type = CountedFeature


class Mount(ArticulationSourceNode):
    def __init__(self, cfg: NodeCfg, env: SimpleNamespace) -> None:
        self.sensor_robot = SimpleNamespace(
            body_names=["mount"],
            data=SimpleNamespace(
                body_link_pose_w=torch.tensor([[[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]]).repeat(
                    2, 1, 1
                )
            ),
        )

    @property
    def robot(self) -> SimpleNamespace:
        return self.sensor_robot

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        pass

    def refresh(self) -> None:
        pass


@dataclass(kw_only=True)
class MountCfg(NodeCfg):
    class_type = Mount


def camera_env() -> SimpleNamespace:
    return SimpleNamespace(
        physics_backend=PhysicsBackend.PHYSX,
        profile=SimpleNamespace(
            cfg=SimpleNamespace(robot_base_pos=(0.0, 0.0, 0.0), robot_base_rot=(0.0, 0.0, 0.0, 1.0))
        ),
        scene=SimpleNamespace(env_origins=torch.zeros(2, 3), sensors={}),
    )


def make_camera(
    env: SimpleNamespace | DexProgramEnv, tick: Tick, *, mounted: bool
) -> tuple[CameraSourceNode, Sensor, torch.Tensor | None]:
    fields: dict[str, Any] = dict(
        data_types=("rgb",),
        img_width=2,
        img_height=2,
        focal_length_mm=10.0,
        horizontal_aperture_mm=10.0,
        depth_clip_far=5.0,
        mask_depth_threshold=1.9,
        renderer_cfg=None,
        rand_rot_range_deg=0.0,
        rand_pos_range_m=0.0,
        mount_jitter="parent_euler",
        intrinsic_matrix=None,
        intrinsics_source_resolution=None,
        lens=PinholeLens(),
        flip="none",
    )
    sensor = Sensor()
    if mounted:
        articulation = MountCfg().make(env, name="articulation")
        body_pose = articulation.robot.data.body_link_pose_w
        camera = CameraSourceNodeCfg(
            **fields,
            name="wrist",
            parent_link="mount",
            pos=(0.5, 0.0, 0.0),
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        ).make(env, parent=articulation, refresh_on=tick.tick, name="camera")
    else:
        body_pose = None
        camera = CameraSourceNodeCfg(
            **fields,
            name="left",
            parent_link=None,
            pos=(1.0, 0.0, 0.0),
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        ).make(env, parent=None, refresh_on=tick.tick, name="camera")
    env.scene.sensors[f"tiled_camera_{camera.cfg.name}"] = sensor
    return camera, sensor, body_pose


@pytest.mark.parametrize("mounted", [False, True])
def test_camera_geometry_refreshes_without_capturing_held_frames(mounted: bool) -> None:
    env = camera_env()
    with build("camera_cadence", info=Info(2, "cpu")) as graph:
        tick = Tick()
        camera, sensor, body_pose = make_camera(env, tick, mounted=mounted)
    camera.bind_scene()
    graph.reset()
    side = "wrist" if mounted else "left"
    tick.step()
    initial = getattr(camera, f"img_{side}_raw").clone()
    reads = sensor.reads
    sensor.value = 3
    if body_pose is not None:
        body_pose[:, :, 0] = 4.0
    camera.set_image_capture(False)
    tick.step()
    pose = getattr(camera, f"camera_{side}_transform")
    assert sensor.reads == reads
    torch.testing.assert_close(pose[:, 0], torch.full((2,), 4.5 if mounted else 1.0))
    torch.testing.assert_close(getattr(camera, f"img_{side}_raw"), initial)
    camera.set_image_capture(True)
    tick.step()
    assert getattr(camera, f"img_{side}_raw").eq(3).all()
    assert sensor.reads == reads + 2


def test_camera_reset_pose_is_mount_local_and_independent_of_arm_motion() -> None:
    env = camera_env()
    with build("camera_reset_pose", info=Info(2, "cpu")) as graph:
        tick = Tick()
        camera, _, body_pose = make_camera(env, tick, mounted=True)
    camera.bind_scene()
    graph.reset()
    tick.step()
    first = camera.reset_pose()
    torch.testing.assert_close(first[:, 0], torch.full((2,), 0.5))
    assert body_pose is not None
    body_pose[:, :, 0] = 4.0
    tick.step()
    torch.testing.assert_close(camera.camera_wrist_transform[:, 0], torch.full((2,), 4.5))
    torch.testing.assert_close(camera.reset_pose(), first)
    camera.cfg.rand_pos_range_m = 0.1
    graph.reset(torch.arange(2))
    second = camera.reset_pose()
    assert not torch.equal(second[:, :3], first[:, :3])
    assert torch.all((second[:, :3] - first[:, :3]).abs() <= 0.1)
    second.zero_()
    assert not torch.equal(camera.reset_pose(), second)


def make_observation_env(
    *,
    packed_teacher: bool = False,
    delay_steps: int = 0,
) -> tuple[DexProgramEnv, SimpleNamespace]:
    env = object.__new__(DexProgramEnv)
    env._is_closed = True
    env.cfg = SimpleNamespace(policy_observations_at_decision_steps=True)
    env.extras = {}
    camera_setup = camera_env()
    env.scene = camera_setup.scene
    env.profile = camera_setup.profile
    env.physics_backend = camera_setup.physics_backend
    with build("observation_cadence", info=Info(2, "cpu")) as graph:
        tick = Tick()
        value = external("value", shape=(2, 1))
        student = CountedFeatureCfg().make(value=value, name="student")
        teacher = CountedFeatureCfg().make(value=value, name="teacher")
        critic = CountedFeatureCfg().make(value=value, name="critic")
        label = CountedFeatureCfg().make(value=value, name="label")
        camera, sensor, _ = make_camera(env, tick, mounted=False)
        frames = {"img_left_raw": camera.img_left_raw, "mask_left": camera.mask_left}
        delay = None
        if delay_steps:
            delay, frames = delayed(
                CameraDelayNodeCfg(
                    channels=tuple(frames),
                    delay_steps=(delay_steps, delay_steps),
                    delay_fraction=(0.0, 0.0),
                    lane_fractions=((0.0, 0.0),),
                    channel_lanes=(0, 0),
                    capacity=delay_steps,
                ),
                env,
                "camera",
                frames,
            )
        image = ImagePreprocNodeCfg(flip="none", frame_height=2).make(
            image=frames["img_left_raw"], name="preproc"
        )
    camera.bind_scene()

    def observations() -> tuple[
        dict[str, dict[str, torch.Tensor] | torch.Tensor], dict[str, torch.Tensor]
    ]:
        return {
            "policy": {"student_state": student.out, "img_left": image.out},
            "critic": {"critic_state": critic.out},
            "teacher": teacher.out if packed_teacher else {"teacher_state": teacher.out},
        }, {"label": label.out, "mask_left": camera.mask_left}

    env.program = graph.program(apply_action=tick.step, get_observations=observations)
    value.set(torch.zeros(2, 1))
    if delay is not None:
        graph.reset()
        tick.step()
        delay.step()
        graph.reset()
    env.program.setup(entries=() if delay is not None else None)
    env._configure_observation_cadence()
    env.refresh_policy_observations = True
    env.refresh_camera_observations = True
    return env, SimpleNamespace(
        tick=tick,
        value=value,
        student=student,
        teacher=teacher,
        critic=critic,
        label=label,
        camera=camera,
        sensor=sensor,
        delay=delay,
    )


@pytest.mark.parametrize("reset", [False, True])
def test_camera_delay_keeps_control_history_while_student_waits(
    monkeypatch: pytest.MonkeyPatch,
    reset: bool,
) -> None:
    monkeypatch.setattr("dextrah.envs.dex_program_env.wp.synchronize", lambda: None)
    env, nodes = make_observation_env(delay_steps=2)
    env.render_enabled = True
    env.request_camera_observation(False)
    env._get_observations()
    calls = nodes.student.calls
    renders = []
    step = 0

    def control_step(
        driver: DexProgramEnv,
        action: torch.Tensor,
    ) -> dict[str, dict[str, torch.Tensor] | torch.Tensor]:
        nonlocal step
        nodes.delay.step()
        step += 1
        nodes.tick.step()
        nodes.value.set(torch.full((2, 1), float(step)))
        if driver.render_enabled:
            renders.append(step)
            nodes.sensor.value = step + 1
        if reset and step == 3:
            driver.program.reset(torch.tensor([0]))
        return driver._get_observations()

    monkeypatch.setattr(DirectRLEnv, "step", control_step)
    for _ in range(3):
        env.request_policy_observation(False)
        env.step(torch.zeros(2, 1))
        assert nodes.student.calls == calls
    env.request_policy_observation(True)
    obs = env.step(torch.zeros(2, 1))
    expected = torch.tensor([4 if reset else 3, 3], dtype=torch.float32) / 255
    torch.testing.assert_close(
        obs["policy"]["img_left"],
        expected[:, None, None, None].expand(2, 3, 2, 2),
    )
    assert renders == [1, 2, 3, 4]
    assert nodes.student.calls == calls + 1


@pytest.mark.parametrize("packed_teacher", [False, True])
def test_selective_teacher_and_aux_reads_leave_student_images_held(
    packed_teacher: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("dextrah.envs.dex_program_env.wp.synchronize", lambda: None)
    env, nodes = make_observation_env(packed_teacher=packed_teacher)
    first = env._get_observations()
    old_image = first["policy"]["img_left"].clone()
    image_address = first["policy"]["img_left"].data_ptr()
    calls, reads = nodes.student.calls, nodes.sensor.reads
    nodes.value.set(torch.full((2, 1), 6.0))
    nodes.sensor.value = 3
    nodes.tick.step()
    env.refresh_policy_observations = False
    env.refresh_camera_observations = False
    nodes.camera.set_image_capture(False)
    teacher_key = "teacher" if packed_teacher else "teacher_state"
    env.request_observation_keys((teacher_key,), camera=False)
    current = env._get_observations()
    assert nodes.student.calls == calls and nodes.sensor.reads == reads
    assert current is first
    assert current["policy"]["img_left"].data_ptr() == image_address
    torch.testing.assert_close(current["policy"]["img_left"], old_image)
    teacher = current["teacher"] if packed_teacher else current["teacher"][teacher_key]
    assert teacher.eq(7).all()
    assert current["critic"]["critic_state"].eq(7).all()
    assert env.extras["aux_info"]["label"].eq(7).all()
    env.refresh_policy_observations = True
    env.refresh_camera_observations = True
    nodes.camera.set_image_capture(True)
    nodes.tick.step()
    refreshed = env._get_observations()
    assert refreshed["policy"]["student_state"].eq(7).all()
    torch.testing.assert_close(refreshed["policy"]["img_left"], torch.full((2, 3, 2, 2), 3 / 255))


@pytest.mark.parametrize("reset_ids", [[0], [0, 1]])
def test_step_defers_reset_renders_until_next_image_request(
    monkeypatch: pytest.MonkeyPatch,
    reset_ids: list[int],
) -> None:
    monkeypatch.setattr("dextrah.envs.dex_program_env.wp.synchronize", lambda: None)
    env, nodes = make_observation_env()
    env.cfg.num_rerenders_on_reset = 2
    env.render_enabled = True
    env.has_rtx_sensors = True
    env._policy_observation_requested = True
    env._camera_observation_requested = False
    env._in_control_step = False
    renders: list[int] = []
    forwards: list[int] = []
    env.sim = SimpleNamespace(
        is_rendering=True, render=lambda: renders.append(1), forward=lambda: forwards.append(1)
    )
    env._get_observations()
    initial_calls, initial_reads = nodes.student.calls, nodes.sensor.reads
    reset = True

    def control_step(
        driver: DexProgramEnv, action: torch.Tensor
    ) -> dict[str, dict[str, torch.Tensor] | torch.Tensor]:
        nodes.value.set(torch.ones(2, 1))
        nodes.tick.step()
        if reset:
            driver._reset_idx(torch.tensor(reset_ids))
            # DirectRLEnv only rerenders resets when rendering is enabled.
            if driver.render_enabled:
                for _ in range(driver.cfg.num_rerenders_on_reset):
                    driver.sim.render()
        return driver._get_observations()

    monkeypatch.setattr(DirectRLEnv, "step", control_step)
    monkeypatch.setattr(DirectRLEnv, "_reset_idx", lambda self, ids: None)
    env.request_policy_observation(False)
    env.request_observation_keys(("teacher_state",), camera=False)
    obs = env.step(torch.zeros(2, 1))
    assert obs["critic"]["critic_state"].eq(2).all()
    assert obs["teacher"]["teacher_state"].eq(2).all()
    assert env.extras["aux_info"]["label"].eq(2).all()
    assert not renders and len(forwards) == 1
    assert env.render_enabled and not env._in_control_step
    assert nodes.student.calls == initial_calls and nodes.sensor.reads == initial_reads
    reset = False
    env.request_policy_observation(False)
    env.request_observation_keys(("teacher_state",), camera=False)
    env.step(torch.zeros(2, 1))
    assert not renders
    env.request_policy_observation(True)
    env.step(torch.zeros(2, 1))
    assert len(renders) == 2
    assert nodes.student.calls > initial_calls and nodes.sensor.reads > initial_reads
    env.step(torch.zeros(2, 1))
    assert len(renders) == 2


@pytest.mark.parametrize("rerenders", [0, 2])
def test_explicit_reset_returns_a_fresh_camera_frame(
    monkeypatch: pytest.MonkeyPatch,
    rerenders: int,
) -> None:
    monkeypatch.setattr("dextrah.envs.dex_program_env.wp.synchronize", lambda: None)
    monkeypatch.setattr(DirectRLEnv, "_reset_idx", lambda self, ids: None)
    env, nodes = make_observation_env()
    env.cfg.num_rerenders_on_reset = rerenders
    env.render_enabled = True
    env.has_rtx_sensors = True
    env._in_control_step = False
    renders = []

    def render() -> None:
        renders.append(1)
        nodes.sensor.value = 2

    env.sim = SimpleNamespace(
        is_rendering=True,
        render=render,
        forward=lambda: None,
    )
    initial = env._get_observations()["policy"]["img_left"].clone()
    env.refresh_policy_observations = False
    env.refresh_camera_observations = False
    nodes.camera.set_image_capture(False)

    env._reset_idx(torch.arange(2))
    # DirectRLEnv.reset forwards the scene, then runs configured rerenders
    # before requesting observations; zero configured rerenders do nothing.
    env.sim.forward()
    for _ in range(rerenders):
        env.sim.render()
    obs = env._get_observations()

    torch.testing.assert_close(initial, torch.full_like(initial, 1 / 255))
    torch.testing.assert_close(obs["policy"]["img_left"], torch.full_like(initial, 2 / 255))
    assert len(renders) == (1 if rerenders == 0 else rerenders)
