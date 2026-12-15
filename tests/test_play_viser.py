import math
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from dex_tensors.network_transport import (
    NetworkTensorBuffer,
    ZeroMQPubSender,
    ZeroMQTransport,
    serialize_tensor,
)

from dextrah.deployment.play_viser import (
    _consume_policy_frame,
    _consume_truth_frame,
    _policy_frame_spec,
)
from dextrah.deployment.tactile_image import tactile_maps_to_rgb
from dextrah.deployment.viser_scene import (
    RobotViserScene,
    _validate_viser_profile_name,
    policy_camera_poses_from_collision_specs,
    tactile_camera_panel_orientation,
    tactile_camera_panel_position,
    tactile_scene_maps_to_rgb,
)
from dextrah.deployment.viser_streams import (
    TRUTH_FRAME,
    PublishRateGate,
    collision_sphere_colors,
    collision_sphere_opacities,
    pack_collision_debug_frame,
    pack_policy_viser_frame,
    policy_stereo_to_rgb,
    select_fabric_world_environment,
    select_policy_stereo_environment,
    unpack_collision_debug_frame,
)
from dextrah.envs.rizon_sharpa.lift.program_env_cfg import (
    DextrahRizonSharpaLiftDistillProgramEnvCfg,
)
from dextrah.nodes.camera_rig import resolve_camera_rig
from dextrah.robots.base import RobotProfile
from dextrah.robots.kuka_allegro.camera_calibration import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    LEFT_CAMERA_TF,
    RIGHT_CAMERA_TF,
    policy_camera_pose_xyzw,
    vertical_fov_and_aspect,
)
from dextrah.robots.kuka_allegro.profile import KUKA_ALLEGRO_PROFILE_CFG
from tests.ports import OTHER_LOOPBACK, free_ports


@pytest.mark.parametrize("malformed", [False, True], ids=["collision-frame", "old-wire"])
def test_viser_main_reads_binary_collision_wire_and_closes_transport(
    monkeypatch: pytest.MonkeyPatch, malformed: bool
) -> None:
    from dex_tensors import network_transport

    from dextrah.deployment import artifacts, play_viser

    policy_port, collision_port = free_ports(2)
    frame = torch.tensor([[0, 0, 1, 2, 3, 0.04, -0.1, 0.2, 0, 0]], dtype=torch.float32)
    payload = b"PK\x03\x04" if malformed else serialize_tensor(frame, 1.0)
    transport = ZeroMQTransport()
    publisher = ZeroMQPubSender("127.0.0.1", collision_port, transport.context)
    receivers: list[ZeroMQTransport] = []

    class CollisionReceived(Exception):
        pass

    class Scene:
        def close(self) -> None:
            pass

        def update_collision_components(
            self,
            positions: torch.Tensor,
            radii: torch.Tensor,
            distances: torch.Tensor,
            engage_depth: float,
            overrides: dict[str, torch.Tensor],
        ) -> None:
            torch.testing.assert_close(positions, torch.tensor([[1.0, 2.0, 3.0]]))
            torch.testing.assert_close(radii, torch.tensor([0.04]))
            torch.testing.assert_close(distances, torch.tensor([-0.1]))
            assert engage_depth == pytest.approx(0.2)
            assert overrides == {}
            raise CollisionReceived

    def make_transport() -> ZeroMQTransport:
        receiver_transport = ZeroMQTransport()
        receivers.append(receiver_transport)
        return receiver_transport

    deadline = time.monotonic() + 5.0

    def publish_collision(buffer: NetworkTensorBuffer, scene: Scene) -> None:
        assert time.monotonic() < deadline, "collision frame never reached Viser"
        publisher.send(payload)

    monkeypatch.setattr(network_transport, "ZeroMQTransport", make_transport)
    monkeypatch.setattr(artifacts, "bind_deployment_trees", lambda *args, **kwargs: None)
    monkeypatch.setattr(play_viser, "RobotViserScene", lambda **kwargs: Scene())
    monkeypatch.setattr(
        play_viser,
        "_load_plan_scene",
        lambda *args: (
            SimpleNamespace(num_joints=23),
            None,
            {},
            (),
            {},
            "none",
            (4, 4),
            None,
            (),
        ),
    )
    monkeypatch.setattr(play_viser, "_consume_policy_frame", publish_collision)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "play_viser",
            "--plan",
            "plan.json",
            "--cell",
            "kuka_allegro",
            "--task",
            "task",
            "--env_hydra_args",
            "args.txt",
            "--robot_host",
            "127.0.0.1",
            "--policy_port",
            str(policy_port),
            "--collision_port",
            str(collision_port),
        ],
    )
    try:
        publisher.open()
        if malformed:
            with pytest.raises(ValueError, match="Unknown message marker"):
                play_viser.main()
        else:
            with pytest.raises(CollisionReceived):
                play_viser.main()
        assert receivers and all(item.context.closed for item in receivers)
    finally:
        publisher.close()
        transport.close()


def test_viser_dials_the_truth_stream_on_the_robot_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """The sim plant binds its truth stream on the run's bind_address, which the launch hands
    Viser as ``--robot_host``."""
    from dex_tensors import network_transport

    from dextrah.deployment import artifacts, play_viser

    class TruthDialled(Exception):
        pass

    def make_buffer(**kwargs: object) -> SimpleNamespace:
        if kwargs["tensor_name"] == TRUTH_FRAME:
            assert (kwargs["host"], kwargs["port"], kwargs["bind"]) == (OTHER_LOOPBACK, 5591, False)
            raise TruthDialled
        return SimpleNamespace()

    monkeypatch.setattr(network_transport, "NetworkTensorBuffer", make_buffer)
    monkeypatch.setattr(network_transport, "ZeroMQTransport", lambda: SimpleNamespace(context=None))
    monkeypatch.setattr(artifacts, "bind_deployment_trees", lambda *args, **kwargs: None)
    monkeypatch.setattr(play_viser, "RobotViserScene", lambda **kwargs: SimpleNamespace())
    monkeypatch.setattr(
        play_viser,
        "_load_plan_scene",
        lambda *args: (SimpleNamespace(num_joints=23), None, {}, (), {}, "none", (4, 4), None, ()),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "play_viser",
            "--plan",
            "plan.json",
            "--cell",
            "kuka_allegro",
            "--task",
            "task",
            "--env_hydra_args",
            "args.txt",
            "--robot_host",
            OTHER_LOOPBACK,
            "--truth_port",
            "5591",
        ],
    )
    with pytest.raises(TruthDialled):
        play_viser.main()


@pytest.mark.parametrize("profile_name", ("kuka_allegro", "rizon4s_sharpa"))
def test_viser_scene_accepts_supported_robot_profiles(profile_name: str) -> None:
    _validate_viser_profile_name(profile_name)


def test_viser_scene_rejects_unknown_robot_profiles() -> None:
    with pytest.raises(ValueError, match="unsupported profile"):
        _validate_viser_profile_name("unknown_robot")


def test_tactile_panel_is_above_right_camera_image_plane() -> None:
    position = tactile_camera_panel_position(panel_height=0.12, camera_vertical_fov=0.5)

    assert position[0] == 0.0
    assert position[1] < -0.06
    assert position[2] == pytest.approx(0.17)


def test_tactile_camera_panel_has_no_pose_rotation() -> None:
    w, x, y, z = tactile_camera_panel_orientation()
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )

    np.testing.assert_allclose(rotation @ (1.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    np.testing.assert_allclose(rotation @ (0.0, 1.0, 0.0), (0.0, 1.0, 0.0))
    np.testing.assert_allclose(rotation @ (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))


def test_tactile_scene_image_reverses_fingers_without_mirroring_pixels() -> None:
    tactile = np.stack(
        (
            np.full((2, 2), 32, dtype=np.uint8),
            np.full((2, 2), 224, dtype=np.uint8),
        )
    )

    scene_image = tactile_scene_maps_to_rgb(
        tactile,
        finger_names=("left", "right"),
        contact_force_magnitudes=(1.0, 2.0),
    )
    expected = tactile_maps_to_rgb(
        tactile[::-1],
        finger_names=("right", "left"),
        contact_force_magnitudes=(2.0, 1.0),
        scale=2,
    )

    np.testing.assert_array_equal(scene_image, expected)


def test_tactile_scene_image_renders_without_contact_forces() -> None:
    tactile = np.zeros((2, 2, 2), dtype=np.uint8)

    scene_image = tactile_scene_maps_to_rgb(
        tactile,
        finger_names=("left", "right"),
        contact_force_magnitudes=None,
    )

    assert scene_image.dtype == np.uint8


class _PolicyFrameBuffer:
    def __init__(self, frame: dict[str, torch.Tensor] | None) -> None:
        self.frame = frame
        self.release_count = 0

    def consumer_acquire(
        self, timeout: float
    ) -> tuple[int | None, dict[str, torch.Tensor] | None, float | None]:
        assert timeout == 0.0
        if self.frame is None:
            return None, None, None
        return 0, self.frame, 1.0

    def consumer_release(self) -> None:
        self.release_count += 1


class _PolicyFrameScene:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.update: dict[str, torch.Tensor | None] | None = None

    def update_deployment_policy_frame(
        self,
        *,
        robot_q: torch.Tensor,
        policy_stereo: torch.Tensor,
        prediction: torch.Tensor | None,
        tactile: torch.Tensor | None,
    ) -> None:
        self.update = {
            "robot_q": robot_q,
            "policy_stereo": policy_stereo,
            "prediction": prediction,
            "tactile": tactile,
        }
        if self.error is not None:
            raise self.error


def _policy_frame(policy_active: bool = True) -> dict[str, torch.Tensor]:
    return {
        "robot_q": torch.arange(23, dtype=torch.float32).reshape(1, 23),
        "policy_stereo": torch.zeros(2, 3, 2, 2),
        "prediction": torch.tensor([[0.1, 0.2, 0.3]]),
        "iteration": torch.tensor([42]),
        "policy_active": torch.tensor([policy_active]),
        "tactile": torch.zeros(1, 5, 2, 2, dtype=torch.uint8),
    }


def test_policy_frame_consumer_releases_after_success() -> None:
    frame = _policy_frame()
    buffer = _PolicyFrameBuffer(frame)
    scene = _PolicyFrameScene()

    result = _consume_policy_frame(buffer, scene)

    assert result == (42, True)
    assert buffer.release_count == 1
    assert scene.update is not None
    assert scene.update["prediction"] is frame["prediction"]
    assert scene.update["tactile"] is frame["tactile"]


def test_policy_frame_consumer_accepts_vision_only_frame() -> None:
    frame = _policy_frame()
    del frame["tactile"]
    buffer = _PolicyFrameBuffer(frame)
    scene = _PolicyFrameScene()

    iteration, policy_active = _consume_policy_frame(buffer, scene)

    assert iteration == 42
    assert policy_active
    assert scene.update is not None
    assert scene.update["tactile"] is None
    assert buffer.release_count == 1


def test_policy_frame_consumer_accepts_prediction_free_frame() -> None:
    # A policy without an object-position head publishes no prediction field.
    frame = _policy_frame()
    del frame["prediction"]
    buffer = _PolicyFrameBuffer(frame)
    scene = _PolicyFrameScene()

    iteration, policy_active = _consume_policy_frame(buffer, scene)

    assert (iteration, policy_active) == (42, True)
    assert scene.update is not None
    assert scene.update["prediction"] is None
    assert buffer.release_count == 1


def test_policy_frame_receive_schema_lists_only_what_every_policy_publishes() -> None:
    # The transport returns a zero tensor for every schema entry whether or not
    # it arrived, so a ``prediction`` entry would show a policy without an
    # object-position head predicting at the origin.
    spec = _policy_frame_spec(num_joints=23, image_shape=(2, 2), tactile_shape=None)
    assert set(spec) == {"robot_q", "policy_stereo", "iteration", "policy_active"}
    assert spec["robot_q"] == ((1, 23), torch.float32)
    assert spec["policy_stereo"] == ((2, 3, 2, 2), torch.float32)
    tactile = _policy_frame_spec(num_joints=23, image_shape=(2, 2), tactile_shape=(1, 5, 2, 2))
    assert tactile["tactile"] == ((1, 5, 2, 2), torch.uint8)


def test_policy_frame_buffer_receives_the_prediction_of_a_policy_with_an_object_head() -> None:
    # The robot declares ``prediction`` only for a policy with an object-position
    # head; the observer cannot know which, so it receives what its schema leaves out.
    receive_spec = _policy_frame_spec(num_joints=23, image_shape=(2, 2), tactile_shape=None)
    send_spec = {**receive_spec, "prediction": ((1, 3), torch.float32)}
    (port,) = free_ports(1)
    producer = _policy_frame_buffer(send_spec, port, is_producer=True)
    consumer = _policy_frame_buffer(receive_spec, port, is_producer=False)
    frame = _policy_frame()
    del frame["tactile"]
    scene = _PolicyFrameScene()
    try:
        deadline = time.monotonic() + 10.0
        while scene.update is None and time.monotonic() < deadline:
            producer.publish(frame, time.time())
            time.sleep(0.02)
            _consume_policy_frame(consumer, scene)
    finally:
        producer.close()
        consumer.close()

    assert scene.update is not None, "the policy frame never reached the observer"
    torch.testing.assert_close(scene.update["prediction"], frame["prediction"])


def _policy_frame_buffer(
    spec: dict[str, tuple[tuple[int, ...], torch.dtype]], port: int, *, is_producer: bool
) -> NetworkTensorBuffer:
    return NetworkTensorBuffer(
        "viser_policy_frame",
        (1,),
        torch.float32,
        is_producer=is_producer,
        bind=is_producer,
        host="127.0.0.1",
        port=port,
        is_dict=True,
        dict_spec=spec,
    )


def test_policy_frame_consumer_releases_after_scene_error() -> None:
    buffer = _PolicyFrameBuffer(_policy_frame())
    scene = _PolicyFrameScene(ValueError("bad frame"))

    with pytest.raises(ValueError, match="bad frame"):
        _consume_policy_frame(buffer, scene)

    assert buffer.release_count == 1


def test_policy_frame_consumer_does_not_release_empty_acquisition() -> None:
    buffer = _PolicyFrameBuffer(None)

    assert _consume_policy_frame(buffer, _PolicyFrameScene()) is None
    assert buffer.release_count == 0


class _TruthScene:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.updates: list[tuple[torch.Tensor, torch.Tensor]] = []

    def update_truth(self, position: torch.Tensor, rotation_xyzw: torch.Tensor) -> None:
        self.updates.append((position, rotation_xyzw))
        if self.error is not None:
            raise self.error


def test_truth_frame_consumer_draws_the_pose_and_releases() -> None:
    frame = {
        "position": torch.tensor([[0.1, -0.2, 0.3]]),
        "rotation_xyzw": torch.tensor([[0.0, 0.0, 0.6, 0.8]]),
    }
    buffer = _PolicyFrameBuffer(frame)
    scene = _TruthScene()

    assert _consume_truth_frame(buffer, scene)

    assert scene.updates == [(frame["position"], frame["rotation_xyzw"])]
    assert buffer.release_count == 1


def test_truth_frame_consumer_releases_after_scene_error() -> None:
    buffer = _PolicyFrameBuffer({"position": torch.zeros(1, 3), "rotation_xyzw": torch.zeros(1, 4)})

    with pytest.raises(ValueError, match="bad pose"):
        _consume_truth_frame(buffer, _TruthScene(ValueError("bad pose")))

    assert buffer.release_count == 1


def test_truth_frame_consumer_does_not_release_empty_acquisition() -> None:
    buffer = _PolicyFrameBuffer(None)
    scene = _TruthScene()

    assert not _consume_truth_frame(buffer, scene)
    assert scene.updates == []
    assert buffer.release_count == 0


def _ka_scene(*, num_envs: int, object_truth: bool) -> RobotViserScene:
    # The real scene loads the robot's URDF, which needs the '.[viser]' extra.
    pytest.importorskip("yourdfpy")
    # Viser moves to the next free port when this one is taken.
    (port,) = free_ports(1)
    return RobotViserScene(
        profile=RobotProfile(KUKA_ALLEGRO_PROFILE_CFG),
        world={},
        policy_camera_poses={},
        camera_flip_side="none",
        num_envs=num_envs,
        host="127.0.0.1",
        port=port,
        image_shape=None,
        tactile_shape=None,
        tactile_finger_names=None,
        object_truth=object_truth,
    )


def test_truth_frame_is_hidden_until_its_first_pose_then_draws_the_selected_env() -> None:
    scene = _ka_scene(num_envs=2, object_truth=True)
    try:
        root = scene.server.scene.get_handle_by_name("/object_truth")
        pose = scene.server.scene.get_handle_by_name("/object_truth/pose")
        assert not root.visible

        scene.update_truth(
            torch.tensor([[0.1, -0.2, 0.3], [0.4, 0.5, 0.6]]),
            torch.tensor([[0.0, 0.0, 0.6, 0.8], [1.0, 0.0, 0.0, 0.0]]),
        )

        assert root.visible
        np.testing.assert_allclose(pose.position, (0.1, -0.2, 0.3), rtol=0, atol=1e-7)
        np.testing.assert_allclose(pose.wxyz, (0.8, 0.0, 0.0, 0.6), rtol=0, atol=1e-7)
        with pytest.raises(ValueError, match="object position must have batch size 2"):
            scene.update_truth(torch.zeros(1, 3), torch.zeros(1, 4))
    finally:
        scene.close()


def test_scene_without_truth_refuses_a_truth_pose() -> None:
    scene = _ka_scene(num_envs=1, object_truth=False)
    try:
        assert scene.server.scene.get_handle_by_name("/object_truth") is None
        with pytest.raises(RuntimeError, match="Object truth was not enabled"):
            scene.update_truth(torch.zeros(1, 3), torch.tensor([[0.0, 0.0, 0.0, 1.0]]))
    finally:
        scene.close()


def test_kuka_stereo_calibration_is_rigid() -> None:
    left = np.asarray(LEFT_CAMERA_TF, dtype=np.float64).reshape(4, 4)
    right = np.asarray(RIGHT_CAMERA_TF, dtype=np.float64).reshape(4, 4)

    for transform in (left, right):
        rot = transform[:3, :3]
        np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=2.0e-7)
        assert np.linalg.det(rot) == pytest.approx(1.0)
    assert not np.allclose(left[:3, 3], right[:3, 3])


def test_kuka_camera_fov_matches_policy_aspect() -> None:
    fov, aspect = vertical_fov_and_aspect()

    assert aspect == pytest.approx(IMAGE_WIDTH / IMAGE_HEIGHT)
    assert 0.0 < fov < math.pi


def test_policy_camera_poses_track_the_postprocessed_right_image() -> None:
    from scipy.spatial.transform import Rotation as R

    left_physical = (0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0)
    right_physical = (0.4, 0.5, 0.6, 0.5, 0.5, 0.5, 0.5)
    specs = {
        "camera_left": {
            "nominal_transform": left_physical,
        },
        "camera_right": {
            "nominal_transform": right_physical,
        },
    }
    rotate_180_about_optical_axis = np.diag((-1.0, -1.0, 1.0))

    poses = policy_camera_poses_from_collision_specs(specs, "right")

    np.testing.assert_allclose(poses["left"], left_physical)
    np.testing.assert_allclose(poses["right"][:3], right_physical[:3])
    physical_rot = R.from_quat(right_physical[3:]).as_matrix()
    policy_rot = R.from_quat(poses["right"][3:]).as_matrix()
    np.testing.assert_allclose(policy_rot, physical_rot @ rotate_180_about_optical_axis, atol=1e-7)


def test_nominal_poses_use_the_same_policy_frame_correction_as_live_updates() -> None:
    physical = (0.4, 0.5, 0.6, 0.5, 0.5, 0.5, 0.5)
    specs = {
        "camera_right": {
            "nominal_transform": physical,
        },
    }

    nominal = policy_camera_poses_from_collision_specs(specs, "right")["right"]
    live = policy_camera_pose_xyzw(physical, rotate_180=True)

    np.testing.assert_allclose(nominal[:3], live[:3])
    assert abs(float(np.dot(nominal[3:], live[3:]))) == pytest.approx(1.0)


def test_policy_camera_poses_skip_inactive_cameras() -> None:
    left_physical = (0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0)
    specs = {
        "camera_left": {
            "nominal_transform": left_physical,
        },
    }

    poses = policy_camera_poses_from_collision_specs(specs, "none")

    assert set(poses) == {"left"}
    np.testing.assert_allclose(poses["left"], left_physical)


def test_policy_camera_poses_keep_unrendered_mounts_out_of_the_frustums() -> None:
    left_physical = (0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0)
    specs = {
        "camera_left": {"nominal_transform": left_physical},
        "camera_mount_basler_center": {
            "nominal_transform": (0.4, 0.5, 0.6, 0.0, 0.0, 0.0, 1.0),
        },
    }

    poses = policy_camera_poses_from_collision_specs(specs, "none")

    assert set(poses) == {"left"}
    np.testing.assert_allclose(poses["left"], left_physical)


def test_a_stereo_rig_with_an_unrendered_mount_keeps_both_eye_poses() -> None:
    """The stereo student may name the fixed basler_center as a mount: its box stays a Fabric
    obstacle while the observer's frustums come from the two rendered eyes."""
    cfg = DextrahRizonSharpaLiftDistillProgramEnvCfg()
    boxes = resolve_camera_rig(
        cfg.profile_cfg.name,
        cfg.cameras,
        fabric_camera_mounts=("basler_center",),
        renderer_cfg=None,
    ).collision_specs

    poses = policy_camera_poses_from_collision_specs(boxes, "none")

    assert "camera_mount_basler_center" in boxes
    assert set(poses) == {"left", "right"}


def test_policy_camera_poses_reject_a_mount_prefix_without_a_camera() -> None:
    specs = {"camera_mount_": {"nominal_transform": (0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0)}}

    with pytest.raises(ValueError, match="camera_mount_"):
        policy_camera_poses_from_collision_specs(specs, "none")


def test_policy_camera_poses_reject_unknown_object_names() -> None:
    specs = {
        "camera_center": {
            "nominal_transform": (0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0),
        },
    }

    with pytest.raises(ValueError, match="camera_center"):
        policy_camera_poses_from_collision_specs(specs, "none")


def test_collision_frame_round_trip_includes_dynamic_obstacles() -> None:
    state = {
        "sphere_positions": torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]),
        "sphere_radii": torch.tensor([0.1, 0.2]),
        "signed_distances": torch.tensor([[0.4, -0.1]]),
        "engage_depth": 0.15,
        "obstacle_transforms": {
            "camera_right": torch.tensor([[7.0, 8.0, 9.0, 0.0, 0.0, 0.0, 1.0]]),
            "camera_left": torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0]]),
        },
    }

    frame = pack_collision_debug_frame(state)
    positions, radii, distances, engage_depth, obstacles = unpack_collision_debug_frame(
        frame, ("camera_left", "camera_right")
    )

    torch.testing.assert_close(positions, state["sphere_positions"].reshape(-1, 3))
    torch.testing.assert_close(radii, state["sphere_radii"])
    torch.testing.assert_close(distances, state["signed_distances"].reshape(-1))
    assert engage_depth == pytest.approx(0.15)
    torch.testing.assert_close(
        obstacles["camera_left"], state["obstacle_transforms"]["camera_left"]
    )
    torch.testing.assert_close(
        obstacles["camera_right"], state["obstacle_transforms"]["camera_right"]
    )


def test_collision_colors_match_isaaclab_thresholds() -> None:
    colors = collision_sphere_colors(torch.tensor([0.3, 0.1, 0.0, -0.1]), 0.1)

    assert colors.tolist() == [
        [26, 230, 51],
        [255, 191, 13],
        [255, 13, 13],
        [255, 13, 13],
    ]
    torch.testing.assert_close(
        collision_sphere_opacities(torch.tensor([0.3, 0.1, 0.0, -0.1]), 0.1),
        torch.tensor([0.16, 0.22, 0.30, 0.30]),
    )


def test_policy_stereo_conversion_preserves_eye_order_and_pixels() -> None:
    stereo = torch.zeros((2, 3, 2, 3), dtype=torch.float32)
    stereo[0, 0, 0, 0] = 1.0
    stereo[1, 2, 1, 2] = 128.0 / 255.0

    left, right = policy_stereo_to_rgb(stereo)

    assert left.shape == (2, 3, 3)
    assert left[0, 0].tolist() == [255, 0, 0]
    assert right[1, 2].tolist() == [0, 0, 128]


def test_policy_viser_frame_keeps_policy_modalities_atomic() -> None:
    proprio = torch.arange(76, dtype=torch.float32).reshape(1, 76)
    stereo = torch.rand(2, 3, IMAGE_HEIGHT, IMAGE_WIDTH)
    prediction = torch.tensor([[0.1, 0.2, 0.3]])

    frame = pack_policy_viser_frame(
        proprio,
        stereo,
        prediction,
        None,
        num_joints=23,
        iteration=42,
        policy_active=True,
    )

    assert set(frame) == {
        "robot_q",
        "policy_stereo",
        "prediction",
        "iteration",
        "policy_active",
    }
    torch.testing.assert_close(frame["robot_q"], proprio[:, :23])
    assert frame["policy_stereo"] is stereo
    assert frame["prediction"] is prediction
    assert frame["iteration"].tolist() == [42]
    assert frame["policy_active"].tolist() == [True]


def test_policy_viser_frame_omits_prediction_for_a_policy_without_one() -> None:
    frame = pack_policy_viser_frame(
        torch.zeros(1, 76),
        torch.zeros(2, 3, IMAGE_HEIGHT, IMAGE_WIDTH),
        None,
        None,
        num_joints=23,
        iteration=3,
        policy_active=True,
    )

    assert "prediction" not in frame
    assert set(frame) == {"robot_q", "policy_stereo", "iteration", "policy_active"}


def test_policy_viser_frame_keeps_tactile_atomic_with_vision() -> None:
    proprio = torch.zeros(1, 76)
    stereo = torch.zeros(2, 3, IMAGE_HEIGHT, IMAGE_WIDTH)
    prediction = torch.zeros(1, 3)
    tactile = torch.arange(20, dtype=torch.uint8).reshape(1, 5, 2, 2)

    frame = pack_policy_viser_frame(
        proprio,
        stereo,
        prediction,
        tactile,
        num_joints=23,
        iteration=7,
        policy_active=True,
    )

    assert frame["tactile"] is tactile


def test_policy_viser_frame_rejects_incompatible_batches() -> None:
    with pytest.raises(ValueError, match="prediction batch"):
        pack_policy_viser_frame(
            torch.zeros(1, 76),
            torch.zeros(2, 3, IMAGE_HEIGHT, IMAGE_WIDTH),
            torch.zeros(2, 3),
            None,
            num_joints=23,
            iteration=1,
            policy_active=False,
        )


def test_policy_stereo_environment_selection_keeps_both_eyes_atomic() -> None:
    stereo = torch.arange(3 * 2 * 3 * 2 * 2).reshape(3, 2, 3, 2, 2)

    selected = select_policy_stereo_environment(stereo, environment_index=1)

    torch.testing.assert_close(selected, stereo[1])


def test_fabric_world_environment_selection_keeps_one_table() -> None:
    world = {
        "left_wall": {"env_index": "all", "type": "box"},
        "table_0": {"env_index": 0, "type": "box", "transform": "zero"},
        "table_1": {"env_index": 1, "type": "box", "transform": "one"},
        "table_2": {"env_index": 2, "type": "box", "transform": "two"},
    }

    selected = select_fabric_world_environment(world, 3, 2)

    assert list(selected) == ["left_wall", "table_0"]
    assert selected["left_wall"]["env_index"] == "all"
    assert selected["table_0"]["env_index"] == 0
    assert selected["table_0"]["transform"] == "two"


def test_publish_rate_gate_is_deterministic() -> None:
    gate = PublishRateGate(10.0)

    assert gate.ready(0.0)
    assert not gate.ready(0.05)
    assert gate.ready(0.1)
    assert not gate.ready(0.19)
    assert gate.ready(0.2)
