"""Tests for the gaze nodes: the action split, the software gaze's step rule and the
teacher's labels."""

from types import SimpleNamespace

import pytest
import torch
from dex_tensors.engine import build, external

from dextrah.nodes.gaze import (
    GazeActionSplitNodeCfg,
    GazeTeacherNodeCfg,
    SoftwareGazeNode,
    SoftwareGazeNodeCfg,
    gaze_toward,
)
from dextrah.program.bases import Info
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from dextrah.sensors.camera_params import fixed_camera_params
from dextrah.sensors.foveated import fovi_camera_calibration

STEP_SIZE, GAZE_LIMIT, STEP_DT, FIELD_RADIUS_DEG = 0.1, 1.0, 1 / 60, 48.35
CAMERA_MODEL = fovi_camera_calibration(
    fixed_camera_params(RIZON_SHARPA_CELL.cameras["basler_center"])
)


def _gaze(num_envs: int) -> tuple[object, object, SoftwareGazeNode]:
    with build("gaze", info=Info(num_envs, "cpu")) as graph:
        action = external("gaze_action", shape=(num_envs, 2))
        node = SoftwareGazeNodeCfg(
            step_size=STEP_SIZE,
            gaze_limit=GAZE_LIMIT,
            step_dt=STEP_DT,
            field_radius_deg=FIELD_RADIUS_DEG,
        ).make(gaze_action=action)
    return graph, action, node


def test_action_split_gives_the_robot_the_leading_part_and_the_gaze_the_rest() -> None:
    with build("split", info=Info(3, "cpu")) as graph:
        action = external("policy_actions", shape=(3, 31))
        split = GazeActionSplitNodeCfg(robot_action_dim=29).make(action=action)
    values = torch.arange(3 * 31, dtype=torch.float32).view(3, 31)
    action.set(values)
    graph.reset()

    torch.testing.assert_close(split.robot_action, values[:, :29])
    torch.testing.assert_close(split.gaze_action, values[:, 29:])


def test_software_gaze_steps_as_the_isaaclab_fovi_gaze_action_does() -> None:
    """The node's steps equal the upstream gaze action's kernel on the same actions, including
    actions beyond [-1, 1] and gazes pushed past the limit."""
    wp = pytest.importorskip("warp")
    gaze_step_kernel = pytest.importorskip("isaaclab_fovi.mdp.gaze").gaze_step_kernel
    num_envs, steps = 64, 40
    graph, action, node = _gaze(num_envs)
    graph.reset()
    wp.init()
    state = wp.zeros(num_envs, dtype=wp.vec4f, device="cpu")
    angles = wp.zeros(num_envs, dtype=wp.vec2f, device="cpu")
    generator = torch.Generator().manual_seed(0)
    for _ in range(steps):
        actions = 3.0 * torch.rand(num_envs, 2, generator=generator) - 1.0
        action.set(actions)
        node.step()
        wp.launch(
            gaze_step_kernel,
            dim=num_envs,
            inputs=[
                wp.from_torch(actions.contiguous(), dtype=wp.vec2f),
                state,
                angles,
                STEP_SIZE,
                GAZE_LIMIT,
                STEP_DT,
                FIELD_RADIUS_DEG,
            ],
            device="cpu",
        )
        torch.testing.assert_close(node.gaze_state, wp.to_torch(state), rtol=0.0, atol=2e-5)
        torch.testing.assert_close(node.gaze_angles_deg, wp.to_torch(angles), rtol=0.0, atol=1e-3)
    # The biased actions drive every gaze to the limit.
    assert node.gaze.norm(dim=-1).max() == pytest.approx(GAZE_LIMIT, abs=1e-5)


def test_software_gaze_clamps_the_action_and_stays_inside_the_limit() -> None:
    graph, action, node = _gaze(2)
    graph.reset()
    action.set(torch.tensor([[5.0, 0.0], [0.6, -0.8]]))

    node.step()
    # An action beyond 1 moves the gaze one step and no further.
    torch.testing.assert_close(node.gaze, torch.tensor([[0.1, 0.0], [0.06, -0.08]]))
    torch.testing.assert_close(node.gaze_angles_deg, node.gaze * FIELD_RADIUS_DEG)
    torch.testing.assert_close(node.gaze_state, torch.cat((node.gaze, node.gaze_velocity), dim=-1))

    for _ in range(30):
        node.step()
    # The gaze stops on the circle of radius gaze_limit, along the direction it moved in.
    torch.testing.assert_close(
        node.gaze, torch.tensor([[1.0, 0.0], [0.6, -0.8]]), atol=1e-5, rtol=0.0
    )
    torch.testing.assert_close(node.gaze_velocity, torch.zeros(2, 2), atol=1e-3, rtol=0.0)


def test_reset_recentres_only_the_reset_envs() -> None:
    graph, action, node = _gaze(3)
    graph.reset()
    action.set(torch.tensor([[1.0, 0.0], [0.0, -1.0], [0.5, 0.5]]))
    node.step()
    node.step()

    graph.reset(torch.tensor([1]))

    torch.testing.assert_close(node.gaze, torch.tensor([[0.2, 0.0], [0.0, 0.0], [0.1, 0.1]]))
    torch.testing.assert_close(node.gaze_velocity[1], torch.zeros(2))
    assert node.gaze_velocity[0, 0] == pytest.approx(STEP_SIZE / STEP_DT, rel=1e-5)


def _direction(gaze: torch.Tensor) -> torch.Tensor:
    """The optical-frame direction a gaze (tilt, pan) [field radii] looks along, as
    ``isaaclab_fovi`` defines it."""
    tilt, pan = torch.deg2rad(gaze * FIELD_RADIUS_DEG).unbind(dim=-1)
    return torch.stack(
        (-torch.cos(tilt) * torch.sin(pan), -torch.sin(tilt), torch.cos(tilt) * torch.cos(pan)),
        dim=-1,
    )


def test_gaze_toward_inverts_the_isaaclab_fovi_gaze_direction() -> None:
    gaze = torch.tensor([[0.0, 0.0], [0.6, 0.0], [0.0, -0.8], [-0.5, 0.7], [1.2, 1.1]])

    recovered = gaze_toward(2.5 * _direction(gaze), FIELD_RADIUS_DEG)

    torch.testing.assert_close(recovered, gaze, rtol=0.0, atol=1e-5)
    # Up in the image is -y of the optical frame and left is -x.
    up_left = gaze_toward(torch.tensor([[-0.2, -0.3, 1.0]]), FIELD_RADIUS_DEG)
    assert up_left[0, 0] > 0.0 and up_left[0, 1] > 0.0


def test_teacher_labels_step_the_gaze_onto_the_target() -> None:
    """One env per case, the camera at (1, 2, 3) turned a quarter turn about its optical
    axis's world image, so the labels depend on the camera's pose."""
    pytest.importorskip("fovi")
    # World +y is the camera's +x (right), world -x its +y (down), world +z its +z.
    quarter_turn = torch.tensor([0.0, 0.0, 0.70710678, 0.70710678])
    position = torch.tensor([1.0, 2.0, 3.0])
    looks = torch.tensor(
        [
            [0.05, -0.03],  # a small step away: the label is the step over step_size
            [0.3, -0.2],  # already looked at: no step
            [0.9, 0.0],  # far above: the label saturates
            [0.0, 1.5],  # seen by the lens but beyond the gaze limit
            [0.0, 2.2],  # 106 degrees off axis: beyond the lens
            [0.99, 0.0],  # within the gaze limit but above the image's top edge
            [0.8, 0.8],  # seen, each coordinate within the limit, the gaze's radius beyond it
        ]
    )
    num_envs = len(looks)
    gazes = torch.zeros(num_envs, 2)
    gazes[1] = looks[1]
    in_camera = 0.8 * _direction(looks)
    in_world = torch.stack((-in_camera[:, 1], in_camera[:, 0], in_camera[:, 2]), dim=-1)
    with build("teacher", info=Info(num_envs, "cpu")) as graph:
        target_pos = external("target_pos", shape=(num_envs, 3))
        camera_transform = external("camera_transform", shape=(num_envs, 7))
        gaze_angles_deg = external("gaze_angles_deg", shape=(num_envs, 2))
        node = GazeTeacherNodeCfg(
            camera_model=CAMERA_MODEL,
            field_radius_deg=FIELD_RADIUS_DEG,
            step_size=STEP_SIZE,
            gaze_limit=GAZE_LIMIT,
        ).make(
            SimpleNamespace(),
            target_pos=target_pos,
            camera_transform=camera_transform,
            gaze_angles_deg=gaze_angles_deg,
        )
    target_pos.set(position + in_world)
    camera_transform.set(torch.cat((position, quarter_turn)).repeat(num_envs, 1))
    gaze_angles_deg.set(gazes * FIELD_RADIUS_DEG)
    graph.reset()

    expected = torch.zeros(num_envs, 2)
    expected[0] = torch.tensor([0.5, -0.3])
    expected[2] = torch.tensor([1.0, 0.0])
    torch.testing.assert_close(node.gaze_teacher_action, expected, rtol=0.0, atol=1e-4)
    torch.testing.assert_close(
        node.gaze_teacher_valid, torch.tensor([[1.0], [1.0], [1.0], [0.0], [0.0], [0.0], [0.0]])
    )


def test_gaze_cfgs_refuse_non_positive_values() -> None:
    with pytest.raises(ValueError, match="gaze_limit must be positive"):
        SoftwareGazeNodeCfg(step_size=0.1, gaze_limit=0.0, step_dt=1 / 60, field_radius_deg=48.0)
    with pytest.raises(ValueError, match="step_size must be positive"):
        GazeTeacherNodeCfg(
            camera_model=CAMERA_MODEL, field_radius_deg=48.0, step_size=0.0, gaze_limit=1.0
        )
    with pytest.raises(TypeError, match="camera_model"):
        GazeTeacherNodeCfg(
            camera_model={"model": "fisheye"}, field_radius_deg=48.0, step_size=0.1, gaze_limit=1.0
        )
