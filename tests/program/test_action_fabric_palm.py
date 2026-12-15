"""Palm-pose feedback per action mode.

Cspace uses measured palm position and the Fabric control frame's Euler ZYX
orientation, checked against Fabric's get_palm_pose at the same joints. Pose-PCA
uses measured position and commanded orientation. Tests distinguish the control
frame from the palm FK body's fixed URDF rotation and run Warp kernels on CPU.
"""

from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch
from dex_tensors.engine import Program

import dextrah.envs.kuka_allegro.lift.gym_setup  # noqa: F401  (gym registration)
from dextrah.geometry.transforms import quat_xyzw_to_euler_zyx
from dextrah.nodes.kinematics import PalmPoseFromFKNode, PalmPoseNode
from dextrah.program.deploy import NO_DEPLOY
from dextrah.robots.base import create_action_layout
from dextrah.robots.kuka_allegro.cell import KUKA_ALLEGRO_CELL
from dextrah.tasks import lift
from dextrah.tasks.action_fabric import ActionFabric
from tests.program.conftest import fake_env_for

CSPACE_ID = "Dextrah-KukaAllegro-Cspace-Lift-Program"
POSE_IDS = (
    "Dextrah-KukaAllegro-Pose-Lift-Program",
    "Dextrah-KukaAllegro-Pose-Lift-Distill-Program",
)
N = 4


def _build(task_id: str) -> tuple[SimpleNamespace, Program]:
    env = fake_env_for(gym.spec(task_id).kwargs["env_cfg_entry_point"](), num_envs=N)
    return env, env.cfg.build_program(env)


def _build_pose_mode(
    monkeypatch: pytest.MonkeyPatch, task_id: str
) -> tuple[SimpleNamespace, Program]:
    """The pose_pca lift ``task_id`` rebuilt with its profile in ``pose`` mode, the cell's PCA
    basis withheld from the action chain."""

    def action_fabric(**kwargs: object) -> ActionFabric:
        return ActionFabric(**{**kwargs, "hand_pca_eigenvectors": None, "hand_pca_offset": None})

    monkeypatch.setattr(lift, "ActionFabric", action_fabric)
    cfg = gym.spec(task_id).kwargs["env_cfg_entry_point"]()
    cfg.profile_cfg = cfg.profile_cfg.replace(action_mode="pose")
    env = fake_env_for(cfg, num_envs=N)
    return env, cfg.build_program(env)


def _pin(program: Program, key: str, value: torch.Tensor) -> None:
    program.graph.pin(program.graph.ref(key), value)


def _seed(env: SimpleNamespace, program: Program) -> None:
    """The inputs the palm pose reaches: a measured joint state off any symmetry, the fabric
    state the cspace mapping integrates from, the curriculum at level 0 and a policy action."""
    gen = torch.Generator().manual_seed(3)
    home = torch.tensor(list(env.profile.cfg.home_position), dtype=torch.float32)
    q = home.unsqueeze(0) + 0.2 * torch.randn(N, home.numel(), generator=gen)
    _pin(program, "articulation.joint_pos", q)
    _pin(program, "fabric.fabric_q", q + 0.1)
    _pin(program, "adr_stepper.adr_level", torch.tensor(0.0))
    for name in ("adr", "static", "noise_params"):
        program.graph.nodes[name].reset()
    action_dim = create_action_layout(env.profile).total_dim
    _pin(program, "policy_actions", torch.linspace(-1, 1, N * action_dim).reshape(N, action_dim))


def _palm_index(env: SimpleNamespace) -> int:
    """The cell's palm body in the profile's primary FK list — never index 0 by assumption."""
    primary = env.profile.cfg.arm_configs[0].fk_body_names["primary"]
    return primary.index(KUKA_ALLEGRO_CELL.hands["primary"].palm_body)


def test_cspace_palm_pose_is_the_fabric_palm_pose() -> None:
    """At one measured q the cspace palm pose equals the fabric's own palm pose: the palm
    position (the control frame's origin is the palm body's) ++ the control frame's
    orientation as Euler ZYX — not the palm FK body's rotation, a fixed URDF offset away,
    and not the relative joint target's slots 3..5. The oracle is
    a bare GlobalFabric on the task's fabric config (the program's own is a CPU-boundary
    stub); collisions off and no capture, the palm pose being a kinematic query."""
    from fabrics_sim.fabrics.global_fabric import GlobalFabric
    from fabrics_sim.taskmaps.robot_frame_origins_taskmap import RobotKinematics

    env, program = _build(CSPACE_ID)
    assert program.deployment_plan is NO_DEPLOY  # the change reaches no deployed plan today
    _seed(env, program)
    nodes = program.graph.nodes
    assert isinstance(nodes["palm_pose"], PalmPoseFromFKNode)
    q = nodes["noise_q"].out
    palm_pose = nodes["palm_pose"].palm_pose
    fabric_cfg = nodes["fabric"].cfg
    fabric = GlobalFabric(
        fabric_cfg.robot_config + ".yaml",
        N,
        "cpu",
        fabric_cfg.dt,
        graph_capturable=False,
        include_collisions=False,
    )
    expected = fabric.get_palm_pose(q, "euler_zyx")
    assert palm_pose.shape == (N, 6)
    assert torch.isfinite(palm_pose).all()
    assert torch.allclose(palm_pose, expected, atol=1e-5)
    # the palm FK body's rotation is a fixed URDF offset away from the control frame's
    kinematics, joint_indices = env.profile.get_kinematics(N, "cpu")
    assert joint_indices is None  # Kuka-Allegro's model joint order is its profile's
    link_transforms, _ = RobotKinematics.apply(q, kinematics)
    palm_body = kinematics.get_link_index(KUKA_ALLEGRO_CELL.hands["primary"].palm_body)
    palm_body_quat = link_transforms[:, palm_body, 3:7].clone()
    assert not torch.allclose(palm_pose[:, 3:6], quat_xyzw_to_euler_zyx(palm_body_quat), atol=1e-2)
    # the orientation slots are not the relative joint target's slots 3..5
    assert not torch.allclose(
        palm_pose[:, 3:6], nodes["action_mapping"].arm_target[:, 3:6], atol=1e-2
    )


def _assert_commanded_orientation(env: SimpleNamespace, program: Program) -> None:
    """The palm pose is the measured FK palm position ++ the commanded palm orientation."""
    _seed(env, program)
    nodes = program.graph.nodes
    assert isinstance(nodes["palm_pose"], PalmPoseNode)
    palm = _palm_index(env)
    expected = torch.cat(
        [
            nodes["fk_palm"].arm_0_pos.view(N, -1, 3)[:, palm],
            nodes["action_mapping"].arm_target[:, 3:6],
        ],
        dim=-1,
    )
    assert torch.equal(nodes["palm_pose"].palm_pose, expected)


@pytest.mark.parametrize("task_id", POSE_IDS)
def test_pose_pca_palm_pose_keeps_the_commanded_orientation(task_id: str) -> None:
    _assert_commanded_orientation(*_build(task_id))


@pytest.mark.parametrize("task_id", POSE_IDS)
def test_pose_palm_pose_keeps_the_commanded_orientation(
    monkeypatch: pytest.MonkeyPatch, task_id: str
) -> None:
    env, program = _build_pose_mode(monkeypatch, task_id)
    assert env.profile.cfg.action_mode == "pose"
    _assert_commanded_orientation(env, program)
