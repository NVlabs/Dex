"""Registered KA lift tasks: observation order, rewards and table-aware terminations on CPU."""

from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch
from dex_tensors.engine import DeployBuild, InertNode, Program, TensorRef

import dextrah.envs.kuka_allegro.lift.gym_setup  # noqa: F401
from dextrah.compat.isaaclab_presets import resolve_presets
from dextrah.envs.kuka_allegro.lift import program_env_cfg as lift_env_cfg
from dextrah.envs.kuka_allegro.lift.obs_layouts import (
    KA_LIFT_STUDENT,
    KA_LIFT_TEACHER,
)
from dextrah.envs.program_env_cfg import program_physics_backend
from dextrah.robots.base import RobotProfile, create_action_layout
from dextrah.tasks.nodes.actions import LastActionsNode

TASK_IDS = (
    "Dextrah-KukaAllegro-Cspace-Lift-Program",
    "Dextrah-KukaAllegro-Pose-Lift-Program",
    "Dextrah-KukaAllegro-Pose-Lift-Distill-Program",
)
N = 4
POLICY_CHANNELS = (
    "joint_pos_noisy",
    "arm_0_fk_pos_noisy",
    "object_state_noisy",
    "object_goal",
    "hand2object",
    "last_actions",
    "fabric_q",
    "nominal_delta_noisy",
)
CRITIC_CHANNELS = (
    "proprio",
    "measured_joint_torque",
    "object_state",
    "object_goal",
    "hand2object",
    "last_actions",
    "fabric_q",
    "nominal_delta",
)
STUDENT_CHANNELS = (
    "img_left",
    "img_right",
    "joint_pos_noisy",
    "arm_0_fk_pos_noisy",
    "object_goal",
    "last_actions",
    "fabric_q",
    "nominal_delta_noisy",
)
STUDENT_CRITIC_CHANNELS = (
    "proprio",
    "measured_joint_torque",
    "object_state",
    "object_goal",
    "5pt_hand2object",
    "last_actions",
    "fabric_q",
    "proprio_nominal_delta",
)
SURVIVING_NODES = {
    "Tick",
    "adr_stepper",
    "adr",
    "static",
    "noise_params",
    "episode",
    "ground",
    "lighting",
    "articulation",
    "obj",
    "table",
    "constants",
    "noise_q",
    "noise_qd",
    "object_state",
    "noise_op",
    "noise_orot",
    "fk_clean",
    "fk_noisy",
    "fk_palm",
    "fk_nominal",
    "proprio_clean",
    "nominal_delta_noisy",
    "nominal_delta_clean",
    "task_obs_noisy",
    "task_obs_clean",
    "object_goal_distance",
    "hand2obj_dist",
    "hand2object_obs",
    "wrench",
    "out_of_bounds",
    "in_success",
    "dwell",
    "success_metric",
    "success_trunc",
    "terminations",
    "object_to_goal_reward",
    "lift_reward",
    "hand_to_object_reward",
    "finger_curl_penalty",
    "reward_agg",
    "true_objective",
    "action_mapping",
    "last_actions",
    "fabric",
    "palm_pose",
    "fabric_targets",
}


@pytest.fixture(params=TASK_IDS)
def built_lift(request: pytest.FixtureRequest) -> tuple[SimpleNamespace, Program]:
    cfg = gym.spec(request.param).kwargs["env_cfg_entry_point"]()
    cfg.scene.num_envs = N
    cfg.sim.device = "cpu"
    cfg.renderer_cfg = cfg.renderer_cfg.default
    cfg = resolve_presets(cfg)
    profile = RobotProfile(cfg.profile_cfg)
    profile.load_urdf()
    env = SimpleNamespace(
        cfg=cfg,
        profile=profile,
        num_envs=N,
        device="cpu",
        physics_backend=program_physics_backend(cfg),
        episode_length_buf=torch.zeros(N, dtype=torch.long),
        max_episode_length=600,
    )
    return env, cfg.build_program(env)


def _pin(program: Program, name: str, value: torch.Tensor) -> None:
    program.graph.pin(program.graph.ref(name), value)


def _seed_task_inputs(env: SimpleNamespace, program: Program) -> None:
    """Replace simulator inputs; observation/reward/termination nodes run normally."""
    q = torch.arange(N * 23, dtype=torch.float32).reshape(N, 23) / 100
    object_pos = torch.tensor(
        [
            [-0.5, 0.0, 0.75],
            [-0.5, 0.0, 0.5],
            [-0.9, 0.0, 0.75],
            [-0.5, 0.0, 0.75],
        ]
    )
    for name, value in {
        "articulation.joint_pos": q,
        "articulation.joint_vel": q + 0.25,
        "articulation.measured_joint_torque": q + 0.5,
        "articulation.env_origins": torch.zeros(N, 3),
        "obj.object_root_pos": object_pos,
        "obj.object_root_quat": torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(N, 4).clone(),
        "obj.object_root_vel": torch.arange(N * 6, dtype=torch.float32).reshape(N, 6) / 10,
        "obj.object_mass": torch.ones(N, 1),
        "fabric.fabric_q": q + 1,
        "fabric.fabric_qd": q + 2,
        "fabric.fabric_qdd": q + 3,
        "adr_stepper.adr_level": torch.tensor(0.0),
        "last_actions.last_actions": torch.linspace(
            -1, 1, N * create_action_layout(env.profile).total_dim
        ).reshape(N, -1),
    }.items():
        _pin(program, name, value)
    program.graph.nodes["adr"].reset()
    program.graph.nodes["static"].reset()
    program.graph.nodes["noise_params"].reset()
    program.graph.nodes["episode"].reset()
    program.graph.nodes["dwell"].reset()
    program.graph.nodes["success_metric"].reset()
    if env.cfg.objects.use_mesh:
        _pin(program, "hand2obj_dist.dists", torch.full((N, 5), 0.2))
    if bool(env.cfg.cameras):
        for side, camera in env.cfg.cameras.items():
            height, width = camera.img_height, camera.img_width
            _pin(
                program,
                f"{side}_camera.img_{side}_raw",
                torch.arange(N * height * width * 3).reshape(N, height, width, 3).to(torch.uint8),
            )
            _pin(program, f"{side}_camera.mask_{side}", torch.zeros(N, 1, height, width))


def test_registered_node_sets(built_lift: tuple[SimpleNamespace, Program]) -> None:
    env, program = built_lift
    expected = set(SURVIVING_NODES)
    if bool(env.cfg.cameras):
        expected |= {
            "left_camera",
            "right_camera",
            "left_image_preproc",
            "right_image_preproc",
            "visual_randomization",
        }
    assert set(program.graph.nodes) == expected


def test_all_roles_are_ordered_dict_channels(built_lift: tuple[SimpleNamespace, Program]) -> None:
    env, program = built_lift
    obs = program.observation_refs()
    expected = {"policy": POLICY_CHANNELS, "critic": CRITIC_CHANNELS}
    if bool(env.cfg.cameras):
        expected = {
            "policy": STUDENT_CHANNELS,
            "critic": STUDENT_CRITIC_CHANNELS,
            "teacher": POLICY_CHANNELS,
        }
    assert tuple(obs) == tuple(expected)
    channel_refs = {}
    for role, names in expected.items():
        assert isinstance(obs[role], dict), role
        assert tuple(obs[role]) == names
        for name, ref in obs[role].items():
            assert isinstance(ref, TensorRef)
            binding = (ref.node, ref.attr)
            if name in channel_refs:
                assert channel_refs[name] == binding, name
            channel_refs[name] = binding


@pytest.mark.parametrize("violation", ["missing_role", "packed_role", "order", "conflicting_ref"])
def test_role_layout_rejects_contract_drift(
    built_lift: tuple[SimpleNamespace, Program],
    violation: str,
) -> None:
    env, program = built_lift
    obs = program.observation_refs()
    layout = KA_LIFT_STUDENT if bool(env.cfg.cameras) else KA_LIFT_TEACHER
    if violation == "missing_role":
        del obs["critic"]
        message = "observation roles differ"
    elif violation == "packed_role":
        obs["critic"] = obs["critic"]["proprio"]
        message = "emits one tensor .* whose channels its producer does not declare"
    elif violation == "order":
        obs["critic"] = dict(reversed(obs["critic"].items()))
        message = "layout.*declares"
    else:
        obs["critic"]["object_goal"] = obs["critic"]["proprio"]
        message = "channel 'object_goal'.*but"
    with pytest.raises(ValueError, match=message):
        layout.check(obs)


def test_channels_pack_at_the_layout_offsets(built_lift: tuple[SimpleNamespace, Program]) -> None:
    env, program = built_lift
    _seed_task_inputs(env, program)
    obs, _ = program.get_observations()
    teacher = obs["teacher"] if "teacher" in obs else obs["policy"]
    assert isinstance(teacher, dict)
    action_dim = create_action_layout(env.profile).total_dim
    critic_layout = KA_LIFT_STUDENT if "teacher" in obs else KA_LIFT_TEACHER
    for channels, layout in (
        (teacher, KA_LIFT_TEACHER.roles["policy"]),
        (obs["critic"], critic_layout.roles["critic"]),
    ):
        packed = torch.cat([channels[name] for name in layout.names], dim=-1)
        offset = 0
        for name, value in channels.items():
            width = value.shape[-1]
            assert torch.equal(value, packed[:, offset : offset + width])
            assert layout.offsets(action_dim=action_dim)[name] == (offset, offset + width)
            offset += width
        assert packed.shape == (N, offset)
        assert layout.width(action_dim=action_dim) == offset


def test_deployment_membership_survives_cfg_entrypoint(
    built_lift: tuple[SimpleNamespace, Program],
) -> None:
    """A deploy host's ``cfg.deploy_build`` builds that process's members, the rest inert."""
    env, _ = built_lift
    env.cfg.deploy_build = DeployBuild("policy", {"last_actions"})
    rebuilt = env.cfg.build_program(env)
    assert rebuilt.graph.is_deploy_build
    assert isinstance(rebuilt.graph.nodes["last_actions"], LastActionsNode)
    assert isinstance(rebuilt.graph.nodes["articulation"], InertNode)


def test_primitive_reset_frame_is_explicit(built_lift: tuple[SimpleNamespace, Program]) -> None:
    env, _ = built_lift
    env.cfg.objects.use_mesh = False
    env.cfg.spawn.x_center = -0.37
    env.cfg.spawn.y_center = 0.23
    env.cfg.spawn.height_above_table = 0.17
    env.cfg.spawn.left_right_offset = 0.05
    program = env.cfg.build_program(env)
    object_cfg = program.graph.nodes["obj"].cfg
    assert (
        object_cfg.x_center,
        object_cfg.y_center,
        object_cfg.left_right_offset,
        object_cfg.height_above_table,
        object_cfg.spawn_z,
    ) == (-0.37, 0.23, 0.05, 0.17, 0.4)


@pytest.mark.parametrize("outside_position", [(-1.1, 0.0, 0.75), (-0.5, 0.0, 0.16)], ids=["x", "z"])
def test_registered_lift_terminates_objects_outside_table_envelope(
    built_lift: tuple[SimpleNamespace, Program], outside_position: tuple[float, float, float]
) -> None:
    env, program = built_lift
    _seed_task_inputs(env, program)
    object_pos = program.graph.nodes["obj"].object_root_pos.clone()
    object_pos[2] = torch.tensor(outside_position)
    _pin(program, "obj.object_root_pos", object_pos)
    env.episode_length_buf[:] = torch.tensor([1, 1, 1, 599])
    program.graph.nodes["episode"].refresh()
    terminated, truncated = program.get_dones()
    assert torch.equal(terminated, torch.tensor([False, False, True, False]))
    assert torch.equal(truncated, torch.tensor([False, False, False, True]))


def test_rewards_terminations_and_adr_values(built_lift: tuple[SimpleNamespace, Program]) -> None:
    env, program = built_lift
    _seed_task_inputs(env, program)
    env.episode_length_buf[:] = torch.tensor([1, 1, 1, 599])
    program.graph.nodes["episode"].refresh()
    terminated, truncated = program.get_dones()
    assert torch.equal(terminated, torch.tensor([False, False, False, False]))
    assert torch.equal(truncated, torch.tensor([False, False, False, True]))
    n = program.graph.nodes
    reward, extras = program.get_rewards()
    assert set(extras) == {
        "adr_num_increments",
        "in_success_region",
        "object_to_goal_reward",
        "lift_reward",
        "hand_to_object_reward",
        "finger_curl_penalty",
        "true_objective_mean",
        "true_objective",
    }
    distance = torch.tensor([0.0, 0.25, 0.4, 0.0])
    vertical = torch.tensor([0.0, 0.25, 0.0, 0.0])
    target = torch.tensor(lift_env_cfg.KUKA_ALLEGRO_CELL.hands["primary"].idle_q)
    expected_terms = (
        5 * torch.exp(-15 * distance),
        5 * torch.exp(-8.5 * vertical),
        torch.exp(-10 * n["hand2obj_dist"].dists.max(dim=-1).values),
        -0.01 * (n["articulation"].joint_pos[:, 7:] - target).norm(dim=-1).square(),
    )
    for name, expected in zip(
        ("object_to_goal_reward", "lift_reward", "hand_to_object_reward", "finger_curl_penalty"),
        expected_terms,
        strict=True,
    ):
        torch.testing.assert_close(n[name].out, expected)
    torch.testing.assert_close(reward, sum(expected_terms))
    assert torch.equal(extras["true_objective"], torch.full((N,), 0.5))
    assert n["adr"].adr_num_increments == 0
    assert n["adr"].reward_weights_lift_weight == 5
    assert n["adr"].observation_annealing_coefficient == 0
    # the stereo student ends an episode at success, as every recipe of it does; the
    # teachers run to the horizon
    student = type(env.cfg) is lift_env_cfg.DextrahKukaAllegroLiftDistillProgramEnvCfg
    assert n["terminations"].cfg.truncate_on_success is student


def test_partial_reset_preserves_other_rows(built_lift: tuple[SimpleNamespace, Program]) -> None:
    env, program = built_lift
    _seed_task_inputs(env, program)
    program.get_dones()
    n = program.graph.nodes
    before = n["dwell"].time_in_success.clone()
    metric = n["success_metric"].mean_success.clone()
    ids = torch.tensor([0, 2])
    n["dwell"].reset(ids)
    n["success_metric"].reset(ids)
    n["episode"].reset(ids)
    assert torch.equal(n["dwell"].time_in_success[ids], torch.zeros(2))
    assert torch.equal(n["dwell"].time_in_success[[1, 3]], before[[1, 3]])
    assert torch.equal(n["success_metric"].mean_success, metric)
    assert n["adr"].adr_num_increments == 0


@pytest.mark.parametrize("level", [25.0, 50.0])
def test_curriculum_values_after_partial_reset(
    built_lift: tuple[SimpleNamespace, Program],
    level: float,
) -> None:
    env, program = built_lift
    _seed_task_inputs(env, program)
    _pin(program, "adr_stepper.adr_level", torch.tensor(level))
    adr = program.graph.nodes["adr"]
    adr.reset(torch.tensor([0, 2]))
    fraction = level / 50
    assert adr.adr_num_increments == level
    torch.testing.assert_close(adr.reward_weights_lift_weight, torch.tensor(5 * (1 - fraction)))
    torch.testing.assert_close(
        adr.reward_weights_finger_curl_reg, torch.tensor(0.01 - 0.005 * fraction)
    )
    torch.testing.assert_close(
        adr.reward_weights_object_to_goal_sharpness, torch.tensor(15 + 5 * fraction)
    )
    torch.testing.assert_close(adr.object_wrench_max_linear_accel, torch.tensor(10 * fraction))
    assert adr.fabric_params_damping_gain == 10
    assert adr.observation_annealing_coefficient == 0
