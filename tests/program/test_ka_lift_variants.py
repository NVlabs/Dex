"""The Kuka-Allegro lift variants beside the teacher and the stereo student, on CPU: the
state student and the mono-depth student.

The state student is a state DAgger
(``src/dextrah/envs/kuka_allegro/lift/agents/dex_rl_dagger_state_cfg.yaml``): its policy
observes the teacher's policy channels under the teacher's names, its
critic is the vision students' and its teacher role the lift teacher's policy. It reads the
simulated object pose, so it declares no plan.

The mono-depth student observes the depth image and the stereo student's state channels with
the stereo student's DAgger shape; its camera is the stereo calibration's left eye rendering
depth alone (no masks). No robot publishes a depth image, so it declares no plan either.
"""

import math
from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch
import yaml
from dex_tensors.engine import Program, TensorRef

import dextrah.envs.kuka_allegro.lift.gym_setup  # noqa: F401  (gym registration)
import dextrah.envs.rizon_sharpa.lift.gym_setup  # noqa: F401  (the wrist calibration's cfg)
from dextrah.assets.trees import TASK_TREES_KWARG
from dextrah.envs import list_tasks
from dextrah.envs.kuka_allegro.lift.obs_layouts import (
    KA_LIFT_DEPTH_STUDENT,
    KA_LIFT_STATE_STUDENT,
    KA_LIFT_STUDENT,
    KA_LIFT_TEACHER,
)
from dextrah.nodes.camera_rig import DepthCameraMaskCfg
from dextrah.nodes.scene.camera import CameraSourceNodeCfg
from dextrah.program.contract import PlanHandle, check_contract
from dextrah.program.deploy import NO_DEPLOY, validate_deployment
from dextrah.robots.base import create_action_layout
from dextrah.robots.kuka_allegro.cell import KUKA_ALLEGRO_CELL
from dextrah.sensors.camera import PinholeLens
from dextrah.sensors.camera_params import fixed_camera_params
from dextrah.training.launch import REPO_ROOT
from tests.program import test_task_kuka_allegro_lift as teacher_test
from tests.program.conftest import fake_env_for

N = teacher_test.N
TEACHER_ID = "Dextrah-KukaAllegro-Pose-Lift-Program"
STEREO_ID = "Dextrah-KukaAllegro-Pose-Lift-Distill-Program"
STATE_ID = "Dextrah-KukaAllegro-Pose-Lift-Distill-State-Program"
DEPTH_ID = "Dextrah-KukaAllegro-Pose-Lift-Distill-Depth-Program"
STUDENT_IDS = (STATE_ID, DEPTH_ID)
AGENTS_PACKAGE = "dextrah.envs.kuka_allegro.lift.agents"
AGENTS_DIR = REPO_ROOT / "src/dextrah/envs/kuka_allegro/lift/agents"
DAGGER_YAMLS = {STATE_ID: "dex_rl_dagger_state_cfg.yaml", DEPTH_ID: "dex_rl_dagger_depth_cfg.yaml"}
LAYOUTS = {STATE_ID: KA_LIFT_STATE_STUDENT, DEPTH_ID: KA_LIFT_DEPTH_STUDENT}
GRAPH_NAMES = {STATE_ID: "lift", DEPTH_ID: "lift_distill_depth"}
TEACHER_NODES = teacher_test.SURVIVING_NODES
EXTRA_NODES = {STATE_ID: frozenset(), DEPTH_ID: frozenset({"left_camera"})}
STATE_POLICY = (
    "joint_pos_noisy",
    "arm_0_fk_pos_noisy",
    "object_state_noisy",
    "object_goal",
    "hand2object",
    "last_actions",
    "fabric_q",
    "nominal_delta_noisy",
)
DEPTH_STATE_CHANNELS = (
    "joint_pos_noisy",
    "arm_0_fk_pos_noisy",
    "object_goal",
    "last_actions",
    "fabric_q",
    "nominal_delta_noisy",
)
# The depth image at the stereo calibration's render size (the layout declares no width).
DEPTH_SHAPE = (1, 120, 160)
# The task fields a student shares with its teacher: a student cfg declares what its teacher declares.
SHARED_TASK_FIELDS = (
    "profile_cfg",
    "goal",
    "objects",
    "num_adr_increments",
    "adr_custom_cfg_dict",
    "static_params_dict",
    "physics_adr_ranges",
    "spawn",
    "table",
    "episode_length_s",
    "decimation",
)
# A camera student truncates at success, as the stereo student does; the state student runs to
# the horizon, as its teacher does.
TRUNCATES_ON_SUCCESS = {STATE_ID: False, DEPTH_ID: True}
# The depth eye differs from the stereo calibration in these fields alone.
DEPTH_CAMERA_FIELDS = {"data_types": ("depth",), "mask": {}}


def _cfg(task_id: str):
    return gym.spec(task_id).kwargs["env_cfg_entry_point"]()


def _built(task_id: str) -> tuple[SimpleNamespace, Program]:
    cfg = _cfg(task_id)
    env = fake_env_for(cfg, N)
    return env, cfg.build_program(env)


@pytest.fixture(params=STUDENT_IDS)
def student(request: pytest.FixtureRequest) -> tuple[SimpleNamespace, Program, str]:
    return (*_built(request.param), request.param)


@pytest.fixture(scope="module")
def teacher() -> Program:
    return _built(TEACHER_ID)[1]


def _pin(program: Program, name: str, value: torch.Tensor) -> None:
    program.graph.pin(program.graph.ref(name), value)


def _seed(env: SimpleNamespace, program: Program) -> None:
    """Replace the simulator's outputs (the KA teacher test's seeds, the depth frame for the
    camera); observation nodes run normally."""
    q = torch.arange(N * 23, dtype=torch.float32).reshape(N, 23) / 100
    action_dim = create_action_layout(env.profile).total_dim
    values = {
        "articulation.joint_pos": q,
        "articulation.joint_vel": q + 0.25,
        "articulation.measured_joint_torque": q + 0.5,
        "articulation.env_origins": torch.zeros(N, 3),
        "obj.object_root_pos": torch.tensor(
            [[-0.5, 0.0, 0.75], [-0.5, 0.0, 0.5], [-0.9, 0.0, 0.75], [-0.5, 0.0, 0.75]]
        ),
        "obj.object_root_quat": torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(N, 4).clone(),
        "obj.object_root_vel": torch.arange(N * 6, dtype=torch.float32).reshape(N, 6) / 10,
        "obj.object_mass": torch.ones(N, 1),
        "fabric.fabric_q": q + 1,
        "fabric.fabric_qd": q + 2,
        "fabric.fabric_qdd": q + 3,
        "adr_stepper.adr_level": torch.tensor(0.0),
        "last_actions.last_actions": torch.linspace(-1, 1, N * action_dim).reshape(N, action_dim),
        # the mesh surface query has no CPU stand-in here: the distances are inputs
        "hand2obj_dist.dists": torch.full((N, 5), 0.2),
    }
    if "left_camera" in program.graph.nodes:
        values["left_camera.depth_left"] = (
            torch.arange(N * 120 * 160, dtype=torch.float32).reshape(N, *DEPTH_SHAPE) / 1e4
        )
    for name, value in values.items():
        _pin(program, name, value)
    for name in ("adr", "static", "noise_params", "episode", "dwell", "success_metric"):
        program.graph.nodes[name].reset()


def _load_yaml(path) -> dict:
    with path.open(encoding="utf-8") as stream:
        loaded = yaml.safe_load(stream)
    assert isinstance(loaded, dict), path
    return loaded


# ── registration and cfg values ──────────────────────────────────────────────


def test_registered_as_dagger_students_of_the_pose_teacher(student) -> None:
    env, _, task_id = student
    assert task_id in list_tasks()
    kwargs = gym.spec(task_id).kwargs
    assert set(kwargs) == {"env_cfg_entry_point", "dex_rl_dagger_entry_point_cfg", TASK_TREES_KWARG}
    assert kwargs["dex_rl_dagger_entry_point_cfg"] == f"{AGENTS_PACKAGE}:{DAGGER_YAMLS[task_id]}"
    cfg, pose_teacher = env.cfg, _cfg(TEACHER_ID)
    fake_env_for(pose_teacher, N)
    for field in SHARED_TASK_FIELDS:
        assert getattr(cfg, field) == getattr(pose_teacher, field), field
    assert cfg.truncate_episodes_on_success is TRUNCATES_ON_SUCCESS[task_id]
    # the state student renders nothing (the teacher's 30 Hz cadence); the depth student
    # renders at the stereo student's 60 Hz
    if task_id == STATE_ID:
        assert cfg.cameras == {}
        assert cfg.sim.render_interval == pose_teacher.sim.render_interval == 4
    else:
        assert cfg.sim.render_interval == _cfg(STEREO_ID).sim.render_interval == 2


def test_depth_eye_is_the_left_stereo_eye_rendering_depth_alone() -> None:
    """A ``depth_left``-only obs set builds the left eye of the stereo calibration, depth
    only, with no mask (the e2e recipe turns mask augmentation off)."""
    env, program = _built(DEPTH_ID)
    depth, stereo = env.cfg.cameras["left"].to_dict(), _cfg(STEREO_ID).cameras["left"].to_dict()
    assert {field: depth[field] for field in DEPTH_CAMERA_FIELDS} == DEPTH_CAMERA_FIELDS
    assert {k: v for k, v in depth.items() if k not in DEPTH_CAMERA_FIELDS} == {
        k: v for k, v in stereo.items() if k not in DEPTH_CAMERA_FIELDS
    }
    assert (env.cfg.cameras["left"].img_height, env.cfg.cameras["left"].img_width) == DEPTH_SHAPE[
        1:
    ]
    assert tuple(env.cfg.cameras) == ("left",)
    # the node, stated by hand: the cell's left Realsense in the robot base frame on its pinhole
    # (no measured K on the KA cell), depth alone at 160x120, upright, no mask, the 2 m clip and
    # the stereo student's 3 deg / 3 cm jitter
    record = fixed_camera_params(KUKA_ALLEGRO_CELL.cameras["left"])
    assert program.graph.nodes["left_camera"].cfg == CameraSourceNodeCfg(
        name="left",
        parent_link=None,
        pos=record.pos,
        quat_xyzw=record.quat_xyzw,
        data_types=("depth",),
        img_width=160,
        img_height=120,
        focal_length_mm=23.59,
        horizontal_aperture_mm=21.02,
        intrinsic_matrix=None,
        intrinsics_source_resolution=None,
        lens=PinholeLens(),
        depth_clip_far=2.0,
        mask_depth_threshold=None,
        flip="none",
        rand_rot_range_deg=3.0,
        rand_pos_range_m=0.03,
        mount_jitter="parent_euler",
        renderer_cfg=env.cfg.renderer_cfg,
    )


DEPTH_RIG_REFUSAL = "the depth student requires only a left depth camera without masks"


@pytest.mark.parametrize("extra", ["right", "wrist"])
def test_depth_rig_refuses_a_second_camera(extra: str) -> None:
    cfg = _cfg(DEPTH_ID)
    cfg.cameras[extra] = cfg.cameras["left"].replace()
    with pytest.raises(ValueError, match=DEPTH_RIG_REFUSAL):
        cfg.build_program(fake_env_for(cfg, N))


def test_depth_rig_refuses_a_mask() -> None:
    cfg = _cfg(DEPTH_ID)
    cfg.cameras["left"] = cfg.cameras["left"].replace(mask=DepthCameraMaskCfg(threshold_m=1.9))
    with pytest.raises(ValueError, match=DEPTH_RIG_REFUSAL):
        cfg.build_program(fake_env_for(cfg, N))


# ── the built graph ──────────────────────────────────────────────────────────


def test_registered_node_set_and_contract(student) -> None:
    _, program, task_id = student
    assert program.graph.name == GRAPH_NAMES[task_id]
    assert set(program.graph.nodes) == TEACHER_NODES | EXTRA_NODES[task_id]
    check_contract(program.graph)


def test_fabric_collides_with_the_left_eye_only(student) -> None:
    """One collision box per fixed eye: the depth student's left eye; the state student has
    no camera, as its teacher."""
    _, program, task_id = student
    collisions = program.graph.nodes["fabric"].cfg.camera_collisions
    if task_id == STATE_ID:
        assert not collisions
    else:
        assert set(collisions) == {"camera_left"}


# ── observation roles ────────────────────────────────────────────────────────


def test_roles_are_ordered_dict_channels(student, teacher: Program) -> None:
    _, program, task_id = student
    layout = LAYOUTS[task_id]
    obs = program.observation_refs()
    assert tuple(obs) == ("policy", "critic", "teacher")
    bindings: dict[str, str] = {}
    for role, role_layout in layout.roles.items():
        assert tuple(obs[role]) == role_layout.names, role
        for name, ref in obs[role].items():
            assert isinstance(ref, TensorRef)
            key = program.graph.ref_key(ref)
            assert bindings.setdefault(name, key) == key, name
    layout.check(obs)
    # the teacher role is the pose teacher's policy, channel for channel and ref for ref
    teacher_obs = teacher.observation_refs()["policy"]
    assert tuple(obs["teacher"]) == tuple(teacher_obs) == KA_LIFT_TEACHER.roles["policy"].names
    assert {name: bindings[name] for name in obs["teacher"]} == {
        name: teacher.graph.ref_key(ref) for name, ref in teacher_obs.items()
    }
    # the critic is the vision students' critic
    assert layout.roles["critic"] is KA_LIFT_STUDENT.roles["critic"]
    # every policy state channel is the teacher's channel of the same name, ref for ref
    for name, ref in obs["policy"].items():
        if name != "depth_left":
            assert program.graph.ref_key(ref) == program.graph.ref_key(obs["teacher"][name]), name
    if task_id == DEPTH_ID:
        assert bindings["depth_left"] == "left_camera.depth_left"


def test_policy_groups_match_the_student_cfgs(student) -> None:
    _, _, task_id = student
    layout = LAYOUTS[task_id]
    groups = _load_yaml(AGENTS_DIR / DAGGER_YAMLS[task_id])["obs_groups"]
    if task_id == STATE_ID:
        assert groups["obs"] == list(STATE_POLICY)
    else:
        assert groups["obs"] == ["depth_left", *DEPTH_STATE_CHANNELS]
    assert list(layout.roles["policy"].names) == groups["obs"]
    assert list(layout.roles["critic"].names) == groups["states"]
    assert list(layout.roles["teacher"].names) == groups["teacher"]


def test_widths(student) -> None:
    env, _, task_id = student
    action_dim = create_action_layout(env.profile).total_dim
    assert action_dim == 11
    layout = LAYOUTS[task_id]
    widths = {
        role: role_layout.width(action_dim=action_dim) for role, role_layout in layout.roles.items()
    }
    assert widths == {"policy": 125 if task_id == STATE_ID else 113, "critic": 192, "teacher": 125}


def test_channel_values(student) -> None:
    env, program, task_id = student
    _seed(env, program)
    obs, aux = program.get_observations()
    n = program.graph.nodes
    policy = obs["policy"]
    for name in policy:
        if name != "depth_left":
            assert torch.equal(policy[name], obs["teacher"][name]), name
    if task_id == STATE_ID:
        teacher_policy = torch.cat(
            [obs["teacher"][name] for name in KA_LIFT_TEACHER.roles["policy"].names], dim=-1
        )
        packed = torch.cat([policy[name] for name in STATE_POLICY], dim=-1)
        assert torch.equal(packed, teacher_policy) and packed.shape == (N, 125)
    else:
        # the camera's depth image is the policy channel itself: no preprocessing node
        assert policy["depth_left"].shape == (N, *DEPTH_SHAPE)
        assert torch.equal(policy["depth_left"], n["left_camera"].depth_left)
    # aux_info: the aux-loss target alone (no masks: neither student renders RGB)
    assert set(aux) == {"object_pos"}
    assert torch.equal(aux["object_pos"], n["object_state"].object_pos)


# ── the deployment plan ──────────────────────────────────────────────────────


def test_students_declare_no_plan_and_the_stereo_plan_still_validates(student) -> None:
    _, program, _ = student
    assert program.deployment_plan is NO_DEPLOY
    assert PlanHandle.find(program) is None
    _, stereo = _built(STEREO_ID)
    assert stereo.deployment_plan
    assert validate_deployment(stereo.graph, stereo.deployment_plan) == stereo.deployment_regions


# ── the agent yamls ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("filename", "expected"),
    (
        ("dex_rl_dagger_cfg.yaml", ["object_goal", "img_left", "img_right"]),
        ("dex_rl_dagger_state_cfg.yaml", ["object_goal"]),
        ("dex_rl_dagger_depth_cfg.yaml", ["object_goal", "depth_left"]),
    ),
)
def test_student_yaml_normalization_ignore_keys(filename: str, expected: list[str]) -> None:
    cfg = _load_yaml(AGENTS_DIR / filename)
    assert cfg["algo_cfg"]["normalization"]["obs"]["ignore_keys"] == expected


def test_depth_dagger_yaml_is_one_step_on_the_depth_image() -> None:
    """The stereo student's one-step DAgger shape folded into the yaml (its
    recipe overrides) and a single depth image the mono encoder reads unaugmented."""
    cfg = _load_yaml(AGENTS_DIR / DAGGER_YAMLS[DEPTH_ID])
    assert cfg["rollout_horizon"] == 1
    assert (cfg["algo_cfg"]["seq_length"], cfg["algo_cfg"]["num_epochs"]) == (1, 1)
    assert cfg["algo_cfg"]["minibatch_size"] == 192
    assert cfg["algo_cfg"]["vision_obs_keys"] == ["depth_left"]
    assert "img_left" not in yaml.safe_dump(cfg)


@pytest.mark.parametrize("task_id", STUDENT_IDS)
def test_student_networks_build_on_the_program_observations(task_id: str) -> None:
    """The student as DAgger builds it (``dagger/assembly.py``), a policy and no critic (pure
    BC): dims resolved from the program's own channel shapes — the depth encoder reads the
    camera's rendered size — and the policy stepping one batch of the seeded observations."""
    from dex_rl.config import TrainingRunConfig
    from dex_rl.models.factory import build_critic, build_policy
    from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg
    from dex_rl.utils.env import EnvInfo

    env, program = _built(task_id)
    _seed(env, program)
    obs, _ = program.get_observations()
    cfg = load_dex_rl_cfg(
        config_path=str(AGENTS_DIR / DAGGER_YAMLS[task_id]), algorithm="dagger", extra_args=[]
    )
    groups = cfg["obs_groups"]
    shapes = {name: tuple(value.shape[1:]) for role in obs.values() for name, value in role.items()}
    action_dim = create_action_layout(env.profile).total_dim
    exp = TrainingRunConfig.from_dex_rl_cfg(
        cfg, task_id=task_id, algorithm="dagger", num_envs=N, device="cpu"
    )
    exp.set_env_info(
        EnvInfo(
            obs_dim=sum(math.prod(shapes[name]) for name in groups["obs"]),
            action_dim=action_dim,
            critic_obs_dim=sum(math.prod(shapes[name]) for name in groups["states"]),
            obs_groups=groups,
            obs_space_shapes=shapes,
            episode_length_steps=env.max_episode_length,
        )
    )
    exp.resolve_env_info()
    if task_id == DEPTH_ID:
        cnn = exp.policy["graph"]["depth_cnn"]
        assert (cnn["in_channels"], cnn["input_height"], cnn["input_width"]) == DEPTH_SHAPE
    policy = build_policy(exp.policy, num_envs=N, device="cpu")
    assert build_critic(exp.critic, exp.env_info.critic_obs_dim, num_envs=N, device="cpu") is None
    with torch.no_grad():
        out = policy.predict({name: obs["policy"][name] for name in groups["obs"]})
    assert out["loc"].shape == (N, action_dim)
