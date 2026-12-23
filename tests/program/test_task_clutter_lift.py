"""The registered Rizon-Sharpa clutter lifts on CPU: the state teacher and the two camera tasks
built on it, the foveated one and the fixed-camera one.

Their cfg is a non-lift root of the lift-knob walk (``test_lift_explicit_knobs``), so what that
walk pins for a lift is pinned here: the wrench cadence and the fabric's timing. Beside them:
where the objects may lie, the curriculum and physics randomization the clutter changes from
the lift's, what a diverged world's episode gets, what the foveated task hands dex-rl's
``foveated_ppo``, that the fixed-camera task is the foveated one without a gaze, and what
each camera task's task with touch adds.
"""

import math
from types import ModuleType, SimpleNamespace

import pytest
import torch
import yaml
from dex_rl.algos.foveated_ppo.algo import GAZE_TEACHER_ACTION_KEY, GAZE_TEACHER_VALID_KEY
from dex_rl.nn.text.instruction_table import VOCABULARY_DIGEST_KEY
from dex_tensors.engine import DeployBuild, GraphError, InertNode, Program
from fabrics_sim.utils.path_utils import get_world_path

from dextrah.adr.events import COLLECTION_MATERIAL
from dextrah.assets.object_nouns import (
    OBJECT_NOUNS_FILE,
    instruction_vocabulary,
    load_object_nouns,
)
from dextrah.compat.isaaclab_presets import resolve_presets
from dextrah.envs.program_env_cfg import OBJECT_ADR_TERMS, OBJECT_ASSET, validate_program_cfg
from dextrah.envs.rizon_sharpa.lift.program_env_cfg import DextrahRizonSharpaLiftProgramEnvCfg
from dextrah.nodes.camera_rig import DepthCameraMaskCfg
from dextrah.nodes.clutter import check_placement_region
from dextrah.nodes.clutter_tactile import ClutterTactileSourceNode
from dextrah.nodes.frozen_vision_encoder import padded_patch_grid
from dextrah.nodes.gaze import GAZE_ACTION_DIM
from dextrah.nodes.scene.camera import CameraSourceNode
from dextrah.nodes.scene.clutter_objects import OBJECTS_ROOT_TEMPLATE
from dextrah.nodes.scene.world import GroundPlaneNode, LightingNode
from dextrah.program.contract import AUX, PORT, PROCESS, image_port, raw_image_port
from dextrah.program.deploy import NO_DEPLOY, choices_digest
from dextrah.robots import robot_cell
from dextrah.robots.base import create_action_layout
from dextrah.robots.cell import active_hand, table_world
from dextrah.sensors.tactile import TACTILE_RECORD_VERSION
from dextrah.tasks.clutter_lift import clutter_region, nominal_table, table_pose_slack
from dextrah.tasks.foveated_clutter_lift import FoveatedClutterLiftTask
from tests.program.cases import rizon_sharpa_clutter_lift as teacher_case
from tests.program.cases import rizon_sharpa_fixed_camera_clutter_lift as fixed_camera_case
from tests.program.cases import rizon_sharpa_foveated_clutter_lift as foveated_case
from tests.program.cases import (
    rizon_sharpa_tactile_fixed_camera_clutter_lift as tactile_fixed_camera_case,
)
from tests.program.cases import rizon_sharpa_tactile_foveated_clutter_lift as tactile_foveated_case
from tests.program.conftest import VISION_TOKEN_WIDTH, TaskCase, fake_env_for
from tests.program.cpu_boundary import apply_cpu_boundary
from tests.program.fakes import TACMAP_SIDE

CASES = (teacher_case.CASE, foveated_case.CASE, fixed_camera_case.CASE)
# The tasks whose policy sees the scene through a camera, as their case modules.
CAMERA_CASES = (foveated_case, fixed_camera_case)
CAMERA_IDS = [case.ID for case in CAMERA_CASES]
# What the fixed-camera cfg states differently from the foveated one: its camera, with no
# retina and no gaze to turn it, the encoder of its image, and how many envs of that image a
# GPU holds.
FIXED_CAMERA_DIFFERENCES = {
    "cameras",
    "foveated_camera",
    "gaze",
    "frozen_vision_encoder",
    "scene",
    "PROGRAM",
}
# Each camera task beside its task with touch, as their case modules.
TOUCH_PAIRS = (
    (foveated_case, tactile_foveated_case),
    (fixed_camera_case, tactile_fixed_camera_case),
)
TOUCH_CASES = tuple(touch for _, touch in TOUCH_PAIRS)
TOUCH_IDS = [case.ID for case in TOUCH_CASES]
# What touch adds to a camera policy's channels, after them.
TACTILE_CHANNELS = ("sharpa_tactile_deform", "sharpa_tactile_anchor_xyz")
TRIGGER_EVERY = 60
FABRIC_DECIMATION = 2  # Integration steps at a 1/60 s policy period.
FABRIC_TIME_DILATION = 2.0  # GLOBAL_FABRIC_TIME_DILATION, src/dextrah/fabric/timing.py
ROBOT_ACTION_DIM = 29  # 6-D palm pose + 22 residuals + 1 synergy coefficient
# The curriculum entries the clutter holds at one value over every level.
HELD_CURRICULUM = {("object_spawn", "rotation"), ("object_wrench", "max_linear_accel")}


@pytest.fixture(params=CASES, ids=[case.id for case in CASES])
def clutter_case(request: pytest.FixtureRequest) -> TaskCase:
    return request.param


@pytest.fixture
def built(clutter_case: TaskCase) -> tuple[SimpleNamespace, Program]:
    env = fake_env_for(clutter_case.cfg_factory())
    return env, env.cfg.build_program(env)


def _action_dim(env: SimpleNamespace) -> int:
    return create_action_layout(env.profile).total_dim + env.cfg.non_robot_action_dim()


def _ready(case: TaskCase, monkeypatch: pytest.MonkeyPatch) -> tuple[SimpleNamespace, Program]:
    """``case``'s program on its simulator stand-ins, after its dry cycle."""
    env = fake_env_for(case.cfg_factory())
    program = env.cfg.build_program(env)
    apply_cpu_boundary(program, monkeypatch)
    for key, value in case.cut_values(env.num_envs).items():
        program.graph.pin(program.graph.ref(key), value)
    program.setup(
        warmup_args={"pre_physics_step": (torch.zeros(env.num_envs, _action_dim(env)),)},
        warmup_repeats={"apply_action": env.cfg.decimation},
    )
    return env, program


@pytest.fixture
def ready(
    clutter_case: TaskCase, monkeypatch: pytest.MonkeyPatch
) -> tuple[SimpleNamespace, Program]:
    return _ready(clutter_case, monkeypatch)


def _cycle(
    env: SimpleNamespace, program: Program
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """One control step at a zero action: terminated, truncated, rewards and reward extras."""
    program.pre_physics_step(torch.zeros(env.num_envs, _action_dim(env)))
    for _ in range(env.cfg.decimation):
        program.apply_action()
    terminated, truncated = program.get_dones()
    rewards, extras = program.get_rewards()
    return terminated, truncated, rewards, extras


def test_clutter_lifts_spell_the_wrench_cadence_and_the_fabric_timing(
    built: tuple[SimpleNamespace, Program],
) -> None:
    _, program = built
    nodes = program.graph.nodes
    assert nodes["wrench"].cfg.trigger_every == TRIGGER_EVERY
    assert nodes["fabric"].cfg.decimation == FABRIC_DECIMATION
    assert nodes["fabric"].cfg.dt == 1 / 60.0
    assert nodes["fabric_targets"].cfg.time_dilation == FABRIC_TIME_DILATION


def test_the_state_teacher_declares_no_deployment_plan() -> None:
    env = fake_env_for(teacher_case.cfg_factory())
    assert env.cfg.build_program(env).deployment_plan is NO_DEPLOY


def test_the_foveated_policy_process_takes_the_lens_frame_and_the_instruction() -> None:
    """Both come from outside the policy process, so the lens camera and the node that draws
    the episode's instruction stay with the sim; the policy samples the foveated image out of
    the cell camera's whole frame, and the traced camera and the gaze's teacher run nowhere."""
    cfg = foveated_case.cfg_factory()
    env = fake_env_for(cfg)
    program = env.cfg.build_program(env)
    policy = program.deployment_plan[0]
    key = program.graph.ref_key
    lens = PORT.IMG_LEFT_RAW

    assert policy.name == PROCESS.POLICY
    assert key(policy.inputs[lens]) == f"left_camera.{lens}"
    assert key(policy.inputs[PORT.INSTRUCTION_INDEX]) == "instruction.instruction_index"
    foveated = {lens, PORT.INSTRUCTION_INDEX}
    assert set(policy.inputs) == foveated | {
        PORT.Q,
        PORT.QD,
        PORT.NOMINAL_Q,
        PORT.NOMINAL_FK,
        PORT.FABRIC_Q,
        PORT.POLICY_ACTIONS,
    }
    assert {PORT.VISION_TOKENS, PORT.INSTRUCTION_CODE} <= set(policy.outputs)
    assert {port for port in policy.outputs if port.startswith("gaze")} == {
        PORT.GAZE_STATE,
        PORT.GAZE_ANGLES_DEG,
    }
    regions = program.deployment_regions
    policy_nodes = {
        "action_split",
        "gaze",
        "retina_sampler",
        "frozen_vision_encoder",
        "instruction_code",
    }
    assert policy_nodes <= regions["policy"]
    assert {"left_camera", "instruction", "visual_randomization"} <= regions["sim"]
    placed = set().union(*regions.values())
    assert not {"foveated_camera", "gaze_teacher"} & placed
    # The frame is the cell camera's own stream at its calibrated size.
    (record,) = policy.camera_records.values()
    assert (record["stream"], record["cell_camera"]) == ("left", cfg.foveated_camera.camera)
    assert (record["height"], record["width"]) == (1200, 1920)


def test_the_sim_mounts_the_deployed_lens_as_training_mounts_its_traced_camera() -> None:
    """A sim deployment builds the lens camera the policy samples; its resets draw the mount
    about the env frame's fixed axes, as the traced training camera draws its own, within that
    camera's bounds."""
    cfg = foveated_case.cfg_factory()
    # Two distinct bounds no shipped cfg states, so a lens holding defaults cannot pass.
    cfg.foveated_camera.rand_pos_range_m = 0.017
    cfg.foveated_camera.rand_rot_range_deg = 3.5
    env = fake_env_for(cfg)
    regions = env.cfg.build_program(env).deployment_regions
    env.cfg.deploy_build = DeployBuild(PROCESS.SIM, set(regions[PROCESS.SIM]))
    lens = env.cfg.build_program(env).graph.nodes["left_camera"]

    assert isinstance(lens, CameraSourceNode)
    assert lens.cfg.mount_jitter == "env_fixed_axes"
    assert (lens.cfg.rand_pos_range_m, lens.cfg.rand_rot_range_deg) == (0.017, 3.5)


def test_the_fixed_camera_policy_process_takes_the_cameras_frame_and_the_instruction() -> None:
    """The foveated task's policy process without a gaze: the camera and the node that draws
    the episode's instruction stay with the sim, and nothing but the joint targets goes back."""
    cfg = fixed_camera_case.cfg_factory()
    env = fake_env_for(cfg)
    program = env.cfg.build_program(env)
    policy = program.deployment_plan[0]
    key = program.graph.ref_key
    ((stream, camera),) = cfg.cameras.items()
    image = raw_image_port(stream)

    assert policy.name == PROCESS.POLICY
    assert key(policy.inputs[image]) == f"{stream}_camera.{image}"
    assert key(policy.inputs[PORT.INSTRUCTION_INDEX]) == "instruction.instruction_index"
    foveated_env = fake_env_for(foveated_case.cfg_factory())
    foveated = foveated_env.cfg.build_program(foveated_env).deployment_plan[0]
    assert set(policy.inputs) == set(foveated.inputs)
    assert set(policy.outputs) == set(foveated.outputs) - {PORT.GAZE_STATE, PORT.GAZE_ANGLES_DEG}
    assert policy.observed == foveated.observed
    regions = program.deployment_regions
    assert {"frozen_vision_encoder", "instruction_code"} <= regions["policy"]
    assert {f"{stream}_camera", "instruction", "visual_randomization"} <= regions["sim"]
    assert not {"gaze", "gaze_teacher", "action_split"} & set(program.graph.nodes)
    # The frame is the cell camera's own stream at the size the task renders it.
    assert list(policy.camera_records) == [image]
    record = policy.camera_records[image]
    assert (record["stream"], record["cell_camera"]) == (stream, camera.camera)
    assert (record["height"], record["width"]) == (camera.img_height, camera.img_width)
    assert not record["mounted"]


def test_fixed_camera_cfg_is_the_foveated_cfg_but_for_its_camera_and_its_encoder() -> None:
    """Whatever else one of the two changes, the other changes with it."""
    fixed, foveated = fixed_camera_case.CFG().to_dict(), foveated_case.CFG().to_dict()

    differing = {
        key for key in fixed.keys() | foveated.keys() if fixed.get(key) != foveated.get(key)
    }
    assert differing == FIXED_CAMERA_DIFFERENCES
    # The scenes differ in their env count alone: a sixth of the foveated task's.
    fixed_scene, foveated_scene = fixed["scene"], foveated["scene"]
    assert (fixed_scene.pop("num_envs"), foveated_scene.pop("num_envs")) == (208, 1248)
    assert fixed_scene == foveated_scene
    # The camera is the one the retina looks through, remounted by the same spread.
    (camera,) = fixed_camera_case.CFG().cameras.values()
    retina_camera = foveated_case.CFG().foveated_camera
    assert camera.camera == retina_camera.camera == "basler_center"
    assert camera.rand_pos_range_m == retina_camera.rand_pos_range_m
    assert camera.rand_rot_range_deg == retina_camera.rand_rot_range_deg
    assert camera.depth_clip_far == retina_camera.clipping_range[1]
    assert (camera.img_width, camera.img_height) == (480, 300)
    # The policy acts for the robot alone.
    assert fixed_camera_case.CFG().non_robot_action_dim() == 0
    encoder = fixed_camera_case.CFG().frozen_vision_encoder
    assert encoder.weights.startswith("hf://facebook/dinov3-vits16plus-pretrain-lvd1689m@")
    assert (encoder.patch_size, encoder.embed_dim) == (16, VISION_TOKEN_WIDTH)


def test_fixed_camera_tokens_are_the_whole_images_patches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env, program = _ready(fixed_camera_case.CASE, monkeypatch)
    (camera,) = env.cfg.cameras.values()
    rows, cols = padded_patch_grid(camera.img_height, camera.img_width, 16)

    obs, _ = program.get_observations()

    assert (rows, cols) == (19, 30)
    assert obs["policy"]["vision_tokens"].shape == (env.num_envs, rows * cols, VISION_TOKEN_WIDTH)
    assert "gaze_state" not in obs["policy"] and "gaze_state" not in obs["critic"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        # A pinhole camera, which the rig lets render depth; the fisheye's rig refuses it first.
        ({"camera": "left", "data_types": ("rgb", "depth")}, r"\['data_types'\] differ"),
        ({"flip": "rotate180"}, r"\['flip'\] differ"),
        ({"delay_steps": (1, 1)}, r"\['delay_steps / delay_fraction'\] differ"),
    ],
)
def test_fixed_camera_task_refuses_a_stream_it_would_not_read_as_rendered(
    change: dict[str, object], message: str
) -> None:
    cfg = fixed_camera_case.cfg_factory()
    (stream,) = cfg.cameras.values()
    for field, value in change.items():
        setattr(stream, field, value)

    with pytest.raises(ValueError, match=message):
        cfg.build_program(fake_env_for(cfg))


def test_fixed_camera_task_refuses_another_count_of_streams() -> None:
    cfg = fixed_camera_case.cfg_factory()
    (stream,) = cfg.cameras.values()
    cfg.cameras["wrist"] = stream.replace(camera="left", mask=DepthCameraMaskCfg(threshold_m=1.0))

    with pytest.raises(ValueError, match="reads one camera stream; cfg.cameras declares"):
        cfg.build_program(fake_env_for(cfg))


def test_foveated_camera_states_the_delay_the_fixed_cameras_stream_states() -> None:
    camera = foveated_case.CFG().foveated_camera
    (stream,) = fixed_camera_case.CFG().cameras.values()

    assert tuple(camera.delay_steps) == tuple(stream.delay_steps) == (0, 0)
    assert tuple(camera.delay_fraction) == tuple(stream.delay_fraction) == (0.0, 0.0)


@pytest.mark.parametrize(
    "case", [foveated_case.CASE, tactile_foveated_case.CASE], ids=lambda c: c.id
)
@pytest.mark.parametrize("pool_enabled", [False, True])
@pytest.mark.parametrize("pool_enabled_deploy", [False, True])
def test_foveated_task_accepts_multiplier_one_only_without_pooling(
    case: TaskCase,
    pool_enabled: bool,
    pool_enabled_deploy: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = case.cfg_factory()
    cfg.foveated_camera.pool_enabled = pool_enabled
    cfg.foveated_camera.pool_enabled_deploy = pool_enabled_deploy
    cfg.foveated_camera.pool_res_mult = 1
    env = fake_env_for(cfg)

    if pool_enabled or pool_enabled_deploy:

        def refuse_view(_task: FoveatedClutterLiftTask, _env: SimpleNamespace) -> None:
            pytest.fail("invalid pooling reached camera/rig construction")

        monkeypatch.setattr(FoveatedClutterLiftTask, "build_view", refuse_view)
        with pytest.raises(ValueError, match="pool_res_mult must be greater than 1 when pooling"):
            cfg.build_program(env)
    else:
        cfg.build_program(env)


@pytest.mark.parametrize(
    "change", [{"delay_steps": (1, 1)}, {"delay_fraction": (0.0, 0.5)}], ids=["steps", "fraction"]
)
def test_foveated_task_refuses_an_image_older_than_its_gaze(change: dict[str, object]) -> None:
    cfg = foveated_case.cfg_factory()
    for field, value in change.items():
        setattr(cfg.foveated_camera, field, value)

    with pytest.raises(ValueError, match="delay_steps / delay_fraction: a robot samples"):
        cfg.build_program(fake_env_for(cfg))


def test_foveated_task_refuses_a_near_plane_its_deployed_lens_cannot_render() -> None:
    cfg = foveated_case.cfg_factory()
    cfg.foveated_camera.clipping_range = (0.05, cfg.foveated_camera.clipping_range[1])

    with pytest.raises(ValueError, match=r"env.foveated_camera.clipping_range: .* got 0.05"):
        cfg.build_program(fake_env_for(cfg))


def test_policy_action_is_the_robot_action_and_the_task_gaze(
    ready: tuple[SimpleNamespace, Program], clutter_case: TaskCase
) -> None:
    env, program = ready
    gaze_dim = GAZE_ACTION_DIM if clutter_case is foveated_case.CASE else 0

    assert create_action_layout(env.profile).total_dim == ROBOT_ACTION_DIM
    assert env.cfg.non_robot_action_dim() == gaze_dim
    # The program takes an action of that width and no other.
    program.pre_physics_step(torch.zeros(env.num_envs, ROBOT_ACTION_DIM + gaze_dim))
    with pytest.raises(GraphError, match="strict-copy: external 'policy_actions'"):
        program.pre_physics_step(torch.zeros(env.num_envs, ROBOT_ACTION_DIM + gaze_dim + 1))


def test_clutter_curriculum_is_the_lifts_with_upright_unpushed_objects() -> None:
    """A tilted spawn rolls an object into its neighbours and the wrench would push only the
    target, so the clutter holds both at zero; the lift's own table keeps its ranges."""
    lift = DextrahRizonSharpaLiftProgramEnvCfg().adr_custom_cfg_dict
    clutter = teacher_case.CFG().adr_custom_cfg_dict

    changed = set()
    for group, entries in lift.items():
        assert clutter[group].keys() == entries.keys()
        for key, value in entries.items():
            if tuple(clutter[group][key]) != tuple(value):
                changed.add((group, key))
    assert clutter.keys() == lift.keys()
    assert changed == HELD_CURRICULUM
    for group, key in HELD_CURRICULUM:
        assert tuple(clutter[group][key]) == (0.0, 0.0)


@pytest.mark.parametrize("case", CASES, ids=[case.id for case in CASES])
def test_object_physics_terms_randomize_the_collection(case: TaskCase) -> None:
    cfg = resolve_presets(case.cfg_factory())

    for name in OBJECT_ADR_TERMS:
        assert cfg.physics_dr()[name].asset == OBJECT_ASSET
        assert name in cfg.physics_adr_ranges
    # Isaac Lab's material randomizer refuses a collection.
    assert cfg.physics_dr()["object_physics_material"].func == COLLECTION_MATERIAL
    # A mass the curriculum scales keeps the object's inertia: the pinned Isaac Lab's PhysX
    # collection cannot write inertias.
    assert cfg.physics_dr()["object_scale_mass"].params["recompute_inertia"] is False
    lift = DextrahRizonSharpaLiftProgramEnvCfg().physics_dr()
    assert "recompute_inertia" not in lift["object_scale_mass"].params
    assert lift["object_physics_material"].func != COLLECTION_MATERIAL
    validate_program_cfg(cfg)


def test_nominal_table_is_where_the_world_yaml_puts_it() -> None:
    """The table source places the table at the world yaml's x and y in the env frame, so
    the region's table is that one, whatever the robot's base pose."""
    name = teacher_case.CFG().profile_cfg.name
    with open(get_world_path(table_world(robot_cell(name)).world_yaml_name)) as file:
        table = yaml.safe_load(file)["table"]
    position = [float(value) for value in table["transform"].split()[:3]]
    size = [float(value) for value in table["scaling"].split()]

    center, half = nominal_table(name)

    assert center == pytest.approx(position[:2])
    assert half == pytest.approx([extent / 2.0 for extent in size])


def test_clutter_regions_follow_the_table_and_its_jitter() -> None:
    cfg = teacher_case.CFG()
    clutter = cfg.clutter
    (center_x, _), (half_x, half_y, _) = nominal_table(cfg.profile_cfg.name)

    # On the nominal table the near side is the table's inset edge, the rest the reach.
    region_x, region_y = clutter_region(cfg, 0.0)
    assert region_x == pytest.approx(
        (center_x - half_x + clutter.table_edge_margin, clutter.reach_x[1])
    )
    assert region_y == pytest.approx(tuple(clutter.reach_y))

    # A table edge comes in by the translation jitter plus its far corner's swing under yaw.
    slack = table_pose_slack(cfg)
    assert slack == pytest.approx(
        cfg.table.max_trans + math.hypot(half_x, half_y) * math.sin(cfg.table.max_z_rotation)
    )
    assert slack > cfg.table.max_trans
    worst_x, worst_y = clutter_region(cfg, slack)
    assert worst_x[0] == pytest.approx(region_x[0] + slack)
    # The far edge comes in too, to inside the reach.
    far_edge = center_x + half_x - clutter.table_edge_margin - slack
    assert far_edge < clutter.reach_x[1]
    assert worst_x[1] == pytest.approx(far_edge)
    # The region left on every table still has room for the objects.
    check_placement_region(worst_x, worst_y, clutter.num_objects, clutter.min_separation)


def test_a_clutter_too_dense_for_the_jittered_table_fails_the_build() -> None:
    cfg = teacher_case.cfg_factory()
    cfg.clutter.min_separation = 0.6

    with pytest.raises(ValueError, match="is too small for 5 objects 0.6 m apart"):
        env = fake_env_for(cfg)
        cfg.build_program(env)


def test_clutter_reach_is_as_far_right_of_the_robot_as_left_and_inside_the_fabric_walls() -> None:
    """No object centre is at or beyond a fabric wall, which the hand cannot cross."""
    cfg = teacher_case.CFG()
    reach_x, reach_y = cfg.clutter.reach_x, cfg.clutter.reach_y
    with open(get_world_path(table_world(robot_cell(cfg.profile_cfg.name)).world_yaml_name)) as f:
        walls = yaml.safe_load(f)

    def face(name: str, axis: int, toward: float) -> float:
        """The wall's face on the side facing the table centre along ``axis``."""
        centre = float(walls[name]["transform"].split()[axis])
        thickness = float(walls[name]["scaling"].split()[axis])
        return centre + toward * thickness / 2.0

    assert reach_y[0] == pytest.approx(-reach_y[1])
    assert reach_x[1] < face("front_wall", 0, -1.0)
    assert reach_y[1] < face("left_wall", 1, -1.0)
    assert reach_y[0] > face("right_wall", 1, 1.0)


def test_goal_is_over_the_middle_of_the_clutter_region_above_the_table(
    ready: tuple[SimpleNamespace, Program],
) -> None:
    """On the nominal table, in the robot base frame: over the centre of the region the
    objects are placed in, ``goal.height_above_table`` over the table's top."""
    env, program = ready
    cfg = env.cfg
    base = cfg.profile_cfg.robot_base_pos
    region_x, region_y = clutter_region(cfg, 0.0)
    table = program.graph.nodes["table"]
    table_top = table.table_transforms[0, 2] + table.table_half_extents[0, 2] - base[2]

    goal = program.graph.nodes["goal"].object_goal

    expected = torch.tensor(
        [
            sum(region_x) / 2.0 - base[0],
            sum(region_y) / 2.0 - base[1],
            float(table_top) + cfg.goal.height_above_table,
        ]
    )
    torch.testing.assert_close(goal, expected.expand(env.num_envs, 3), atol=1e-6, rtol=0.0)


@pytest.mark.parametrize(
    ("state", "entry"),
    [
        ("articulation.joint_pos", (1, 0)),
        ("articulation.joint_vel", (1, 0)),
        ("obj.all_object_root_pos", (1, 3, 2)),
        ("obj.all_object_root_quat", (1, 3, 0)),
        ("obj.all_object_root_vel", (1, 3, 5)),
    ],
)
def test_a_diverged_world_ends_its_episode_without_reward(
    ready: tuple[SimpleNamespace, Program],
    clutter_case: TaskCase,
    state: str,
    entry: tuple[int, ...],
) -> None:
    """Whichever of the robot's joints or the objects' poses and velocities stops being a
    number: each feeds an observation."""
    env, program = ready
    # The hook hands out the graph's reward buffer, which the next step overwrites.
    healthy_rewards = _cycle(env, program)[2].clone()
    values = clutter_case.cut_values(env.num_envs)[state]
    values[entry] = float("nan")
    program.graph.pin(program.graph.ref(state), values)

    terminated, _, rewards, extras = _cycle(env, program)

    diverged = torch.zeros(env.num_envs, dtype=torch.bool)
    diverged[1] = True
    assert torch.equal(terminated, diverged)
    assert (healthy_rewards != 0).all()
    assert rewards[1] == 0 and extras["true_objective"][1] == 0
    assert torch.isfinite(rewards).all()
    assert float(extras["non_finite_share"]) == pytest.approx(1 / env.num_envs)
    # The reported means skip the diverged env's terms.
    assert all(torch.isfinite(value).all() for value in extras.values())


def test_teacher_hands_the_algorithm_the_target_position_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, program = _ready(teacher_case.CASE, monkeypatch)
    _, aux = program.get_observations()
    assert set(aux) == {"object_pos"}


def test_foveated_task_hands_dex_rl_the_gaze_labels_the_digest_and_the_foveated_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env, program = _ready(foveated_case.CASE, monkeypatch)
    cfg = env.cfg
    res = cfg.foveated_camera.foveated_res

    _, aux = program.get_observations()

    # The keys are dex-rl's: its algorithm clones the gaze from the first two and checks the
    # third against the vocabulary its policy holds.
    assert AUX.GAZE_TEACHER_ACTION == GAZE_TEACHER_ACTION_KEY
    assert AUX.GAZE_TEACHER_VALID == GAZE_TEACHER_VALID_KEY
    assert AUX.INSTRUCTION_VOCABULARY_DIGEST == VOCABULARY_DIGEST_KEY
    assert set(aux) == {
        "object_pos",
        GAZE_TEACHER_ACTION_KEY,
        GAZE_TEACHER_VALID_KEY,
        VOCABULARY_DIGEST_KEY,
        image_port("foveated"),
    }
    assert aux[GAZE_TEACHER_ACTION_KEY].shape == (env.num_envs, GAZE_ACTION_DIM)
    assert aux[GAZE_TEACHER_VALID_KEY].shape[0] == env.num_envs
    assert aux[image_port("foveated")].shape == (env.num_envs, res, res, 3)
    assert aux[image_port("foveated")].dtype == torch.uint8
    # The digest is of the instructions for the objects' nouns.
    vocabulary = instruction_vocabulary(load_object_nouns(OBJECT_NOUNS_FILE))
    assert aux[VOCABULARY_DIGEST_KEY].tolist() == [[choices_digest(vocabulary)]] * env.num_envs


def test_fixed_camera_task_hands_dex_rl_the_digest_and_the_cameras_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env, program = _ready(fixed_camera_case.CASE, monkeypatch)
    ((stream, camera),) = env.cfg.cameras.items()

    _, aux = program.get_observations()

    # The foveated task's keys without the gaze labels, the image under its stream's name.
    assert set(aux) == {"object_pos", VOCABULARY_DIGEST_KEY, image_port(stream)}
    image = aux[image_port(stream)]
    assert image.shape == (env.num_envs, camera.img_height, camera.img_width, 3)
    assert image.dtype == torch.uint8
    vocabulary = instruction_vocabulary(load_object_nouns(OBJECT_NOUNS_FILE))
    assert aux[VOCABULARY_DIGEST_KEY].tolist() == [[choices_digest(vocabulary)]] * env.num_envs


@pytest.mark.parametrize("case", CAMERA_CASES, ids=CAMERA_IDS)
def test_camera_task_redraws_its_dome_light(case: ModuleType) -> None:
    def redraws_dome_light(presets: tuple[str, ...]) -> bool:
        env = fake_env_for(resolve_presets(case.cfg_factory(), presets))
        nodes = env.cfg.build_program(env).graph.nodes
        return nodes["visual_randomization"].cfg.randomize_dome_light

    assert redraws_dome_light(())


def test_the_tasks_that_render_draw_no_ground_under_their_dome_light() -> None:
    def ground_visible(case: ModuleType, presets: tuple[str, ...]) -> bool:
        env = fake_env_for(resolve_presets(case.cfg_factory(), presets))
        nodes = env.cfg.build_program(env).graph.nodes
        return next(
            node for node in nodes.values() if isinstance(node, GroundPlaneNode)
        ).cfg.visible

    # Authored so, on every renderer: Newton's fixes the shapes it draws when its model is
    # built.
    for case in CAMERA_CASES:
        assert not ground_visible(case, ())
        assert not ground_visible(case, ("newton_renderer",))
    assert ground_visible(teacher_case, ())
    assert ground_visible(teacher_case, ("newton_renderer",))


@pytest.mark.parametrize("case", CAMERA_CASES, ids=CAMERA_IDS)
def test_camera_task_gives_each_env_its_own_dome_light_only_when_asked(case: ModuleType) -> None:
    def dome_lights_per_env(
        presets: tuple[str, ...], dome_light_per_env: bool
    ) -> tuple[bool, bool]:
        """Whether the rig authors, and the randomizer re-draws, one dome light per env."""
        cfg = resolve_presets(case.cfg_factory(), presets)
        cfg.dome_light_per_env = dome_light_per_env
        env = fake_env_for(cfg)
        nodes = env.cfg.build_program(env).graph.nodes
        lights = next(node for node in nodes.values() if isinstance(node, LightingNode))
        return lights.cfg.dome_per_env, nodes["visual_randomization"].cfg.dome_light_per_env

    assert not case.CFG().dome_light_per_env
    assert dome_lights_per_env(("ovrtx",), False) == (False, False)
    assert dome_lights_per_env(("ovrtx",), True) == (True, True)
    # Newton's renderer reads no USD light: the rig authors the shared one, and the
    # randomizer shows each env's own draw behind its scene.
    assert dome_lights_per_env(("newton_renderer",), True) == (False, True)
    # Isaac RTX, the cfg's own renderer, shows every env every dome light.
    with pytest.raises(ValueError, match="dome_light_per_env needs renderer=ovrtx"):
        dome_lights_per_env((), True)


@pytest.mark.parametrize("case", CAMERA_CASES, ids=CAMERA_IDS)
def test_camera_task_draws_its_dome_light_textures_at_the_stated_width(case: ModuleType) -> None:
    def texture_width_px(presets: tuple[str, ...], width_px: int | None) -> int | None:
        cfg = resolve_presets(case.cfg_factory(), presets)
        cfg.dome_light_texture_width_px = width_px
        env = fake_env_for(cfg)
        nodes = env.cfg.build_program(env).graph.nodes
        return nodes["visual_randomization"].cfg.dome_light_texture_width_px

    assert case.CFG().dome_light_texture_width_px is None
    assert texture_width_px((), None) is None
    assert texture_width_px((), 1024) == 1024


@pytest.mark.parametrize("case", CAMERA_CASES, ids=CAMERA_IDS)
def test_camera_cfg_renders_once_per_policy_step(case: ModuleType) -> None:
    cfg = case.CFG()
    assert cfg.sim.render_interval == cfg.decimation

    # A decimation overridden after construction is followed when the task cfg is derived.
    cfg.decimation = 4
    cfg.derive_task_cfg()
    assert cfg.sim.render_interval == 4


@pytest.mark.parametrize("case", CAMERA_CASES, ids=CAMERA_IDS)
def test_camera_task_without_touch_feels_nothing(case: ModuleType) -> None:
    env = fake_env_for(case.cfg_factory())
    program = env.cfg.build_program(env)

    assert not {"sharpa_tactile", "tactile_preproc", "tactile_anchor"} & set(program.graph.nodes)
    assert program.deployment_plan[0].tactile_record is None


@pytest.mark.parametrize(("camera", "touch"), TOUCH_PAIRS, ids=TOUCH_IDS)
def test_touch_task_adds_the_hands_maps_after_the_camera_policys_channels(
    camera: ModuleType, touch: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain = fake_env_for(camera.cfg_factory())
    plain_policy = plain.cfg.build_program(plain).deployment_plan[0]
    env = fake_env_for(touch.cfg_factory())
    cfg = env.cfg
    program = cfg.build_program(env)
    rig = active_hand(env.profile.cfg).tactile

    # The policy's channels are the camera policy's, then the maps and their anchors; the
    # critic is the camera task's.
    layouts, plain_layouts = cfg.obs_layouts(), plain.cfg.obs_layouts()
    assert layouts.roles["policy"].names == (
        *plain_layouts.roles["policy"].names,
        *TACTILE_CHANNELS,
    )
    assert layouts.roles["critic"] == plain_layouts.roles["critic"]
    # Every finger feels every object of its env.
    source = program.graph.nodes["sharpa_tactile"]
    assert isinstance(source, ClutterTactileSourceNode)
    assert source.cfg.target_mesh_prim_expr == OBJECTS_ROOT_TEMPLATE.format(".*")
    assert source.object_source is program.graph.nodes["obj"]
    assert {"obj.all_object_root_pos", "obj.all_object_root_quat"} <= program.graph.reads(
        "sharpa_tactile"
    )
    # The robot's TacMap bytes enter the policy process raw, held to the trained record; the
    # sensor stays with the sim.
    policy = program.deployment_plan[0]
    assert set(policy.inputs) == set(plain_policy.inputs) | {PORT.TACTILE_DEFORM_RAW}
    assert set(policy.outputs) == set(plain_policy.outputs) | {
        PORT.TACTILE_DEFORM,
        PORT.TACTILE_ANCHOR_XYZ,
    }
    assert policy.tactile_record == {
        "version": TACTILE_RECORD_VERSION,
        "port": PORT.TACTILE_DEFORM_RAW,
        "finger_order": list(rig.finger_order),
        "driver_finger_order": list(rig.driver_finger_order),
        "anchor_link_names": list(rig.anchor_link_names),
        "blur": rig.blur,
        "resolution_step": cfg.tactile.resolution_step,
    }
    regions = program.deployment_regions
    assert {"tactile_anchor_fk", "tactile_anchor", "tactile_preproc"} <= regions["policy"]
    assert "sharpa_tactile" in regions["sim"]

    apply_cpu_boundary(program, monkeypatch)
    for name, value in touch.CASE.cut_values(env.num_envs).items():
        program.graph.pin(program.graph.ref(name), value)
    program.setup(
        warmup_args={"pre_physics_step": (torch.zeros(env.num_envs, _action_dim(env)),)},
        warmup_repeats={"apply_action": cfg.decimation},
    )
    obs, _ = program.get_observations()
    fingers = len(rig.finger_order)
    side = math.ceil(TACMAP_SIDE / cfg.tactile.resolution_step)
    assert obs["policy"]["sharpa_tactile_deform"].shape == (env.num_envs, fingers, side, side)
    assert obs["policy"]["sharpa_tactile_anchor_xyz"].shape == (env.num_envs, fingers, 3)
    assert not set(TACTILE_CHANNELS) & set(obs["critic"])


@pytest.mark.parametrize("case", TOUCH_CASES, ids=TOUCH_IDS)
def test_a_robot_host_builds_the_tactile_task_without_its_clutter(case: ModuleType) -> None:
    """A robot's processes hold neither the objects nor the sensor that feels them, so what
    the task builds there can read no fact off the clutter source."""
    env = fake_env_for(case.cfg_factory())
    regions = env.cfg.build_program(env).deployment_regions
    members = set(regions[PROCESS.POLICY]) | set(regions[PROCESS.FABRIC])
    env.cfg.deploy_build = DeployBuild(f"{PROCESS.POLICY}+{PROCESS.FABRIC}", members)
    robot = env.cfg.build_program(env)
    assert isinstance(robot.graph.nodes["obj"], InertNode)
    assert isinstance(robot.graph.nodes["sharpa_tactile"], InertNode)
    assert not any(isinstance(robot.graph.nodes[name], InertNode) for name in members)


@pytest.mark.parametrize(
    "change", [{"delay_steps": (1, 1)}, {"delay_fraction": (0.0, 0.5)}], ids=["steps", "fraction"]
)
def test_tactile_clutter_refuses_a_delay_it_wires_no_ring_for(change: dict[str, object]) -> None:
    cfg = tactile_foveated_case.cfg_factory()
    for field, value in change.items():
        setattr(cfg.tactile, field, value)

    with pytest.raises(ValueError, match="wires no delay ring on its tactile maps"):
        cfg.build_program(fake_env_for(cfg))
