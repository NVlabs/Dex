"""The two registered Rizon-Sharpa lift students on CPU: the fixed stereo pair and the left
eye + the hand-mounted wrist camera, as ``DistillLiftTask`` factories on the RS cell.

The cell supplies the fixed stereo rig and the wrist camera's calibration and mount.
Fabric collision boxes cover the fixed eyes; robot spheres cover the wrist camera.
Each camera reaches the policy at its render size and has its own encoder. The task values are
the RS lift teacher's; the student's state channels are the teacher's same-named channels, its
critic the teacher's and its teacher role the teacher's policy. The agent yamls and the stereo
recipe are checked against the declared program layouts and task settings.
"""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch
import yaml
from dex_tensors.engine import GraphError, Program, TensorRef, Tick, build

import dextrah.envs.rizon_sharpa.lift.gym_setup  # noqa: F401  (gym registration)
from dextrah.assets.trees import TASK_TREES_KWARG
from dextrah.envs.renderer_cfg import DextrahRendererCfg
from dextrah.envs.rizon_sharpa.lift.obs_layouts import RS_LIFT_TEACHER, rs_lift_student
from dextrah.envs.rizon_sharpa.lift.program_env_cfg import (
    DextrahRizonSharpaLiftProgramEnvCfg,
)
from dextrah.nodes.scene.camera import CameraSourceNode, CameraSourceNodeCfg
from dextrah.program import contract
from dextrah.program.bases import Info
from dextrah.program.contract import ImageStreamHandle, PlanHandle, check_contract
from dextrah.program.deploy import validate_deployment
from dextrah.program.obs_layout import RoleObs
from dextrah.robots.rizon_sharpa.camera_calibration import WRIST_CAMERA_LINK
from dextrah.robots.rizon_sharpa.camera_intrinsics import RIZON_WRIST_INTRINSIC_MATRICES
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from dextrah.sensors.camera import PinholeLens
from dextrah.sensors.camera_params import mounted_camera_params
from dextrah.training.launch import REPO_ROOT, load_recipe
from tests.program import test_task_rizon_sharpa_lift as teacher_test
from tests.program.conftest import fake_env_for
from tests.program.fakes import rs_stereo_eye_node_cfg
from tests.recipe_paths import recipe_path

# The RS lift teacher's seeds, widths and node set: a student is that task plus its cameras.
N = teacher_test.N
TEACHER_NODES = teacher_test.NODES
TEACHER_ID = "Dextrah-RizonSharpa-Lift-Program"
STEREO_ID = "Dextrah-RizonSharpa-Lift-Distill-Program"
LEFT_WRIST_ID = "Dextrah-RizonSharpa-Lift-Distill-LeftWrist-Program"
AGENTS_PACKAGE = "dextrah.envs.rizon_sharpa.lift.agents"
AGENTS_DIR = REPO_ROOT / "src/dextrah/envs/rizon_sharpa/lift/agents"
FIXED_CAMERA = {"width": 160, "height": 120}
WRIST_CAMERA = {"width": 160, "height": 100}
VISION_NODES = frozenset({"left_camera", "left_image_preproc", "visual_randomization"})
RIGHT_NODES = frozenset({"right_camera", "right_image_preproc"})
WRIST_NODES = frozenset({"wrist_camera", "wrist_image_preproc"})
STATE_CHANNELS = (
    "joint_pos_noisy",
    "arm_0_fk_pos_noisy",
    "object_goal",
    "last_actions",
    "fabric_q",
    "nominal_delta_noisy",
)
# The task fields a student shares with its teacher: a student cfg declares what its teacher declares.
SHARED_TASK_FIELDS = (
    "goal",
    "objects",
    "num_adr_increments",
    "success_for_adr",
    "adr_custom_cfg_dict",
    "static_params_dict",
    "physics_adr_ranges",
    "spawn",
    "table",
    "episode_length_s",
    "decimation",
)


@dataclass(frozen=True)
class Rig:
    """One student: its id, layout and agent yaml, and the plan's ## Interfaces for its second
    image stream (the center eye or the wrist camera)."""

    task_id: str
    layout: RoleObs
    dagger_yaml: str
    graph_name: str  # the PROGRAM_NODES key check_contract selects the node set by
    second_image: str  # the policy channel beside img_left
    second_raw: tuple[str, str]  # (node, attr) of its raw frame
    second_mask: tuple[str, str]  # (node, attr) of its mask
    image_refs: dict[str, tuple[str, str]]  # policy image channel -> (node, attr)
    # the contract's port sets for the rig's policy process (contract.py declares them; the
    # built plan is the fact they are pinned against here)
    policy_inputs: frozenset[str]
    policy_outputs: frozenset[str]
    extra_nodes: frozenset[str]
    collision_objects: frozenset[str]

    @property
    def mask_keys(self) -> frozenset[str]:
        return frozenset({"mask_left", self.second_mask[1]})


STEREO = Rig(
    task_id=STEREO_ID,
    layout=rs_lift_student(("left", "right")),
    dagger_yaml="dex_rl_dagger_cfg.yaml",
    graph_name="lift_distill",
    second_image="img_right",
    second_raw=("right_camera", "img_right_raw"),
    second_mask=("right_camera", "mask_right"),
    image_refs={
        "img_left": ("left_image_preproc", "out"),
        "img_right": ("right_image_preproc", "out"),
    },
    policy_inputs=contract.policy_inputs(("left", "right")),
    policy_outputs=contract.policy_outputs(0, ("left", "right")),
    extra_nodes=VISION_NODES | RIGHT_NODES,
    collision_objects=frozenset({"camera_left", "camera_right"}),
)
LEFT_WRIST = Rig(
    task_id=LEFT_WRIST_ID,
    layout=rs_lift_student(("left", "wrist")),
    dagger_yaml="dex_rl_dagger_left_wrist_cfg.yaml",
    graph_name="lift_distill_left_wrist",
    second_image="img_wrist",
    second_raw=("wrist_camera", "img_wrist_raw"),
    second_mask=("wrist_camera", "mask_wrist"),
    image_refs={
        "img_left": ("left_image_preproc", "out"),
        "img_wrist": ("wrist_image_preproc", "out"),
    },
    policy_inputs=contract.policy_inputs(("left", "wrist")),
    policy_outputs=contract.policy_outputs(0, ("left", "wrist")),
    extra_nodes=VISION_NODES | WRIST_NODES,
    collision_objects=frozenset({"camera_left"}),
)
RIGS = (STEREO, LEFT_WRIST)


def _cfg(task_id: str):
    return gym.spec(task_id).kwargs["env_cfg_entry_point"]()


@pytest.fixture(params=RIGS, ids=lambda rig: rig.task_id)
def student(request: pytest.FixtureRequest) -> tuple[SimpleNamespace, Program, Rig]:
    rig = request.param
    cfg = _cfg(rig.task_id)
    env = fake_env_for(cfg, N)
    return env, cfg.build_program(env), rig


@pytest.fixture
def left_wrist() -> tuple[SimpleNamespace, Program]:
    cfg = _cfg(LEFT_WRIST_ID)
    env = fake_env_for(cfg, N)
    return env, cfg.build_program(env)


def _pin(program: Program, name: str, value: torch.Tensor) -> None:
    program.graph.pin(program.graph.ref(name), value)


def _frame(num_envs: int, height: int, width: int, seed: int) -> torch.Tensor:
    """A deterministic raw camera frame, (N, H, W, 3) uint8, distinct per seed."""
    return (
        ((torch.arange(num_envs * height * width * 3) * 7 + seed) % 251)
        .to(torch.uint8)
        .reshape(num_envs, height, width, 3)
    )


def _mask(num_envs: int, height: int, width: int, seed: int) -> torch.Tensor:
    return (
        ((torch.arange(num_envs * height * width) + seed) % 3 == 0)
        .float()
        .reshape(num_envs, 1, height, width)
    )


def _seed_task_inputs(env: SimpleNamespace, program: Program, rig: Rig) -> None:
    """Replace the simulator's outputs (the RS teacher's seeds plus the rig's raw frames and
    masks); observation nodes run normally."""
    num_joints, action_dim = teacher_test.NUM_JOINTS, teacher_test.ACTION_DIM
    q = torch.arange(N * num_joints, dtype=torch.float32).reshape(N, num_joints) / 100
    second_height = WRIST_CAMERA["height"] if rig is LEFT_WRIST else FIXED_CAMERA["height"]
    for name, value in {
        "articulation.joint_pos": q,
        "articulation.joint_vel": q + 0.25,
        "articulation.measured_joint_torque": q + 0.5,
        "articulation.env_origins": torch.zeros(N, 3),
        "obj.object_root_pos": teacher_test.OBJECT_POS.clone(),
        "obj.object_root_quat": torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(N, 4).clone(),
        "obj.object_root_vel": torch.arange(N * 6, dtype=torch.float32).reshape(N, 6) / 10,
        "obj.object_mass": torch.ones(N, 1),
        "fabric.fabric_q": q + 1,
        "fabric.fabric_qd": q + 2,
        "fabric.fabric_qdd": q + 3,
        "adr_stepper.adr_level": torch.tensor(0.0),
        "last_actions.last_actions": torch.linspace(-1, 1, N * action_dim).reshape(N, action_dim),
        # the mesh surface query has no CPU stand-in here: the distances are inputs
        "hand2obj_dist.dists": teacher_test.HAND_OBJECT_DISTS.clone(),
        "left_camera.img_left_raw": _frame(
            N, FIXED_CAMERA["height"], FIXED_CAMERA["width"], seed=1
        ),
        "left_camera.mask_left": _mask(N, FIXED_CAMERA["height"], FIXED_CAMERA["width"], seed=1),
        ".".join(rig.second_raw): _frame(N, second_height, FIXED_CAMERA["width"], seed=2),
        ".".join(rig.second_mask): _mask(N, second_height, FIXED_CAMERA["width"], seed=2),
    }.items():
        _pin(program, name, value)
    for name in ("adr", "static", "noise_params", "episode", "dwell", "success_metric"):
        program.graph.nodes[name].reset()


def _to_policy_image(raw: torch.Tensor) -> torch.Tensor:
    """The preprocessing both eyes keep upright: BHWC uint8 -> BCHW float [0, 1], no flip."""
    return raw.permute(0, 3, 1, 2).float() / 255.0


def _load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        loaded = yaml.safe_load(stream)
    assert isinstance(loaded, dict), path
    return loaded


# ── registration and cfg values ──────────────────────────────────────────────


def test_registered_as_a_dagger_student_of_the_rs_lift_teacher(student) -> None:
    env, _, rig = student
    kwargs = gym.spec(rig.task_id).kwargs
    assert set(kwargs) == {"env_cfg_entry_point", "dex_rl_dagger_entry_point_cfg", TASK_TREES_KWARG}
    assert kwargs["dex_rl_dagger_entry_point_cfg"] == f"{AGENTS_PACKAGE}:{rig.dagger_yaml}"
    cfg, teacher = env.cfg, _cfg(TEACHER_ID)
    assert isinstance(cfg, DextrahRizonSharpaLiftProgramEnvCfg)
    for field in SHARED_TASK_FIELDS:
        assert getattr(cfg, field) == getattr(teacher, field), field
    # the student trains with the finger-curl penalty always on; the teacher gates at 0.10
    assert (cfg.finger_curl_gate.min_dist, teacher.finger_curl_gate.min_dist) == (None, 0.10)
    assert cfg.program_inputs()["finger_curl_gate_min_dist"] is None
    # the student spawns objects from the shared prototypes, the family default
    assert cfg.objects.spawn_per_env is teacher.objects.spawn_per_env is False
    assert teacher.cameras == {}
    assert ("right" in cfg.cameras) is (rig is STEREO)


def test_fixed_cameras_are_the_measured_stereo_calibration(student) -> None:
    """The cell's left + center eyes use measured K resized from the 320x240
    calibration, both upright; the left + wrist student keeps the left eye alone with the same
    calibration. Every value reaches the camera node."""
    env, program, rig = student
    jitter = {"left": (3.0, 0.03), "right": (2.0, 0.003)}
    for name in ("left", "right") if rig is STEREO else ("left",):
        cam = env.cfg.cameras[name]
        assert cam.camera == ("left" if name == "left" else "center")
        rot, pos = jitter[name]
        assert program.graph.nodes[f"{name}_camera"].cfg == rs_stereo_eye_node_cfg(
            name,
            img_width=160,
            img_height=120,
            rand_rot_range_deg=rot,
            rand_pos_range_m=pos,
            renderer_cfg=env.cfg.renderer_cfg,
        )


@pytest.mark.parametrize("rig", RIGS, ids=lambda rig: rig.task_id)
def test_fixed_eye_depth_clip_far_override_reaches_the_camera_node(rig: Rig) -> None:
    """``env.cameras.left.depth_clip_far`` is a public override the launch gate accepts
    (``test_lift_program_overrides.py``). The clip sets the USD clipping_range and the
    ``_read_depth`` clamp the mask threshold is compared under; the program re-spells the
    calibration into ``CameraSourceNodeCfg`` field by field and the clip must be among them — at the default
    (2.0 on both cfgs) an omission is invisible, so this pins a non-default."""
    cfg = _cfg(rig.task_id)
    assert cfg.cameras["left"].depth_clip_far == 2.0
    cfg.cameras["left"] = cfg.cameras["left"].replace(depth_clip_far=3.0)
    program = cfg.build_program(fake_env_for(cfg, N))
    assert program.graph.nodes["left_camera"].cfg.depth_clip_far == 3.0


def test_wrist_camera_is_the_mounted_basler(left_wrist) -> None:
    """The hand-mounted camera rides ``wrist_camera_optical_frame`` at
    robot-control's calibrated offset, renders 160x100 (the sensor's 16:10 field of view) with
    its measured K, and reaches the policy at that size, with no letterbox canvas (the program
    has no such knob)."""
    env, program = left_wrist
    wrist = env.cfg.cameras["wrist"]
    mount = mounted_camera_params(RIZON_SHARPA_CELL.cameras["wrist"])
    assert wrist.camera == "wrist"
    assert WRIST_CAMERA_LINK == "wrist_camera_optical_frame"
    assert mount.parent_body == WRIST_CAMERA_LINK
    assert (wrist.img_width, wrist.img_height) == (WRIST_CAMERA["width"], WRIST_CAMERA["height"])
    assert mount.intrinsic_matrix == RIZON_WRIST_INTRINSIC_MATRICES["wrist"]
    n = program.graph.nodes
    node_cfg = n["wrist_camera"].cfg
    for field in (
        "data_types",
        "img_width",
        "img_height",
        "depth_clip_far",
        "flip",
        "rand_rot_range_deg",
        "rand_pos_range_m",
    ):
        assert getattr(node_cfg, field) == getattr(wrist, field), field
    assert node_cfg.mask_depth_threshold == wrist.mask.threshold_m
    assert (node_cfg.parent_link, node_cfg.pos, node_cfg.quat_xyzw) == (
        mount.parent_body,
        mount.mount_pos,
        mount.mount_quat,
    )
    for field in (
        "focal_length_mm",
        "horizontal_aperture_mm",
        "intrinsic_matrix",
        "intrinsics_source_resolution",
    ):
        assert getattr(node_cfg, field) == getattr(mount, field), field
    # the preproc takes the wrist frame at its render height and pads nothing; no cfg has a canvas
    assert n["wrist_image_preproc"].cfg.frame_height == wrist.img_height == WRIST_CAMERA["height"]
    assert not hasattr(env.cfg, "wrist_camera_canvas_height")
    assert not hasattr(_cfg(STEREO_ID), "wrist_camera_canvas_height")
    # the stereo student has no wrist: the camera field exists on the left + wrist leaf alone
    assert "wrist" not in _cfg(STEREO_ID).cameras


def test_a_stream_naming_no_cell_camera_is_refused_by_name() -> None:
    cfg = _cfg(LEFT_WRIST_ID)
    cfg.cameras["wrist"] = cfg.cameras["wrist"].replace(camera="nope")
    with pytest.raises(ValueError, match=r"names cell camera 'nope'; the 'rizon4s_sharpa' cell"):
        cfg.build_program(fake_env_for(cfg, N))


def test_wrist_render_size_keeps_the_sensor_aspect_at_build() -> None:
    """A hydra override of ``env.cameras.wrist.img_width`` / ``img_height`` lands after the
    module-import check, so ``build_program`` re-runs the sensor-aspect rule: 160x120 (4:3)
    would otherwise render a field of view
    the measured rectified 640x400 K does not describe."""
    cfg = _cfg(LEFT_WRIST_ID)
    cfg.cameras["wrist"] = cfg.cameras["wrist"].replace(img_height=FIXED_CAMERA["height"])
    with pytest.raises(ValueError, match=r"160x120 does not keep the sensor aspect ratio 640x400"):
        cfg.build_program(fake_env_for(cfg, N))


# The camera nodes' range guards (``require_camera_ranges``): a non-positive focal length,
# aperture or far clip, and a mask threshold outside (0, depth_clip_far]. The threshold case is
# the one that bites — ``_read_depth`` clamps the depth to the clip and ``refresh`` compares the
# raw threshold, so a threshold the clamp can never reach builds and publishes an all-zero wrist
# mask: the student's background replacement silently stops on the wrist stream while the left
# eye keeps it. The calibration is 1.9 m under a 2.0 m clip. The fixed eyes run the same guards:
# their clip is a live override, which makes the same silent all-zero ``mask_left`` reachable by
# Hydra.
MASK_RANGE_CASES = [
    pytest.param(
        {"mask_depth_threshold": 3.0},
        r"mask_depth_threshold must be None or within \(0, depth_clip_far=2\.0\] \(got 3\.0\)",
        id="threshold-above-clip",
    ),
    pytest.param(
        {"depth_clip_far": 1.5},
        r"mask_depth_threshold must be None or within \(0, depth_clip_far=1\.5\] \(got 1\.9\)",
        id="clip-below-threshold",
    ),
    pytest.param(
        {"mask_depth_threshold": 0.0},
        r"mask_depth_threshold must be None or within \(0, depth_clip_far=2\.0\] \(got 0\.0\)",
        id="threshold-zero",
    ),
]
POSITIVE_CASES = [
    pytest.param(
        {"focal_length_mm": -1.0},
        r"focal_length_mm must be positive and finite \(got -1\.0\)",
        id="focal-negative",
    ),
    pytest.param(
        {"horizontal_aperture_mm": 0.0},
        r"horizontal_aperture_mm must be positive and finite \(got 0\.0\)",
        id="aperture-zero",
    ),
    pytest.param(
        {"depth_clip_far": 0.0},
        r"depth_clip_far must be positive and finite \(got 0\.0\)",
        id="clip-zero",
    ),
]
# A fixed eye's non-optional depth clip rejects Hydra's null at type validation.
FIXED_NONE_CASES = [
    pytest.param(
        {"depth_clip_far": None},
        r"CameraSourceNodeCfg.depth_clip_far: expected float, got NoneType None",
        id="clip-none",
    ),
]
# The fixed eyes' stand-in: the same threshold and clip, a 2x2 upright mono frame.
FIXED_NODE_FIELDS = dict(
    name="left",
    parent_link=None,
    data_types=("rgb",),
    pos=(0.0, 0.0, 0.0),
    quat_xyzw=(0.0, 0.0, 0.0, 1.0),
    img_width=2,
    img_height=2,
    focal_length_mm=10.0,
    horizontal_aperture_mm=10.0,
    depth_clip_far=2.0,
    mask_depth_threshold=1.9,
    flip="none",
    rand_rot_range_deg=0.0,
    rand_pos_range_m=0.0,
    intrinsic_matrix=None,
    intrinsics_source_resolution=None,
    renderer_cfg=None,
    lens=PinholeLens(),
)


@pytest.mark.parametrize(("override", "match"), MASK_RANGE_CASES + POSITIVE_CASES)
def test_mounted_camera_node_refuses_invalid_ranges(override: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        CameraSourceNodeCfg(
            **{**FIXED_NODE_FIELDS, "name": "wrist", "parent_link": "mount", **override}
        )


@pytest.mark.parametrize(("override", "match"), MASK_RANGE_CASES + POSITIVE_CASES)
def test_fixed_camera_node_refuses_the_ranges_the_wrist_refuses(override: dict, match: str) -> None:
    """The fixed eyes' node runs the same guards (``require_camera_ranges``, one source for both
    program cameras)."""
    env = SimpleNamespace(profile=None, scene=SimpleNamespace(env_origins=torch.zeros(N, 3)))
    with pytest.raises(ValueError, match=match):
        with build("fixed_camera_guards", info=Info(N, "cpu")):
            tick = Tick()
            CameraSourceNodeCfg(**{**FIXED_NODE_FIELDS, **override}).make(
                env, parent=None, refresh_on=tick.tick
            )


@pytest.mark.parametrize(("override", "match"), FIXED_NONE_CASES)
def test_fixed_camera_node_refuses_null_depth_clip(override: dict[str, None], match: str) -> None:
    with pytest.raises(TypeError, match=match):
        CameraSourceNodeCfg(**{**FIXED_NODE_FIELDS, **override})


class _PoseRecordingCameraSim:
    """The camera's simulator side: a sensor that records its last pose write."""

    def __init__(self) -> None:
        self.written: dict[str, torch.Tensor] = {}

    def make_sensor(self, node: CameraSourceNode, camera_cfg: object) -> SimpleNamespace:
        return SimpleNamespace(set_world_poses=lambda **kwargs: self.written.update(kwargs))


def test_mono_fixed_camera_first_reset_and_absent_eye() -> None:
    """First and subset resets write only this camera's pose, including nonzero env origins."""
    from tests.program.fakes import _fake_distill_env

    env = _fake_distill_env()
    origins = torch.arange(N * 3, dtype=torch.float32).reshape(N, 3)
    env.scene = SimpleNamespace(env_origins=origins, sensors={})
    position = (0.1, 0.2, 0.3)
    sim = _PoseRecordingCameraSim()
    written = sim.written
    with build("mono_fixed_camera", profile=env.profile, info=Info(N, "cpu")) as graph:
        camera = CameraSourceNodeCfg(
            **{**FIXED_NODE_FIELDS, "pos": position, "renderer_cfg": DextrahRendererCfg().default}
        ).make(env, parent=None, refresh_on=Tick().tick, name="left_camera", sim_io=sim)
    camera.setup_scene()
    camera.reset(torch.arange(N))
    expected = torch.tensor([*position, 0.0, 0.0, 0.0, 1.0]).expand(N, -1)
    torch.testing.assert_close(camera.camera_left_transform, expected)
    torch.testing.assert_close(written["positions"], torch.tensor(position) + origins)
    ids = torch.tensor([3, 1])
    camera.reset(ids)
    torch.testing.assert_close(written["positions"], torch.tensor(position) + origins[ids])
    torch.testing.assert_close(camera.camera_left_transform, expected)
    for attr in ("img_right_raw", "mask_right", "camera_right_transform"):
        with pytest.raises(GraphError, match=attr):
            graph.ref(f"left_camera.{attr}")


@pytest.mark.parametrize("rig", RIGS, ids=lambda rig: rig.task_id)
@pytest.mark.parametrize(("override", "match"), MASK_RANGE_CASES)
def test_students_refuse_an_out_of_range_fixed_eye_mask_at_build(
    rig: Rig, override: dict, match: str
) -> None:
    """``env.cameras.left.mask.threshold_m`` and ``depth_clip_far`` are both lift experiment
    settings the launch gate accepts (``test_lift_program_overrides.py``); the clip reaches
    the node, so a clip under the calibration's 1.9 m threshold would clamp every pixel
    below it and publish an all-zero ``mask_left`` — refused at build, as the wrist is."""
    cfg = _cfg(rig.task_id)
    stream = cfg.cameras["left"]
    assert (stream.mask.threshold_m, stream.depth_clip_far) == (1.9, 2.0)
    if "mask_depth_threshold" in override:
        stream.mask.threshold_m = override["mask_depth_threshold"]
        if stream.mask.threshold_m == 0:
            match = "DepthCameraMaskCfg.threshold_m must be finite and positive"
    else:
        stream.depth_clip_far = override["depth_clip_far"]
    with pytest.raises(ValueError, match=match):
        cfg.build_program(fake_env_for(cfg, N))


@pytest.mark.parametrize(("override", "match"), MASK_RANGE_CASES)
def test_left_wrist_student_refuses_an_out_of_range_wrist_mask_at_build(
    override: dict, match: str
) -> None:
    """The nested field is public — a Hydra override of ``env.cameras.wrist.mask.threshold_m``
    or ``depth_clip_far`` lands after construction and ``task/vision.py`` passes it straight to
    the node — so the registered student's build is where the refusal must come from."""
    cfg = _cfg(LEFT_WRIST_ID)
    stream = cfg.cameras["wrist"]
    assert (stream.mask.threshold_m, stream.depth_clip_far) == (1.9, 2.0)
    if "mask_depth_threshold" in override:
        stream.mask.threshold_m = override["mask_depth_threshold"]
        if stream.mask.threshold_m == 0:
            match = "DepthCameraMaskCfg.threshold_m must be finite and positive"
    else:
        stream.depth_clip_far = override["depth_clip_far"]
    with pytest.raises(ValueError, match=match):
        cfg.build_program(fake_env_for(cfg, N))


# ── the built graph ──────────────────────────────────────────────────────────


def test_registered_node_set_and_contract(student) -> None:
    _, program, rig = student
    assert program.graph.name == rig.graph_name
    assert set(program.graph.nodes) == TEACHER_NODES | rig.extra_nodes
    check_contract(program.graph)


def test_image_stream_handles_follow_the_declared_rig(student) -> None:
    env, program, _ = student
    names = set(program.graph.nodes)
    for name in ("left", "right", "wrist"):
        assert ImageStreamHandle.present(names, name) is (name in env.cfg.cameras)
        if name in env.cfg.cameras:
            assert ImageStreamHandle.resolve(program, name).flip == "none"
        else:
            with pytest.raises(KeyError, match=f"{name}_image_preproc"):
                ImageStreamHandle.resolve(program, name)


def test_fabric_collides_with_the_fixed_cameras_only(student) -> None:
    """A collision box per fixed eye; the wrist camera has none because the
    fabric's own robot spheres cover the hand it rides."""
    _, program, rig = student
    assert set(program.graph.nodes["fabric"].cfg.camera_collisions) == rig.collision_objects


# ── observation roles ────────────────────────────────────────────────────────


def test_roles_are_ordered_dict_channels(student) -> None:
    env, program, rig = student
    obs = program.observation_refs()
    assert tuple(obs) == ("policy", "critic", "teacher")
    bindings: dict[str, str] = {}
    for role, layout in rig.layout.roles.items():
        assert isinstance(obs[role], dict), role
        assert tuple(obs[role]) == layout.names
        for name, ref in obs[role].items():
            assert isinstance(ref, TensorRef)
            key = program.graph.ref_key(ref)
            assert bindings.setdefault(name, key) == key, name
    rig.layout.check(obs)
    assert tuple(obs["policy"])[:2] == ("img_left", rig.second_image)
    for name, (node, attr) in rig.image_refs.items():
        assert bindings[name] == f"{node}.{attr}", name
    # the teacher role is the RS lift teacher's policy, channel for channel and ref for ref
    teacher_cfg = _cfg(TEACHER_ID)
    teacher = teacher_cfg.build_program(fake_env_for(teacher_cfg, N))
    teacher_obs = teacher.observation_refs()["policy"]
    assert tuple(obs["teacher"]) == tuple(teacher_obs) == RS_LIFT_TEACHER.roles["policy"].names
    assert {name: bindings[name] for name in obs["teacher"]} == {
        name: teacher.graph.ref_key(ref) for name, ref in teacher_obs.items()
    }


def test_channel_values_follow_the_layouts(student) -> None:
    env, program, rig = student
    _seed_task_inputs(env, program, rig)
    obs, aux = program.get_observations()
    n = program.graph.nodes
    # the state roles pack their channels in layout order, each at its declared width
    for role in ("teacher", "critic"):
        channels, layout = obs[role], rig.layout.roles[role]
        assert tuple(channels) == layout.names, role
        for part in layout.parts:
            assert channels[part.name].shape == (N, part.width), part.name
        packed = torch.cat([channels[name] for name in layout.names], dim=-1)
        assert packed.shape == (N, layout.width()), role
    # the student's state columns are the teacher's same-named channels
    policy = obs["policy"]
    assert tuple(policy) == ("img_left", rig.second_image, *STATE_CHANNELS)
    for name in STATE_CHANNELS:
        assert torch.equal(policy[name], obs["teacher"][name]), name
    # the images: upright, [0, 1] float, channels first, each at its own camera's render size
    height, width = FIXED_CAMERA["height"], FIXED_CAMERA["width"]
    assert torch.equal(policy["img_left"], _to_policy_image(n["left_camera"].img_left_raw))
    assert policy["img_left"].shape == (N, 3, height, width)
    second_camera = WRIST_CAMERA if rig is LEFT_WRIST else FIXED_CAMERA
    second_raw = _to_policy_image(getattr(n[rig.second_raw[0]], rig.second_raw[1]))
    assert torch.equal(policy[rig.second_image], second_raw)
    assert second_raw.shape == (N, 3, second_camera["height"], second_camera["width"])
    # aux_info: the aux-loss target and one depth mask per image, at the render size
    assert set(aux) == {"object_pos"} | rig.mask_keys
    assert torch.equal(aux["object_pos"], n["object_state"].object_pos)
    assert aux["object_pos"].shape == (N, 3)
    assert torch.equal(aux["mask_left"], n["left_camera"].mask_left)
    assert aux["mask_left"].shape == (N, 1, height, width)
    second_mask = aux[rig.second_mask[1]]
    assert torch.equal(second_mask, getattr(n[rig.second_mask[0]], rig.second_mask[1]))
    assert second_mask.shape == (N, 1, second_raw.shape[2], width)


# ── the deployment plan ──────────────────────────────────────────────────────


def test_deploy_plan_names_the_rigs_streams(student) -> None:
    """The built plan's policy process is the contract's port set for the rig — the stereo
    sets, or the left + wrist sets ``contract.py`` derives from them, so those constants and the
    built plan cannot drift apart unnoticed."""
    _, program, rig = student
    handle = PlanHandle.find(program)
    assert handle is not None
    policy, fabric = handle.robot_processes()
    assert (policy.name, fabric.name) == ("policy", "fabric")
    assert [proc.name for proc in handle.processes] == ["policy", "fabric", "sim"]
    assert validate_deployment(program.graph, program.deployment_plan) == program.deployment_regions
    assert set(policy.inputs) == rig.policy_inputs
    assert set(policy.outputs) == rig.policy_outputs
    raw_port = f"{rig.second_image}_raw"
    assert raw_port in rig.policy_inputs and rig.second_image in rig.policy_outputs
    key = program.graph.ref_key
    assert key(policy.inputs["img_left_raw"]) == "left_camera.img_left_raw"
    assert key(policy.inputs[raw_port]) == ".".join(rig.second_raw)
    for name, (node, attr) in rig.image_refs.items():
        assert key(policy.outputs[name]) == f"{node}.{attr}", name


# ── the agent yamls ──────────────────────────────────────────────────────────


def test_left_wrist_dagger_yaml_encodes_each_camera_on_its_own() -> None:
    """The intended diffs vs the stereo student: one single-view encoder per camera, both on
    the warmup schedule, fused as two views; everything else stays in lockstep (modulo the
    wrist key)."""
    stereo = _load_yaml(AGENTS_DIR / STEREO.dagger_yaml)
    text = (AGENTS_DIR / LEFT_WRIST.dagger_yaml).read_text(encoding="utf-8")
    assert "img_right" not in text
    graph = yaml.safe_load(text)["policy"]["graph"]
    for name, image, tokens in (
        ("left_encoder", "img_left", "left_tokens"),
        ("wrist_encoder", "img_wrist", "wrist_tokens"),
    ):
        assert graph[name] == {
            "_include": "dexrl:blocks/encoders/image_encoder.yaml",
            "inputs": [image],
            "outputs": [tokens],
            "freeze": True,
        }
    assert graph["stereo_fusion"]["inputs"] == ["left_tokens", "wrist_tokens"]
    # put the stereo student's shared encoder back and the two documents are equal
    normalized = yaml.safe_load(text.replace("img_wrist", "img_right"))
    normalized_graph, stereo_graph = normalized["policy"]["graph"], stereo["policy"]["graph"]
    del normalized_graph["left_encoder"], normalized_graph["wrist_encoder"]
    normalized_graph["stereo_resnet"] = stereo_graph["stereo_resnet"]
    normalized_graph["stereo_fusion"]["inputs"] = stereo_graph["stereo_fusion"]["inputs"]
    assert normalized["algo_cfg"]["warmup"] == {"left_encoder": 5000, "wrist_encoder": 5000}
    normalized["algo_cfg"]["warmup"] = stereo["algo_cfg"]["warmup"]
    assert normalized == stereo


def test_fisheye_wrist_dagger_yaml_differs_from_the_left_wrist_student_only_as_declared() -> None:
    """The intended diffs vs the left+wrist student: the one-step DAgger settings the stereo
    recipe passes, no background replacement (the fisheye stream has no depth to mask) and so no
    background dir or backgrounds tree, and mixed precision with evaluation video, as the RS
    FMB vision students train; everything else stays in lockstep."""
    left_wrist = _load_yaml(AGENTS_DIR / LEFT_WRIST.dagger_yaml)
    fisheye = _load_yaml(AGENTS_DIR / "dex_rl_dagger_fisheye_wrist_cfg.yaml")
    one_step = load_recipe(str(recipe_path("rizon_sharpa_lift_distill_stereo"))).hydra_args
    algo, background = fisheye["algo_cfg"], fisheye["embedding"]["augmentation"]["background"]
    assert fisheye["rollout_horizon"] == one_step["rollout_horizon"]
    for key in ("seq_length", "num_epochs", "minibatch_size"):
        assert algo[key] == one_step[f"algo_cfg.{key}"], key
    assert algo["amp"] is True and background["enabled"] is False
    assert fisheye.pop("evaluation")["video"]["enabled"] is True
    fisheye["rollout_horizon"] = left_wrist["rollout_horizon"]
    for key in ("seq_length", "num_epochs", "minibatch_size", "amp"):
        algo[key] = left_wrist["algo_cfg"][key]
    assert "dir" not in background and "asset_trees" not in fisheye
    background["enabled"] = True
    background["dir"] = left_wrist["embedding"]["augmentation"]["background"]["dir"]
    fisheye["asset_trees"] = left_wrist["asset_trees"]
    assert fisheye == left_wrist


@pytest.mark.parametrize("rig", RIGS, ids=lambda rig: rig.task_id)
def test_dagger_yaml_mirrors_its_layout(rig: Rig) -> None:
    cfg = _load_yaml(AGENTS_DIR / rig.dagger_yaml)
    groups = cfg["obs_groups"]
    assert groups["obs"] == list(rig.layout.roles["policy"].names)
    assert groups["states"] == list(rig.layout.roles["critic"].names)
    assert (
        groups["teacher"]
        == list(rig.layout.roles["teacher"].names)
        == list(RS_LIFT_TEACHER.roles["policy"].names)
    )
    assert list(cfg["policy"]["obs_specs"]) == groups["obs"]
    assert cfg["algo_cfg"]["vision_obs_keys"] == ["img_left", rig.second_image]
    ignore_keys = cfg["algo_cfg"]["normalization"]["obs"]["ignore_keys"]
    expected = {"object_goal", "img_left", rig.second_image}
    assert set(ignore_keys) == expected and len(ignore_keys) == len(expected)


# ── the recipes ──────────────────────────────────────────────────────────────


def test_stereo_recipe_selects_the_student_and_requires_a_teacher() -> None:
    recipe = load_recipe(str(recipe_path("rizon_sharpa_lift_distill_stereo")))
    assert recipe.cli_args["task"] == STEREO_ID
    assert recipe.cli_args["config_path"] == str(
        (AGENTS_DIR / STEREO.dagger_yaml).relative_to(REPO_ROOT)
    )
    assert recipe.cli_args["experiment_name"] == "rs_lift_program_distill_stereo"
    assert recipe.cli_args["teacher_ckpt"] == "???"
    assert "env.objects.spawn_per_env" not in recipe.hydra_args
