"""The two Rizon-Sharpa FMB students: the vision student
(``Dextrah-RizonSharpa-Cspace-FMB-Distill-Vision-Program``) and the visuotactile student
(``Dextrah-RizonSharpa-Cspace-FMB-Distill-Visuotactile-Program``), ``VisionDistillInsertionTask``
and ``VisuotactileDistillInsertionTask`` factories on the RS cell over the
FMB teacher's task. The CPU half builds both through the fakes; the ``gpu`` half builds each
on the simulator, cameras (and tactile) live, in a child process.

The channels are the student agent yamls'
(``src/dextrah/envs/rizon_sharpa/insertion/fmb/agents/dex_rl_cspace_fmb_distill_vision_cfg.yaml`` and
``dex_rl_cspace_fmb_distill_visuotactile_cfg.yaml``) ``obs_groups`` — no critic
(``states: []``), the teacher group the FMB teacher's policy; the aux labels are the
FMB students' (``peg_tight_keypoints_flat`` the one the yamls' aux head learns); the
camera is the RS lift student's stereo rig at the dex-rl FMB student recipes' resolution and
randomization (their ``hydra_args``);
the tactile rig is the cell's on the peg (authored at the object source's
``object/grasp_object``), its anchors FK of the noisy joints.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch
import yaml
from dex_tensors.engine import DeployBuild, InertNode, Program

import dextrah.envs.rizon_sharpa.insertion.fmb.gym_setup  # noqa: F401  (gym registration)
import dextrah.envs.rizon_sharpa.lift.gym_setup  # noqa: F401  (gym registration)
from dextrah.assets.trees import TASK_TREES_KWARG
from dextrah.envs.program_env_cfg import assemble_runtime_cfg
from dextrah.envs.rizon_sharpa.insertion.fmb.obs_layouts import (
    RS_FMB_VISION_STUDENT,
    RS_FMB_VISUOTACTILE_STUDENT,
)
from dextrah.envs.rizon_sharpa.insertion.fmb.program_env_cfg import (
    DextrahRizonSharpaCspaceFMBProgramEnvCfg,
)
from dextrah.envs.rizon_sharpa.insertion.fmb.spec import RIZON_SHARPA_FMB_INSERTION
from dextrah.envs.rizon_sharpa.insertion.obs_layouts import RS_FMB_TEACHER
from dextrah.nodes.contact import ContactBinaryNode
from dextrah.nodes.goal import InsertionGoalNode
from dextrah.nodes.keypoint import KeypointNode, ObjectRot6dNode
from dextrah.nodes.kinematics import FKBodyPoseNode
from dextrah.nodes.scene.mesh_object import MESH_OBJECT_PRIM_TEMPLATE
from dextrah.nodes.scene.visual_randomization import VisualRandomizationNode
from dextrah.nodes.tactile import (
    SharpaTactileSourceNode,
    TactileAnchorNode,
    TactilePreprocNode,
)
from dextrah.program import contract
from dextrah.program.contract import PlanHandle, check_contract
from dextrah.program.deploy import validate_deployment
from dextrah.program.obs_layout import ObsLayout, ObsPart, RoleObs
from dextrah.robots.base import create_action_layout
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from dextrah.tasks.insertion import (
    build_insertion_vision_distill_program,
    build_insertion_visuotactile_distill_program,
)
from dextrah.training.launch import REPO_ROOT
from tests.program.conftest import fake_env_for
from tests.program.cpu_boundary import apply_cpu_boundary
from tests.program.fakes import (
    TACMAP_SIDE,
    fixed_tactile_maps,
    rs_stereo_eye_node_cfg,
    sensor_blurred,
)

N = 4
VISION_ID = "Dextrah-RizonSharpa-Cspace-FMB-Distill-Vision-Program"
VISUOTACTILE_ID = "Dextrah-RizonSharpa-Cspace-FMB-Distill-Visuotactile-Program"
TEACHER_ID = "Dextrah-RizonSharpa-Cspace-FMB-Program"
LIFT_STUDENT_ID = "Dextrah-RizonSharpa-Lift-Distill-Program"
AGENTS_DIR = REPO_ROOT / "src/dextrah/envs/rizon_sharpa/insertion/fmb/agents"

# The student's state channels (the yamls' obs after the images).
STATE = ("joint_pos_noisy", "arm_0_fk_pos_noisy", "fabric_q")
IMAGES = ("img_left", "img_right")
TACTILE = ("sharpa_tactile_deform", "sharpa_tactile_anchor_xyz")
# The camera fields the dex-rl FMB student recipes set (``env.camera_<field>`` hydra_args, both
# recipes); every other value is the RS lift student's rig.
FMB_CAMERA_FIELDS = ("img_width", "img_height", "rand_rot_range_deg", "rand_pos_range_m")
# The aux labels (aux_info keys) the FMB students publish, then the masks the background
# augmentation reads.
AUX_LABELS = (
    "object_pos",
    "object_rot_6d",
    "peg_keypoints_flat",
    "peg_tight_keypoints_flat",
    "board_pos",
    "fingertip_contact_forces",
    "fingertip_contact_binary",
    "object_target_contact_force",
    "object_target_contact_binary",
)
MASKS = ("mask_left", "mask_right")
# The five tactile labels, per finger: (N, 5) summaries, (N, 5, 3) / (N, 5, 9) anchors.
FINGERS = len(RIZON_SHARPA_CELL.hands["primary"].tactile.finger_order)
TACTILE_AUX_SHAPES = {
    "sharpa_tactile_deform_max": (FINGERS,),
    "sharpa_tactile_deform_mean": (FINGERS,),
    "sharpa_tactile_contact": (FINGERS,),
    "sharpa_tactile_anchor_xyz": (FINGERS, 3),
    "sharpa_tactile_anchor_pose6d": (FINGERS, 9),
}
# the peg where the object source authors it
TACTILE_TARGET = MESH_OBJECT_PRIM_TEMPLATE.format(".*")
VISION_NODES = frozenset(
    {
        "left_camera",
        "right_camera",
        "left_image_preproc",
        "right_image_preproc",
        "visual_randomization",
    }
)


@dataclass(frozen=True)
class Student:
    task_id: str
    layout: RoleObs
    agent_yaml: str
    graph_name: str
    builder: object
    tactile: bool

    @property
    def policy_names(self) -> tuple[str, ...]:
        return (*IMAGES, *(TACTILE if self.tactile else ()), *STATE)


VISION = Student(
    task_id=VISION_ID,
    layout=RS_FMB_VISION_STUDENT,
    agent_yaml="dex_rl_cspace_fmb_distill_vision_cfg.yaml",
    graph_name="insertion_distill_vision",
    builder=build_insertion_vision_distill_program,
    tactile=False,
)
VISUOTACTILE = Student(
    task_id=VISUOTACTILE_ID,
    layout=RS_FMB_VISUOTACTILE_STUDENT,
    agent_yaml="dex_rl_cspace_fmb_distill_visuotactile_cfg.yaml",
    graph_name="insertion_distill_visuotactile",
    builder=build_insertion_visuotactile_distill_program,
    tactile=True,
)
STUDENTS = (VISION, VISUOTACTILE)

# The policy process's ports: the robot's joints, cameras (and TacMap bytes) and the fabric
# position in; the student's channels — joint_pos_noisy and fabric_q are the q and fabric_q
# inputs themselves — and the fabric targets out.
POLICY_INPUTS = {
    "q",
    "qd",
    "img_left_raw",
    "img_right_raw",
    "fabric_q",
    "policy_actions",
}
POLICY_OUTPUTS = {
    "img_left",
    "img_right",
    "arm_0_fk_pos_noisy",
    "arm_target",
    "hand_target",
}
TACTILE_INPUTS = {"sharpa_tactile_deform_raw"}
TACTILE_OUTPUTS = set(TACTILE)


def _cfg(task_id: str):
    return gym.spec(task_id).kwargs["env_cfg_entry_point"]()


def _build(task_id: str) -> tuple[SimpleNamespace, Program]:
    cfg = _cfg(task_id)
    env = fake_env_for(cfg, N)
    return env, cfg.build_program(env)


def _one(program: Program, kind: type) -> tuple[str, object]:
    """The program's one node of ``kind``, with its name."""
    found = [(name, node) for name, node in program.graph.nodes.items() if isinstance(node, kind)]
    assert len(found) == 1, f"{kind.__name__}: {[name for name, _ in found]}"
    return found[0]


def _load_yaml(path: Path) -> dict:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict), path
    return loaded


def _frame(height: int, width: int, seed: int) -> torch.Tensor:
    """A deterministic raw camera frame, (N, H, W, 3) uint8, distinct per seed."""
    return (
        ((torch.arange(N * height * width * 3) * 7 + seed) % 251)
        .to(torch.uint8)
        .reshape(N, height, width, 3)
    )


def _ready(
    env: SimpleNamespace,
    program: Program,
    student: Student,
    monkeypatch: pytest.MonkeyPatch,
    *,
    adr_level: float = 0.0,
) -> dict:
    """Pin the case's stand-ins with distinct frames, masks, contact forces and TacMap bytes on
    top, run the dry cycle at the cfg's decimation, and return the pinned values."""
    from tests.program.cases import (
        rizon_sharpa_fmb_distill_vision,
        rizon_sharpa_fmb_distill_visuotactile,
    )

    case = (
        rizon_sharpa_fmb_distill_visuotactile
        if student.tactile
        else rizon_sharpa_fmb_distill_vision
    ).CASE
    cam = env.cfg.cameras["left"]
    h, w = cam.img_height, cam.img_width
    values = case.cut_values(N)
    values |= {
        "adr_stepper.adr_level": torch.tensor(adr_level),
        "left_camera.img_left_raw": _frame(h, w, seed=1),
        "right_camera.img_right_raw": _frame(h, w, seed=2),
        "left_camera.mask_left": (torch.arange(N * h * w) % 3 == 0).float().reshape(N, 1, h, w),
        "right_camera.mask_right": (torch.arange(N * h * w) % 5 == 0).float().reshape(N, 1, h, w),
        # straddle the aux contact-label threshold (0.1 N) on both sides
        "contact_sensors.fingertip_contact_forces": torch.linspace(0.0, 0.2, N * 6).reshape(N, 6),
        "contact_sensors.object_target_contact_scalar": torch.tensor([0.0, 0.05, 0.1, 0.5]),
    }
    if student.tactile:
        side = math.ceil(TACMAP_SIDE / env.cfg.tactile.resolution_step)
        raw = fixed_tactile_maps(N, FINGERS, side, side, seed=3)
        values |= {
            "sharpa_tactile.sharpa_tactile_deform_raw": raw,
            "sharpa_tactile.sharpa_tactile_deform_max": raw.float().amax(dim=(2, 3)) / 255,
            "sharpa_tactile.sharpa_tactile_deform_mean": raw.float().mean(dim=(2, 3)) / 255,
            "sharpa_tactile.sharpa_tactile_contact": (raw.amax(dim=(2, 3)) >= 1).float(),
        }
    apply_cpu_boundary(program, monkeypatch)
    for key, value in values.items():
        program.graph.pin(program.graph.ref(key), value)
    actions = torch.zeros(N, create_action_layout(env.profile).total_dim)
    program.setup(
        warmup_args={"pre_physics_step": (actions,)},
        warmup_repeats={"apply_action": env.cfg.decimation},
    )
    return values


def _with_policy(layout: RoleObs, parts: tuple[ObsPart, ...], **roles: ObsLayout) -> RoleObs:
    """``layout`` with its policy channels replaced by ``parts`` (and ``roles`` added)."""
    policy = layout.roles["policy"]
    return RoleObs(**{**layout.roles, "policy": ObsLayout(f"{policy.name}_drift", parts), **roles})


def _build_with(student: Student, obs: RoleObs) -> Program:
    """The student's family builder on its registered env with another layout table."""
    env = fake_env_for(_cfg(student.task_id), N)
    assemble_runtime_cfg(env.cfg)
    return student.builder(env, spec=RIZON_SHARPA_FMB_INSERTION, obs=obs)


@pytest.fixture(params=STUDENTS, ids=lambda student: student.task_id)
def student(request: pytest.FixtureRequest) -> Student:
    return request.param


@pytest.fixture
def built(student: Student) -> tuple[SimpleNamespace, Program, Student]:
    env, program = _build(student.task_id)
    return env, program, student


# ── the student layouts, tolerance and augmentation ─────────────────────────


@pytest.mark.parametrize("adr_level", [0.0, 20.0, 50.0])
def test_goal_tolerance_stays_at_two_centimetres(
    built: tuple[SimpleNamespace, Program, Student],
    adr_level: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A teacher sidecar can pin any ADR level, including before the final tolerance."""
    env, program, student = built
    _ready(env, program, student, monkeypatch, adr_level=adr_level)
    program.get_observations()
    _, goal = _one(program, InsertionGoalNode)
    torch.testing.assert_close(goal.goal_tolerance, torch.full((N,), 0.02))


def test_texture_curriculum_uses_the_full_pool(
    built: tuple[SimpleNamespace, Program, Student],
) -> None:
    """A submax teacher level must not shrink the recipes' full texture pool."""
    _, program, student = built
    _, visual = _one(program, VisualRandomizationNode)
    assert visual.cfg.texture_curriculum_full_from_start is True


def test_layout_is_the_student_yaml(student: Student) -> None:
    """The dex-rl student yaml (not edited here) is the layout's mirror: its groups, the
    network's input specs, the state keys its concat reads, the normalizer's ignore keys, the
    vision keys and the one aux target with a loss."""
    cfg = _load_yaml(AGENTS_DIR / student.agent_yaml)
    groups, policy, teacher = (
        cfg["obs_groups"],
        student.layout.roles["policy"],
        student.layout.roles["teacher"],
    )
    assert groups["obs"] == list(policy.names) == list(student.policy_names)
    assert groups["states"] == []
    assert groups["teacher"] == list(teacher.names)
    assert list(cfg["policy"]["obs_specs"]) == groups["obs"]
    state_keys = [part.name for part in policy.parts if part.kind == "state"]
    assert state_keys == list(STATE)
    if "state_obs_keys" in cfg:
        assert cfg["state_obs_keys"] == state_keys
    ignore_keys = cfg["algo_cfg"]["normalization"]["obs"]["ignore_keys"]
    expected_ignore = list(IMAGES)
    if student.tactile:
        expected_ignore.append("sharpa_tactile_deform")
    assert ignore_keys == expected_ignore
    assert cfg["algo_cfg"]["vision_obs_keys"] == list(IMAGES)
    # dex-rl reads aux_info under an ``aux_`` prefix; the one head with a loss reads the tight box
    targets = {spec["target_key"] for spec in cfg["algo_cfg"]["aux_specs"]}
    assert targets == {"aux_peg_tight_keypoints_flat"}


def test_roles_are_the_policy_and_the_fmb_teacher(student: Student) -> None:
    """No critic (the students train none); the teacher role IS the FMB teacher's
    policy layout, the same object; the student's columns are its state channels alone, its
    image (and tactile) channels are not columns."""
    roles = student.layout.roles
    assert tuple(roles) == ("policy", "teacher")
    assert roles["teacher"] is RS_FMB_TEACHER.roles["policy"]
    policy = roles["policy"]
    assert tuple(policy.offsets()) == STATE
    parts = {part.name: part for part in policy.parts}
    for name in IMAGES:
        assert (parts[name].width, parts[name].kind) == (None, "vision")
    if student.tactile:
        # shaped by the sensor and the finger count, so no width and no columns; the deformation
        # maps are in the yaml's ignore keys like the images, the anchors normalize
        deform, anchors = parts["sharpa_tactile_deform"], parts["sharpa_tactile_anchor_xyz"]
        assert (deform.width, deform.kind) == (None, "tactile")
        assert (anchors.width, anchors.kind) == (None, "tactile")
        with pytest.raises(
            ValueError, match="tactile channel 'sharpa_tactile_deform' declares no width"
        ):
            ObsPart("sharpa_tactile_deform", 18000, kind="tactile")


# ── registration and cfg values ──────────────────────────────────────────────


def test_registered_beside_the_fmb_teacher(student: Student) -> None:
    """A program DAgger student using its dex-rl agent yaml, whose cfg is the
    FMB teacher's with the cameras on."""
    kwargs = gym.spec(student.task_id).kwargs
    assert set(kwargs) == {"env_cfg_entry_point", "dex_rl_dagger_entry_point_cfg", TASK_TREES_KWARG}
    assert kwargs["dex_rl_dagger_entry_point_cfg"] == (
        f"dextrah.envs.rizon_sharpa.insertion.fmb.agents:{student.agent_yaml}"
    )
    cfg, teacher = _cfg(student.task_id), _cfg(TEACHER_ID)
    assert isinstance(cfg, DextrahRizonSharpaCspaceFMBProgramEnvCfg)
    for field in (
        "adr_custom_cfg_dict",
        "static_params_dict",
        "physics_adr_ranges",
        "num_adr_increments",
        "success_for_adr",
        "min_steps_for_dr_change",
        "truncate_episodes_on_success",
        "table",
        "episode_length_s",
        "decimation",
        "objects",
    ):
        assert getattr(cfg, field) == getattr(teacher, field), field
    assert teacher.cameras == {}


def test_camera_is_the_lift_rig_at_the_fmb_student_resolution(built) -> None:
    """The RS lift student's stereo rig (left + center eyes, measured K, upright, 1.9 m mask)
    with the four values the dex-rl FMB student recipes set, and every value reaches the node."""
    env, program, student = built
    cam = env.cfg.cameras["left"]
    lift = _cfg(LIFT_STUDENT_ID).cameras["left"]
    expected = dict(img_width=320, img_height=240, rand_rot_range_deg=0.5, rand_pos_range_m=0.005)
    assert cam == lift.replace(**expected)
    assert {field: getattr(lift, field) for field in FMB_CAMERA_FIELDS} != expected
    assert env.cfg.cameras["right"] == _cfg(LIFT_STUDENT_ID).cameras["right"].replace(
        img_width=320, img_height=240
    )
    jitter = {"left": (0.5, 0.005), "right": (2.0, 0.003)}
    assert tuple(env.cfg.cameras) == tuple(jitter)
    for stream, (rot, pos) in jitter.items():
        assert program.graph.nodes[f"{stream}_camera"].cfg == rs_stereo_eye_node_cfg(
            stream,
            img_width=320,
            img_height=240,
            rand_rot_range_deg=rot,
            rand_pos_range_m=pos,
            renderer_cfg=env.cfg.renderer_cfg,
        )
    # Fabric collision geometry includes both fixed eyes.
    assert set(program.graph.nodes["fabric"].cfg.camera_collisions) == {
        "camera_left",
        "camera_right",
    }


def test_tactile_rig_is_the_cells_on_the_peg(built) -> None:
    """The visuotactile student's TacMap chain: the cell's rig at the cfg's step on the peg, its
    anchors FK of the noisy joints at the rig's anchor links, its float maps the source's
    bytes; the vision student builds none of it."""
    env, program, student = built
    kinds = (SharpaTactileSourceNode, FKBodyPoseNode, TactileAnchorNode, TactilePreprocNode)
    if not student.tactile:
        assert not any(isinstance(node, kinds) for node in program.graph.nodes.values())
        return
    rig, graph = RIZON_SHARPA_CELL.hands["primary"].tactile, program.graph
    source_name, source = _one(program, SharpaTactileSourceNode)
    assert source_name == contract.NODE.SHARPA_TACTILE
    assert dict(source.cfg.finger_bodies) == dict(rig.finger_bodies)
    assert tuple(source.cfg.finger_order) == tuple(rig.finger_order)
    assert source.cfg.blur is rig.blur
    assert source.cfg.robot_prim_name == "Robot"
    assert source.cfg.resolution_step == env.cfg.tactile.resolution_step
    assert source.cfg.target_mesh_prim_expr == TACTILE_TARGET
    assert graph.reads(source_name) >= {"obj.object_root_pos", "obj.object_root_quat"}
    fk_name, fk = _one(program, FKBodyPoseNode)
    assert tuple(fk.cfg.link_names) == tuple(rig.anchor_link_names)
    assert graph.reads(fk_name) == {"noise_q.out"}
    anchor_name, anchor = _one(program, TactileAnchorNode)
    assert tuple(anchor.cfg.finger_order) == tuple(rig.finger_order)
    assert graph.reads(anchor_name) == {f"{fk_name}.pos", f"{fk_name}.quat"}
    preproc_name, _ = _one(program, TactilePreprocNode)
    assert graph.reads(preproc_name) == {f"{source_name}.sharpa_tactile_deform_raw"}


# ── the built graph ──────────────────────────────────────────────────────────


def test_node_set_and_contract(built) -> None:
    """The teacher's insertion graph plus the cameras, the aux-label nodes and (visuotactile)
    the TacMap chain, under the student's own contract table."""
    _, program, student = built
    graph = program.graph
    assert graph.name == student.graph_name
    names = set(graph.nodes)
    assert names == contract.PROGRAM_NODES[student.graph_name]
    assert contract.INSERTION_NODES | VISION_NODES <= names
    assert (contract.NODE.SHARPA_TACTILE in names) is student.tactile
    check_contract(graph)


def test_roles_bind_the_fmb_teacher_pool(built) -> None:
    """``policy`` and ``teacher`` only, as ordered channel dicts; the teacher role is the
    registered FMB teacher's policy, ref for ref; each student state channel is the
    teacher's same-named tensor; the images are the preprocessed pair; the tactile channels the
    preprocessed maps and the anchors."""
    _, program, student = built
    obs = program.observation_refs()
    assert tuple(obs) == ("policy", "teacher")
    student.layout.check(obs)
    key = program.graph.ref_key
    assert tuple(obs["policy"]) == student.policy_names
    _, teacher = _build(TEACHER_ID)
    teacher_obs = teacher.observation_refs()["policy"]
    assert tuple(obs["teacher"]) == tuple(teacher_obs)
    assert {name: key(ref) for name, ref in obs["teacher"].items()} == {
        name: teacher.graph.ref_key(ref) for name, ref in teacher_obs.items()
    }
    for name in STATE:
        assert key(obs["policy"][name]) == key(obs["teacher"][name]), name
    assert {name: key(obs["policy"][name]) for name in IMAGES} == {
        "img_left": "left_image_preproc.out",
        "img_right": "right_image_preproc.out",
    }
    if student.tactile:
        preproc_name, _ = _one(program, TactilePreprocNode)
        anchor_name, _ = _one(program, TactileAnchorNode)
        assert {name: key(obs["policy"][name]) for name in TACTILE} == {
            "sharpa_tactile_deform": f"{preproc_name}.sharpa_tactile_deform",
            "sharpa_tactile_anchor_xyz": f"{anchor_name}.sharpa_tactile_anchor_xyz",
        }


def test_channel_and_aux_values(built, monkeypatch: pytest.MonkeyPatch) -> None:
    """After a driven cycle: the teacher at its layout's columns, the student's state columns
    equal to the teacher's same-named ones, the images upright [0, 1] channels-first, the
    TacMap maps the bytes / 255 and the anchors FK, and every aux label its producer's."""
    env, program, student = built
    values = _ready(env, program, student, monkeypatch)
    obs, aux = program.get_observations()
    nodes = program.graph.nodes
    teacher, policy = obs["teacher"], obs["policy"]
    teacher_layout = student.layout.roles["teacher"]
    assert torch.cat([teacher[name] for name in teacher_layout.names], dim=-1).shape == (
        N,
        teacher_layout.width(),
    )
    for name, (start, stop) in teacher_layout.offsets().items():
        assert teacher[name].shape == (N, stop - start), name
    for name, (start, stop) in student.layout.roles["policy"].offsets().items():
        assert policy[name].shape == (N, stop - start), name
        assert torch.equal(policy[name], teacher[name]), name
    h, w = env.cfg.cameras["left"].img_height, env.cfg.cameras["left"].img_width
    for name in IMAGES:
        raw = values[f"{name.removeprefix('img_')}_camera.{name}_raw"]
        assert policy[name].shape == (N, 3, h, w)
        assert torch.equal(policy[name], raw.permute(0, 3, 1, 2).float() / 255.0), name
    expected_aux = (
        set(AUX_LABELS) | set(MASKS) | (set(TACTILE_AUX_SHAPES) if student.tactile else set())
    )
    assert set(aux) == expected_aux
    for name in MASKS:
        assert torch.equal(aux[name], values[f"{name.removeprefix('mask_')}_camera.{name}"]), name
    sensors = nodes["contact_sensors"]
    assert torch.equal(aux["object_pos"], nodes["object_state"].object_pos)
    assert torch.equal(aux["board_pos"], nodes["board"].board_pos)
    assert torch.equal(aux["fingertip_contact_forces"], sensors.fingertip_contact_forces)
    assert torch.equal(aux["object_target_contact_force"], sensors.object_target_contact_force)
    forces = values["contact_sensors.fingertip_contact_forces"]
    scalar = values["contact_sensors.object_target_contact_scalar"]
    binaries = [node for node in nodes.values() if isinstance(node, ContactBinaryNode)]
    threshold = binaries[0].cfg.threshold
    assert [node.cfg.threshold for node in binaries] == [threshold] * 2
    assert torch.equal(aux["fingertip_contact_binary"], (forces > threshold).float())
    assert torch.equal(aux["object_target_contact_binary"], (scalar > threshold).float()[:, None])
    assert 0 < aux["fingertip_contact_binary"].sum() < forces.numel()
    # the tight box is the spec's auxiliary half extents; the other set is the reward keypoints
    keypoints = {name: node for name, node in nodes.items() if isinstance(node, KeypointNode)}
    tight = [
        node
        for node in keypoints.values()
        if tuple(node.cfg.half_extents)
        == tuple(RIZON_SHARPA_FMB_INSERTION.object.aux_keypoint_half_extents_m)
    ]
    assert len(tight) == 1
    assert torch.equal(aux["peg_tight_keypoints_flat"], tight[0].keypoints.reshape(N, 24))
    assert torch.equal(aux["peg_keypoints_flat"], nodes["peg_keypoints"].keypoints.reshape(N, 24))
    assert not torch.equal(aux["peg_tight_keypoints_flat"], aux["peg_keypoints_flat"])
    rot6d_name, rot6d = _one(program, ObjectRot6dNode)
    assert torch.equal(aux["object_rot_6d"], rot6d.object_rot_6d)
    assert program.graph.reads(rot6d_name) == {"object_state.object_rot"}
    if not student.tactile:
        return
    side = math.ceil(TACMAP_SIDE / env.cfg.tactile.resolution_step)
    raw = values["sharpa_tactile.sharpa_tactile_deform_raw"]
    assert policy["sharpa_tactile_deform"].shape == (N, FINGERS, side, side)
    assert torch.equal(
        policy["sharpa_tactile_deform"],
        sensor_blurred(raw, env.cfg.tactile.resolution_step).float() / 255.0,
    )
    _, fk = _one(program, FKBodyPoseNode)
    assert torch.equal(policy["sharpa_tactile_anchor_xyz"], fk.pos)
    for name, shape in TACTILE_AUX_SHAPES.items():
        assert aux[name].shape == (N, *shape), name
    for name in ("deform_max", "deform_mean", "contact"):
        assert torch.equal(
            aux[f"sharpa_tactile_{name}"], values[f"sharpa_tactile.sharpa_tactile_{name}"]
        ), name
    assert torch.equal(aux["sharpa_tactile_anchor_xyz"], policy["sharpa_tactile_anchor_xyz"])
    assert torch.equal(aux["sharpa_tactile_anchor_pose6d"][..., :3], fk.pos)


# ── what fails loud at construction ──────────────────────────────────────────


def test_a_tactile_channel_on_the_vision_student_fails() -> None:
    """The tactile channels enter the pool only with the TacMap chain: the vision builder
    refuses the visuotactile layout, naming the channel and the layout."""
    with pytest.raises(KeyError, match="sharpa_tactile_deform") as failure:
        _build_with(VISION, RS_FMB_VISUOTACTILE_STUDENT)
    assert RS_FMB_VISUOTACTILE_STUDENT.roles["policy"].name in str(failure.value)


def test_an_unpublished_channel_fails(student: Student) -> None:
    parts = (*student.layout.roles["policy"].parts, ObsPart("img_wrist", None, kind="vision"))
    bad = _with_policy(student.layout, parts)
    with pytest.raises(KeyError, match="img_wrist") as failure:
        _build_with(student, bad)
    assert bad.roles["policy"].name in str(failure.value)


def test_a_width_mismatch_fails(student: Student) -> None:
    parts = tuple(
        ObsPart(part.name, 28) if part.name == "fabric_q" else part
        for part in student.layout.roles["policy"].parts
    )
    with pytest.raises(ValueError, match="fabric_q") as failure:
        _build_with(student, _with_policy(student.layout, parts))
    assert "28" in str(failure.value) and "29" in str(failure.value)


def test_a_critic_role_fails(student: Student) -> None:
    """The students emit ``policy`` / ``teacher``: a table declaring the teacher's critic too
    is refused."""
    bad = RoleObs(**dict(student.layout.roles), critic=RS_FMB_TEACHER.roles["critic"])
    with pytest.raises(ValueError, match="critic"):
        _build_with(student, bad)


def test_a_student_without_a_camera_fails(student: Student) -> None:
    cfg = _cfg(student.task_id)
    cfg.cameras = {}
    with pytest.raises(ValueError, match="cameras"):
        cfg.build_program(fake_env_for(cfg, N))


# ── the deployment plan ──────────────────────────────────────────────────────


def test_deploy_plan_serves_the_students_channels(built) -> None:
    """policy / fabric / sim; the policy process takes the robot's joints, both raw frames (and
    the TacMap bytes) and the fabric readback, and puts out exactly the student's channels
    (joint_pos_noisy is the q input), the noisy FK position and the fabric targets; the built plan has exactly the expected ports."""
    _, program, student = built
    handle = PlanHandle.find(program)
    assert handle is not None
    assert [proc.name for proc in handle.processes] == ["policy", "fabric", "sim"]
    assert validate_deployment(program.graph, program.deployment_plan) == program.deployment_regions
    policy, fabric = handle.robot_processes()
    assert (policy.name, fabric.name) == ("policy", "fabric")
    inputs = POLICY_INPUTS | (TACTILE_INPUTS if student.tactile else set())
    outputs = POLICY_OUTPUTS | (TACTILE_OUTPUTS if student.tactile else set())
    assert set(policy.inputs) == inputs
    assert set(policy.outputs) == outputs
    key = program.graph.ref_key
    channels = program.observation_refs()["policy"]
    # the network reads the fabric readback input directly, declared as observed
    assert policy.observed == ("fabric_q",)
    served = {name: key(ref) for name, ref in policy.outputs.items()} | {
        "joint_pos_noisy": key(policy.inputs["q"]),
        "fabric_q": key(policy.inputs["fabric_q"]),
    }
    assert {name: key(ref) for name, ref in channels.items()} == {
        name: served[name] for name in channels
    }
    assert key(policy.inputs["img_left_raw"]) == "left_camera.img_left_raw"
    assert key(policy.inputs["img_right_raw"]) == "right_camera.img_right_raw"
    if student.tactile:
        assert (
            key(policy.inputs["sharpa_tactile_deform_raw"])
            == "sharpa_tactile.sharpa_tactile_deform_raw"
        )


def test_a_deploy_host_builds_only_the_plans_process(built) -> None:
    """The robot host and the sim plant set ``cfg.deploy_build`` and pass no context: the
    student then builds only the policy process's members and the scene stays inert."""
    env, program, _ = built
    members = set(program.deployment_regions["policy"])
    env.cfg.deploy_build = DeployBuild("policy", members)
    rebuilt = env.cfg.build_program(env)
    assert rebuilt.graph.is_deploy_build
    assert isinstance(rebuilt.graph.nodes["articulation"], InertNode)
    assert not any(isinstance(rebuilt.graph.nodes[name], InertNode) for name in members)
    assert (env.cfg.deploy_build.process, env.cfg.deploy_build.members) == ("policy", members)


# ── on the simulator ─────────────────────────────────────────────────────────

GPU_ENVS = 4
GPU_STEPS = 20
GPU_PROBE_OK = "INSERTION_STUDENT_PROBE_OK"
GPU_PROBE_BOOTSTRAP = (
    "import sys; task_id = sys.argv[1]; "
    "from isaaclab.app import AppLauncher; "
    "app = AppLauncher(headless=True, enable_cameras=True, device='cuda:0').app; "
    "from tests.program.test_insertion_students import run_gpu_probe; run_gpu_probe(app, task_id)"
)


@pytest.mark.gpu
@pytest.mark.parametrize("student", STUDENTS, ids=lambda student: student.task_id)
def test_student_on_the_simulator(student: Student) -> None:
    """``run_gpu_probe`` for the student; Kit stays in a child so the CPU suite keeps its
    runtime."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    result = subprocess.run(
        [sys.executable, "-c", GPU_PROBE_BOOTSTRAP, student.task_id],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=1800,
        check=False,
    )
    tail = result.stdout[-20000:]
    assert result.returncode == 0, tail
    assert GPU_PROBE_OK in result.stdout, tail
    print(next(line for line in result.stdout.splitlines() if GPU_PROBE_OK in line))


def _stats(value: torch.Tensor) -> str:
    value = value.float()
    return f"{tuple(value.shape)} min {value.min().item():.3g} max {value.max().item():.3g} mean {value.mean().item():.3g}"


def run_gpu_probe(app, task_id: str) -> None:
    """Child body (Kit launched by the caller with cameras): build ``task_id`` through
    ``gym.make`` on the simulator, reset once (every env's board resolves the shaders the
    randomizer recolours) and step twenty times on zero actions; every
    step the images (and TacMap maps) are finite and in [0, 1] at the layout's shapes, the
    state channels at their widths, every aux label present and finite; the frames are not
    blank."""
    env = None
    try:
        from isaaclab_tasks.utils import parse_env_cfg

        from dextrah.envs.program_env_cfg import validate_program_cfg
        from tests.program.asset_bindings import bind_probe_assets

        bind_probe_assets(task_id)
        student = next(s for s in STUDENTS if s.task_id == task_id)
        cfg = parse_env_cfg(task_id, device="cuda:0", num_envs=GPU_ENVS)
        validate_program_cfg(cfg)
        env = gym.make(task_id, cfg=cfg)
        raw = env.unwrapped
        obs, _ = env.reset()
        # The board is recoloured with the objects: every env's
        # board resolved its shaders at the first reset
        boards = raw.program.graph.nodes["visual_randomization"]._board_mat_prims
        assert len(boards) == GPU_ENVS and all(boards), [len(group) for group in boards]
        actions = torch.zeros(
            GPU_ENVS, create_action_layout(raw.profile).total_dim, device="cuda:0"
        )
        h, w = cfg.cameras["left"].img_height, cfg.cameras["left"].img_width
        side = math.ceil(TACMAP_SIDE / cfg.tactile.resolution_step) if student.tactile else None
        lines = []
        for step in range(GPU_STEPS):
            obs, _, _, _, extras = env.step(actions)
            aux = extras["aux_info"]
            assert tuple(obs) == ("policy", "teacher"), tuple(obs)
            assert tuple(obs["policy"]) == student.policy_names, tuple(obs["policy"])
            policy = obs["policy"]
            for name, (start, stop) in student.layout.roles["policy"].offsets().items():
                assert policy[name].shape == (GPU_ENVS, stop - start), name
            teacher = obs["teacher"]
            teacher_width = student.layout.roles["teacher"].width()
            assert torch.cat(list(teacher.values()), dim=-1).shape == (GPU_ENVS, teacher_width)
            maps = {name: policy[name] for name in IMAGES}
            for name in IMAGES:
                assert policy[name].shape == (GPU_ENVS, 3, h, w), (name, policy[name].shape)
            if student.tactile:
                maps["sharpa_tactile_deform"] = policy["sharpa_tactile_deform"]
                assert policy["sharpa_tactile_deform"].shape == (GPU_ENVS, FINGERS, side, side)
                assert policy["sharpa_tactile_anchor_xyz"].shape == (GPU_ENVS, FINGERS, 3)
                assert torch.isfinite(policy["sharpa_tactile_anchor_xyz"]).all()
            for name, value in maps.items():
                assert torch.isfinite(value).all(), (step, name)
                assert value.min() >= 0 and value.max() <= 1, (step, name)
            expected = (
                set(AUX_LABELS)
                | set(MASKS)
                | (set(TACTILE_AUX_SHAPES) if student.tactile else set())
            )
            assert set(aux) == expected, sorted(set(aux) ^ expected)
            for name in AUX_LABELS:
                assert aux[name].shape[0] == GPU_ENVS, name
                assert torch.isfinite(aux[name]).all(), (step, name)
            for name, shape in TACTILE_AUX_SHAPES.items() if student.tactile else ():
                assert aux[name].shape == (GPU_ENVS, *shape), name
                assert torch.isfinite(aux[name]).all(), (step, name)
            if step == GPU_STEPS - 1:
                lines = [f"{name} {_stats(value)}" for name, value in maps.items()]
                if student.tactile:
                    lines.append(
                        f"sharpa_tactile_deform_max {_stats(aux['sharpa_tactile_deform_max'])}"
                    )
                    lines.append(
                        f"sharpa_tactile_anchor_xyz {_stats(policy['sharpa_tactile_anchor_xyz'])}"
                    )
        for name in IMAGES:
            assert policy[name].std() > 0, f"{name} is blank after {GPU_STEPS} steps"
        print(
            f"{GPU_PROBE_OK} {task_id}: {GPU_STEPS} steps after one reset, roles (policy, teacher) at "
            f"the layout's widths, aux {sorted(aux)}; " + "; ".join(lines),
            flush=True,
        )
    except BaseException:
        # Kit's close can exit successfully, masking a probe exception.
        traceback.print_exc()
        os._exit(1)
    else:
        env.close()
        app.close()
