"""The declared RS lift rigs: graph, layout, collision and deployment camera contracts."""

from dataclasses import dataclass
from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch
from dex_tensors.engine import Program

import dextrah.envs.rizon_sharpa.lift.gym_setup  # noqa: F401  (gym registration)
from dextrah.deployment.program import launch as program_launch
from dextrah.envs.rizon_sharpa.common import RS_LEFT_CAMERA, RS_RIGHT_ON_LEFT_CAMERA
from dextrah.envs.rizon_sharpa.lift.obs_layouts import rs_lift_student
from dextrah.envs.rizon_sharpa.lift.program_env_cfg import RS_WRIST_CAMERA
from dextrah.program import contract
from dextrah.program.contract import PlanHandle, check_contract
from dextrah.program.deploy import validate_deployment
from dextrah.program.obs_layout import RoleObs
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from tests.program import test_task_rizon_sharpa_lift as teacher_test
from tests.program.conftest import fake_env_for
from tests.program.fakes import patch_robot_cell
from tests.program.test_program_deploy_schema import DEPLOY_CASES, _export

N = teacher_test.N


@dataclass(frozen=True)
class Rig:
    """One declared rig: its task id, its streams in declaration order and its policy layout
    name, spelled literally (a layout name is a checkpoint's stamp)."""

    task_id: str
    streams: tuple[str, ...]
    policy_layout: str

    @property
    def table(self) -> RoleObs:
        return rs_lift_student(self.streams)


STEREO = Rig(
    "Dextrah-RizonSharpa-Lift-Distill-Program", ("left", "right"), "rs_lift_student_policy"
)
LEFT_WRIST = Rig(
    "Dextrah-RizonSharpa-Lift-Distill-LeftWrist-Program",
    ("left", "wrist"),
    "rs_lift_student_left_wrist_policy",
)
RIGS = (STEREO, LEFT_WRIST)
CAMERAS = {
    STEREO.task_id: {"left": RS_LEFT_CAMERA, "right": RS_RIGHT_ON_LEFT_CAMERA},
    LEFT_WRIST.task_id: {"left": RS_LEFT_CAMERA, "wrist": RS_WRIST_CAMERA},
}
FIXED_STREAMS = {"left", "right"}


def _cfg(task_id: str):
    return gym.spec(task_id).kwargs["env_cfg_entry_point"]()


def _build(cfg) -> tuple[SimpleNamespace, Program]:
    env = fake_env_for(cfg, N)
    return env, cfg.build_program(env)


@pytest.fixture(params=RIGS, ids=lambda rig: rig.task_id)
def rig(request: pytest.FixtureRequest) -> Rig:
    return request.param


# ── the declaration ──────────────────────────────────────────────────────────


def test_every_declared_rig_is_a_registered_student() -> None:
    """The forward direction of ``LIFT_DISTILL_RIGS``: each declared camera set is a registered
    student whose cfg declares exactly those streams (the build refuses the reverse)."""
    assert {student.streams for student in RIGS} == set(contract.LIFT_DISTILL_RIGS)
    for student in RIGS:
        assert tuple(_cfg(student.task_id).cameras) == student.streams, student.task_id


@pytest.mark.parametrize(
    ("suffix", "streams"),
    [("Right", ("right",)), ("Wrist", ("wrist",)), ("ThreeCamera", ("left", "right", "wrist"))],
)
def test_unused_rigs_are_not_registered_or_buildable(suffix: str, streams: tuple[str, ...]) -> None:
    assert f"Dextrah-RizonSharpa-Lift-Distill-{suffix}-Program" not in gym.registry
    cfg = _cfg(STEREO.task_id)
    cameras = {
        "left": RS_LEFT_CAMERA,
        "right": RS_LEFT_CAMERA.replace(camera="center"),
        "wrist": RS_WRIST_CAMERA,
    }
    cfg.cameras = {name: cameras[name] for name in streams}
    with pytest.raises(ValueError, match="no declared rig"):
        _build(cfg)


@pytest.mark.parametrize("student", RIGS, ids=lambda student: student.task_id)
def test_each_rigs_table_is_derived_from_its_cameras(student: Rig) -> None:
    """The cfg's table is ``rs_lift_student`` of its declared streams, one object per rig,
    under the policy layout name the rig's checkpoints record."""
    assert _cfg(student.task_id).obs_layouts() is student.table
    assert student.table.roles["policy"].name == student.policy_layout


def test_the_derivation_refuses_a_camera_set_no_rig_declares() -> None:
    with pytest.raises(ValueError, match=r"cameras \['wrist', 'left'\] are no declared rig"):
        rs_lift_student(("wrist", "left"))


def test_cameras_are_the_declared_records(rig: Rig) -> None:
    cfg = _cfg(rig.task_id)
    assert tuple(cfg.cameras) == rig.streams
    assert cfg.cameras == CAMERAS[rig.task_id]


# ── the graph and the plan follow the declared set ───────────────────────────


def test_graph_is_the_contracts_for_the_rig(rig: Rig) -> None:
    """The rig's graph contains exactly its declared camera and task nodes."""
    _, program = _build(_cfg(rig.task_id))
    graph = program.graph
    assert graph.name == contract.LIFT_DISTILL_RIGS[rig.streams]
    check_contract(graph)
    assert set(graph.nodes) == contract.lift_distill_nodes(rig.streams)
    cameras = {name for name in graph.nodes if name.endswith("_camera")}
    assert cameras == {contract.camera_node(stream) for stream in rig.streams}


def test_plan_ports_are_the_contracts_for_the_rig(rig: Rig) -> None:
    _, program = _build(_cfg(rig.task_id))
    handle = PlanHandle.find(program)
    assert handle is not None
    policy, _ = handle.robot_processes()
    assert validate_deployment(program.graph, program.deployment_plan) == program.deployment_regions
    assert set(policy.inputs) == contract.policy_inputs(rig.streams)
    assert set(policy.outputs) == contract.policy_outputs(0, rig.streams)
    key = program.graph.ref_key
    for stream in rig.streams:
        raw = contract.raw_image_port(stream)
        assert key(policy.inputs[raw]) == f"{stream}_camera.{raw}"
        assert key(policy.outputs[f"img_{stream}"]) == f"{stream}_image_preproc.out"


def test_policy_images_come_in_declaration_order_at_each_cameras_size(rig: Rig) -> None:
    cfg = _cfg(rig.task_id)
    env, program = _build(cfg)
    obs = program.observation_refs()
    images = [name for name in obs["policy"] if name.startswith("img_")]
    assert images == [f"img_{stream}" for stream in rig.streams]
    rig.table.check(obs)
    for stream in rig.streams:
        node = program.graph.nodes[contract.camera_node(stream)].cfg
        declared = cfg.cameras[stream]
        assert (node.img_width, node.img_height) == (declared.img_width, declared.img_height)


def test_fabric_collides_with_the_fixed_cameras_only(rig: Rig) -> None:
    _, program = _build(_cfg(rig.task_id))
    boxes = program.graph.nodes["fabric"].cfg.camera_collisions
    assert set(boxes) == {f"camera_{s}" for s in rig.streams if s in FIXED_STREAMS}


def test_the_rs_student_layouts_differ_exactly_where_their_camera_sets_differ() -> None:
    """Each student's policy is its own input: its images are its streams in order, everything
    after them the shared state, and no two students share a layout name."""
    tables = [student.table for student in RIGS]
    names = [table.roles["policy"].name for table in tables]
    assert len(set(names)) == len(names), names
    states = set()
    for student, table in zip(RIGS, tables, strict=True):
        parts = table.roles["policy"].parts
        images = tuple(part.name for part in parts if part.kind == "vision")
        assert images == tuple(f"img_{stream}" for stream in student.streams)
        assert tuple(part.name for part in parts[: len(images)]) == images
        states.add(parts[len(images) :])
        assert table.roles["critic"] is tables[0].roles["critic"]
        assert table.roles["teacher"] is tables[0].roles["teacher"]
    assert len(states) == 1


# ── refusals ─────────────────────────────────────────────────────────────────


def test_a_rig_on_a_cell_without_its_camera_is_refused_at_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cameras = {key: cam for key, cam in RIZON_SHARPA_CELL.cameras.items() if key != "wrist"}
    patch_robot_cell(monkeypatch, RIZON_SHARPA_CELL.replace(cameras=cameras))
    cfg = _cfg(LEFT_WRIST.task_id)
    with pytest.raises(ValueError, match=r"camera stream 'wrist' names cell camera 'wrist'"):
        _build(cfg)


def test_a_camera_set_no_rig_declares_is_refused_at_build() -> None:
    """Declaration order is part of the rig: the wrist before the left eye is no declared task."""
    cfg = _cfg(LEFT_WRIST.task_id)
    cfg.cameras = {"wrist": RS_WRIST_CAMERA, "left": RS_LEFT_CAMERA}
    with pytest.raises(ValueError, match=r"cameras \['wrist', 'left'\] are no declared rig"):
        _build(cfg)


def test_a_deploy_cell_without_the_rigs_camera_is_refused() -> None:
    """The KA cell has no wrist camera: the wrist rig's plan is refused naming its port."""
    (case,) = (case for case in DEPLOY_CASES if case.id == LEFT_WRIST.task_id)
    head = _export(case)
    camera = next(
        camera
        for camera in program_launch.check_cameras(head.plan, "rizon4s_sharpa")
        if camera.cell_camera == "wrist"
    )
    assert (camera.port, camera.cell_camera) == ("img_wrist_raw", "wrist")
    with pytest.raises(
        ValueError, match="cell 'kuka_allegro' does not match recorded cameras"
    ) as caught:
        program_launch.check_cameras(head.plan, "kuka_allegro")
    assert ("\n  img_wrist_raw: recorded cell_camera 'wrist' is not in the cell") in str(
        caught.value
    )


def test_each_rig_runs_its_observations_on_stand_in_frames(rig: Rig) -> None:
    """Black frames at each camera's size through the built graph: every policy image is the
    preprocessed frame at that size and one mask per stream reaches aux."""
    cfg = _cfg(rig.task_id)
    env, program = _build(cfg)
    case = next(case for case in DEPLOY_CASES if case.id == rig.task_id)
    q = case.cut_values(N)["articulation.joint_pos"]
    action_dim = teacher_test.ACTION_DIM
    for name, value in {
        **case.cut_values(N),
        "fabric.fabric_q": q,
        "fabric.fabric_qd": torch.zeros_like(q),
        "fabric.fabric_qdd": torch.zeros_like(q),
        "last_actions.last_actions": torch.zeros(N, action_dim),
        # the mesh surface query has no CPU stand-in here: the distances are inputs
        "hand2obj_dist.dists": teacher_test.HAND_OBJECT_DISTS.clone(),
    }.items():
        program.graph.pin(program.graph.ref(name), value)
    for name in ("adr", "static", "noise_params", "episode", "dwell", "success_metric"):
        program.graph.nodes[name].reset()
    obs, aux = program.get_observations()
    for stream in rig.streams:
        declared = cfg.cameras[stream]
        image = obs["policy"][f"img_{stream}"]
        assert image.shape == (N, 3, declared.img_height, declared.img_width)
        assert torch.equal(image, torch.zeros_like(image))
        assert aux[f"mask_{stream}"].shape == (N, 1, declared.img_height, declared.img_width)
    assert {key for key in aux if key.startswith("mask_")} == {f"mask_{s}" for s in rig.streams}
