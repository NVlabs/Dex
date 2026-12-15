"""The Droid lift program on CPU: its graphs against the contract rows and their registration
order, the so3 noise builds, its rewards and terminations against their formulas, the fabric's
bring-up targets, the policy process ports the shipped student config feeds from, its isolation
unit and the registered cfgs it builds on.

Every program here is built from the registered cfgs (``fake_env_for``): the teacher
``DextrahDroidLiftProgramEnvCfg`` and the stereo student ``DextrahDroidLiftDistillProgramEnvCfg``.
Beside the graphs, the cfgs' knob records are followed to the nodes and the robot cfg they set,
the emitted columns are held to the trimmed observation layouts, and the
stereo pair is followed through a dry cycle on the Droid's raised base, the one camera cell
whose base is off the env origin.
"""

import importlib.resources
import math
from copy import deepcopy
from dataclasses import asdict, astuple, fields
from types import SimpleNamespace
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import torch
import yaml
from dex_tensors import engine

from dextrah.compat.isaaclab_cfg import configclass, mdp, resolve_presets
from dextrah.envs.droid.lift.obs_layouts import DROID_LIFT_STUDENT, DROID_LIFT_TEACHER
from dextrah.envs.droid.lift.program_env_cfg import (
    ACTION_RATE_WEIGHT,
    DROID_LIFT_PHYSICS_DR,
    DextrahDroidLiftDistillProgramEnvCfg,
    DextrahDroidLiftProgramEnvCfg,
)
from dextrah.envs.program_env_cfg import assemble_runtime_cfg, validate_program_cfg
from dextrah.geometry.transforms import transform_from_pose_xyzw
from dextrah.nodes.camera_rig import (
    CameraStreamParentCfg,
    NoCameraMaskCfg,
    RobotBaseCameraParentCfg,
)
from dextrah.nodes.scene.camera import CameraSourceNode, camera_transform_name
from dextrah.nodes.scene.table import nominal_table_transform
from dextrah.program.bases import Info
from dextrah.program.contract import (
    LIFT_NODES,
    NODE,
    PORT,
    PROCESS,
    PROGRAM_NODES,
    camera_node,
    check_contract,
    image_preproc_node,
)
from dextrah.program.deploy import NO_DEPLOY, Sourced
from dextrah.program.registry import get_program_builder
from dextrah.program.specs.gripper_lift import GraspSpec
from dextrah.robots.base import create_action_layout
from dextrah.robots.droid import camera_calibration as droid_cal
from dextrah.robots.droid.cell import DROID_FR3_CELL
from dextrah.robots.droid.profile import DROID_FR3_PROFILE_CFG
from dextrah.tasks.deploy_plan import deployment_build, ready_targets
from dextrah.tasks.droid_lift import DroidLiftDistillTask, DroidLiftSimIO, DroidLiftTask
from tests.program.cases.droid_lift import CASE as TEACHER_CASE
from tests.program.cases.droid_lift_distill import CASE as STUDENT_CASE
from tests.program.conftest import fake_env_for
from tests.program.cpu_boundary import apply_cpu_boundary, simulator_input_keys
from tests.program.fakes import patch_robot_cell
from tests.program.test_cells import _env_pose_from_link0
from tests.program.test_generic_suite import _build_case, _dry_cycle, _setup_case
from tests.program.test_program_isolation import PROGRAMS

# The teacher adds finger contacts for the critic's hand forces, and gripper rewards and penalties.
_TEACHER_NODES = LIFT_NODES | {
    NODE.CONTACTS,
    NODE.OBJECT_SUPPORT_HEIGHT,
    NODE.GRASP_REWARD,
    NODE.ACTION_RATE_PENALTY,
    NODE.CONTACT_PENALTY,
}
_STUDENT_NODES = (
    _TEACHER_NODES
    | {NODE.VISUAL_RANDOMIZATION}
    | {
        name_fn(stream)
        for stream in ("left", "right")
        for name_fn in (camera_node, image_preproc_node)
    }
)
_BUILDS = {
    "droid_lift": (DextrahDroidLiftProgramEnvCfg, _TEACHER_NODES),
    "droid_lift_distill": (DextrahDroidLiftDistillProgramEnvCfg, _STUDENT_NODES),
}
# The registration order the module docstrings of task/droid_lift.py and its parts state.
_TEACHER_ORDER = (
    "Tick",
    # Curriculum
    "adr_stepper",
    "adr",
    "static",
    "noise_params",
    "episode",
    # DroidLiftScene
    "ground",
    "lighting",
    "articulation",
    "obj",
    "table",
    "constants",
    # RobotSensing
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
    # ActionFabric
    "action_mapping",
    "last_actions",
    "fabric",
    "palm_pose",
    "fabric_targets",
    # SuccessChain
    "out_of_bounds",
    "in_success",
    "dwell",
    "success_metric",
    "success_trunc",
    "terminations",
    # GripperLiftRewards
    "contacts",
    "object_to_goal_reward",
    "lift_reward",
    "hand_to_object_reward",
    "finger_curl_penalty",
    "object_support_height",
    "grasp_reward",
    "action_rate_penalty",
    "contact_penalty",
    # The program's own aggregator
    "reward_agg",
    "true_objective",
)
_STUDENT_ORDER = (
    *_TEACHER_ORDER,
    "left_camera",
    "right_camera",
    "left_image_preproc",
    "right_image_preproc",
    "visual_randomization",
)
# Post-break widths: noisy positions only, fabric position only; measured finger forces stay.
_POLICY_WIDTHS = {
    "joint_pos_noisy": 8,
    "arm_0_fk_pos_noisy": 9,
    "object_state_noisy": 7,
    "object_goal": 3,
    "3pt_hand2object": 3,
    "last_actions": 7,
    "fabric_q": 8,
    "nominal_delta_noisy": 17,
}
_CRITIC_WIDTHS = {
    "proprio": 34,
    "hand_forces": 6,
    "measured_joint_torque": 8,
    "object_state": 13,
    "object_goal": 3,
    "3pt_hand2object": 3,
    "last_actions": 7,
    "fabric_q": 8,
    "proprio_nominal_delta": 17,
}


def _env(name: str, *, object_rot_noise_mode: str = "additive") -> SimpleNamespace:
    cfg = _BUILDS[name][0]()
    cfg.object_rot_noise_mode = object_rot_noise_mode
    return fake_env_for(cfg)


def _build(name: str, *, object_rot_noise_mode: str = "additive"):
    env = _env(name, object_rot_noise_mode=object_rot_noise_mode)
    return env.cfg.build_program(env)


@pytest.fixture(scope="module")
def student_program():
    return _build("droid_lift_distill")


@pytest.mark.parametrize("name", sorted(_BUILDS))
def test_droid_lift_node_set_matches_contract(name: str) -> None:
    program = _build(name)
    graph = program.graph
    assert graph.name == name
    check_contract(graph)
    assert set(graph.nodes) == PROGRAM_NODES[name] == _BUILDS[name][1]
    if name == "droid_lift":
        assert program.deployment_plan == NO_DEPLOY
    else:
        assert [process.name for process in program.deployment_plan] == [
            PROCESS.POLICY,
            PROCESS.FABRIC,
            PROCESS.SIM,
        ]


@pytest.mark.parametrize(
    ("name", "order"), [("droid_lift", _TEACHER_ORDER), ("droid_lift_distill", _STUDENT_ORDER)]
)
def test_droid_lift_registration_order(name: str, order: tuple[str, ...]) -> None:
    """Reset order is registration order: the parts in their documented order, the action chain
    before the success chain and the gripper rewards after it."""
    assert tuple(_build(name).graph.nodes) == order


@pytest.mark.parametrize("name", sorted(_BUILDS))
def test_droid_lift_so3_graph_exists(name: str) -> None:
    assert PROGRAM_NODES[f"{name}_so3"] == PROGRAM_NODES[name] | {NODE.NOISE_OROT_AXIS}
    graph = _build(name, object_rot_noise_mode="so3").graph
    assert graph.name == f"{name}_so3"
    check_contract(graph)


def test_fabric_process_ready_targets_are_home_and_open(student_program) -> None:
    """The fabric comes up alone at the home palm pose with the gripper open, the targets a
    zero action decodes to, not at the limit midpoints (a half-closed gripper)."""
    fabric = next(p for p in student_program.deployment_plan if p.name == PROCESS.FABRIC)
    arm, hand = fabric.inputs[PORT.ARM_TARGET], fabric.inputs[PORT.HAND_TARGET]
    assert isinstance(arm, Sourced) and isinstance(hand, Sourced)
    # Exact: the limit midpoints hold the home palm pose only to float32 rounding.
    assert arm.default == [list(DROID_FR3_PROFILE_CFG.home_palm_pose)]
    assert hand.default == [[0.0]]


def test_shipped_student_config_inputs_are_ports_of_the_policy_process(student_program) -> None:
    """The deploy host feeds the network from the policy process by the input names the shipped
    DAgger config declares, so each must be an output or a frozen input of that process."""
    module, filename = gym.spec(STUDENT_CASE.id).kwargs["dex_rl_dagger_entry_point_cfg"].split(":")
    run_cfg = yaml.safe_load(importlib.resources.files(module).joinpath(filename).read_text())
    graph = student_program.graph
    policy = next(p for p in student_program.deployment_plan if p.name == PROCESS.POLICY)
    proc_plan = {
        "outputs": {port: graph.ref_key(ref) for port, ref in policy.outputs.items()},
        "inputs": {port: graph.ref_key(ref) for port, ref in policy.inputs.items()},
        "frozen": list(policy.frozen),
    }
    channels = student_program.observation_refs()["policy"]
    assert set(run_cfg["policy"]["obs_specs"]) == set(channels)
    available_refs = set(proc_plan["outputs"].values()) | set(proc_plan["inputs"].values())
    assert {graph.ref_key(ref) for ref in channels.values()} <= available_refs


def test_ready_targets_of_a_pose_profile_need_a_home_palm_pose(monkeypatch) -> None:
    profile = _env("droid_lift").profile
    ready = ready_targets(profile)
    assert ready["arm"] == [list(DROID_FR3_PROFILE_CFG.home_palm_pose)]
    assert ready["hand"] == [[0.0]]
    monkeypatch.setattr(profile.cfg, "home_palm_pose", None)
    with pytest.raises(ValueError, match="needs a home_palm_pose"):
        ready_targets(profile)


def test_derived_out_of_bounds_box_contains_the_trained_box() -> None:
    """The box derived from the droid_fr3_boxes world at the 0.05 m and 5 deg table jitter, the
    values the module docstring declares, contains the box the existing Droid teachers trained
    with, its z floor included."""
    bounds = _build("droid_lift").graph.nodes[NODE.OUT_OF_BOUNDS].cfg
    assert (bounds.x_min, bounds.x_max) == pytest.approx((-1.407, 0.027), abs=5e-4)
    assert (bounds.y_min, bounds.y_max) == pytest.approx((-0.581, 0.581), abs=5e-4)
    assert bounds.z_min == pytest.approx(-0.08)
    assert bounds.x_min <= -0.80 and bounds.x_max >= -0.30
    assert bounds.y_min <= -0.30 and bounds.y_max >= 0.50
    assert bounds.z_min <= -0.05


# Mid-curriculum, so every annealed weight and the contact penalty's ramp are nonzero: the goal
# sharpness 17.5, the lift weight 2.5, the finger-curl weight 0.075, the contact scale 0.125.
_ADR_LEVEL = 25.0
# The gripper joint per env: closed past the 0.6 closure cap (0.7 / 0.8) around the object at
# the hand, so the cap zeroes a grasp the engagement gate would pay, then two grips and open.
_GRIPPER_Q = (0.7, 0.3, 0.3, 0.0)
# Object centres in the robot frame: at the home TCP (in the goal's tolerance), 3 cm under it,
# resting 3 cm over the table top and past the derived box's x_min.
_OBJECT_POS = ((-0.55, 0.0, 0.499), (-0.55, 0.0, 0.469), (-0.5, 0.1, 0.03), (-1.6, 0.0, 0.499))
# Each finger's force along the squeeze axis and across it, N, scaled per env: the along part
# stays under contact_force_ref 0.2 (the contact gate unsaturated) but in env 2, and the across
# part passes the 5 N deadband.
_ALONG_N, _ACROSS_N = (0.1, 0.15), (4.0, 3.5)
_FORCE_SCALE = (1.0, 1.0, 2.0, 1.0)


def _droid_cut_values(env, forces_ln3: torch.Tensor, forces_rn3: torch.Tensor):
    """Stand-ins for every simulator output the teacher reads (``simulator_input_keys``)."""
    n = env.num_envs
    profile = env.profile.cfg
    q = torch.tensor(profile.home_position).repeat(n, 1)
    q[:, 7] = torch.tensor(_GRIPPER_Q)
    base_z = float(profile.robot_base_pos[2])
    root = torch.tensor(_OBJECT_POS) + torch.tensor([0.0, 0.0, base_z])
    table = torch.tensor(nominal_table_transform("droid_fr3_boxes", base_z))
    return {
        "articulation.joint_pos": q,
        "articulation.joint_vel": torch.zeros_like(q),
        "articulation.measured_joint_torque": torch.zeros_like(q),
        "articulation.env_origins": torch.zeros(n, 3),
        "obj.object_root_pos": root,
        "obj.object_root_quat": torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(n, 1),
        "obj.object_root_vel": torch.zeros(n, 6),
        "obj.object_mass": torch.ones(n, 1),
        "adr_stepper.adr_level": torch.tensor(_ADR_LEVEL),
        "table.table_transforms": table.repeat(n, 1),
        "contacts.contact_force_left": forces_ln3,
        "contacts.contact_force_right": forces_rn3,
        "contacts.hand_forces": torch.cat([forces_ln3, forces_rn3], dim=-1),
    }


def _cycle(env, program, actions: torch.Tensor):
    program.pre_physics_step(actions)
    for _ in range(env.cfg.decimation):
        program.apply_action()
    dones = program.get_dones()
    rewards = program.get_rewards()
    program.get_observations()
    program.assert_cycle_complete()
    return dones, rewards


def test_droid_lift_rewards_and_terminations(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each term against its formula, restated in this test, on two control cycles, the total as
    the terms minus the penalties, and one out-of-bounds row and one timeout."""
    env = _env("droid_lift")
    program = env.cfg.build_program(env)
    nodes = program.graph.nodes
    assert nodes[NODE.OBJECT_TO_GOAL_REWARD].cfg.gate_sharpness == 12.0
    grasp_cfg = nodes[NODE.GRASP_REWARD].cfg
    assert (grasp_cfg.close_ref, grasp_cfg.finger_fk_indices, grasp_cfg.lifted_gate_sharpness) == (
        pytest.approx(0.8),
        (1, 2),
        15.0,
    )
    assert nodes[NODE.CONTACTS].cfg.finger_bodies == {
        "left": "robotiq_left_inner_finger",
        "right": "robotiq_right_inner_finger",
    }
    apply_cpu_boundary(program, monkeypatch)
    n = env.num_envs
    cuts = _droid_cut_values(env, torch.zeros(n, 3), torch.zeros(n, 3))
    for key, value in cuts.items():
        program.graph.pin(program.graph.ref(key), value)
    action_dim = create_action_layout(env.profile).total_dim
    program.setup(
        warmup_args={"pre_physics_step": (torch.zeros(n, action_dim),)},
        warmup_repeats={"apply_action": env.cfg.decimation},
    )
    assert set(cuts) == simulator_input_keys(program)

    # The squeeze axis from the clean FK the first cycle computes, the forces built on it.
    first = torch.linspace(-0.5, 0.5, n * action_dim).reshape(n, action_dim)
    _cycle(env, program, first)
    fk_nk3 = nodes[NODE.FK_CLEAN].arm_0_pos.view(n, -1, 3)
    axis_n3 = fk_nk3[:, 2] - fk_nk3[:, 1]
    axis_n3 = axis_n3 / (axis_n3.norm(dim=-1, keepdim=True) + 1e-6)
    across_n3 = torch.linalg.cross(axis_n3, torch.tensor([0.0, 0.0, 1.0]).expand(n, 3))
    across_n3 = across_n3 / across_n3.norm(dim=-1, keepdim=True)
    scale_n1 = torch.tensor(_FORCE_SCALE).unsqueeze(-1)
    forces = [
        scale_n1 * (along * axis_n3 + across * across_n3)
        for along, across in zip(_ALONG_N, _ACROSS_N, strict=True)
    ]
    for key, value in _droid_cut_values(env, *forces).items():
        program.graph.pin(program.graph.ref(key), value)
    env.episode_length_buf[:] = torch.tensor([1, 1, env.max_episode_length - 1, 1])
    second = -0.3 * first.flip(0)
    (terminated, truncated), (reward, extras) = _cycle(env, program, second)

    assert torch.equal(terminated, torch.tensor([False, False, False, True]))
    assert torch.equal(truncated, torch.tensor([False, False, True, False]))
    assert set(extras) == {
        "adr_num_increments",
        "in_success_region",
        "object_to_goal_reward",
        "lift_reward",
        "hand_to_object_reward",
        "finger_curl_penalty",
        "grasp_reward",
        "grasp_reward_proximity",
        "grasp_reward_contact",
        "action_rate_penalty",
        "contact_penalty",
        "true_objective_mean",
        "true_objective",
    }
    obj_n3 = torch.tensor(_OBJECT_POS)
    goal_n3 = torch.tensor([-0.5, 0.0, 0.5]).expand(n, 3)
    error_n = (goal_n3 - obj_n3).norm(dim=-1)
    vertical_n = (goal_n3 - obj_n3)[:, 2].abs()
    farthest_n = nodes["hand2obj_dist"].dists.max(dim=-1).values
    hand_q_n = torch.tensor(_GRIPPER_Q)
    # GatedExpRewardNode: exp(-12 * d) * weight * exp(-sharpness * error)
    goal_n = torch.exp(-12.0 * farthest_n) * 5.0 * torch.exp(-17.5 * error_n)
    lift_n = 2.5 * torch.exp(-3.0 * vertical_n)
    hand_n = 2.17 * torch.exp(-17.7 * farthest_n)
    curl_n = -0.075 * hand_q_n.square()
    # GraspRewardNode on the table top at robot z 0 (droid_fr3_boxes: -0.015 + 0.015)
    gate_n = torch.exp(-25.0 * farthest_n)
    closure_n = (hand_q_n / 0.8).clamp(0.0, 1.0)
    ok_n = (closure_n < 0.6).float()
    along_n2 = torch.stack([(f * axis_n3).sum(dim=-1) for f in forces], dim=-1)
    contact_gate_n = (along_n2.abs().min(dim=-1).values / 0.2).clamp(0.0, 1.0)
    lifted_n = 1.0 - torch.exp(-15.0 * obj_n3[:, 2].clamp(min=0.0))
    grasp_n = 2.0 * gate_n * closure_n * ok_n + (
        2.0 * gate_n * closure_n * contact_gate_n * ok_n * (0.2 + 0.8 * lifted_n)
    )
    nongrasp_n = sum((f - along_n2[:, [i]] * axis_n3).norm(dim=-1) for i, f in enumerate(forces))
    rate_n = 0.1 * (second - first).square().sum(dim=-1)
    contact_n = (nongrasp_n - 5.0).clamp(min=0.0) * 0.125
    expected = {
        NODE.OBJECT_TO_GOAL_REWARD: goal_n,
        NODE.LIFT_REWARD: lift_n,
        NODE.HAND_TO_OBJECT_REWARD: hand_n,
        NODE.FINGER_CURL_PENALTY: curl_n,
        NODE.GRASP_REWARD: grasp_n,
        NODE.ACTION_RATE_PENALTY: rate_n,
        NODE.CONTACT_PENALTY: contact_n,
    }
    for name, value in expected.items():
        torch.testing.assert_close(nodes[name].out, value, msg=name)
    torch.testing.assert_close(
        reward, goal_n + lift_n + hand_n + curl_n + grasp_n - rate_n - contact_n
    )
    # Every term pays somewhere, so a swap or a dropped term moves the total.
    assert all(bool((value.abs() > 1e-4).any()) for value in expected.values())
    # Env 0 encloses the object closed past the cap: without the cap its grasp would pay.
    assert gate_n[0] > 0.5 and closure_n[0] > 0.6 and grasp_n[0] == 0.0
    assert torch.equal(extras["true_objective"], torch.full((n,), _ADR_LEVEL))


def _run_droid_lift_cycles(monkeypatch: pytest.MonkeyPatch):
    """The teacher on the CPU boundary through three control cycles at fixed actions, simulator
    stand-ins and finger forces. Returns the task and its program."""
    env = _env("droid_lift")
    assemble_runtime_cfg(env.cfg)
    with engine.build(
        "droid_lift",
        profile=env.profile,
        info=Info(env.num_envs, "cpu"),
        deploy=deployment_build(env.cfg),
    ) as graph:
        task = DroidLiftTask(env, **env.cfg.program_inputs())
    program = task.program(graph)
    apply_cpu_boundary(program, monkeypatch)
    n = env.num_envs
    for key, value in _droid_cut_values(env, torch.zeros(n, 3), torch.zeros(n, 3)).items():
        program.graph.pin(program.graph.ref(key), value)
    action_dim = create_action_layout(env.profile).total_dim
    program.setup(
        warmup_args={"pre_physics_step": (torch.zeros(n, action_dim),)},
        warmup_repeats={"apply_action": env.cfg.decimation},
    )
    first = torch.linspace(-0.5, 0.5, n * action_dim).reshape(n, action_dim)
    _cycle(env, program, first)
    # The finger forces are built on the squeeze axis the first cycle's clean FK computes.
    fk_nk3 = program.graph.nodes[NODE.FK_CLEAN].arm_0_pos.view(n, -1, 3)
    axis_n3 = fk_nk3[:, 2] - fk_nk3[:, 1]
    axis_n3 = axis_n3 / (axis_n3.norm(dim=-1, keepdim=True) + 1e-6)
    across_n3 = torch.linalg.cross(axis_n3, torch.tensor([0.0, 0.0, 1.0]).expand(n, 3))
    across_n3 = across_n3 / across_n3.norm(dim=-1, keepdim=True)
    scale_n1 = torch.tensor(_FORCE_SCALE).unsqueeze(-1)
    forces = [
        scale_n1 * (along * axis_n3 + across * across_n3)
        for along, across in zip(_ALONG_N, _ACROSS_N, strict=True)
    ]
    for key, value in _droid_cut_values(env, *forces).items():
        program.graph.pin(program.graph.ref(key), value)
    _cycle(env, program, -0.3 * first.flip(0))
    _cycle(env, program, 0.2 * first.roll(1, dims=0))
    return task, program


def test_reward_terms_and_penalties_in_aggregation_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reward block hands over its terms and penalties in the order the program's own
    aggregator sums them, and the aggregator is wired to exactly those."""
    task, program = _run_droid_lift_cycles(monkeypatch)
    nodes = program.graph.nodes
    terms = (
        NODE.OBJECT_TO_GOAL_REWARD,
        NODE.LIFT_REWARD,
        NODE.HAND_TO_OBJECT_REWARD,
        NODE.FINGER_CURL_PENALTY,
        NODE.GRASP_REWARD,
    )
    penalties = (NODE.ACTION_RATE_PENALTY, NODE.CONTACT_PENALTY)
    handed_terms, handed_penalties = task.rewards.terms(), task.rewards.penalties()
    assert len(handed_terms) == len(terms) and len(handed_penalties) == len(penalties)
    for handed, name in zip(handed_terms + handed_penalties, terms + penalties, strict=True):
        assert torch.equal(handed, nodes[name].out), name
    agg = task.reward_agg
    for binding, names in (("terms", terms), ("penalties", penalties)):
        wired = [program.graph.ref_key(ref) for ref in agg._dx.inputs[binding]]
        assert wired == [f"{name}.out" for name in names]
    total = sum(handed_terms[1:], handed_terms[0])
    for penalty in handed_penalties:
        total = total - penalty
    assert torch.equal(agg.total_reward, total)


def test_grasp_spec_reaches_the_grasp_cfg() -> None:
    """Each GraspSpec field lands on its GraspRewardNodeCfg field. Distinct values, where the
    registered spec has two equal pairs (both weights 2.0, the force reference and the floor
    0.2)."""
    spec = GraspSpec(
        near_weight=2.0,
        contact_weight=3.0,
        gate_sharpness=25.0,
        contact_force_ref=0.2,
        closure_cap=0.6,
        lifted_gate_floor=0.3,
    )
    assert len(set(astuple(spec))) == len(fields(GraspSpec))
    env = _env("droid_lift")
    assemble_runtime_cfg(env.cfg)
    inputs = {**env.cfg.program_inputs(), "grasp": spec}
    program = get_program_builder("droid_lift")(env, **inputs)
    grasp_cfg = program.graph.nodes[NODE.GRASP_REWARD].cfg
    assert {f.name: getattr(grasp_cfg, f.name) for f in fields(GraspSpec)} == asdict(spec)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("contact_force_ref", 0.0),
        ("gate_sharpness", -1.0),
        ("closure_cap", 1.5),
        ("lifted_gate_floor", -0.1),
        ("near_weight", math.inf),
    ],
)
def test_grasp_spec_refuses_out_of_range_values(field: str, value: float) -> None:
    values = {**asdict(DextrahDroidLiftProgramEnvCfg().program_inputs()["grasp"]), field: value}
    with pytest.raises(ValueError, match=f"GraspSpec.{field}"):
        GraspSpec(**values)


def test_gripper_rewards_refuse_a_gripper_open_at_its_upper_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The grasp reads closure as q over the gripper's upper limit, so a gripper whose open pose
    sits at its upper limit is refused at build. The Droid opens at its lower limit."""
    profile = _env("droid_lift").profile
    hand_slice = profile.get_arm_config(0).hand_joint_slice
    lower, upper = (limits[hand_slice] for limits in profile.joint_position_limits)
    assert DROID_FR3_CELL.hands["primary"].idle_q == tuple(lower)
    cell = deepcopy(DROID_FR3_CELL)
    cell.hands["primary"].idle_q = tuple(upper)
    patch_robot_cell(monkeypatch, cell)
    with pytest.raises(ValueError, match="gripper must open at its lower limit"):
        _build("droid_lift")


def test_isolation_table_lists_droid_lift() -> None:
    assert PROGRAMS["droid_lift"] == ("droid_lift",)


@pytest.mark.parametrize(
    ("cfg_cls", "obs"),
    [
        (DextrahDroidLiftProgramEnvCfg, DROID_LIFT_TEACHER),
        (DextrahDroidLiftDistillProgramEnvCfg, DROID_LIFT_STUDENT),
    ],
)
def test_program_inputs_are_the_cfgs_knobs(cfg_cls: type, obs: Any) -> None:
    """The builder's arguments come off the cfg: the role layouts, the grasp record as the spec
    by its field names, the contact penalty's deadband and the task's action-rate weight and
    gate sharpnesses."""
    cfg = cfg_cls()
    inputs = cfg.program_inputs()
    assert inputs == {
        "obs": obs,
        "grasp": GraspSpec(**asdict(cfg.grasp)),
        "action_rate_weight": ACTION_RATE_WEIGHT,
        "goal_gate_sharpness": 12.0,
        "lifted_gate_sharpness": 15.0,
        "contact_penalty_deadband_n": cfg.contact_penalty.deadband_n,
    }


def test_gate_sharpnesses_reach_their_nodes(monkeypatch: pytest.MonkeyPatch) -> None:
    """The goal reward's and the grasp's gate sharpnesses are the cfg module's constants, not
    values the part holds."""
    monkeypatch.setattr("dextrah.envs.droid.lift.program_env_cfg.GOAL_GATE_SHARPNESS", 7.0)
    monkeypatch.setattr("dextrah.envs.droid.lift.program_env_cfg.LIFTED_GATE_SHARPNESS", 9.0)
    nodes = _build("droid_lift").graph.nodes
    assert nodes[NODE.OBJECT_TO_GOAL_REWARD].cfg.gate_sharpness == 7.0
    assert nodes[NODE.GRASP_REWARD].cfg.lifted_gate_sharpness == 9.0


def test_grasp_and_penalty_overrides_reach_their_nodes() -> None:
    """``env.grasp.*`` and ``env.contact_penalty.deadband_n`` land on the nodes that read them,
    as a recipe's nested keys arrive (``from_dict``)."""
    cfg = DextrahDroidLiftProgramEnvCfg()
    cfg.from_dict(
        {"grasp": {"near_weight": 3.0, "closure_cap": 0.5}, "contact_penalty": {"deadband_n": 4.0}}
    )
    env = fake_env_for(cfg)
    nodes = cfg.build_program(env).graph.nodes
    grasp = nodes[NODE.GRASP_REWARD].cfg
    assert (grasp.near_weight, grasp.closure_cap, grasp.contact_weight) == (3.0, 0.5, 2.0)
    assert nodes[NODE.CONTACT_PENALTY].cfg.force_deadband_n == 4.0
    assert nodes[NODE.ACTION_RATE_PENALTY].cfg.weight == ACTION_RATE_WEIGHT


def _arm_gains(robot_cfg: Any, field: str) -> dict[str, float]:
    actuators = robot_cfg.actuators
    shoulder, forearm = actuators["panda_shoulder"], actuators["panda_forearm"]
    return {**getattr(shoulder, field), **getattr(forearm, field)}


def test_the_robot_cfg_turns_the_finger_contact_reporters_on() -> None:
    """The finger contact sensors find a reporter only when the robot spawns with them on. The
    cell's asset keeps them off."""
    assert DextrahDroidLiftProgramEnvCfg().robot_cfg.spawn.activate_contact_sensors is True
    assert DROID_FR3_CELL.robot_cfg.spawn.activate_contact_sensors is False


def test_arm_gains_reach_the_arm_actuators_once_validated() -> None:
    """``env.arm_gains`` is the arm PD gains' one key: validation writes it onto the shoulder
    and forearm actuators joint by joint, and leaves the cell's asset untouched."""
    joints = [f"panda_joint{i}" for i in range(1, 8)]
    cfg = DextrahDroidLiftProgramEnvCfg()
    stated = dict(zip(joints, cfg.arm_gains.stiffness, strict=True))
    assert _arm_gains(cfg.robot_cfg, "stiffness") == stated
    stiffness = [100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0]
    cfg.from_dict({"arm_gains": {"stiffness": stiffness}})
    validate_program_cfg(resolve_presets(cfg))
    assert _arm_gains(cfg.robot_cfg, "stiffness") == dict(zip(joints, stiffness, strict=True))
    damping = dict(zip(joints, cfg.arm_gains.damping, strict=True))
    assert _arm_gains(cfg.robot_cfg, "damping") == damping
    assert _arm_gains(DROID_FR3_CELL.robot_cfg, "stiffness") == stated


def test_arm_gains_pin_survives_a_second_derivation_after_an_override() -> None:
    """The build derives the cfg again after a recipe override of ``arm_gains``. The pinned
    gains then equal the override, not the declared asset gains, and must not be refused."""
    cfg = DextrahDroidLiftProgramEnvCfg()
    joints = [f"panda_joint{i}" for i in range(1, 8)]
    stiffness = [float(10 * (i + 1)) for i in range(len(joints))]
    cfg.from_dict({"arm_gains": {"stiffness": stiffness}})
    validate_program_cfg(resolve_presets(cfg))
    cfg.derive_task_cfg()
    assert _arm_gains(cfg.robot_cfg, "stiffness") == dict(zip(joints, stiffness, strict=True))


def test_arm_gains_refuse_a_gain_moved_on_the_robot_cfg() -> None:
    """A gain moved on ``robot_cfg`` itself is a second key the pin would overwrite, so it is
    refused by name."""
    cfg = DextrahDroidLiftProgramEnvCfg()
    cfg.robot_cfg.actuators["panda_forearm"].stiffness["panda_joint7"] = 99.0
    # The cfg holds its own copy of the asset.
    assert _arm_gains(DROID_FR3_CELL.robot_cfg, "stiffness")["panda_joint7"] == 50.0
    resolve_presets(cfg)
    with pytest.raises(
        ValueError, match=r"actuators\.panda_forearm\.stiffness=.*env\.arm_gains\.stiffness"
    ):
        validate_program_cfg(cfg)


def test_arm_gains_refuse_a_gain_list_of_another_width() -> None:
    cfg = DextrahDroidLiftProgramEnvCfg()
    cfg.from_dict({"arm_gains": {"damping": [30.0] * 6}})
    resolve_presets(cfg)
    with pytest.raises(ValueError, match="arm_gains.damping holds 6 gains; the Droid arm has 7"):
        validate_program_cfg(cfg)


def test_arm_gains_refusal_compares_against_the_declared_robot_cfg() -> None:
    """A subclass declaring other arm gains on its robot cfg is no second key: the pin writes
    ``arm_gains`` over the gains its own class declares."""
    actuators = DROID_FR3_CELL.robot_cfg.actuators
    forearm = actuators["panda_forearm"].replace(
        stiffness={f"panda_joint{i}": 10.0 for i in (5, 6, 7)}
    )

    @configclass
    class SofterForearmCfg(DextrahDroidLiftProgramEnvCfg):
        robot_cfg = DextrahDroidLiftProgramEnvCfg().robot_cfg.replace(
            actuators={**actuators, "panda_forearm": forearm}
        )

    cfg = SofterForearmCfg()
    validate_program_cfg(resolve_presets(cfg))
    joints = [f"panda_joint{i}" for i in range(1, 8)]
    assert _arm_gains(cfg.robot_cfg, "stiffness") == dict(
        zip(joints, cfg.arm_gains.stiffness, strict=True)
    )


# The Droid lift values the existing checkpoints trained with, literally.
_TRAINED_ADR = {
    "object_wrench": {"max_linear_accel": (0.0, 10.0)},
    "object_spawn": {
        "x_width_spawn": (0.0, 0.4),
        "y_width_spawn": (0.0, 0.7),
        "rotation": (0.0, 1.0),
    },
    "object_state_noise": {
        "object_pos_noise": (0.0, 0.05),
        "object_pos_bias": (0.0, 0.02),
        "object_rot_noise": (0.0, 0.1),
        "object_rot_bias": (0.0, 0.08),
    },
    "robot_spawn": {"joint_pos_noise": (0.0, 0.0), "joint_vel_noise": (0.0, 0.0)},
    "robot_state_noise": {
        "robot_joint_pos_noise": (0.0, 0.08),
        "robot_joint_pos_bias": (0.0, 0.08),
        "robot_joint_vel_noise": (0.0, 0.18),
        "robot_joint_vel_bias": (0.0, 0.08),
    },
    "reward_weights": {
        "finger_curl_reg": (0.1, 0.05),
        "object_to_goal_sharpness": (15.0, 20.0),
        "lift_weight": (5.0, 0.0),
    },
    "pd_targets": {"velocity_target_factor": (1.0, 0.0)},
    "fabric_params": {
        "damping_gain": (10.0, 10.0),
        "arm_speed_scale": (1.0, 1.0),
        "hand_speed_scale": (1.0, 1.0),
    },
    "observation_annealing": {"coefficient": (0.0, 0.0)},
    "contact_penalty": {"scale": (0.0, 0.25)},
}
_UNIT = (1.0, 1.0)
# The materials at (1.0, 1.0), the friction and restitution those checkpoints trained at.
_TRAINED_PHYSICS_ADR = {
    "robot_physics_material": dict.fromkeys(
        ("static_friction_range", "dynamic_friction_range", "restitution_range"), _UNIT
    ),
    "robot_joint_stiffness_and_damping": {
        "stiffness_distribution_params": (0.5, 2.0),
        "damping_distribution_params": (0.5, 2.0),
    },
    "robot_joint_friction": {"friction_distribution_params": (0.0, 5.0)},
    "object_physics_material": dict.fromkeys(
        ("static_friction_range", "dynamic_friction_range", "restitution_range"), _UNIT
    ),
    "object_scale_mass": {"mass_distribution_params": (0.5, 3.0)},
}
_MATERIAL = {
    "static_friction_range": _UNIT,
    "dynamic_friction_range": _UNIT,
    "restitution_range": _UNIT,
    "num_buckets": 250,
}
_SCALED = {"operation": "scale", "distribution": "uniform"}
_TRAINED_PHYSICS_DR = {  # no armature term
    "robot_physics_material": (mdp.randomize_rigid_body_material, "robot", ".*", None, _MATERIAL),
    "robot_joint_stiffness_and_damping": (
        mdp.randomize_actuator_gains,
        "robot",
        None,
        ".*",
        {"stiffness_distribution_params": _UNIT, "damping_distribution_params": _UNIT, **_SCALED},
    ),
    "robot_joint_friction": (
        mdp.randomize_joint_parameters,
        "robot",
        None,
        ".*",
        {"friction_distribution_params": (0.0, 0.0), **_SCALED},
    ),
    "object_physics_material": (mdp.randomize_rigid_body_material, "object", ".*", None, _MATERIAL),
    "object_scale_mass": (
        mdp.randomize_rigid_body_mass,
        "object",
        None,
        None,
        {"mass_distribution_params": _UNIT, **_SCALED},
    ),
}
# (camera, parent, pair_with, width, height, data_types, flip, clip, mask, jitter deg, jitter m):
# 160x120 RGB, the right eye rendered upside down.
_TRAINED_CAMERAS = {
    "left": (
        "left",
        RobotBaseCameraParentCfg(),
        None,
        160,
        120,
        ("rgb",),
        "none",
        2.0,
        NoCameraMaskCfg(),
        3.0,
        0.03,
    ),
    "right": (
        "right",
        CameraStreamParentCfg(stream="left"),
        "left",
        160,
        120,
        ("rgb",),
        "rotate180",
        2.0,
        NoCameraMaskCfg(),
        2.0,
        0.003,
    ),
}


def test_droid_lift_cfg_holds_the_trained_values() -> None:
    """The registered cfgs hold the existing Droid checkpoints' training values table by table,
    against the literals above."""
    teacher, student = DextrahDroidLiftProgramEnvCfg(), DextrahDroidLiftDistillProgramEnvCfg()
    assert (teacher.sim_dt, teacher.sim.dt, teacher.decimation, teacher.episode_length_s) == (
        1 / 120.0,
        1 / 120.0,
        2,
        10.0,
    )
    assert (teacher.sim.render_interval, student.sim.render_interval) == (4, 2)
    assert (teacher.truncate_episodes_on_success, student.truncate_episodes_on_success) == (
        False,
        True,
    )
    assert asdict(teacher.objects) == {
        "spawn_per_env": True,
        "dir": "cube_assets",
        "use_mesh": True,
        "scale_min": 1.0,
        "scale_max": 1.2,
    }
    assert asdict(teacher.spawn) == {
        "x_center": -0.54,
        "y_center": 0.0,
        "left_right_offset": 0.0,
        "height_above_table": 0.1,
    }
    assert asdict(teacher.arm_gains) == {  # franka_ros
        "stiffness": (600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0),
        "damping": (30.0, 30.0, 30.0, 30.0, 10.0, 10.0, 5.0),
    }
    assert teacher.adr_custom_cfg_dict == _TRAINED_ADR
    assert teacher.physics_adr_ranges == _TRAINED_PHYSICS_ADR
    assert {
        name: (term.func, term.asset, term.body_names, term.joint_names, term.params)
        for name, term in DROID_LIFT_PHYSICS_DR.items()
    } == _TRAINED_PHYSICS_DR
    assert teacher.physics_dr() is student.physics_dr() is DROID_LIFT_PHYSICS_DR
    stream_fields = (
        "camera",
        "parent",
        "pair_with",
        "img_width",
        "img_height",
        "data_types",
        "flip",
        "depth_clip_far",
        "mask",
        "rand_rot_range_deg",
        "rand_pos_range_m",
    )
    cameras = {
        name: tuple(getattr(stream, f) for f in stream_fields)
        for name, stream in student.cameras.items()
    }
    assert cameras == _TRAINED_CAMERAS and teacher.cameras == {}


@pytest.mark.parametrize("case", [TEACHER_CASE, STUDENT_CASE], ids=lambda case: case.id)
def test_widths_are_the_post_break_columns(case: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The dry cycle emits the post-break widths and shares teacher inputs across stages."""
    env, program = _build_case(case)
    program = _setup_case(case, env, program, monkeypatch)
    observations, _ = program.get_observations()
    widths = {
        role: {name: value.shape[-1] for name, value in channels.items()}
        for role, channels in observations.items()
    }
    assert widths["critic"] == _CRITIC_WIDTHS
    assert sum(_POLICY_WIDTHS.values()) == 62 and sum(_CRITIC_WIDTHS.values()) == 99
    if case is TEACHER_CASE:
        assert widths["policy"] == _POLICY_WIDTHS
        return
    assert widths["teacher"] == _POLICY_WIDTHS
    state = {
        name: width
        for name, width in _POLICY_WIDTHS.items()
        if name in DROID_LIFT_STUDENT.roles["policy"].names
    }
    assert {name: widths["policy"][name] for name in state} == state


class _RecordingSensor:
    """The Isaac camera as a pinhole stream uses it: blank frames for its refresh and the world
    poses its resets write, recorded."""

    def __init__(self, camera_cfg: Any, num_envs: int) -> None:
        frame = (num_envs, camera_cfg.height, camera_cfg.width)
        rgb = torch.zeros(*frame, 4, dtype=torch.uint8)
        self.data = SimpleNamespace(output={"rgb": rgb, "depth": torch.zeros(*frame, 1)})
        self.world_poses: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def set_world_poses(
        self,
        *,
        positions: torch.Tensor,
        orientations: torch.Tensor,
        env_ids: torch.Tensor,
        convention: str,
    ) -> None:
        assert convention == "ros"
        self.world_poses.append((positions.clone(), orientations.clone(), env_ids.clone()))


class _RecordingCameraSim:
    """The cameras' simulator side: one recording sensor per stream."""

    def __init__(self, num_envs: int) -> None:
        self.num_envs = num_envs
        self.sensors: dict[str, _RecordingSensor] = {}

    def make_sensor(self, node: CameraSourceNode, camera_cfg: Any) -> _RecordingSensor:
        self.sensors[node.cfg.name] = _RecordingSensor(camera_cfg, self.num_envs)
        return self.sensors[node.cfg.name]


def _matrices(poses: torch.Tensor) -> np.ndarray:
    """(k, 7) poses (x, y, z, qx, qy, qz, qw) as (k, 4, 4) float64 transforms."""
    return np.stack([transform_from_pose_xyzw(row[:3], row[3:]) for row in poses.double().numpy()])


def test_the_stereo_pair_sits_at_its_calibrated_pose_through_a_dry_cycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The registered student's eyes, without their jitter, on the Droid's raised base: each
    camera's nominal pose, its transform after the dry cycle and its transform after a reset of
    non-contiguous envs on offset env origins are the panda_link0 calibration yawed 180 degrees
    onto the 0.5 m pedestal (`_env_pose_from_link0`), where the existing Droid students had that
    camera. The reset writes each sensor that pose plus the env origin. The cameras run
    their real setup, reset and refresh on recording sensors, every other source is cut."""
    cfg = DextrahDroidLiftDistillProgramEnvCfg()
    cfg.cameras = {
        name: stream.replace(rand_rot_range_deg=0.0, rand_pos_range_m=0.0)
        for name, stream in cfg.cameras.items()
    }
    env = fake_env_for(cfg)
    origins = torch.arange(env.num_envs * 3, dtype=torch.float32).reshape(-1, 3) * 2.5
    env.scene = SimpleNamespace(env_origins=origins, sensors={})
    sim = _RecordingCameraSim(env.num_envs)
    assemble_runtime_cfg(cfg)
    inputs = cfg.program_inputs()
    with engine.build(
        "droid_lift_distill",
        profile=env.profile,
        info=Info(env.num_envs, "cpu"),
        deploy=deployment_build(cfg),
    ) as graph:
        task = DroidLiftDistillTask(env, sim_io=DroidLiftSimIO(camera=sim), **inputs)
    program = task.program(graph)
    expected = {
        "left": _env_pose_from_link0(droid_cal.LEFT_CAMERA_POSE_LINK0),
        "right": _env_pose_from_link0(droid_cal.RIGHT_CAMERA_POSE_LINK0),
    }
    cameras = {name: program.graph.nodes[camera_node(name)] for name in expected}
    for name, node in cameras.items():
        np.testing.assert_allclose(
            transform_from_pose_xyzw(*node.nominal_env_pose()), expected[name], rtol=0, atol=1e-9
        )
        node.setup_scene()
    apply_cpu_boundary(program, monkeypatch, real=(CameraSourceNode,))
    for key, value in STUDENT_CASE.cut_values(env.num_envs).items():
        if key.rpartition(".")[0] not in {camera_node(name) for name in cameras}:
            program.graph.pin(program.graph.ref(key), value)
    _dry_cycle(env, program)

    ids = torch.tensor([1, 3])
    transforms = {
        name: getattr(node, camera_transform_name(name)) for name, node in cameras.items()
    }
    for name, transform in transforms.items():
        np.testing.assert_allclose(
            _matrices(transform),
            np.broadcast_to(expected[name], (env.num_envs, 4, 4)),
            rtol=0,
            atol=1e-5,
        )
        # Blanked, so only the reset can restore them.
        transform[ids] = 0.0
    program.reset(ids)
    for name, transform in transforms.items():
        np.testing.assert_allclose(
            _matrices(transform),
            np.broadcast_to(expected[name], (env.num_envs, 4, 4)),
            rtol=0,
            atol=1e-5,
        )
        positions, orientations, written_ids = sim.sensors[name].world_poses[-1]
        torch.testing.assert_close(written_ids, ids, rtol=0, atol=0)
        torch.testing.assert_close(positions, transform[ids, :3] + origins[ids])
        torch.testing.assert_close(orientations, transform[ids, 3:])
