"""The registered Rizon-Sharpa lift teacher on CPU: node set, Dict channels packed at the
layout's offsets, reward terms at the cfg's weights, terminations, curriculum interpolation and
the finger-curl gate.

The out-of-bounds box derives from the table and spawn envelope (``RS_BOUNDS``).
Positions on the nominal tabletop and within its shifted-and-yawed footprint stay in play.
"""

from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch
from dex_tensors.engine import Program, TensorRef, build, external

import dextrah.envs.rizon_sharpa.lift.gym_setup  # noqa: F401  (gym registration)
from dextrah.envs.rizon_sharpa.lift.obs_layouts import RS_LIFT_TEACHER
from dextrah.program.bases import Info
from dextrah.robots.base import create_action_layout
from dextrah.robots.cell import active_hand, table_world
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from dextrah.robots.rizon_sharpa.constants import CURLED_Q
from dextrah.tasks.nodes.rewards import QuadPenaltyNodeCfg
from tests.program.conftest import fake_env_for

TASK_ID = "Dextrah-RizonSharpa-Lift-Program"
N = 6
NUM_JOINTS = 29  # 7 arm + 22 hand
HAND_SLICE = (7, 29)
ACTION_DIM = 29  # 6-D palm pose + 22 residuals + 1 synergy coefficient; the only action mode
NUM_FK_POINTS = 6  # five fingertips + palm
NUM_ALL_FK_POINTS = 15  # + nine proximal/middle collision links (constants.FK_BODY_NAMES)
GATE_MIN_DIST = 0.10  # the finger-curl gate the fixture's hand-to-object distances straddle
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
NODES = {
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
# Row 0 at the goal; row 1 0.25 m below it; rows 2-4 outside the box in x, y and z
# (beyond the table-derived ``RS_BOUNDS``); row 5 at the
# goal and timed out.
OBJECT_POS = torch.tensor(
    [
        [0.55, 0.0, 0.75],
        [0.55, 0.0, 0.50],
        [1.20, 0.0, 0.75],
        [0.55, 0.90, 0.75],
        [0.55, 0.0, 0.10],
        [0.55, 0.0, 0.75],
    ]
)
GOAL_DISTANCE = torch.tensor([0.0, 0.25, 0.65, 0.90, 0.65, 0.0])
VERTICAL_ERROR = torch.tensor([0.0, 0.25, 0.0, 0.0, 0.65, 0.0])
TERMINATED = torch.tensor([False, False, True, True, True, False])
# The table-derived out-of-bounds box. Independent oracle: the rizon4s_sharpa_boxes table,
# centre (.585, 0, .215), half sizes (.3675, .61, .015), shifted by up to ±.05 and yawed by
# up to ±5°, 3 cm margin: x half-extent .3675·cos 5° + .61·sin 5° + .05 = .46927 about .585,
# y half-extent .61·cos 5° + .3675·sin 5° + .05 = .68971 about 0; the widest spawn box
# [.45, .85] × [−.25, .25] lies inside; z_min = top .23 − .05 − .03.
RS_BOUNDS = dict(
    x_min=0.08573344537521202,
    x_max=1.084266554624788,
    y_min=-0.7197085012957293,
    y_max=0.7197085012957293,
    z_min=0.15,
)
# Per-point hand-to-object distances, one column per FK body the mesh query measures: the
# six primaries (fingertips + palm — the ``hand2object`` channel) and then the nine
# proximal/middle collision links. The collision columns give the two reductions that read
# all 15 points something the first six cannot: a farther point in every row (the ``max``
# behind hand_to_object_reward) and, in row 3, the nearest point (the gate's ``min``).
PRIMARY_DISTS = torch.tensor(
    [
        [0.05, 0.06, 0.07, 0.08, 0.09, 0.12],
        [0.20, 0.21, 0.22, 0.23, 0.24, 0.25],
        [0.10, 0.11, 0.12, 0.13, 0.14, 0.15],
        [0.30, 0.31, 0.32, 0.33, 0.34, 0.35],
        [0.08, 0.09, 0.10, 0.11, 0.12, 0.13],
        [0.15, 0.16, 0.17, 0.18, 0.19, 0.20],
    ]
)
COLLISION_DISTS = torch.tensor(
    [
        [0.40, 0.41, 0.42, 0.43, 0.44, 0.45, 0.46, 0.47, 0.48],
        [0.50, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.57, 0.58],
        [0.60, 0.61, 0.62, 0.63, 0.64, 0.65, 0.66, 0.67, 0.68],
        [0.04, 0.70, 0.71, 0.72, 0.73, 0.74, 0.75, 0.76, 0.77],
        [0.80, 0.81, 0.82, 0.83, 0.84, 0.85, 0.86, 0.87, 0.88],
        [0.90, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98],
    ]
)
HAND_OBJECT_DISTS = torch.cat([PRIMARY_DISTS, COLLISION_DISTS], dim=-1)
# The nearest of all 15 points is beyond the 0.10 gate in rows 1 and 5 only: row 2 sits
# exactly on it (not far), and row 3's fingertips are far but its thumb PP is at 0.04.
FAR_FROM_OBJECT = torch.tensor([False, True, False, False, False, True])


@pytest.fixture
def built_lift() -> tuple[SimpleNamespace, Program]:
    cfg = gym.spec(TASK_ID).kwargs["env_cfg_entry_point"]()
    cfg.finger_curl_gate.min_dist = GATE_MIN_DIST
    env = fake_env_for(cfg, N)
    return env, cfg.build_program(env)


def _pin(program: Program, name: str, value: torch.Tensor) -> None:
    program.graph.pin(program.graph.ref(name), value)


def _seed_task_inputs(env: SimpleNamespace, program: Program) -> None:
    """Replace simulator inputs; observation, reward and termination nodes run normally."""
    assert env.cfg.objects.use_mesh, "RS lift uses the visdex_objects mesh library"
    q = torch.arange(N * NUM_JOINTS, dtype=torch.float32).reshape(N, NUM_JOINTS) / 100
    for name, value in {
        "articulation.joint_pos": q,
        "articulation.joint_vel": q + 0.25,
        "articulation.measured_joint_torque": q + 0.5,
        "articulation.env_origins": torch.zeros(N, 3),
        "obj.object_root_pos": OBJECT_POS.clone(),
        "obj.object_root_quat": torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(N, 4).clone(),
        "obj.object_root_vel": torch.arange(N * 6, dtype=torch.float32).reshape(N, 6) / 10,
        "obj.object_mass": torch.ones(N, 1),
        "fabric.fabric_q": q + 1,
        "fabric.fabric_qd": q + 2,
        "fabric.fabric_qdd": q + 3,
        "adr_stepper.adr_level": torch.tensor(0.0),
        "last_actions.last_actions": torch.linspace(-1, 1, N * ACTION_DIM).reshape(N, ACTION_DIM),
        # the mesh surface query has no CPU stand-in here: the distances are inputs
        "hand2obj_dist.dists": HAND_OBJECT_DISTS.clone(),
    }.items():
        _pin(program, name, value)
    for name in ("adr", "static", "noise_params", "episode", "dwell", "success_metric"):
        program.graph.nodes[name].reset()


def _expected_terms(env: SimpleNamespace, program: Program) -> dict[str, torch.Tensor]:
    """The four reward terms from the seeded inputs, at the cfg's static weights and its ADR
    table's level-0 values."""
    static = env.cfg.static_params_dict["reward_weights"]
    level0 = {key: lo for key, (lo, _) in env.cfg.adr_custom_cfg_dict["reward_weights"].items()}
    n = program.graph.nodes
    hand_dof = n["articulation"].joint_pos[:, slice(*HAND_SLICE)]
    farthest = HAND_OBJECT_DISTS.max(dim=-1).values
    curl = (hand_dof - torch.tensor(CURLED_Q)).norm(dim=-1).square()
    return {
        "object_to_goal_reward": static["object_to_goal_weight"]
        * torch.exp(-level0["object_to_goal_sharpness"] * GOAL_DISTANCE),
        "lift_reward": level0["lift_weight"]
        * torch.exp(-static["lift_sharpness"] * VERTICAL_ERROR),
        "hand_to_object_reward": static["hand_to_object_weight"]
        * torch.exp(-static["hand_to_object_sharpness"] * farthest),
        "finger_curl_penalty": -level0["finger_curl_reg"] * curl,
    }


def test_robot_dims_and_horizon(built_lift: tuple[SimpleNamespace, Program]) -> None:
    env, _ = built_lift
    assert env.profile.cfg.name == "rizon4s_sharpa"
    assert env.profile.num_joints == NUM_JOINTS
    assert create_action_layout(env.profile).total_dim == ACTION_DIM
    assert env.cfg.num_adr_increments == 50
    assert env.max_episode_length == 600  # 10 s at sim_dt 1/120, decimation 2


def test_registered_node_set(built_lift: tuple[SimpleNamespace, Program]) -> None:
    _, program = built_lift
    assert set(program.graph.nodes) == NODES


def test_out_of_bounds_box_is_derived_from_the_table(
    built_lift: tuple[SimpleNamespace, Program],
) -> None:
    """The program lift types no box: ``SuccessChain`` derives it from the table at its
    worst-case pose and the widest spawn box."""
    _, program = built_lift
    actual = program.graph.nodes["out_of_bounds"].cfg
    box = {key: getattr(actual, key) for key in RS_BOUNDS}
    assert box == pytest.approx(RS_BOUNDS, abs=1e-12)


@pytest.mark.parametrize(
    "object_pos",
    [(0.20, 0.0, 0.75), (1.00, 0.0, 0.75), (0.55, 0.60, 0.75), (0.55, -0.60, 0.75)],
    ids=["x_min", "x_max", "y_max", "y_min"],
)
def test_object_within_the_table_envelope_stays_in_play(
    built_lift: tuple[SimpleNamespace, Program], object_pos: tuple[float, float, float]
) -> None:
    """The table-derived box keeps these positions in play: the y pair rests
    on the nominal tabletop, the x pair inside the table's shifted-and-yawed footprint."""
    env, program = built_lift
    _seed_task_inputs(env, program)
    object_root_pos = OBJECT_POS.clone()
    object_root_pos[0] = torch.tensor(object_pos)
    _pin(program, "obj.object_root_pos", object_root_pos)
    env.episode_length_buf[:] = 1
    program.graph.nodes["episode"].refresh()
    terminated, truncated = program.get_dones()
    assert torch.equal(terminated, TERMINATED)
    assert not truncated.any()


def test_palm_pose_reads_the_palm_body(built_lift: tuple[SimpleNamespace, Program]) -> None:
    """RS orders its primary FK bodies five fingertips first and the palm LAST
    (``constants.PRIMARY_FK_BODY_NAMES``; KA leads with the palm), so the cortex feedback
    ``palm_pose`` must take the palm's FK point — the cell's ``palm_body_name`` — not point 0,
    which here is the thumb tip."""
    env, program = built_lift
    _seed_task_inputs(env, program)
    n = program.graph.nodes
    primaries = env.profile.cfg.arm_configs[0].fk_body_names["primary"]
    palm = primaries.index(active_hand(RIZON_SHARPA_CELL.profile_cfg).palm_body)
    assert palm == NUM_FK_POINTS - 1, primaries
    fk = n["fk_palm"].arm_0_pos
    palm_pos, thumb_pos = fk[:, 3 * palm : 3 * palm + 3], fk[:, :3]
    assert not torch.allclose(palm_pos, thumb_pos)  # distinct bodies at HOME
    palm_pose = n["palm_pose"].palm_pose
    assert torch.equal(
        palm_pose[:, 3:], n["action_mapping"].arm_target[:, 3:6]
    )  # commanded orientation
    assert torch.equal(palm_pose[:, :3], palm_pos)


def test_roles_are_ordered_dict_channels(built_lift: tuple[SimpleNamespace, Program]) -> None:
    _, program = built_lift
    obs = program.observation_refs()
    assert tuple(obs) == ("policy", "critic")
    bindings: dict[str, tuple[object, str]] = {}
    for role, names in (("policy", POLICY_CHANNELS), ("critic", CRITIC_CHANNELS)):
        assert isinstance(obs[role], dict), role
        assert tuple(obs[role]) == names
        assert RS_LIFT_TEACHER.roles[role].names == names
        for name, ref in obs[role].items():
            assert isinstance(ref, TensorRef)
            assert bindings.setdefault(name, (ref.node, ref.attr)) == (ref.node, ref.attr), name
    RS_LIFT_TEACHER.check(obs)


def test_channels_pack_at_the_layout_offsets(built_lift: tuple[SimpleNamespace, Program]) -> None:
    env, program = built_lift
    _seed_task_inputs(env, program)
    obs, _ = program.get_observations()
    for role in ("policy", "critic"):
        channels, layout = obs[role], RS_LIFT_TEACHER.roles[role]
        assert isinstance(channels, dict)
        packed = torch.cat([channels[name] for name in layout.names], dim=-1)
        offset = 0
        for name, value in channels.items():
            assert layout.offsets()[name] == (offset, offset + value.shape[-1])
            assert torch.equal(value, packed[:, offset : offset + value.shape[-1]])
            offset += value.shape[-1]
        assert packed.shape == (N, offset)
        assert layout.width() == offset


def test_rewards_terminations_and_adr_values(built_lift: tuple[SimpleNamespace, Program]) -> None:
    env, program = built_lift
    _seed_task_inputs(env, program)
    env.episode_length_buf[:] = torch.tensor([1, 1, 1, 1, 1, 599])
    program.graph.nodes["episode"].refresh()
    terminated, truncated = program.get_dones()
    assert torch.equal(terminated, TERMINATED)
    assert torch.equal(truncated, torch.tensor([False, False, False, False, False, True]))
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
    expected = _expected_terms(env, program)
    # The gate suspends the regularizer: zero within reach of
    # the object, the ungated value beyond.
    expected["finger_curl_penalty"] = expected["finger_curl_penalty"] * FAR_FROM_OBJECT.float()
    for name, value in expected.items():
        torch.testing.assert_close(n[name].out, value)
    assert torch.equal(expected["finger_curl_penalty"] == 0, ~FAR_FROM_OBJECT)
    torch.testing.assert_close(reward, sum(expected.values()))
    assert torch.equal(
        n["in_success"].in_success_region, torch.tensor([True, False, False, False, False, True])
    )
    torch.testing.assert_close(extras["true_objective"], torch.full((N,), 2 / 6))
    table = env.cfg.adr_custom_cfg_dict
    assert n["adr"].adr_num_increments == 0
    assert n["adr"].reward_weights_lift_weight == table["reward_weights"]["lift_weight"][0]
    assert (
        n["adr"].observation_annealing_coefficient
        == table["observation_annealing"]["coefficient"][0]
    )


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
    fraction = level / env.cfg.num_adr_increments
    assert adr.adr_num_increments == level
    for group, values in env.cfg.adr_custom_cfg_dict.items():
        for key, (lo, hi) in values.items():
            if group == "fabric_params":  # fabric params interpolate in log space
                expected = lo * (hi / lo) ** fraction
            else:
                expected = lo + (hi - lo) * fraction
            torch.testing.assert_close(
                torch.as_tensor(getattr(adr, f"{group}_{key}")).float(),
                torch.tensor(expected),
                msg=f"{group}.{key}",
            )


def test_hand_to_object_distances_cover_every_fk_body(
    built_lift: tuple[SimpleNamespace, Program],
) -> None:
    """The mesh query measures every FK body — the six primaries the ``hand2object``
    channel reports and the nine collision links — and both
    ``hand_to_object_reward`` (``max``) and the finger-curl gate (``min``) reduce over all of
    them. KA cannot tell the two
    apart (its collision list is empty), so the fixture here must: a collision column is the
    farthest point in every row and the nearest in row 3."""
    env, program = built_lift
    _seed_task_inputs(env, program)
    n = program.graph.nodes
    arm = env.profile.cfg.arm_configs[0]
    assert arm.all_fk_body_names == arm.fk_body_names["primary"] + arm.fk_body_names["collision"]
    assert len(arm.all_fk_body_names) == NUM_ALL_FK_POINTS
    assert "fk_clean.arm_0_all_pos" in program.graph.reads("hand2obj_dist")  # every body is queried
    assert n["fk_clean"].arm_0_all_pos.shape == (N, 3 * NUM_ALL_FK_POINTS)
    assert HAND_OBJECT_DISTS.shape == (N, len(arm.all_fk_body_names))
    assert torch.equal(n["hand2object_obs"].out, PRIMARY_DISTS)  # the channel is the primaries
    assert (COLLISION_DISTS.max(dim=-1).values > PRIMARY_DISTS.max(dim=-1).values).all()
    assert not torch.equal(PRIMARY_DISTS.min(dim=-1).values > GATE_MIN_DIST, FAR_FROM_OBJECT)
    assert torch.equal(HAND_OBJECT_DISTS.min(dim=-1).values > GATE_MIN_DIST, FAR_FROM_OBJECT)


def test_finger_curl_gate_suspends_the_penalty_near_the_object(
    built_lift: tuple[SimpleNamespace, Program],
) -> None:
    env, gated_program = built_lift
    _seed_task_inputs(env, gated_program)
    reward, _ = gated_program.get_rewards()
    gated = gated_program.graph.nodes["finger_curl_penalty"].out.clone()

    env.cfg.finger_curl_gate.min_dist = None  # opt-out: always-on penalty
    ungated_program = env.cfg.build_program(env)
    assert set(ungated_program.graph.nodes) == NODES  # the gate adds no node
    _seed_task_inputs(env, ungated_program)
    ungated_program.get_rewards()
    ungated = ungated_program.graph.nodes["finger_curl_penalty"].out
    assert (ungated < 0).all()
    assert torch.equal(HAND_OBJECT_DISTS.min(dim=-1).values > GATE_MIN_DIST, FAR_FROM_OBJECT)
    # The penalty stands while the hand is far and is zero near the object.
    torch.testing.assert_close(gated, ungated * FAR_FROM_OBJECT.float())
    assert torch.equal(gated == 0, ~FAR_FROM_OBJECT)
    expected = _expected_terms(env, gated_program)
    expected["finger_curl_penalty"] = gated
    torch.testing.assert_close(reward, sum(expected.values()))


@pytest.mark.parametrize("missing", ["gate_dists", "gate_min_dist"])
def test_half_a_gate_is_refused(built_lift: tuple[SimpleNamespace, Program], missing: str) -> None:
    env, _ = built_lift
    cfg = QuadPenaltyNodeCfg(
        hand_slice=HAND_SLICE,
        target_q=tuple(CURLED_Q),
        gate_min_dist=None if missing == "gate_min_dist" else GATE_MIN_DIST,
    )
    with pytest.raises(ValueError, match="set together or both left unset"):
        with build("half_gate", profile=env.profile, info=Info(N, "cpu")):
            joint_pos = external("joint_pos", shape=(N, NUM_JOINTS))
            weight = external("weight", shape=(1,))
            dists = external("dists", shape=(N, NUM_FK_POINTS))
            cfg.make(
                env,
                joint_pos=joint_pos,
                weight=weight,
                gate_dists=None if missing == "gate_dists" else dists,
            )


def test_a_profile_without_an_indexed_cell_is_refused(
    built_lift: tuple[SimpleNamespace, Program],
) -> None:
    env, _ = built_lift
    env.profile.cfg.name = "unindexed_robot"
    with pytest.raises(ValueError, match="robot 'unindexed_robot' has no cell"):
        env.cfg.build_program(env)


def test_a_robot_without_a_table_world_is_refused_by_name() -> None:
    """A missing world is refused before building the program's scene."""
    with pytest.raises(ValueError, match="cell 'rizon4s_sharpa' records no table world"):
        table_world(RIZON_SHARPA_CELL.replace(world=None))
