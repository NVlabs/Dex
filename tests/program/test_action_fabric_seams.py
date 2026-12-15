"""The action chain's `pose` mode, the fabric node cfg it builds and its injectable mapping.

Under `pose` the chain maps a 6-D palm pose target plus absolute hand joint targets, with
no PCA basis. The `action_mapping_cfg` argument replaces the default pose mapping under the same
five node names, is made with the default mapping's wiring and is refused under `cspace`. The
fabric node cfg is pinned for the Kuka-Allegro pose_pca lift and the Droid lift. The fabric node
exposes the adapter its first reset builds as `fabric_adapter`.

The pose programs are the Kuka-Allegro pose lifts with the profile's `action_mode` set to
`pose` and the cell's PCA basis withheld. The adapter test runs a fabric node on a mock adapter
in a minimal graph. CPU only, no Isaac Lab.
"""

from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import gymnasium as gym
import pytest
import torch
from dex_tensors.engine import Program, build, external

import dextrah.envs.droid.lift.gym_setup  # noqa: F401  (gym registration)
import dextrah.envs.kuka_allegro.lift.gym_setup  # noqa: F401  (gym registration)
from dextrah.nodes import fabric as fabric_nodes
from dextrah.nodes.fabric import FabricNode, FabricNodeCfg, global_fabric_timing
from dextrah.nodes.kinematics import PalmPoseNode
from dextrah.program.bases import Info
from dextrah.robots.base import create_action_layout
from dextrah.robots.kuka_allegro.cell import KUKA_ALLEGRO_CELL
from dextrah.tasks import lift
from dextrah.tasks.action_fabric import ActionFabric
from dextrah.tasks.nodes.actions import (
    PoseActionTargetsNode,
    PoseActionTargetsNodeCfg,
    RelativeActionTargetsNodeCfg,
)
from tests.program.conftest import fake_env_for

N = 4
NUM_JOINTS = 8
POSE_LIFT = "Dextrah-KukaAllegro-Pose-Lift-Program"
DROID_LIFT = "Dextrah-Droid-Lift"
CSPACE_LIFT = "Dextrah-KukaAllegro-Cspace-Lift-Program"
# The action chain's node group, in registration order, whatever is injected.
ACTION_CHAIN = (
    "action_mapping",
    "last_actions",
    "fabric",
    "palm_pose",
    "fabric_targets",
)

Keywords = dict[str, Any]


def _lift(
    monkeypatch: pytest.MonkeyPatch,
    action_mode: str,
    extra: Callable[[Keywords], Keywords] = lambda kwargs: {},
    *,
    withhold_pca: bool = True,
) -> tuple[SimpleNamespace, Program]:
    """The Kuka-Allegro lift built in ``action_mode``, its ``ActionFabric`` called with the lift's
    keywords plus ``extra(keywords)``. Under ``pose`` the cell's PCA basis is withheld unless the
    test asks for it, since a pose chain refuses one."""

    def action_fabric(**kwargs: Any) -> ActionFabric:
        if action_mode == "pose" and withhold_pca:
            kwargs.update(hand_pca_eigenvectors=None, hand_pca_offset=None)
        return ActionFabric(**kwargs, **extra(kwargs))

    monkeypatch.setattr(lift, "ActionFabric", action_fabric)
    task_id = {"pose": POSE_LIFT, "cspace": CSPACE_LIFT}[action_mode]
    cfg = gym.spec(task_id).kwargs["env_cfg_entry_point"]()
    cfg.profile_cfg = cfg.profile_cfg.replace(action_mode=action_mode)
    env = fake_env_for(cfg, num_envs=N)
    return env, cfg.build_program(env)


def _inputs_of(program: Program, name: str) -> list[str]:
    """The node's input and output lines of the graph's wiring dump, without the header line
    that names the node's type."""
    lines = program.graph.wiring().splitlines()
    start = lines.index(next(line for line in lines if line.startswith(f"{name}  [")))
    block = []
    for line in lines[start + 1 :]:
        if not line.startswith("    "):
            break
        block.append(line)
    return block


def _assert_action_chain_order(program: Program) -> None:
    names = list(program.graph.nodes)
    first = names.index(ACTION_CHAIN[0])
    assert tuple(names[first : first + len(ACTION_CHAIN)]) == ACTION_CHAIN


# -- probes ---------------------------------------------------------------------------------


class _ProbePoseMapping(PoseActionTargetsNode):
    """A pose mapping of another type than the default, as a robot's own mapping would be."""


@dataclass(kw_only=True)
class _ProbePoseMappingCfg(PoseActionTargetsNodeCfg):
    class_type = _ProbePoseMapping


def _mock_adapter(events: list[str]) -> Mock:
    """A fabric adapter that records each integration in `events`."""

    def integrate(q: torch.Tensor, qd: torch.Tensor, *args: Any, **kwargs: Any) -> tuple:
        events.append("adapter")
        return torch.zeros_like(q), torch.zeros_like(qd)

    adapter = Mock(side_effect=integrate)
    adapter.qdd = torch.zeros(N, NUM_JOINTS)
    return adapter


class _ProbeFabricNode(FabricNode):
    """A fabric node on a mock adapter that records adapter builds and integrations in `events`."""

    def __init__(self, cfg: FabricNodeCfg, **wiring: Any) -> None:
        super().__init__(cfg, **wiring)
        self.events: list[str] = []

    def _create_fabric(self) -> Mock:
        self.events.append("create")
        return _mock_adapter(self.events)


@dataclass(kw_only=True)
class _ProbeFabricNodeCfg(FabricNodeCfg):
    class_type = _ProbeFabricNode


def _fabric_program(cfg_type: type[FabricNodeCfg]) -> tuple[Program, Any]:
    """A minimal program around one fabric node, its inputs set, before its first reset."""
    profile = SimpleNamespace(
        num_joints=NUM_JOINTS,
        cfg=SimpleNamespace(robot_base_pos=(0.0, 0.0, 0.5), action_mode="pose"),
    )
    with build("fabric", profile=profile, info=Info(N, "cpu")) as graph:
        arm = external("arm", shape=(N, 6))
        hand = external("hand", shape=(N, 1))
        damping = external("damping", shape=(1,))
        arm_scale = external("arm_scale", shape=(1,))
        hand_scale = external("hand_scale", shape=(1,))
        seed = external("seed", shape=(N, NUM_JOINTS))
        table = external("table", shape=(N, 7))
        origins = external("origins", shape=(N, 3))
        fabric = cfg_type(
            robot_config="droid_fr3",
            world_name="droid_fr3_boxes",
            camera_collisions=None,
            eager=False,
            **global_fabric_timing(1 / 60),
        ).make(
            arm_targets=[arm],
            hand_targets=[hand],
            damping=damping,
            arm_speed_scale=arm_scale,
            hand_speed_scale=hand_scale,
            seed_from=seed,
            table_transforms=table,
            env_origins=origins,
        )
    for ext, value in (
        (arm, torch.zeros(N, 6)),
        (hand, torch.zeros(N, 1)),
        (damping, torch.tensor([30.0])),
        (arm_scale, torch.tensor([0.7])),
        (hand_scale, torch.tensor([0.4])),
        (seed, torch.zeros(N, NUM_JOINTS)),
        (table, torch.zeros(N, 7)),
        (origins, torch.zeros(N, 3)),
    ):
        ext.set(value)
    return graph.program(), fabric


@pytest.fixture
def adapter_cache(monkeypatch: pytest.MonkeyPatch) -> dict:
    """An empty host adapter cache for the test, with the cache switched on."""
    cache: dict = {}
    monkeypatch.setattr(fabric_nodes, "_ADAPTER_CACHE", cache)
    return cache


# -- pose mode ------------------------------------------------------------------------------


def test_pose_mode_builds_five_node_names_without_pca(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pose chain registers the five names in order. Its mapping lerps the raw action into the
    arm's palm pose limits and the hand's joint limits, its palm pose is ``PalmPoseNode`` (the
    palm test pins the values) and the fabric gets no PCA basis."""
    env, program = _lift(monkeypatch, "pose")
    _assert_action_chain_order(program)
    nodes = program.graph.nodes
    assert type(nodes["action_mapping"]) is PoseActionTargetsNode
    assert type(nodes["palm_pose"]) is PalmPoseNode
    fabric_cfg = nodes["fabric"].cfg
    assert fabric_cfg.hand_pca_eigenvectors is None
    assert fabric_cfg.hand_pca_offset is None

    arm = env.profile.get_arm_config(0)
    action_dim = create_action_layout(env.profile).total_dim
    assert action_dim == 6 + arm.num_hand_joints
    action = torch.linspace(-1, 1, N * action_dim).reshape(N, action_dim)
    program.graph.pin(program.graph.ref("policy_actions"), action)
    pose_lower, pose_upper = (torch.tensor(v, dtype=torch.float32) for v in arm.pose_limits)
    hand_lower, hand_upper = (
        torch.as_tensor(v, dtype=torch.float32)[arm.hand_joint_slice]
        for v in env.profile.joint_position_limits
    )
    mapping = nodes["action_mapping"]
    expected_arm = pose_lower + (action[:, :6] + 1) / 2 * (pose_upper - pose_lower)
    expected_hand = hand_lower + (action[:, 6:] + 1) / 2 * (hand_upper - hand_lower)
    assert torch.allclose(mapping.arm_target, expected_arm, atol=1e-6)
    assert torch.allclose(mapping.hand_target, expected_hand, atol=1e-6)


def test_pose_mode_refuses_a_hand_pca_basis(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pose hand half is absolute joint targets: a PCA basis handed in is a build error,
    never a basis the adapter would silently ignore."""
    with pytest.raises(ValueError, match="pose.*PCA"):
        _lift(monkeypatch, "pose", withhold_pca=False)


# -- injected action mapping ----------------------------------------------------------------


def test_injected_mapping_cfg_replaces_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """An injected mapping cfg is made under the name ``action_mapping`` with the wiring the
    default pose mapping gets, and the fabric reads its targets."""
    _, default = _lift(monkeypatch, "pose")
    default_mapping = default.graph.nodes["action_mapping"]
    injected_cfg = _ProbePoseMappingCfg()
    _, program = _lift(monkeypatch, "pose", lambda kwargs: {"action_mapping_cfg": injected_cfg})
    _assert_action_chain_order(program)
    nodes = program.graph.nodes
    mapping = nodes["action_mapping"]
    assert type(mapping) is _ProbePoseMapping
    assert mapping.cfg is injected_cfg
    assert _inputs_of(program, "action_mapping") == _inputs_of(default, "action_mapping")
    for name in ("arm_lower", "arm_upper", "hand_lower", "hand_upper"):
        assert torch.equal(getattr(mapping, name), getattr(default_mapping, name))
    assert nodes["fabric"]._dx.inputs["arm_targets"][0].node is mapping
    assert nodes["fabric"]._dx.inputs["hand_targets"][0].node is mapping


def test_injected_mapping_cfg_is_refused_under_cspace(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cspace chain has no injectable mapping: a cfg handed in, even a relative mapping's
    own, is a build error."""
    injected_cfg = RelativeActionTargetsNodeCfg(max_delta=0.1, num_arm_joints=7)
    with pytest.raises(ValueError, match="action_mapping_cfg.*cspace"):
        _lift(monkeypatch, "cspace", lambda kwargs: {"action_mapping_cfg": injected_cfg})


# -- built fabric cfg -----------------------------------------------------------------------

_KA_PCA = KUKA_ALLEGRO_CELL.hands["primary"].pca
# Both lifts run the fabric at the 1/60 s policy period with no camera collisions.
_PERIOD_S = 1 / 60


@pytest.mark.parametrize(
    "task_id, expected",
    [
        pytest.param(
            POSE_LIFT,
            FabricNodeCfg(
                robot_config="kuka_allegro",
                camera_collisions=None,
                eager=False,
                **global_fabric_timing(_PERIOD_S),
                world_name="kuka_allegro_boxes",
                hand_pca_eigenvectors=_KA_PCA.eigenvectors,
                hand_pca_offset=_KA_PCA.offset,
            ),
            id="kuka_allegro_pose_pca_lift",
        ),
        pytest.param(
            DROID_LIFT,
            FabricNodeCfg(
                robot_config="droid_fr3",
                camera_collisions=None,
                eager=False,
                **global_fabric_timing(_PERIOD_S),
                world_name="droid_fr3_boxes",
            ),
            id="droid_lift",
        ),
    ],
)
def test_chain_builds_the_fabric_node_cfg_from_its_arguments(
    task_id: str, expected: FabricNodeCfg
) -> None:
    """The lift's fabric node cfg holds exactly the robot config, world, timing and hand PCA basis
    the lift hands the chain, and the targets node reads the same time dilation."""
    cfg = gym.spec(task_id).kwargs["env_cfg_entry_point"]()
    nodes = cfg.build_program(fake_env_for(cfg, num_envs=N)).graph.nodes
    assert type(nodes["fabric"]) is FabricNode
    assert nodes["fabric"].cfg == expected
    assert nodes["fabric_targets"].cfg.time_dilation == expected.time_dilation


# -- fabric adapter -------------------------------------------------------------------------


def test_fabric_adapter_is_the_adapter_the_first_reset_builds(adapter_cache: dict) -> None:
    """The accessor refuses before the first reset, then hands out the adapter the node steps."""
    program, fabric = _fabric_program(_ProbeFabricNodeCfg)
    with pytest.raises(RuntimeError, match="fabric adapter not built yet"):
        fabric.fabric_adapter
    program.reset()
    adapter = fabric.fabric_adapter
    adapter.assert_not_called()
    fabric.step()
    adapter.assert_called_once()


@pytest.mark.parametrize("field", ["fabric_q", "fabric_qd", "fabric_qdd"])
def test_fabric_carry_refuses_mismatched_shape_without_partial_restore(
    adapter_cache: dict, field: str
) -> None:
    program, fabric = _fabric_program(_ProbeFabricNodeCfg)
    program.reset()
    before = fabric.get_state()
    blob = {name: value + 1 for name, value in before.items()}
    blob[field] = torch.zeros(N - 1, NUM_JOINTS)
    with pytest.raises(ValueError, match=field):
        fabric.set_state(blob)
    for name, value in fabric.get_state().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_fabric_carry_refuses_missing_fields_without_partial_restore(adapter_cache: dict) -> None:
    program, fabric = _fabric_program(_ProbeFabricNodeCfg)
    program.reset()
    before = fabric.get_state()
    for missing in before:
        blob = {name: value + 1 for name, value in before.items() if name != missing}
        with pytest.raises(ValueError, match=missing):
            fabric.set_state(blob)
        for name, value in fabric.get_state().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
