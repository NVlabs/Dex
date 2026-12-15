"""Absolute-hand targets against joint-limit arithmetic, including the block opt-in on both
reposing cells' cspace programs (the KA lift, the RS FMB teacher); the cell spec's recorded
mode is the block's declared default, which the families omit; and both cells' action chains
in both hand modes on the real fabric (``-m gpu``): eager against captured, and absolute
against relative in lockstep."""

import inspect
from dataclasses import dataclass, replace
from functools import partial
from types import ModuleType, SimpleNamespace

import gymnasium as gym
import pytest
import torch
from dex_tensors.engine import Program, build, external

import dextrah.envs.kuka_allegro.lift.gym_setup  # noqa: F401
from dextrah.envs.kuka_allegro.cspace_reposing.spec import KUKA_ALLEGRO_REPOSING
from dextrah.envs.rizon_sharpa.cspace_reposing.spec import RIZON_SHARPA_REPOSING
from dextrah.nodes.fabric import FabricNode
from dextrah.nodes.reposing import (
    RelativeArmAbsoluteHandActionMappingNode,
    RelativeArmAbsoluteHandActionMappingNodeCfg,
)
from dextrah.program.bases import Info
from dextrah.program.specs.reposing import HAND_ACTION_MODES
from dextrah.robots.base import RobotProfile, create_action_layout
from dextrah.robots.kuka_allegro.profile import KUKA_ALLEGRO_PROFILE_CFG
from dextrah.tasks import insertion as insertion
from dextrah.tasks import lift as lift
from dextrah.tasks.action_fabric import ActionFabric
from dextrah.tasks.nodes.actions import RelativeActionTargetsNode
from tests.program.cases.kuka_allegro_cspace_lift import CASE as KA_CSPACE_LIFT
from tests.program.cases.rizon_sharpa_insertion import CASE as RS_CSPACE_FMB
from tests.program.conftest import TaskCase, fake_env_for
from tests.program.cpu_boundary import apply_cpu_boundary

N = 8


@pytest.fixture
def profile() -> RobotProfile:
    profile = RobotProfile(KUKA_ALLEGRO_PROFILE_CFG.replace(action_mode="cspace"))
    profile.load_urdf()
    return profile


def _inputs(profile: RobotProfile) -> tuple[torch.Tensor, torch.Tensor]:
    lower, upper = (torch.as_tensor(v, dtype=torch.float32) for v in profile.joint_position_limits)
    current = torch.lerp(lower, upper, torch.linspace(0, 1, N).unsqueeze(1))
    actions = 3 * torch.randn(N, profile.num_joints, generator=torch.Generator().manual_seed(13))
    actions[:5] = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0]).unsqueeze(1)
    return actions, current


def _expected_targets(
    profile: RobotProfile,
    actions: torch.Tensor,
    current: torch.Tensor,
    *,
    max_delta: float,
    hand_absolute: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scalar double-precision arithmetic, independent of the batched node code."""
    lower, upper = profile.joint_position_limits
    arm_width = profile.get_arm_config(0).num_arm_joints
    rows = []
    for action_row, current_row in zip(actions.tolist(), current.tolist(), strict=True):
        row = []
        for joint, (action, position) in enumerate(zip(action_row, current_row, strict=True)):
            lo, hi = float(lower[joint]), float(upper[joint])
            if hand_absolute and joint >= arm_width:
                fraction = min(1.0, max(0.0, (action + 1.0) / 2.0))
                target = (1.0 - fraction) * lo + fraction * hi
            else:
                target = position + action * max_delta
            row.append(min(hi, max(lo, target)))
        rows.append(row)
    expected = torch.tensor(rows, dtype=actions.dtype)
    return expected[:, :arm_width], expected[:, arm_width:]


@pytest.mark.parametrize("max_delta", (0.0025, 0.1))
def test_absolute_hand_targets_follow_joint_limits(profile: RobotProfile, max_delta: float) -> None:
    actions, current = _inputs(profile)
    expected_arm, expected_hand = _expected_targets(
        profile, actions, current, max_delta=max_delta, hand_absolute=True
    )
    lower, upper = (torch.as_tensor(v, dtype=torch.float32) for v in profile.joint_position_limits)
    arm_width = profile.get_arm_config(0).num_arm_joints
    with build("mapping", profile=profile, info=Info(N, "cpu")):
        action = external("actions", shape=actions.shape)
        prev_q = external("current", shape=current.shape)
        node = RelativeArmAbsoluteHandActionMappingNodeCfg(
            max_delta=max_delta, num_arm_joints=arm_width
        ).make(action=action, prev_q=prev_q, lower=lower, upper=upper)
    action.set(actions)
    prev_q.set(current)
    torch.testing.assert_close(node.arm_target, expected_arm)
    torch.testing.assert_close(node.hand_target, expected_hand)
    assert torch.equal(node.hand_target[:2], lower[arm_width:].expand(2, -1))
    assert torch.equal(node.hand_target[3:5], upper[arm_width:].expand(2, -1))
    assert torch.equal(node.arm_target[2], current[2, :arm_width])
    assert not torch.equal(node.hand_target[2], current[2, arm_width:])
    assert torch.equal(node.arm_target[0], lower[:arm_width])
    # Hand targets depend on the action and limits, not the previous hand posture.
    original_hand = node.hand_target.clone()
    moved_hand = current.clone()
    moved_hand[:, arm_width:] = upper[arm_width:]
    prev_q.set(moved_hand)
    assert torch.equal(node.hand_target, original_hand)


def _lift_program(
    monkeypatch: pytest.MonkeyPatch, *, action_mode: str, hand_absolute: bool | None
) -> tuple[SimpleNamespace, Program]:
    if hand_absolute is not None:
        monkeypatch.setattr(
            lift, "ActionFabric", partial(ActionFabric, hand_absolute=hand_absolute)
        )
    control = {"cspace": "Cspace", "pose_pca": "Pose"}[action_mode]
    cfg = gym.spec(f"Dextrah-KukaAllegro-{control}-Lift-Program").kwargs["env_cfg_entry_point"]()
    env = fake_env_for(cfg, num_envs=N)
    return env, cfg.build_program(env)


@pytest.mark.parametrize(
    "hand_absolute", (None, False, True), ids=("omitted", "relative", "absolute")
)
def test_action_fabric_selects_mapping_and_preserves_relative_targets(
    monkeypatch: pytest.MonkeyPatch, hand_absolute: bool | None
) -> None:
    env, program = _lift_program(monkeypatch, action_mode="cspace", hand_absolute=hand_absolute)
    mapping = program.graph.nodes["action_mapping"]
    expected_type = (
        RelativeArmAbsoluteHandActionMappingNode if hand_absolute else RelativeActionTargetsNode
    )
    assert type(mapping) is expected_type
    actions, current = _inputs(env.profile)
    program.graph.pin(program.graph.ref("policy_actions"), actions)
    program.graph.pin(program.graph.ref("fabric.fabric_q"), current)
    expected_arm, expected_hand = _expected_targets(
        env.profile,
        actions,
        current,
        max_delta=mapping.cfg.max_delta,
        hand_absolute=bool(hand_absolute),
    )
    torch.testing.assert_close(mapping.arm_target, expected_arm)
    torch.testing.assert_close(mapping.hand_target, expected_hand)


def test_action_fabric_rejects_absolute_hand_with_pose_pca(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="hand_absolute.*cspace"):
        _lift_program(monkeypatch, action_mode="pose_pca", hand_absolute=True)


def _force_action_fabric(
    monkeypatch: pytest.MonkeyPatch, family: ModuleType, **forced: bool
) -> None:
    """Build the family's ActionFabric with ``forced`` over the keywords the family passes
    (the lift passes ``eager`` itself, so a ``partial`` would lose to the call)."""

    def action_fabric(**kwargs: object) -> ActionFabric:
        return ActionFabric(**{**kwargs, **forced})

    monkeypatch.setattr(family, "ActionFabric", action_fabric)


@pytest.mark.parametrize(
    "hand_absolute", (None, False, True), ids=("omitted", "relative", "absolute")
)
def test_action_fabric_selects_mapping_on_the_rizon_sharpa_fmb_teacher(
    monkeypatch: pytest.MonkeyPatch, hand_absolute: bool | None
) -> None:
    """The RS cspace chain respects joint limits in either hand mode."""
    if hand_absolute is not None:
        _force_action_fabric(monkeypatch, insertion, hand_absolute=hand_absolute)
    cfg = RS_CSPACE_FMB.cfg_factory()
    env = fake_env_for(cfg, num_envs=N)
    program = cfg.build_program(env)
    mapping = program.graph.nodes["action_mapping"]
    expected_type = (
        RelativeArmAbsoluteHandActionMappingNode if hand_absolute else RelativeActionTargetsNode
    )
    assert type(mapping) is expected_type
    actions, current = _inputs(env.profile)
    program.graph.pin(program.graph.ref("policy_actions"), actions)
    program.graph.pin(program.graph.ref("fabric.fabric_q"), current)
    expected_arm, expected_hand = _expected_targets(
        env.profile,
        actions,
        current,
        max_delta=mapping.cfg.max_delta,
        hand_absolute=bool(hand_absolute),
    )
    torch.testing.assert_close(mapping.arm_target, expected_arm)
    torch.testing.assert_close(mapping.hand_target, expected_hand)


# ── both reposing cells' action chains on the real fabric (GPU, Kit-free) ─────────────

GPU_DEVICE = "cuda:0"
GPU_STEPS = 8
RUNS_PER_PATH = 3
# The registered cspace program of each reposing cell, the family module whose ActionFabric
# it builds and the cell's spec: the RS lift is pose_pca, so the RS cell's cspace chain is its
# FMB teacher's.
REPOSING_CELLS = {
    "kuka_allegro": (KA_CSPACE_LIFT, lift, KUKA_ALLEGRO_REPOSING),
    "rizon_sharpa": (RS_CSPACE_FMB, insertion, RIZON_SHARPA_REPOSING),
}

GraphIdentity = tuple[str, list[tuple[str, type, type, dict | None]]]


def _graph_identity(program: Program) -> GraphIdentity:
    """The program's wiring dump and, per node, its type, its cfg's type and fields (the
    ``Tick`` has no cfg; its type and wiring are in the dump)."""
    nodes = []
    for name, node in program.graph.nodes.items():
        cfg = getattr(node, "cfg", None)
        nodes.append((name, type(node), type(cfg), None if cfg is None else vars(cfg)))
    return program.graph.wiring(), nodes


def _but_the_mapping(graph: GraphIdentity) -> GraphIdentity:
    """The graph identity without the ``action_mapping`` node's own entry: its cfg and its
    wiring header (which names its type); the wiring of its inputs stays."""
    wiring, nodes = graph
    lines = [line for line in wiring.splitlines() if not line.startswith("action_mapping ")]
    return "\n".join(lines), [node for node in nodes if node[0] != "action_mapping"]


def _record_action_fabric_keywords(
    monkeypatch: pytest.MonkeyPatch, family: ModuleType
) -> list[dict[str, object]]:
    """Record the keywords each ``ActionFabric`` the family builds is called with."""
    calls: list[dict[str, object]] = []

    def action_fabric(**kwargs: object) -> ActionFabric:
        calls.append(kwargs)
        return ActionFabric(**kwargs)

    monkeypatch.setattr(family, "ActionFabric", action_fabric)
    return calls


@pytest.mark.parametrize("cell", tuple(REPOSING_CELLS))
def test_reposing_cell_spec_mode_is_the_action_fabric_declared_default(
    monkeypatch: pytest.MonkeyPatch, cell: str
) -> None:
    """The cell spec's recorded hand mode is the one ``ActionFabric`` declares as its
    default, and the family builds its ``ActionFabric`` without the keyword: the default
    stands, so the cell's chain maps relative today."""
    case, family, spec = REPOSING_CELLS[cell]
    declared = inspect.signature(ActionFabric).parameters["hand_absolute"].default
    assert spec.action.hand_absolute is declared
    calls = _record_action_fabric_keywords(monkeypatch, family)
    cfg = case.cfg_factory()
    program = cfg.build_program(fake_env_for(cfg, num_envs=N))
    assert len(calls) == 1
    assert "hand_absolute" not in calls[0]
    assert type(program.graph.nodes["action_mapping"]) is RelativeActionTargetsNode


@pytest.mark.parametrize("cell", tuple(REPOSING_CELLS))
def test_reposing_cell_spec_mode_passed_explicitly_builds_the_familys_graph(
    monkeypatch: pytest.MonkeyPatch, cell: str
) -> None:
    """The cell's program built with the spec's mode passed to ``ActionFabric`` is the
    graph its family builds with the keyword omitted: the same nodes in order, types, cfgs
    and wiring."""
    case, family, spec = REPOSING_CELLS[cell]
    cfg = case.cfg_factory()
    family_graph = _graph_identity(cfg.build_program(fake_env_for(cfg, num_envs=N)))
    _force_action_fabric(monkeypatch, family, hand_absolute=spec.action.hand_absolute)
    cfg = case.cfg_factory()
    assert _graph_identity(cfg.build_program(fake_env_for(cfg, num_envs=N))) == family_graph


@dataclass(frozen=True)
class _Run:
    mapping_type: type
    arm_width: int
    graph: GraphIdentity
    pre_step_state: torch.Tensor  # (steps, 3, N, J) fabric q, qd, qdd entering each step
    mapping_targets: torch.Tensor  # (steps, N, J) the arm | hand targets each step is fed
    fabric_targets: torch.Tensor  # (steps, N, 2J) joint position | velocity targets after it


def _record_fabric_feed(monkeypatch: pytest.MonkeyPatch) -> list[torch.Tensor]:
    """Record the arm | hand targets each fabric step is fed: the mapping's outputs as the
    fabric reads them inside ``pre_physics_step`` (any later read of the mapping recomputes
    it from the stepped fabric q)."""
    from dextrah.fabric.adapter import GlobalFabricAdapter

    call = getattr(GlobalFabricAdapter.__call__, "unrecorded", GlobalFabricAdapter.__call__)
    fed: list[torch.Tensor] = []

    def recording_call(
        self: GlobalFabricAdapter,
        q: torch.Tensor,
        qd: torch.Tensor,
        arm_targets: list[torch.Tensor],
        hand_targets: list[torch.Tensor],
        *args: object,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fed.append(torch.cat([*arm_targets, *hand_targets], dim=-1).clone())
        return call(self, q, qd, arm_targets, hand_targets, *args, **kwargs)

    recording_call.unrecorded = call
    monkeypatch.setattr(GlobalFabricAdapter, "__call__", recording_call)
    return fed


def _gpu_actions(case: TaskCase) -> torch.Tensor:
    profile = RobotProfile(case.cfg_factory().profile_cfg)
    width = create_action_layout(profile).total_dim
    generator = torch.Generator().manual_seed(29)
    actions = 2.0 * torch.rand(GPU_STEPS, N, width, generator=generator) - 1.0
    actions[0, :5] = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0]).unsqueeze(1)
    return actions.to(GPU_DEVICE)


def _drive_on_cuda(
    monkeypatch: pytest.MonkeyPatch,
    case: TaskCase,
    actions: torch.Tensor,
    lockstep: torch.Tensor | None = None,
) -> _Run:
    """The registered program of ``case`` on cuda with the real fabric adapter (every other
    simulator seam stubbed, its outputs pinned to the case's cut values), driven through
    the replay's hook order. With ``lockstep`` (a reference run's ``pre_step_state``) the
    fabric's state is overwritten before each step, so no step inherits another step's
    atomics noise."""
    cfg = case.cfg_factory()
    env = fake_env_for(cfg, num_envs=N)
    cfg.sim.device = env.device = GPU_DEVICE
    env.episode_length_buf = env.episode_length_buf.to(GPU_DEVICE)
    program = cfg.build_program(env)
    apply_cpu_boundary(program, monkeypatch, real=(FabricNode,))
    for key, value in case.cut_values(N).items():
        program.graph.pin(program.graph.ref(key), value.to(GPU_DEVICE))
    torch.manual_seed(0)
    program.setup(
        warmup_args={"pre_physics_step": (torch.zeros_like(actions[0]),)},
        warmup_repeats={"apply_action": cfg.decimation},
    )
    program.reset(None)
    nodes = program.graph.nodes
    fabric, mapping, targets = nodes["fabric"], nodes["action_mapping"], nodes["fabric_targets"]
    fed = _record_fabric_feed(monkeypatch)
    states, tracked = [], []
    for step, action in enumerate(actions):
        state = (fabric.fabric_q, fabric.fabric_qd, fabric.fabric_qdd)
        if lockstep is not None:
            for buffer, value in zip(state, lockstep[step], strict=True):
                buffer.copy_(value)
        states.append(torch.stack(state).clone())
        program.pre_physics_step(action)
        for _ in range(cfg.decimation):
            program.apply_action()
        program.get_dones()
        program.get_rewards()
        program.get_observations()
        tracked.append(
            torch.cat([targets.joint_pos_target, targets.joint_vel_target], dim=-1).clone()
        )
    torch.cuda.synchronize()
    assert len(fed) == len(actions)  # one fabric step per policy step
    return _Run(
        mapping_type=type(mapping),
        arm_width=mapping.cfg.num_arm_joints,
        graph=_graph_identity(program),
        pre_step_state=torch.stack(states),
        mapping_targets=torch.stack(fed).cpu(),
        fabric_targets=torch.stack(tracked).cpu(),
    )


def _within_substrate_floor(
    label: str, path_a: list[torch.Tensor], path_b: list[torch.Tensor]
) -> None:
    """The repo's rule for fabric traces, whose collision-term atomics are not bitwise: the
    floor is the worst same-path pair, the closest cross pair must lie within
    ``max(2·floor, 1e-6)``."""
    same = [(a, b) for runs in (path_a, path_b) for i, a in enumerate(runs) for b in runs[i + 1 :]]
    floor = max((a - b).abs().max().item() for a, b in same)
    cross = min((a - b).abs().max().item() for a in path_a for b in path_b)
    print(f"\n{label}: floor={floor:.3e} cross={cross:.3e}")
    assert floor < 1e-2
    assert cross < 5e-3
    assert cross < max(2.0 * floor, 1e-6), (
        f"{label}: cross={cross:.3e} lies beyond the substrate floor={floor:.3e}"
    )


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")


@pytest.mark.gpu
@pytest.mark.parametrize("mode", HAND_ACTION_MODES)
@pytest.mark.parametrize("cell", tuple(REPOSING_CELLS))
def test_reposing_cell_chain_eager_vs_captured_within_the_substrate_floor(
    monkeypatch: pytest.MonkeyPatch, cell: str, mode: str
) -> None:
    """Each cell's cspace chain in each hand mode (the spec's mode through ``ActionFabric``),
    the fabric's eager substeps against its self-captured ones: three free runs per path
    under the substrate-floor rule; the first step's mapping, before any fabric noise,
    bitwise across all six."""
    _require_cuda()
    case, family, spec = REPOSING_CELLS[cell]
    hand_absolute = replace(spec.action, hand_action_mode=mode).hand_absolute
    actions = _gpu_actions(case)
    paths = {}
    for eager in (True, False):
        _force_action_fabric(monkeypatch, family, hand_absolute=hand_absolute, eager=eager)
        paths[eager] = [_drive_on_cuda(monkeypatch, case, actions) for _ in range(RUNS_PER_PATH)]
    expected_type = (
        RelativeArmAbsoluteHandActionMappingNode if hand_absolute else RelativeActionTargetsNode
    )
    first = paths[True][0]
    for run in paths[True] + paths[False]:
        assert run.mapping_type is expected_type
        assert torch.isfinite(run.mapping_targets).all()
        assert torch.isfinite(run.fabric_targets).all()
        assert torch.equal(run.mapping_targets[0], first.mapping_targets[0])

    def traces(runs: list[_Run]) -> list[torch.Tensor]:
        return [torch.cat([run.mapping_targets, run.fabric_targets], dim=-1) for run in runs]

    _within_substrate_floor(
        f"{cell} {mode} eager vs captured", traces(paths[True]), traces(paths[False])
    )


@pytest.mark.gpu
@pytest.mark.parametrize("cell", tuple(REPOSING_CELLS))
def test_reposing_cell_absolute_hand_keeps_the_relative_arm_targets_in_lockstep(
    monkeypatch: pytest.MonkeyPatch, cell: str
) -> None:
    """Each cell's chain in the absolute-hand mode against its relative chain (the family's
    own build), in lockstep with a free relative run's pre-step fabric states: the graphs
    are the same but for the ``action_mapping`` node, the arm targets fed to the fabric are
    bitwise the relative ones at every step and the hand's move. A second relative run in
    the same lockstep has the reference's graph and is fed its targets bitwise: the
    lockstep leaves no fabric noise in the mapping."""
    _require_cuda()
    case, family, _ = REPOSING_CELLS[cell]
    actions = _gpu_actions(case)
    relative = _drive_on_cuda(monkeypatch, case, actions)
    lockstep = relative.pre_step_state
    calibration = _drive_on_cuda(monkeypatch, case, actions, lockstep)
    _force_action_fabric(monkeypatch, family, hand_absolute=True)
    absolute = _drive_on_cuda(monkeypatch, case, actions, lockstep)

    assert relative.mapping_type is RelativeActionTargetsNode
    assert calibration.graph == relative.graph
    assert torch.equal(calibration.mapping_targets, relative.mapping_targets)
    assert absolute.mapping_type is RelativeArmAbsoluteHandActionMappingNode
    assert absolute.graph != relative.graph
    assert _but_the_mapping(absolute.graph) == _but_the_mapping(relative.graph)
    arm = relative.arm_width
    assert torch.equal(absolute.mapping_targets[..., :arm], relative.mapping_targets[..., :arm])
    assert not torch.equal(absolute.mapping_targets[..., arm:], relative.mapping_targets[..., arm:])
