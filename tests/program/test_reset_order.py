"""The reset order each task relies on, pinned per case, and the audits' own fixtures.

``check_reset_order`` runs on every registered case from the generic suite; here the
held bindings it returns are pinned per task, and toy programs show what it raises
on (a reset read re-derived through a stateless node, or through an idempotent node
whose refresh the engine runs on read, onto owned state that resets later — a counter,
or a refreshing simulator source whose refresh re-reads the unreset sim — and a
consumer's own binding onto such a source, which refreshes rather than holds), what
it stays silent on, and what it returns.
``expected_steps_for`` is pinned per class on a toy program and, per registered case,
against the step accounting the task declares, by node name.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch
from dex_tensors.engine import (
    AuditError,
    Feedback,
    IdempotentStatefulNode,
    Node,
    NodeCfg,
    OutTensor,
    Program,
    ProgressiveStatefulNode,
    Tick,
    build,
    external,
)

from dextrah.program.checks import HeldBinding, ResetOrderError, check_reset_order
from tests.program.conftest import CASES
from tests.program.test_generic_suite import (
    _build_case,
    _setup_case,
    expected_steps_for,
)

if TYPE_CHECKING:
    from tests.program.conftest import TaskCase


# The held reads each task relies on at reset, by case id: the ADR stepper advances on
# the success metric's mean, a Feedback onto the later-registered metric, so at reset
# it reads the end-of-episode value (a Feedback holds by the engine's contract). A case
# without a row fails loud.
# the clutter lift's ADR also waits for a run of successes, a Feedback onto the streak
CLUTTER_LIFT_HELD = (
    HeldBinding("adr_stepper", "success_metric.mean_success"),
    HeldBinding("adr_stepper", "success_streak.sustained"),
)
HELD_BINDINGS: dict[str, tuple[HeldBinding, ...]] = {
    "Dextrah-KukaAllegro-Cspace-Lift-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-KukaAllegro-Pose-Lift-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-KukaAllegro-Pose-Lift-Distill-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-KukaAllegro-Pose-Lift-Distill-State-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-KukaAllegro-Pose-Lift-Distill-Depth-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-RizonSharpa-Lift-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-RizonSharpa-Lift-Distill-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-RizonSharpa-Lift-Distill-LeftWrist-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-Droid-Lift": (HeldBinding("adr_stepper", "success_metric.mean_success"),),
    "Dextrah-Droid-Lift-Distill": (HeldBinding("adr_stepper", "success_metric.mean_success"),),
    "Dextrah-RizonSharpa-ClutterLift-Program": CLUTTER_LIFT_HELD,
    "Dextrah-RizonSharpa-FoveatedClutterLift-Program": CLUTTER_LIFT_HELD,
    "Dextrah-RizonSharpa-FixedCameraClutterLift-Program": CLUTTER_LIFT_HELD,
    "Dextrah-RizonSharpa-TactileFoveatedClutterLift-Program": CLUTTER_LIFT_HELD,
    "Dextrah-RizonSharpa-TactileFixedCameraClutterLift-Program": CLUTTER_LIFT_HELD,
    "Dextrah-KukaAllegro-Cspace-FMB-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-KukaAllegro-Cspace-FMB-Distill-Vision-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-RizonSharpa-Cspace-FMB-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-RizonSharpa-Cspace-FMB-Contact-Penalties-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-RizonSharpa-Cspace-FMB-Distill-Vision-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-RizonSharpa-Cspace-FMB-Distill-Visuotactile-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-RizonSharpa-Cspace-BookshelfShoe-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-RizonSharpa-Cspace-LWTestTube-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-RizonSharpa-Cspace-MotorRotorInsertion-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-RizonSharpa-Cspace-PlugSocket-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-KukaAllegro-Cspace-FMB-BC-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-RizonSharpa-Cspace-FMB-BC-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-RizonSharpa-Cspace-FMB-Contact-Penalties-BC-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-RizonSharpa-Cspace-BookshelfShoe-BC-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-RizonSharpa-Cspace-LWTestTube-BC-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-RizonSharpa-Cspace-MotorRotorInsertion-BC-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-RizonSharpa-Cspace-PlugSocket-BC-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    # reposing
    "Dextrah-KukaAllegro-Cspace-Reposing-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-KukaAllegro-Cspace-Reposing-Gravity-Anneal-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-KukaAllegro-Cspace-Reposing-Contact-Gated-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-KukaAllegro-Cspace-Reposing-Contact-Gated-Gravity-Anneal-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-RizonSharpa-Cspace-Reposing-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-RizonSharpa-Cspace-Reposing-Gravity-Anneal-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
    "Dextrah-RizonSharpa-Cspace-Reposing-Force-Penalty-Program": (
        HeldBinding("adr_stepper", "success_metric.mean_success"),
    ),
}

# The step accounting each task declares for one env step, by case id and node name: the
# progressive nodes its family steps once per physics substep (the lift family's
# ``expected_steps``: its simulator clock and its wrench, ``cfg.decimation`` times) and the
# ones it steps once per env step (the fabric's target wave, the measurement-side
# transitions). Stated here, not derived from the oracle's walk, so the oracle can
# disagree with it. A case without a row fails loud.
LIFT_PER_SUBSTEP = frozenset({"Tick", "wrench"})
LIFT_ONCE_PER_STEP = frozenset({"last_actions", "fabric", "dwell", "success_metric"})
# the Droid lift also charges each env step's action change against the last one
DROID_LIFT_ONCE_PER_STEP = LIFT_ONCE_PER_STEP | {"action_rate_penalty"}
REPOSING_ONCE_PER_STEP = LIFT_ONCE_PER_STEP | {"goal"}
# the clutter lift also counts each env step's successes in a row; its foveated task moves
# the gaze once per env step
CLUTTER_LIFT_ONCE_PER_STEP = LIFT_ONCE_PER_STEP | {"success_streak"}
DECLARED_STEPS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "Dextrah-KukaAllegro-Cspace-Lift-Program": (LIFT_PER_SUBSTEP, LIFT_ONCE_PER_STEP),
    "Dextrah-KukaAllegro-Pose-Lift-Program": (LIFT_PER_SUBSTEP, LIFT_ONCE_PER_STEP),
    "Dextrah-KukaAllegro-Pose-Lift-Distill-Program": (LIFT_PER_SUBSTEP, LIFT_ONCE_PER_STEP),
    "Dextrah-KukaAllegro-Pose-Lift-Distill-State-Program": (LIFT_PER_SUBSTEP, LIFT_ONCE_PER_STEP),
    "Dextrah-KukaAllegro-Pose-Lift-Distill-Depth-Program": (LIFT_PER_SUBSTEP, LIFT_ONCE_PER_STEP),
    "Dextrah-RizonSharpa-Lift-Program": (LIFT_PER_SUBSTEP, LIFT_ONCE_PER_STEP),
    "Dextrah-RizonSharpa-Lift-Distill-Program": (LIFT_PER_SUBSTEP, LIFT_ONCE_PER_STEP),
    "Dextrah-RizonSharpa-Lift-Distill-LeftWrist-Program": (LIFT_PER_SUBSTEP, LIFT_ONCE_PER_STEP),
    "Dextrah-Droid-Lift": (LIFT_PER_SUBSTEP, DROID_LIFT_ONCE_PER_STEP),
    "Dextrah-Droid-Lift-Distill": (LIFT_PER_SUBSTEP, DROID_LIFT_ONCE_PER_STEP),
    "Dextrah-RizonSharpa-ClutterLift-Program": (LIFT_PER_SUBSTEP, CLUTTER_LIFT_ONCE_PER_STEP),
    "Dextrah-RizonSharpa-FoveatedClutterLift-Program": (
        LIFT_PER_SUBSTEP,
        CLUTTER_LIFT_ONCE_PER_STEP | {"gaze"},
    ),
    "Dextrah-RizonSharpa-FixedCameraClutterLift-Program": (
        LIFT_PER_SUBSTEP,
        CLUTTER_LIFT_ONCE_PER_STEP,
    ),
    "Dextrah-RizonSharpa-TactileFoveatedClutterLift-Program": (
        LIFT_PER_SUBSTEP,
        CLUTTER_LIFT_ONCE_PER_STEP | {"gaze"},
    ),
    "Dextrah-RizonSharpa-TactileFixedCameraClutterLift-Program": (
        LIFT_PER_SUBSTEP,
        CLUTTER_LIFT_ONCE_PER_STEP,
    ),
    # the insertion family steps the lift's progressive nodes (its goal, keypoints and
    # contacts are idempotent: they re-derive from the sources each wave)
    "Dextrah-KukaAllegro-Cspace-FMB-Program": (LIFT_PER_SUBSTEP, LIFT_ONCE_PER_STEP),
    "Dextrah-KukaAllegro-Cspace-FMB-Distill-Vision-Program": (LIFT_PER_SUBSTEP, LIFT_ONCE_PER_STEP),
    "Dextrah-RizonSharpa-Cspace-FMB-Program": (LIFT_PER_SUBSTEP, LIFT_ONCE_PER_STEP),
    "Dextrah-RizonSharpa-Cspace-FMB-Contact-Penalties-Program": (
        LIFT_PER_SUBSTEP,
        LIFT_ONCE_PER_STEP,
    ),
    "Dextrah-RizonSharpa-Cspace-FMB-Distill-Vision-Program": (LIFT_PER_SUBSTEP, LIFT_ONCE_PER_STEP),
    "Dextrah-RizonSharpa-Cspace-FMB-Distill-Visuotactile-Program": (
        LIFT_PER_SUBSTEP,
        LIFT_ONCE_PER_STEP,
    ),
    "Dextrah-RizonSharpa-Cspace-BookshelfShoe-Program": (LIFT_PER_SUBSTEP, LIFT_ONCE_PER_STEP),
    "Dextrah-RizonSharpa-Cspace-LWTestTube-Program": (LIFT_PER_SUBSTEP, LIFT_ONCE_PER_STEP),
    "Dextrah-RizonSharpa-Cspace-MotorRotorInsertion-Program": (
        LIFT_PER_SUBSTEP,
        LIFT_ONCE_PER_STEP,
    ),
    "Dextrah-RizonSharpa-Cspace-PlugSocket-Program": (LIFT_PER_SUBSTEP, LIFT_ONCE_PER_STEP),
    "Dextrah-KukaAllegro-Cspace-FMB-BC-Program": (LIFT_PER_SUBSTEP, LIFT_ONCE_PER_STEP),
    "Dextrah-RizonSharpa-Cspace-FMB-BC-Program": (LIFT_PER_SUBSTEP, LIFT_ONCE_PER_STEP),
    "Dextrah-RizonSharpa-Cspace-FMB-Contact-Penalties-BC-Program": (
        LIFT_PER_SUBSTEP,
        LIFT_ONCE_PER_STEP,
    ),
    "Dextrah-RizonSharpa-Cspace-BookshelfShoe-BC-Program": (LIFT_PER_SUBSTEP, LIFT_ONCE_PER_STEP),
    "Dextrah-RizonSharpa-Cspace-LWTestTube-BC-Program": (LIFT_PER_SUBSTEP, LIFT_ONCE_PER_STEP),
    "Dextrah-RizonSharpa-Cspace-MotorRotorInsertion-BC-Program": (
        LIFT_PER_SUBSTEP,
        LIFT_ONCE_PER_STEP,
    ),
    "Dextrah-RizonSharpa-Cspace-PlugSocket-BC-Program": (LIFT_PER_SUBSTEP, LIFT_ONCE_PER_STEP),
    # the reposing family steps the lift's progressive nodes plus its resampling goal
    "Dextrah-KukaAllegro-Cspace-Reposing-Program": (LIFT_PER_SUBSTEP, REPOSING_ONCE_PER_STEP),
    "Dextrah-KukaAllegro-Cspace-Reposing-Gravity-Anneal-Program": (
        LIFT_PER_SUBSTEP,
        REPOSING_ONCE_PER_STEP,
    ),
    "Dextrah-KukaAllegro-Cspace-Reposing-Contact-Gated-Program": (
        LIFT_PER_SUBSTEP,
        REPOSING_ONCE_PER_STEP,
    ),
    "Dextrah-KukaAllegro-Cspace-Reposing-Contact-Gated-Gravity-Anneal-Program": (
        LIFT_PER_SUBSTEP,
        REPOSING_ONCE_PER_STEP,
    ),
    "Dextrah-RizonSharpa-Cspace-Reposing-Program": (LIFT_PER_SUBSTEP, REPOSING_ONCE_PER_STEP),
    "Dextrah-RizonSharpa-Cspace-Reposing-Gravity-Anneal-Program": (
        LIFT_PER_SUBSTEP,
        REPOSING_ONCE_PER_STEP,
    ),
    "Dextrah-RizonSharpa-Cspace-Reposing-Force-Penalty-Program": (
        LIFT_PER_SUBSTEP,
        REPOSING_ONCE_PER_STEP,
    ),
}


@pytest.fixture(scope="module")
def audited_case(
    module_case: tuple[TaskCase, pytest.MonkeyPatch],
) -> tuple[TaskCase, SimpleNamespace, Program]:
    """The case's audited program after its dry cycles, set up once for both read-only pins."""
    task_case, patch = module_case
    env, program = _build_case(task_case)
    return task_case, env, _setup_case(task_case, env, program, patch)


def test_held_bindings_are_pinned_per_case(
    audited_case: tuple[TaskCase, SimpleNamespace, Program],
) -> None:
    task_case, _, program = audited_case
    assert task_case.id in HELD_BINDINGS, f"{task_case.id}: pin its held bindings in HELD_BINDINGS"
    assert check_reset_order(program) == HELD_BINDINGS[task_case.id]


def test_expected_steps_per_case(
    audited_case: tuple[TaskCase, SimpleNamespace, Program],
) -> None:
    """The suite's oracle agrees with what the task declares, node by node: its per-substep
    nodes at the cfg decimation, its once-per-step nodes at one, nothing else progressive."""
    task_case, env, program = audited_case
    assert task_case.id in DECLARED_STEPS, (
        f"{task_case.id}: pin its declared steps in DECLARED_STEPS"
    )
    per_substep, once_per_step = DECLARED_STEPS[task_case.id]
    assert env.cfg.decimation > 1  # the pin tells the two cadences apart
    names = {node: name for name, node in program.graph.nodes.items()}
    oracle = {names[node]: steps for node, steps in expected_steps_for(program, env.cfg).items()}
    declared = {
        **dict.fromkeys(once_per_step, 1),
        **dict.fromkeys(per_substep, env.cfg.decimation),
    }
    assert oracle == declared


def test_rows_name_only_registered_cases() -> None:
    """A row for an id no case covers (a renamed or deferred task) pins nothing: the two
    tables hold exactly the registered cases."""
    ids = {case.id for case in CASES}
    assert set(HELD_BINDINGS) == ids
    assert set(DECLARED_STEPS) == ids


# ── toy nodes ──────────────────────────────────────────────────────────────────────────


class _Counter(ProgressiveStatefulNode):
    """Owned state; pre-allocated so a read before its first reset sees zeros."""

    def __init__(self, cfg: NodeCfg) -> None:
        self.count = OutTensor(shape=(1,))

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self.count = torch.full((1,), float(self.cfg.start))

    def step(self) -> None:
        self.count = self.count + 1


@dataclass(kw_only=True)
class _CounterCfg(NodeCfg):
    class_type = _Counter
    start: float


class _Double(Node):
    def __init__(self, cfg: NodeCfg, *, x: object) -> None:
        self.x = x
        self.out = OutTensor()

    def compute(self) -> None:
        self.out = self.x * 2


@dataclass(kw_only=True)
class _DoubleCfg(NodeCfg):
    class_type = _Double


class _SeedAtReset(IdempotentStatefulNode):
    """Seeds its state from a stateless chain at reset — the pitfall when the chain's
    root resets later."""

    def __init__(self, cfg: NodeCfg, *, seed: object) -> None:
        self.seed = seed
        self.value = OutTensor(shape=(1,))

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self.value = self.seed.clone()


@dataclass(kw_only=True)
class _SeedAtResetCfg(NodeCfg):
    class_type = _SeedAtReset


class _SeedAtStep(ProgressiveStatefulNode):
    """The same chain read in step(), where the root is already seeded; its reset reads
    an earlier-registered node directly, a fresh forward read."""

    def __init__(self, cfg: NodeCfg, *, seed: object, base: object) -> None:
        self.seed = seed
        self.base = base
        self.value = OutTensor(shape=(1,))

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self.value = self.base.clone()

    def step(self) -> None:
        self.value = self.seed.clone()


@dataclass(kw_only=True)
class _SeedAtStepCfg(NodeCfg):
    class_type = _SeedAtStep


class _Held(IdempotentStatefulNode):
    """No refresh(): what reset() seeds is what a reader gets — here a later node's
    owned state through its own Feedback binding, held by design."""

    def __init__(self, cfg: NodeCfg, *, x: object) -> None:
        self.x = x
        self.out = OutTensor(shape=(1,))

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self.out = self.x * 2


@dataclass(kw_only=True)
class _HeldCfg(NodeCfg):
    class_type = _Held


class _Mirror(IdempotentStatefulNode):
    """Idempotent state the engine re-syncs on read: reset() seeds zeros, refresh()
    derives from its input — pending whenever the input changed since."""

    def __init__(self, cfg: NodeCfg, *, x: object) -> None:
        self.x = x
        self.out = OutTensor(shape=(1,))

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self.out = torch.zeros(1)

    def refresh(self) -> None:
        self.out = self.x * 2


@dataclass(kw_only=True)
class _MirrorCfg(NodeCfg):
    class_type = _Mirror


class _EagerMirror(_Mirror):
    """The same, keeping a pending refresh across its own reset (a camera's contract)."""

    refresh_after_reset = True


@dataclass(kw_only=True)
class _EagerMirrorCfg(NodeCfg):
    class_type = _EagerMirror


class _MirrorPair(_Mirror):
    """A mirror over two inputs: a second source whose reset re-arms the refresh."""

    def __init__(self, cfg: NodeCfg, *, x: object, y: object) -> None:
        super().__init__(cfg, x=x)
        self.y = y

    def refresh(self) -> None:
        self.out = self.x * 2 + self.y


@dataclass(kw_only=True)
class _MirrorPairCfg(NodeCfg):
    class_type = _MirrorPair


class _SimSource(IdempotentStatefulNode):
    """A simulator source on a refresh clock (the scene sources' shape): reset() writes
    the sim out of band and reads it back; refresh() re-reads the sim, which the physics
    step moves behind the graph. Its owned state is its own root: nothing in the graph
    feeds it, so a chain onto it ends here."""

    def __init__(self, cfg: NodeCfg) -> None:
        self._sim = torch.full((1,), float(cfg.start))
        self.pose = OutTensor(shape=(1,))

    def physics_step(self) -> None:
        self._sim.fill_(float(self.cfg.moved))

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self._sim.fill_(float(self.cfg.start))
        self.pose = self._sim.clone()

    def refresh(self) -> None:
        self.pose = self._sim.clone()


@dataclass(kw_only=True)
class _SimSourceCfg(NodeCfg):
    class_type = _SimSource
    start: float
    moved: float


def _chain_program(consumer_cfg: NodeCfg, *, setup: bool = True) -> Program:
    """consumer -> double (stateless) -> counter.count, the counter registered last."""
    with build("reset_order_chain") as graph:
        count_fb = Feedback()
        double = _DoubleCfg().make(x=count_fb, name="double")
        base = None
        if consumer_cfg.class_type is _SeedAtStep:
            base = _CounterCfg(start=5).make(name="base")
            consumer = consumer_cfg.make(seed=double.out, base=base.count, name="consumer")
        else:
            consumer = consumer_cfg.make(seed=double.out, name="consumer")
        counter = _CounterCfg(start=3).make(name="counter")
        count_fb.connect(counter.count)

    def pre_physics_step() -> None:
        if base is not None:
            base.step()
        counter.step()
        if isinstance(consumer, ProgressiveStatefulNode):
            consumer.step()

    def get_observations() -> dict[str, torch.Tensor]:
        return {"policy": consumer.value}

    program = graph.program(pre_physics_step=pre_physics_step, get_observations=get_observations)
    if setup:
        program.setup()
    return program


def test_check_before_the_dry_cycle_is_loud() -> None:
    program = _chain_program(_SeedAtResetCfg(), setup=False)
    with pytest.raises(AuditError, match=r"no reset-stage read was recorded.*Program\.setup\(\)"):
        check_reset_order(program)


def test_reset_through_a_stateless_chain_onto_later_state_is_rejected() -> None:
    program = _chain_program(_SeedAtResetCfg())
    # The engine let it through: setup's closing reset seeded the consumer from the
    # counter's end-of-cycle value (3 + 1) * 2, not from its fresh seed 3 * 2.
    assert program.buffer("consumer.value").item() == 8.0
    with pytest.raises(
        ResetOrderError,
        match=r"consumer\.reset\(\) -> double -> counter\.count \(counter\.reset\(\) runs after",
    ):
        check_reset_order(program)


def test_the_same_chain_read_in_step_is_silent() -> None:
    program = _chain_program(_SeedAtStepCfg())
    assert check_reset_order(program) == ()
    assert program.buffer("consumer.value").item() == 5.0  # reset: the earlier base, fresh
    program.pre_physics_step()
    assert program.buffer("consumer.value").item() == 8.0  # step: the counter, (3 + 1) * 2


def test_a_direct_feedback_read_at_reset_is_returned_as_held() -> None:
    with build("reset_order_feedback") as graph:
        metric_fb = Feedback()
        gate = _HeldCfg().make(x=metric_fb, name="gate")
        metric = _CounterCfg(start=1).make(name="metric")
        metric_fb.connect(metric.count)

    def pre_physics_step() -> None:
        metric.step()

    def get_observations() -> dict[str, torch.Tensor]:
        return {"policy": gate.out}

    program = graph.program(pre_physics_step=pre_physics_step, get_observations=get_observations)
    program.setup()
    assert check_reset_order(program) == (HeldBinding("gate", "metric.count"),)


def _hop_program(hop_cfg: NodeCfg, *, hop_first: bool, mid: str | None = None) -> Program:
    """consumer -> hop -> counter.count, the counter registered last; the hop (an
    idempotent node over the counter) registered before or after the consumer. With
    ``mid``, the hop also reads a second counter registered ``"before"`` it or
    ``"between"`` it and the consumer (``hop_first`` only)."""
    with build("reset_order_hop") as graph:
        count_fb = Feedback()
        inputs: dict[str, object] = {"x": count_fb}
        second = None
        if mid == "before":
            second = _CounterCfg(start=0).make(name="mid")
            inputs["y"] = second.count
        elif mid == "between":
            inputs["y"] = mid_fb = Feedback()
        if hop_first:
            hop = hop_cfg.make(**inputs, name="hop")
            if mid == "between":
                second = _CounterCfg(start=0).make(name="mid")
                mid_fb.connect(second.count)
            consumer = _SeedAtResetCfg().make(seed=hop.out, name="consumer")
        else:
            hop_fb = Feedback()
            consumer = _SeedAtResetCfg().make(seed=hop_fb, name="consumer")
            hop = hop_cfg.make(**inputs, name="hop")
            hop_fb.connect(hop.out)
        counter = _CounterCfg(start=3).make(name="counter")
        count_fb.connect(counter.count)

    def pre_physics_step() -> None:
        counter.step()
        if second is not None:
            second.step()

    def get_observations() -> dict[str, torch.Tensor]:
        return {"policy": consumer.value}

    program = graph.program(pre_physics_step=pre_physics_step, get_observations=get_observations)
    program.setup()
    return program


def _value_after_a_driven_reset(program: Program) -> float:
    """One step, then a reset wave: the consumer's seed as training would see it."""
    program.pre_physics_step()
    program.reset()
    return program.buffer("consumer.value").item()


def test_reset_through_a_refreshing_node_registered_later_is_rejected() -> None:
    program = _hop_program(_MirrorCfg(), hop_first=False)
    # The engine let it through: the hop's refresh was still pending when the
    # consumer read it, so it served the counter's end-of-cycle (3 + 1) * 2. The audit
    # names both roots: the hop's own state, read before its reset seeds it, and the
    # counter the hop re-derived it from.
    assert _value_after_a_driven_reset(program) == 8.0
    with pytest.raises(
        ResetOrderError,
        match=(
            r"consumer\.reset\(\) -> hop\.out \(hop\.reset\(\) runs after consumer\.reset\(\)\); "
            r"consumer\.reset\(\) -> hop -> counter\.count \(counter\.reset\(\) runs after"
        ),
    ):
        check_reset_order(program)


def test_reset_through_a_refreshing_node_registered_earlier_is_not_a_violation() -> None:
    program = _hop_program(_MirrorCfg(), hop_first=True)
    # The hop's own reset ran first and cancelled its pending refresh: the consumer
    # read the hop's fresh seed. What remains is the hop's own Feedback onto the
    # later counter — a wired held pair, named for the hop, not the consumer.
    assert _value_after_a_driven_reset(program) == 0.0
    assert check_reset_order(program) == (HeldBinding("hop", "counter.count"),)


def test_reset_through_a_node_that_keeps_its_refresh_is_rejected() -> None:
    program = _hop_program(_EagerMirrorCfg(), hop_first=True)
    # Registered first, but its reset keeps the pending refresh: the consumer's read
    # ran it on the unreset counter.
    assert _value_after_a_driven_reset(program) == 8.0
    with pytest.raises(
        ResetOrderError,
        match=r"consumer\.reset\(\) -> hop -> counter\.count \(counter\.reset\(\) runs after",
    ):
        check_reset_order(program)


def test_reset_through_a_refreshing_node_rearmed_by_a_source_between_is_rejected() -> None:
    program = _hop_program(_MirrorPairCfg(), hop_first=True, mid="between")
    # Registered first and reset first, but the second source's reset — between the
    # hop's and the consumer's — re-armed its refresh: the consumer's read ran it on
    # the unreset counter, (3 + 1) * 2 + the fresh mid 0.
    assert _value_after_a_driven_reset(program) == 8.0
    with pytest.raises(
        ResetOrderError,
        match=r"consumer\.reset\(\) -> hop -> counter\.count \(counter\.reset\(\) runs after",
    ):
        check_reset_order(program)


def test_a_source_resetting_before_the_refreshing_node_does_not_rearm_it() -> None:
    program = _hop_program(_MirrorPairCfg(), hop_first=True, mid="before")
    # The second source reset before the hop cleared its refresh: the consumer read
    # the hop's fresh seed, and only the hop's own Feedback onto the counter remains.
    assert _value_after_a_driven_reset(program) == 0.0
    assert check_reset_order(program) == (HeldBinding("hop", "counter.count"),)


def test_a_held_node_in_the_chain_is_the_one_that_accepted_the_held_read() -> None:
    program = _hop_program(_HeldCfg(), hop_first=True)
    # Same value, by design: the hop's own reset read the counter held through its
    # Feedback, and the consumer read the hop's fresh seed. The audit names the hop.
    assert _value_after_a_driven_reset(program) == 8.0
    assert check_reset_order(program) == (HeldBinding("hop", "counter.count"),)


def _later_source_program(*, direct: bool = False) -> Program:
    """consumer -> double (stateless) -> source.pose — or, ``direct``, consumer ->
    source.pose through the consumer's own Feedback — the source a refreshing simulator
    source registered last: the clock arms its refresh every physics step, and its own
    reset writes the sim back to its spawn value."""
    with build("reset_order_later_source") as graph:
        tick = Tick()
        pose_fb = Feedback()
        if direct:
            consumer = _SeedAtResetCfg().make(seed=pose_fb, name="consumer")
        else:
            double = _DoubleCfg().make(x=pose_fb, name="double")
            consumer = _SeedAtResetCfg().make(seed=double.out, name="consumer")
        source = _SimSourceCfg(start=3, moved=11).make(refresh_on=tick.tick, name="source")
        pose_fb.connect(source.pose)

    def pre_physics_step() -> None:
        source.physics_step()
        tick.step()

    def get_observations() -> dict[str, torch.Tensor]:
        return {"policy": consumer.value}

    program = graph.program(pre_physics_step=pre_physics_step, get_observations=get_observations)
    program.setup()
    return program


def test_reset_through_a_chain_onto_a_later_registered_simulator_source_is_rejected() -> None:
    program = _later_source_program()
    # The engine let it through: at setup's closing reset the source's refresh was still
    # pending from the warmup tick, so the consumer's read through the chain re-read the
    # moved sim, 11 * 2, before the source's own reset wrote it back to 3.
    assert program.buffer("source.pose").item() == 3.0
    assert program.buffer("consumer.value").item() == 22.0
    with pytest.raises(
        ResetOrderError,
        match=r"consumer\.reset\(\) -> double -> source\.pose \(source\.reset\(\) runs after",
    ):
        check_reset_order(program)


def test_a_direct_read_of_a_later_registered_simulator_source_at_reset_is_rejected() -> None:
    program = _later_source_program(direct=True)
    # The same hole one hop shorter: the consumer's own Feedback onto the source is not a
    # held read, since the source refreshes — its refresh was still pending, so the read
    # re-read the moved sim, 11, before the source's own reset wrote it back to 3. The
    # direct shape is judged by the chain's rule and is not a held binding.
    assert program.buffer("source.pose").item() == 3.0
    assert program.buffer("consumer.value").item() == 11.0
    with pytest.raises(
        ResetOrderError,
        match=r"consumer\.reset\(\) -> source\.pose \(source\.reset\(\) runs after consumer",
    ):
        check_reset_order(program)


def test_expected_steps_for_counts_the_clock_per_substep() -> None:
    with build("expected_steps_toy") as graph:
        tick = Tick()
        action = external("action", shape=(1,))
        counter = _CounterCfg(start=0).make(name="counter")
        double = _DoubleCfg().make(x=action, name="double")

    def pre_physics_step(actions: torch.Tensor) -> None:
        action.set(actions)
        counter.step()

    def apply_action() -> None:
        tick.step()

    def get_observations() -> dict[str, torch.Tensor]:
        return {"policy": double.out}

    program = graph.program(
        pre_physics_step=pre_physics_step,
        apply_action=apply_action,
        get_observations=get_observations,
    )
    cfg = SimpleNamespace(decimation=3)
    assert expected_steps_for(program, cfg) == {tick: 3, counter: 1}
