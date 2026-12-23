"""Reposing nodes on CPU.

Goal owner: a partial hit holds the misses; threshold 0 holds and consumes no RNG; one success
decision moves position AND orientation even when the error derives from the goal (the
two-owner invalidation pitfall). Gravity: the owned scalar reaches the simulator at every
annealing fraction, the reset is sync-free, ``adopt()`` seeds without a push, a push before
the first reset is refused. Reward: the gate requires thumb and another finger. Mapping:
construction gate and the formula on hand numbers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from dex_tensors.engine import (
    Feedback,
    GraphError,
    NodeCfg,
    OutTensor,
    Ref,
    build,
    external,
)

from dextrah.envs.kuka_allegro.cspace_reposing.program_env_cfg import (
    DextrahKukaAllegroCspaceReposingProgramEnvCfg as KAReposingCfg,
)
from dextrah.envs.rizon_sharpa.cspace_reposing.program_env_cfg import (
    DextrahRizonSharpaCspaceReposingProgramEnvCfg as RSReposingCfg,
)
from dextrah.geometry.transforms import rpy_to_quat_xyzw
from dextrah.nodes.reposing import (
    ContactGatedReposingRewardNodeCfg,
    GravityAnnealNodeCfg,
    RelativeArmAbsoluteHandActionMappingNodeCfg,
    ResamplingGoalNodeCfg,
    goal_box,
)
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.bases import ComputeNode, Info
from dextrah.tasks.nodes.rewards import RewardAggregatorNodeCfg
from tests.program.cpu_boundary import apply_cpu_boundary
from tests.program.fixtures.reposing_sim_writes import record_gravity_writes

N = 6
INFO = Info(N, "cpu")
BOX = ((-0.8, -0.4), (-0.25, 0.25), (0.30, 0.95))
RPY = ((-0.5, 0.5), (-0.3, 0.3), (-math.pi, math.pi))
THRESHOLD = 0.1
GRAVITY_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)  # ADR gravity range (0.0, -9.81)


@pytest.fixture
def no_host_sync(monkeypatch):
    """Every tensor→host read raises, ``nonzero`` included:
    a stage that survives this fixture performs no host sync."""

    def boom(*args, **kwargs):
        raise AssertionError("host sync (.item()/.cpu()/.tolist()/.numpy()/nonzero)")

    for name in ("item", "cpu", "tolist", "numpy", "nonzero"):
        monkeypatch.setattr(torch.Tensor, name, boom)
    monkeypatch.setattr(torch, "nonzero", boom)


def _goal(threshold: float, box=BOX, rpy=RPY):
    with build("goal", info=INFO) as graph:
        error = external("error", shape=(N,))
        node = ResamplingGoalNodeCfg(
            x_range=box[0],
            y_range=box[1],
            z_range=box[2],
            roll_range=rpy[0],
            pitch_range=rpy[1],
            yaw_range=rpy[2],
            resample_threshold=threshold,
        ).make(error=error)
    return graph, error, node


def _in_box(pos: torch.Tensor, box=BOX) -> bool:
    return all(
        bool(((pos[:, i] >= lo) & (pos[:, i] <= hi)).all()) for i, (lo, hi) in enumerate(box)
    )


# ── goal owner: reset draws ─────────────────────────────────────────────────


class TestGoalReset:
    def test_partial_reset_redraws_only_the_selected_rows(self) -> None:
        graph, _, node = _goal(0.0)
        torch.manual_seed(1)
        graph.reset()
        before_pos, before_quat = node.object_goal.clone(), node.goal_quat.clone()
        env_ids = torch.tensor([1, 4])
        torch.manual_seed(2)
        graph.reset(env_ids)
        held = torch.tensor([0, 2, 3, 5])
        assert torch.equal(node.object_goal[held], before_pos[held])
        assert torch.equal(node.goal_quat[held], before_quat[held])
        assert not torch.equal(node.object_goal[env_ids], before_pos[env_ids])

    def test_reset_draws_lie_in_the_ranges(self) -> None:
        graph, _, node = _goal(0.0)
        torch.manual_seed(3)
        graph.reset()
        assert _in_box(node.object_goal)
        torch.testing.assert_close(node.goal_quat.norm(dim=-1), torch.ones(N))

    def test_fixed_goal_uses_degenerate_position_and_angle_ranges(self) -> None:
        """Degenerate ranges pin the position and a half-turn about Y in XYZW."""
        x, y, z = 0.5, 0.0, 0.75
        box = ((x, x), (y, y), (z, z))
        rpy = ((0.0, 0.0), (math.pi, math.pi), (0.0, 0.0))
        graph, _, node = _goal(0.0, box=box, rpy=rpy)
        torch.manual_seed(5)
        graph.reset()
        assert torch.equal(node.object_goal, torch.tensor([[x, y, z]]).expand(N, 3))
        torch.testing.assert_close(
            node.goal_quat, torch.tensor([[0.0, 1.0, 0.0, 0.0]]).expand(N, 4), atol=1e-6, rtol=0
        )

    def test_rpy_to_quat_xyzw_hand_values(self) -> None:
        """Pure yaw and pure roll on their axes, hand values: a changed composition is caught."""
        half = torch.tensor([math.pi / 2])
        zero = torch.zeros(1)
        yaw = rpy_to_quat_xyzw(zero, zero, half)[0]
        torch.testing.assert_close(yaw, torch.tensor([0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)]))
        roll = rpy_to_quat_xyzw(half, zero, zero)[0]
        torch.testing.assert_close(roll, torch.tensor([math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]))


# ── goal owner: resample on success ─────────────────────────────────────────


class _Distance(ComputeNode):
    """A derived error: ``|goal − object|`` off the goal owner's own output."""

    def __init__(self, cfg: NodeCfg, *, goal: Ref, object_pos: Ref) -> None:
        self.goal = goal
        self.object_pos = object_pos
        self.error = OutTensor()

    def compute(self) -> None:
        self.error = (self.goal - self.object_pos).norm(dim=-1)


@dataclass(kw_only=True)
class _DistanceCfg(NodeCfg):
    class_type = _Distance


class TestGoalResample:
    def test_partial_hit_holds_misses_and_redraws_hits(self) -> None:
        graph, error, node = _goal(THRESHOLD)
        torch.manual_seed(13)
        graph.reset()
        before_pos, before_quat = node.object_goal.clone(), node.goal_quat.clone()
        error.set(torch.tensor([0.0, 1.0, 0.05, 1.0, THRESHOLD, 1.0]))  # strict <: env 4 misses
        node.step()
        hit, miss = torch.tensor([0, 2]), torch.tensor([1, 3, 4, 5])
        assert torch.equal(node.object_goal[miss], before_pos[miss])
        assert torch.equal(node.goal_quat[miss], before_quat[miss])
        assert (node.object_goal[hit] != before_pos[hit]).all(dim=-1).all()
        assert (node.goal_quat[hit] != before_quat[hit]).any(dim=-1).all()
        assert _in_box(node.object_goal)
        torch.testing.assert_close(node.goal_quat.norm(dim=-1), torch.ones(N))

    def test_threshold_zero_holds_and_draws_no_rng(self) -> None:
        graph, error, node = _goal(0.0)
        torch.manual_seed(14)
        graph.reset()
        before_pos, before_quat = node.object_goal.clone(), node.goal_quat.clone()
        error.set(torch.zeros(N))
        rng = torch.get_rng_state()
        node.step()
        assert torch.equal(node.object_goal, before_pos)
        assert torch.equal(node.goal_quat, before_quat)
        assert torch.equal(torch.get_rng_state(), rng)

    def test_one_success_decision_moves_position_and_orientation(self) -> None:
        """The error derives from the goal itself (a Feedback, as in a family): the step's
        hit set is decided once, so the orientation is redrawn with the position. Two
        owners reading the same derived error would recompute it from the fresh position
        between their steps and never redraw the orientation (engine rule 4)."""
        with build("pair", info=INFO) as graph:
            goal = Feedback()
            object_pos = external("object_pos", shape=(N, 3))
            distance = _DistanceCfg().make(goal=goal, object_pos=object_pos)
            node = ResamplingGoalNodeCfg(
                x_range=BOX[0],
                y_range=BOX[1],
                z_range=BOX[2],
                roll_range=RPY[0],
                pitch_range=RPY[1],
                yaw_range=RPY[2],
                resample_threshold=1e-8,
            ).make(error=distance.error)
            goal.connect(node.object_goal)
        torch.manual_seed(15)
        graph.reset()
        before_pos, before_quat = node.object_goal.clone(), node.goal_quat.clone()
        object_pos.set(before_pos)
        assert torch.equal(distance.error, torch.zeros(N))
        node.step()
        assert (node.object_goal != before_pos).all()
        assert (node.goal_quat != before_quat).any(dim=-1).all()
        assert (distance.error > 0).all()  # the error now reads the fresh goal

    def test_reset_and_step_without_host_sync(self, no_host_sync) -> None:
        graph, error, node = _goal(THRESHOLD)
        graph.reset()
        graph.reset(torch.tensor([0, 3]))
        error.set(torch.tensor([0.0, 1.0, 0.0, 1.0, 1.0, 1.0]))
        node.step()
        assert node.object_goal.shape == (N, 3) and node.goal_quat.shape == (N, 4)


# ── goal owner: construction gate and the goal box ───────────────────────────


class TestGoalCfg:
    def test_required_fields_refuse_at_construction(self) -> None:
        with pytest.raises(
            TypeError,
            match="missing 6 required keyword-only arguments:.*'y_range'.*'resample_threshold'",
        ):
            with build("goal", info=INFO):
                ResamplingGoalNodeCfg(x_range=BOX[0]).make(error=external("error", shape=(N,)))

    @pytest.mark.parametrize(
        "bad,exc,match",
        [
            (dict(x_range=(1.0, 0.0)), ValueError, "must be"),
            (dict(yaw_range=(0.0,)), TypeError, "yaw_range: expected .*got tuple"),
            (dict(z_range=(0.0, math.inf)), ValueError, "must be"),
        ],
    )
    def test_bad_ranges_refuse_at_construction(
        self, bad: dict[str, tuple[float, ...]], exc: type[Exception], match: str
    ) -> None:
        fields = dict(
            x_range=BOX[0],
            y_range=BOX[1],
            z_range=BOX[2],
            roll_range=RPY[0],
            pitch_range=RPY[1],
            yaw_range=RPY[2],
            resample_threshold=0.0,
        )
        fields.update(bad)
        with pytest.raises(exc, match=match):
            with build("goal", info=INFO):
                ResamplingGoalNodeCfg(**fields).make(error=external("error", shape=(N,)))

    def test_error_of_the_wrong_rank_refuses(self) -> None:
        with build("goal", info=INFO) as graph:
            error = external("error", shape=(N, 1))
            node = ResamplingGoalNodeCfg(
                x_range=BOX[0],
                y_range=BOX[1],
                z_range=BOX[2],
                roll_range=RPY[0],
                pitch_range=RPY[1],
                yaw_range=RPY[2],
                resample_threshold=THRESHOLD,
            ).make(error=error)
        graph.reset()
        error.set(torch.zeros(N, 1))
        with pytest.raises(ValueError, match=r"\(N,\) error"):
            node.step()

    @pytest.mark.parametrize(
        ("cfg_type", "expected"),
        [
            pytest.param(
                KAReposingCfg, ((-0.80, -0.40), (-0.20, 0.40), (0.30, 0.95)), id="kuka_allegro"
            ),
            pytest.param(
                RSReposingCfg, ((0.385, 0.785), (-0.30, 0.30), (0.30, 0.95)), id="rizon_sharpa"
            ),
        ],
    )
    def test_goal_box_matches_the_inset_spawn_footprint(
        self,
        cfg_type: type[KAReposingCfg | RSReposingCfg],
        expected: tuple[tuple[float, float], ...],
    ) -> None:
        """A 0.50 x 0.70 m footprint inset by 0.05 m has half-widths 0.20 and 0.30 m.

        KA centres it at (-0.60, 0.10), RS at (0.585, 0.0); both keep the z band.
        """
        cfg = cfg_type()
        spec = cfg.reposing_spec()
        spawn = cfg.adr_custom_cfg_dict["object_spawn"]
        assert spec.goal.inset_m is not None
        assert spec.goal.z_range_m is not None
        actual = goal_box(
            center_xy=(spec.spawn.x_center_m, spec.spawn.y_center_m),
            spawn_widths_xy=(spawn["x_width_spawn"][1], spawn["y_width_spawn"][1]),
            goal_inset=spec.goal.inset_m,
            z_range=spec.goal.z_range_m,
        )
        for actual_range, expected_range in zip(actual, expected, strict=True):
            assert actual_range == pytest.approx(expected_range, rel=0, abs=1e-12)

    def test_goal_box_refuses_an_inset_past_the_half_width(self) -> None:
        with pytest.raises(ValueError, match="band is empty"):
            goal_box(
                center_xy=(0.0, 0.0),
                spawn_widths_xy=(0.2, 0.6),
                goal_inset=0.15,
                z_range=(0.3, 0.9),
            )


# ── gravity curriculum ───────────────────────────────────────────────────────


def _gravity(backend: PhysicsBackend = PhysicsBackend.PHYSX):
    with build("gravity", info=INFO) as graph:
        z_component = external("z_component", shape=())
        node = GravityAnnealNodeCfg().make(
            env=SimpleNamespace(physics_backend=backend), z_component=z_component
        )
    return graph, z_component, node


class TestGravity:
    """The first ``set_gravity`` runs inside ``record_gravity_writes`` so the node captures
    its handles through the real ``isaaclab.sim`` + ``carb`` seam (stubbed to record);
    later calls reuse the captured handles, as on the robot."""

    @pytest.mark.parametrize("fraction", GRAVITY_FRACTIONS)
    def test_scalar_and_push_follow_each_curriculum_fraction(
        self, fraction: float, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        z = torch.tensor(-9.81 * fraction, dtype=torch.float32)
        graph, z_component, node = _gravity()
        z_component.set(z)
        graph.reset()
        with record_gravity_writes(monkeypatch) as pushes:
            node.set_gravity()
        assert torch.equal(node.gravity_z, z)
        assert node.gravity_z.dtype == torch.float32 and node.gravity_z.shape == ()
        assert pushes == [(0.0, 0.0, float(z))]

    def test_reset_without_host_sync(self, no_host_sync) -> None:
        graph, z_component, node = _gravity()
        z_component.set(torch.tensor(-4.905))
        graph.reset()
        graph.reset(torch.tensor([2]))
        assert node.gravity_z.shape == ()

    def test_set_gravity_before_the_first_reset_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        graph, z_component, node = _gravity()
        z_component.set(torch.tensor(-9.0))
        with record_gravity_writes(monkeypatch) as pushes:
            with pytest.raises(
                GraphError, match=r"gravity_z has no value: reset\(\) has not seeded"
            ):
                node.set_gravity()
            assert pushes == []  # never a silent zero push
            graph.reset()
            node.set_gravity()
        assert pushes == [(0.0, 0.0, -9.0)]

    def test_adopt_seeds_without_a_push(self, monkeypatch: pytest.MonkeyPatch) -> None:
        graph, z_component, node = _gravity()
        z_component.set(torch.tensor(-2.0))
        graph.reset()
        with record_gravity_writes(monkeypatch) as pushes:
            node.set_gravity()
        z_component.set(torch.tensor(-7.0))
        node.adopt()
        assert torch.equal(node.gravity_z, torch.tensor(-7.0))
        assert pushes == [(0.0, 0.0, -2.0)]

    def test_set_gravity_pushes_the_owned_scalar_once_per_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        graph, z_component, node = _gravity()
        z_component.set(torch.tensor(-3.0))
        graph.reset()
        with record_gravity_writes(monkeypatch) as pushes:
            node.set_gravity()
        z_component.set(torch.tensor(-6.0))  # not yet seeded: the push is the owned value
        node.set_gravity()
        assert pushes == [(0.0, 0.0, -3.0), (0.0, 0.0, -3.0)]

    def test_cpu_boundary_stubs_the_push_and_keeps_the_scalar_reset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        graph, z_component, node = _gravity()
        program = graph.program()
        apply_cpu_boundary(program, monkeypatch)
        z_component.set(torch.tensor(-1.0))
        program.reset()
        z_component.set(torch.tensor(-8.0))
        program.reset()
        node.set_gravity()  # no PhysX on this host: the boundary's no-op
        assert torch.equal(node.gravity_z, torch.tensor(-8.0))


class TestNewtonGravity:
    """Under Newton the write lands in the model's gravity buffer on device and queues one
    model change per reset pass:
    the per-step driver calls between resets write nothing."""

    @pytest.fixture
    def model(self, monkeypatch: pytest.MonkeyPatch) -> tuple[torch.Tensor, set]:
        wp = pytest.importorskip("warp")
        sim_module = pytest.importorskip("isaaclab.sim")
        # Newton reserves the final gravity row for global bodies.
        gravity = wp.array([[0.1, 0.2, -9.81]] * (N + 1), dtype=wp.vec3, device="cpu")
        changes: set = set()
        sim = SimpleNamespace(
            backend_manager=SimpleNamespace(
                backend=SimpleNamespace(model=SimpleNamespace(gravity=gravity)),
                add_model_change=changes.add,
            )
        )
        monkeypatch.setattr(sim_module.SimulationContext, "instance", classmethod(lambda cls: sim))
        return wp.to_torch(gravity), changes

    def test_the_model_buffer_takes_each_reset_pass_value_once(self, model) -> None:
        from newton import ModelFlags

        view, changes = model
        graph, z_component, node = _gravity(PhysicsBackend.NEWTON)
        for fraction in GRAVITY_FRACTIONS:
            z_component.set(torch.tensor(-9.81 * fraction))
            graph.reset()
            node.set_gravity()
            assert changes == {ModelFlags.MODEL_PROPERTIES}
            changes.clear()
            node.set_gravity()  # a later step of the same pass: no write, no model change
            assert changes == set()
            assert torch.equal(view[:, 2], torch.full((N + 1,), -9.81 * fraction))
            assert torch.equal(view[:, :2], torch.tensor([0.1, 0.2]).expand(N + 1, 2))

    def test_a_driver_call_before_the_first_reset_writes_nothing(self, model) -> None:
        view, changes = model
        _graph, _z_component, node = _gravity(PhysicsBackend.NEWTON)
        node.set_gravity()
        assert changes == set()
        assert torch.equal(view[:, 2], torch.full((N + 1,), -9.81))


# ── contact-gated reward terms ───────────────────────────────────────────────


REWARD_INPUTS = dict(
    raw="object_to_goal_reward",
    lift="lift_reward",
    hand_to_object="arm_0_hand_to_object_reward",
    finger_curl="arm_0_finger_curl_penalty",
    thumb="contact_force_thumb",
)
OTHER_FINGERS = ("contact_force_index", "contact_force_middle", "contact_force_ring")
PENALTIES = ("action_penalty", "joint_vel_penalty")


def _reward_inputs(seed: int) -> dict[str, torch.Tensor]:
    """Forces straddling the gate (norms from ~0 to ~3), one thumb row exactly at the
    threshold beside a pressing finger (strict ``>``: off), and signed scalar terms."""
    g = torch.Generator().manual_seed(seed)
    inputs = {
        REWARD_INPUTS["raw"]: torch.rand(N, generator=g),
        REWARD_INPUTS["lift"]: torch.rand(N, generator=g),
        REWARD_INPUTS["hand_to_object"]: torch.rand(N, generator=g),
        REWARD_INPUTS["finger_curl"]: -torch.rand(N, generator=g),
        REWARD_INPUTS["thumb"]: torch.randn(N, 3, generator=g) * 1.2,
    }
    inputs[REWARD_INPUTS["thumb"]][1] = torch.tensor([1.0, 0.0, 0.0])
    for name in OTHER_FINGERS:
        inputs[name] = torch.randn(N, 3, generator=g) * 1.2
    inputs[OTHER_FINGERS[0]][1] = torch.tensor([0.0, 2.0, 0.0])  # env 1: only the thumb decides
    inputs[OTHER_FINGERS[0]][2] = torch.zeros(3)  # env 2: only the other two can gate
    for name in PENALTIES:
        inputs[name] = torch.rand(N, generator=g) * 0.1
    return inputs


def _reward_program(inputs: dict[str, torch.Tensor], threshold: float, weight: float):
    with build("reward", info=INFO) as graph:
        ext = {name: external(name, shape=tuple(value.shape)) for name, value in inputs.items()}
        node = ContactGatedReposingRewardNodeCfg(
            contact_gate_threshold=threshold, good_contact_weight=weight
        ).make(
            object_to_goal_reward=ext[REWARD_INPUTS["raw"]],
            thumb_force=ext[REWARD_INPUTS["thumb"]],
            other_forces=[ext[name] for name in OTHER_FINGERS],
        )
        # Preserve summation order: hand_to_object + gated + finger_curl + lift + good.
        total = RewardAggregatorNodeCfg().make(
            terms=[
                ext[REWARD_INPUTS["hand_to_object"]],
                node.object_to_goal_reward_gated,
                ext[REWARD_INPUTS["finger_curl"]],
                ext[REWARD_INPUTS["lift"]],
                node.good_contact_reward,
            ],
            penalties=[ext[name] for name in PENALTIES],
        )
    for name, value in inputs.items():
        ext[name].set(value.clone())
    return graph, node, total


class TestContactGatedReward:
    @pytest.mark.parametrize("seed", [21, 22])
    def test_gate_terms_and_total(self, seed: int) -> None:
        inputs = _reward_inputs(seed)
        _, node, total = _reward_program(inputs, threshold=1.0, weight=0.01)
        thumb = inputs[REWARD_INPUTS["thumb"]].norm(dim=-1) > 1.0
        other = torch.stack([inputs[name].norm(dim=-1) > 1.0 for name in OTHER_FINGERS]).any(0)
        gate = (thumb & other).float()
        assert gate[1] == 0.0 and other[1]  # thumb norm exactly at the threshold: strict
        assert 0.0 < gate.sum() < N  # the fixture straddles the gate
        assert torch.equal(node.contact_gate, gate)
        assert torch.equal(node.good_contact_reward, 0.01 * gate)
        raw = inputs[REWARD_INPUTS["raw"]]
        assert torch.equal(node.object_to_goal_reward_gated, raw * gate)
        expected = (
            inputs[REWARD_INPUTS["hand_to_object"]]
            + raw * gate
            + inputs[REWARD_INPUTS["finger_curl"]]
            + inputs[REWARD_INPUTS["lift"]]
            + 0.01 * gate
            - inputs[PENALTIES[0]]
            - inputs[PENALTIES[1]]
        )
        torch.testing.assert_close(total.total_reward, expected)

    def test_gate_is_thumb_and_another_finger(self) -> None:
        inputs = _reward_inputs(23)
        zero = torch.zeros(N, 3)
        inputs[REWARD_INPUTS["thumb"]] = torch.tensor([[2.0, 0.0, 0.0]]).expand(N, 3).clone()
        for name in OTHER_FINGERS:
            inputs[name] = zero.clone()
        inputs[OTHER_FINGERS[2]][3] = torch.tensor([0.0, 0.0, 1.5])  # env 3: ring presses
        _, node, _ = _reward_program(inputs, threshold=1.0, weight=0.01)
        expected = torch.zeros(N)
        expected[3] = 1.0
        assert torch.equal(node.contact_gate, expected)
        assert torch.equal(node.good_contact_reward, 0.01 * expected)
        assert torch.equal(
            node.object_to_goal_reward_gated, inputs[REWARD_INPUTS["raw"]] * expected
        )

    def test_requires_a_second_finger(self) -> None:
        """The gate is thumb AND another finger: the engine refuses the empty binding."""
        with pytest.raises(GraphError, match="other_forces=\\[\\]"):
            with build("reward", info=INFO):
                ContactGatedReposingRewardNodeCfg(
                    contact_gate_threshold=1.0, good_contact_weight=0.01
                ).make(
                    object_to_goal_reward=external("raw", shape=(N,)),
                    thumb_force=external("thumb", shape=(N, 3)),
                    other_forces=[],
                )

    def test_required_fields_refuse_at_construction(self) -> None:
        with pytest.raises(
            TypeError, match="missing 1 required keyword-only argument: 'good_contact_weight'"
        ):
            with build("reward", info=INFO):
                ContactGatedReposingRewardNodeCfg(contact_gate_threshold=1.0).make(
                    object_to_goal_reward=external("raw", shape=(N,)),
                    thumb_force=external("thumb", shape=(N, 3)),
                    other_forces=[external("index", shape=(N, 3))],
                )

    def test_compute_without_host_sync(self, no_host_sync) -> None:
        _, node, total = _reward_program(_reward_inputs(24), threshold=1.0, weight=0.01)
        assert node.contact_gate.shape == (N,) and total.total_reward.shape == (N,)


# ── relative-arm / absolute-hand mapping ─────────────────────────────────────


class TestHandAbsoluteMapping:
    def test_formula_on_hand_numbers(self) -> None:
        """Two arm joints (relative, clamped), two hand joints (absolute lerp into the
        limits: action −1 → lower, 0 → mid, +1 → upper, beyond ±1 clamped)."""
        lower = torch.tensor([-1.0, -1.0, 0.0, -2.0])
        upper = torch.tensor([1.0, 1.0, 1.0, 2.0])
        with build("map", info=Info(3, "cpu")) as graph:
            action = external("action", shape=(3, 4))
            prev_q = external("prev_q", shape=(3, 4))
            node = RelativeArmAbsoluteHandActionMappingNodeCfg(
                max_delta=0.1, num_arm_joints=2
            ).make(action=action, prev_q=prev_q, lower=lower, upper=upper)
        graph.reset()
        prev_q.set(torch.tensor([[0.0, 0.95, 0.5, 0.5]]).expand(3, 4).clone())
        action.set(
            torch.tensor(
                [
                    [1.0, 1.0, -1.0, 0.0],
                    [-0.5, 0.0, 1.0, 1.0],
                    [0.0, -1.0, 3.0, -3.0],
                ]
            )
        )
        torch.testing.assert_close(
            node.arm_target, torch.tensor([[0.1, 1.0], [-0.05, 0.95], [0.0, 0.85]])
        )
        torch.testing.assert_close(
            node.hand_target, torch.tensor([[0.0, 0.0], [1.0, 2.0], [1.0, -2.0]])
        )

    def test_required_fields_refuse_at_construction(self) -> None:
        with pytest.raises(
            TypeError, match="missing 1 required keyword-only argument: 'num_arm_joints'"
        ):
            with build("map", info=INFO):
                RelativeArmAbsoluteHandActionMappingNodeCfg(max_delta=0.1).make(
                    action=external("action", shape=(N, 4)),
                    prev_q=external("prev_q", shape=(N, 4)),
                    lower=torch.zeros(4),
                    upper=torch.ones(4),
                )

    @pytest.mark.parametrize(
        "max_delta,exc,match",
        [
            *[
                (value, ValueError, "positive and finite")
                for value in (0.0, -0.1, math.nan, math.inf)
            ],
            (True, TypeError, "max_delta: expected .*got bool True"),
        ],
    )
    def test_max_delta_must_be_positive_and_finite(
        self, max_delta: float | bool, exc: type[Exception], match: str
    ) -> None:
        """A frozen or NaN arm is a cfg error."""
        with pytest.raises(exc, match=match):
            with build("map", info=INFO):
                RelativeArmAbsoluteHandActionMappingNodeCfg(
                    max_delta=max_delta, num_arm_joints=2
                ).make(
                    action=external("action", shape=(N, 4)),
                    prev_q=external("prev_q", shape=(N, 4)),
                    lower=torch.zeros(4),
                    upper=torch.ones(4),
                )
