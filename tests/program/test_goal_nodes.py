"""Insertion goal geometry and curricula against hand-computed values."""

from __future__ import annotations

import pytest
import torch
from dex_tensors.engine import build, external

from dextrah.nodes.goal import HeldPathFractionNodeCfg, InsertionGoalNodeCfg
from dextrah.program.bases import Info
from dextrah.tasks.nodes.adr import ADRFractionNodeCfg

N = 4
INFO = Info(N, "cpu")
F64 = torch.float64

# The test's own KA FMB-shaped board pose and peg goal geometry
BOARD_POS = (-0.6, 0.2, 0.275)
PEG_GOAL_OFFSET = (-0.07268, 0.07098, 0.05)
PEG_BASE_ROT = (1.0, 0.0, 0.0, 0.0)
ABOVE_HEIGHT = 0.2
INITIAL_GOAL_HEIGHT = 0.5
MIDPOINT, MAX_INCREMENT, NUM_INCREMENTS = 24, 49, 50
TOL_INITIAL, TOL_FINAL = 0.030, 0.020

PEG_RESET = [(-0.55, 0.15, 0.30), (-0.50, 0.25, 0.31), (-0.62, 0.18, 0.29), (-0.58, 0.22, 0.30)]
FINAL = (-0.67268, 0.27098, 0.325)  # BOARD_POS + PEG_GOAL_OFFSET
ABOVE_FINAL = (-0.67268, 0.27098, 0.525)  # FINAL + (0, 0, ABOVE_HEIGHT)

KA_CFG = dict(
    final_goal_offset=PEG_GOAL_OFFSET,
    goal_quat=PEG_BASE_ROT,
    above_height=ABOVE_HEIGHT,
    initial_goal_height=INITIAL_GOAL_HEIGHT,
    midpoint_increment=MIDPOINT,
    max_increment=MAX_INCREMENT,
    num_adr_increments=NUM_INCREMENTS,
    tolerance_initial=TOL_INITIAL,
    tolerance_final=TOL_FINAL,
    anneal_goal_path=True,
)

STEPS = [0, 6, 12, 24, 25, 36, 49, 50, 80]  # both legs, their ends, and beyond max


@pytest.fixture
def no_host_sync(monkeypatch):
    """Every tensor→host read raises: a graph stage that survives this
    fixture performs no host sync (copy of ``test_nodes.py``'s fixture)."""

    def boom(self, *args, **kwargs):
        raise AssertionError("host sync (.item()/.cpu()/.tolist()/.numpy())")

    for name in ("item", "cpu", "tolist", "numpy"):
        monkeypatch.setattr(torch.Tensor, name, boom)


# ── the program node ────────────────────────────────────────────────────────


def _make(cfg_over=None, *, with_scale=True, fraction_shape=(), path_fraction=None):
    """Build the node on float64 externals; returns ``(node, set_fraction, scale)``
    where ``set_fraction(value)`` writes the curriculum fraction. A ``path_fraction``
    value wires the held-path input at it."""
    with build("g", info=INFO):
        peg = external("object_reset_pos", shape=(N, 3), dtype=F64)
        board = external("board_reset_pos", shape=(N, 3), dtype=F64)
        fraction = external("adr_fraction", shape=fraction_shape, dtype=F64)
        wiring = dict(object_reset_pos=peg, board_reset_pos=board, adr_fraction=fraction)
        scale = None
        if with_scale:
            scale = external("board_scale", shape=(N, 1), dtype=F64)
            wiring["board_scale"] = scale
        if path_fraction is not None:
            wiring["path_fraction"] = external("path_fraction", shape=(), dtype=F64)
        node = InsertionGoalNodeCfg(**{**KA_CFG, **(cfg_over or {})}).make(**wiring)
    if path_fraction is not None:
        wiring["path_fraction"].set(torch.tensor(path_fraction, dtype=F64))
    peg.set(torch.tensor(PEG_RESET, dtype=F64))
    board.set(torch.tensor([BOARD_POS] * N, dtype=F64))
    if scale is not None:
        scale.set(torch.ones(N, 1, dtype=F64))

    def set_fraction(value: float) -> None:
        fraction.set(torch.full(fraction_shape, value, dtype=F64))

    return node, set_fraction, scale


def _assert_rows(goal: torch.Tensor, expected: tuple) -> None:
    torch.testing.assert_close(goal, torch.tensor([expected] * N, dtype=F64), atol=1e-12, rtol=0)


# ── the goal path ───────────────────────────────────────────────────────────


class TestGoalPath:
    @pytest.mark.parametrize(
        "step, expected",
        [
            (0, (-0.55, 0.15, 0.5)),
            (6, (-0.58067, 0.180245, 0.50625)),
            (12, (-0.61134, 0.21049, 0.5125)),
            (24, ABOVE_FINAL),
            (25, (-0.67268, 0.27098, 0.517)),
            (36, (-0.67268, 0.27098, 0.429)),
            (49, FINAL),
            (50, FINAL),
            (80, FINAL),
        ],
    )
    def test_goal_at_every_phase(self, step: int, expected: tuple[float, ...]) -> None:
        node, set_fraction, _ = _make()
        set_fraction(step / NUM_INCREMENTS)
        assert node.object_goal.dtype == F64
        torch.testing.assert_close(
            node.object_goal[0], torch.tensor(expected, dtype=F64), atol=1e-12, rtol=0
        )

    @pytest.mark.parametrize(
        "step, expected",
        [
            (0, (-0.55, 0.15, 0.5)),
            (6, (-0.59884, 0.19799, 0.51875)),
            (12, (-0.64768, 0.24598, 0.5375)),
            (24, (-0.74536, 0.34196, 0.575)),
            (25, (-0.74536, 0.34196, 0.567)),
            (36, (-0.74536, 0.34196, 0.479)),
            (49, (-0.74536, 0.34196, 0.375)),
            (50, (-0.74536, 0.34196, 0.375)),
            (80, (-0.74536, 0.34196, 0.375)),
        ],
    )
    def test_board_scale_changes_offset_not_origin(
        self, step: int, expected: tuple[float, ...]
    ) -> None:
        node, set_fraction, scale = _make()
        scale.set(torch.full((N, 1), 2.0, dtype=F64))
        set_fraction(step / NUM_INCREMENTS)
        torch.testing.assert_close(
            node.object_goal[0], torch.tensor(expected, dtype=F64), atol=1e-12, rtol=0
        )

    def test_fraction_zero_is_initial_goal_over_the_peg_reset(self):
        node, set_fraction, _ = _make()
        set_fraction(0.0)
        expected = torch.tensor([(x, y, INITIAL_GOAL_HEIGHT) for x, y, _ in PEG_RESET], dtype=F64)
        torch.testing.assert_close(node.object_goal, expected, atol=1e-12, rtol=0)

    def test_half_way_to_midpoint_is_the_hand_computed_lerp(self):
        node, set_fraction, _ = _make()
        set_fraction(12 / NUM_INCREMENTS)  # 0.24
        torch.testing.assert_close(
            node.object_goal[0],
            torch.tensor([-0.61134, 0.21049, 0.5125], dtype=F64),
            atol=1e-12,
            rtol=0,
        )

    def test_midpoint_fraction_is_above_final(self):
        node, set_fraction, _ = _make()
        set_fraction(MIDPOINT / NUM_INCREMENTS)  # 0.48
        _assert_rows(node.object_goal, ABOVE_FINAL)

    def test_fraction_one_is_final_goal(self):
        node, set_fraction, _ = _make()
        set_fraction(1.0)
        _assert_rows(node.object_goal, FINAL)

    def test_beyond_the_curriculum_clamps_to_final(self):
        node, set_fraction, _ = _make()
        set_fraction(1.6)  # a step beyond max_step reaches the final goal
        _assert_rows(node.object_goal, FINAL)

    @pytest.mark.parametrize("step", STEPS)
    def test_anneal_goal_path_false_pins_final(self, step):
        node, set_fraction, _ = _make({"anneal_goal_path": False})
        set_fraction(step / NUM_INCREMENTS)
        _assert_rows(node.object_goal, FINAL)

    def test_board_scale_omitted_is_unit_scale(self):
        node, set_fraction, _ = _make(with_scale=False)
        set_fraction(0.98)
        _assert_rows(node.object_goal, FINAL)

    def test_one_element_fraction_accepted(self):
        node, set_fraction, _ = _make(fraction_shape=(1,))
        set_fraction(0.24)
        assert node.object_goal.shape == (N, 3)
        torch.testing.assert_close(
            node.object_goal[0],
            torch.tensor([-0.61134, 0.21049, 0.5125], dtype=F64),
            atol=1e-12,
            rtol=0,
        )


# ── a held path with a live tolerance curriculum ───────────────────────────


class TestHeldPath:
    @pytest.mark.parametrize(
        "held, expected",
        [
            (12, (-0.61134, 0.21049, 0.5125)),
            (24, ABOVE_FINAL),
            (36, (-0.67268, 0.27098, 0.429)),
            (49, FINAL),
        ],
    )
    @pytest.mark.parametrize(
        "step, tolerance",
        [
            (0, 0.030),
            (6, 0.0288),
            (12, 0.0276),
            (24, 0.0252),
            (25, 0.025),
            (36, 0.0228),
            (49, 0.0202),
            (50, 0.020),
            (80, 0.020),
        ],
    )
    def test_held_path_keeps_live_tolerance(
        self, step: int, tolerance: float, held: int, expected: tuple[float, ...]
    ) -> None:
        node, set_fraction, _ = _make(path_fraction=held / NUM_INCREMENTS)
        set_fraction(step / NUM_INCREMENTS)
        torch.testing.assert_close(
            node.object_goal[0], torch.tensor(expected, dtype=F64), atol=1e-12, rtol=0
        )
        torch.testing.assert_close(
            node.goal_tolerance, torch.full((N,), tolerance, dtype=F64), atol=1e-12, rtol=0
        )

    def test_an_unannealed_path_ignores_it(self):
        node, set_fraction, _ = _make({"anneal_goal_path": False}, path_fraction=0.24)
        set_fraction(0.0)
        _assert_rows(node.object_goal, FINAL)

    @pytest.mark.parametrize("held", [0, 20, MIDPOINT, MAX_INCREMENT, NUM_INCREMENTS])
    def test_the_held_fraction_is_the_live_fraction_at_that_level(self, held):
        """``HeldPathFractionNode`` at ``k`` is bitwise ``ADRFractionNode`` at the stepper's
        float32 level ``k``."""
        with build("g", info=INFO):
            level = external("adr_level", shape=())
            live = ADRFractionNodeCfg(num_adr_increments=NUM_INCREMENTS).make(adr_level=level)
            node = HeldPathFractionNodeCfg(path_step=held, num_adr_increments=NUM_INCREMENTS).make()
        level.set(torch.tensor(float(held)))
        assert node.path_fraction.shape == ()
        assert torch.equal(node.path_fraction, live.adr_fraction)

    def test_the_held_fraction_refuses_an_empty_curriculum(self):
        with pytest.raises(ValueError, match="num_adr_increments=0"):
            with build("g", info=INFO):
                HeldPathFractionNodeCfg(path_step=0, num_adr_increments=0).make()


# ── tolerance, quaternion, phase ────────────────────────────────────────────


class TestGoalOutputs:
    @pytest.mark.parametrize(
        "fraction, tolerance", [(0.0, 0.030), (0.48, 0.0252), (0.98, 0.0202), (1.0, 0.020)]
    )
    def test_tolerance_anneals_initial_to_final(self, fraction, tolerance):
        node, set_fraction, _ = _make()
        set_fraction(fraction)
        assert node.goal_tolerance.shape == (N,)
        torch.testing.assert_close(
            node.goal_tolerance, torch.full((N,), tolerance, dtype=F64), atol=1e-12, rtol=0
        )

    def test_tolerance_clamps_beyond_the_curriculum(self):
        node, set_fraction, _ = _make()
        set_fraction(1.6)
        torch.testing.assert_close(
            node.goal_tolerance, torch.full((N,), TOL_FINAL, dtype=F64), atol=1e-12, rtol=0
        )

    def test_tolerance_anneals_when_the_path_is_pinned(self):
        # Holding the goal path leaves the tolerance curriculum active.
        node, set_fraction, _ = _make({"anneal_goal_path": False})
        set_fraction(0.48)
        torch.testing.assert_close(
            node.goal_tolerance, torch.full((N,), 0.0252, dtype=F64), atol=1e-12, rtol=0
        )

    def test_goal_quat_is_the_cfg_constant_per_env(self):
        node, set_fraction, _ = _make()
        set_fraction(0.3)
        assert node.goal_quat.shape == (N, 4)
        assert torch.equal(node.goal_quat, torch.tensor([PEG_BASE_ROT] * N))


# ── construction gates ──────────────────────────────────────────────────────


class TestConstruction:
    @pytest.mark.parametrize("offset", [(0.05,), (0.1, 0.2), (0.1, 0.2, 0.3, 0.4)])
    def test_final_goal_offset_width_refused(self, offset):
        with pytest.raises(
            TypeError, match="InsertionGoalNodeCfg.final_goal_offset: expected .*got tuple"
        ):
            _make({"final_goal_offset": offset})

    @pytest.mark.parametrize("quat", [(1.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0, 0.0)])
    def test_goal_quat_width_refused(self, quat):
        with pytest.raises(TypeError, match="InsertionGoalNodeCfg.goal_quat: expected .*got tuple"):
            _make({"goal_quat": quat})

    def test_increment_order_refused(self):
        with pytest.raises(ValueError, match="midpoint_increment.*max_increment"):
            _make({"midpoint_increment": 49, "max_increment": 24})

    def test_max_increment_beyond_curriculum_refused(self):
        with pytest.raises(ValueError, match="max_increment.*num_adr_increments"):
            _make({"max_increment": 51})

    def test_missing_ref_refused_in_words(self):
        with pytest.raises(TypeError, match="board_reset_pos"):
            with build("g", info=INFO):
                peg = external("object_reset_pos", shape=(N, 3))
                fraction = external("adr_fraction", shape=())
                InsertionGoalNodeCfg(**KA_CFG).make(object_reset_pos=peg, adr_fraction=fraction)


# ── no host sync ────────────────────────────────────────────────────────────


class TestNoHostSync:
    def test_every_output_without_host_sync(self, no_host_sync):
        node, set_fraction, _ = _make()
        for value in (0.0, 0.24, 0.48, 0.98, 1.0, 1.6):
            set_fraction(value)
            for out in (node.object_goal, node.goal_quat, node.goal_tolerance):
                assert out.shape[0] == N

    def test_pinned_path_without_host_sync(self, no_host_sync):
        node, set_fraction, _ = _make({"anneal_goal_path": False}, with_scale=False)
        set_fraction(0.48)
        assert node.object_goal.shape == (N, 3)
        assert node.goal_tolerance.shape == (N,)
