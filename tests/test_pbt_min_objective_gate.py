"""PBT must not select on noise: no replacement or mutation restart until the population's
best objective clears ``pbt.min_best_objective``."""

from unittest.mock import Mock

from dextrah.training.pbt.population import _PbtStep


def _step_at_pbt_round(
    checkpoints: dict[int, dict[str, object]], *, min_best_objective: float
) -> _PbtStep:
    """A selection step poised to run one PBT round over ``checkpoints``.

    Everything that touches the filesystem or reports metrics is mocked; the
    replacement decision itself runs the real code.
    """
    step = object.__new__(_PbtStep)
    step._restart_params = None
    step.generation = 1
    step.population_steps = 1000
    step.policy_idx = 0
    step.pbt_num_policies = len(checkpoints)
    step.pbt_replace_fraction = 0.4
    step.pbt_replace_threshold_frac_std = 1.0
    step.pbt_replace_threshold_frac_absolute = 0.1
    # Deterministic: the gate decision is under test, not the coin-flip mutation.
    step.pbt_mutation_rate = 0.0
    step.pbt_change_min = 1.1
    step.pbt_change_max = 2.0
    step.pbt_min_best_objective = min_best_objective
    step.params = {}
    step.params_to_mutate = {"algo_cfg.optimizer.lr": "mutate_float"}
    step.live_objective = checkpoints[0]["true_objective"]
    step._load_population_checkpoints = Mock(return_value=checkpoints)
    step._maybe_save_best_policy = Mock()
    step._pbt_summaries = Mock()
    step._log_pbt_replacement = Mock()
    step._acquire_restart_checkpoint = Mock(side_effect=lambda policy, path: path)
    return step


def _checkpoints(objectives: list[float]) -> dict[int, dict[str, object]]:
    return {
        idx: {
            "true_objective": objective,
            "checkpoint": f"/pbt/{idx:03d}/000001.pth",
            "params": {"algo_cfg.optimizer.lr": 1e-3},
        }
        for idx, objective in enumerate(objectives)
    }


# Policy 0 is the population's worst by a margin far above the std/absolute thresholds.
_NOISE_OBJECTIVES = [0.0001, 0.0009, 0.0007, 0.0006, 0.0008]
_REAL_OBJECTIVES = [0.01, 0.30, 0.25, 0.20, 0.28]


def test_noise_level_population_does_not_restart() -> None:
    step = _step_at_pbt_round(_checkpoints(_NOISE_OBJECTIVES), min_best_objective=0.05)

    step._select()

    assert step._restart_params is None
    step._acquire_restart_checkpoint.assert_not_called()
    # The gate skips only the replacement decision; the per-round bookkeeping the
    # rest of the population depends on (best-policy tracking, summaries) must
    # still run.
    step._load_population_checkpoints.assert_called_once()
    step._maybe_save_best_policy.assert_called_once()
    step._pbt_summaries.assert_called_once()


def test_population_with_real_signal_still_replaces_the_worst() -> None:
    step = _step_at_pbt_round(_checkpoints(_REAL_OBJECTIVES), min_best_objective=0.05)

    step._select()

    assert step._restart_params is not None
    step._acquire_restart_checkpoint.assert_called_once()
    donor = step._acquire_restart_checkpoint.call_args.args[0]
    assert donor != 0


def test_zero_gate_keeps_the_previous_behavior() -> None:
    step = _step_at_pbt_round(_checkpoints(_NOISE_OBJECTIVES), min_best_objective=0.0)

    step._select()

    assert step._restart_params is not None


# One leader has taken off; the rest of the "best" group is still noise.
_ONE_LEADER_OBJECTIVES = [0.0001, 0.30, 0.0009, 0.0008, 0.0007]


def test_donor_must_clear_the_bar(monkeypatch) -> None:
    """A noise-level policy must never be the donor once the gate is open.

    With replace_fraction 0.4 over 5 policies the donor pool is the top 2, i.e.
    the leader plus one noise-level policy. Drawing the noise policy would fail
    the objective-delta threshold and fall through to a mutation-only restart,
    so the recipient loses 5+ minutes and learns nothing from the leader.
    """
    step = _step_at_pbt_round(_checkpoints(_ONE_LEADER_OBJECTIVES), min_best_objective=0.05)
    # Force the unlucky draw: without the donor filter this picks the noise policy.
    monkeypatch.setattr("dextrah.training.pbt.population.random.choice", lambda pool: pool[-1])

    step._select()

    assert step._restart_params is not None
    donor = step._acquire_restart_checkpoint.call_args.args[0]
    assert donor == 1
