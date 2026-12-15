"""Explicit ADR settings must reach the lift program unchanged."""

from dataclasses import fields
from types import SimpleNamespace

import pytest

from dextrah.compat.isaaclab_presets import resolve_presets
from dextrah.envs.kuka_allegro.lift.obs_layouts import KA_LIFT_STUDENT, KA_LIFT_TEACHER
from dextrah.envs.program_env_cfg import ProgramEnvCfg, freeze, validate_program_cfg
from dextrah.program.obs_layout import RoleObs
from tests.program.cfg_snapshot import CFG_CLASSES
from tests.program.fakes import stub_program_builder


@pytest.mark.parametrize("cfg_class", CFG_CLASSES, ids=lambda cls: cls.__name__)
def test_lift_declares_the_adr_flag_assigned_by_existing_hosts(
    cfg_class: type[ProgramEnvCfg],
) -> None:
    cfg = cfg_class()
    names = {field.name for field in fields(cfg)}
    assert "start_at_max_adr" in names and "distillation" not in names
    assert cfg.to_dict()["start_at_max_adr"] is False


@pytest.mark.parametrize("cfg_class", CFG_CLASSES, ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("advancement", [False, True])
@pytest.mark.parametrize("frozen", [False, True], ids=["unfrozen", "validated-frozen"])
@pytest.mark.parametrize(
    ("start_at_max_adr", "initial", "expected"),
    [(False, 0, 0), (False, 7, 7), (True, 7, 50)],
    ids=["default", "explicit-start", "max-start"],
)
def test_lift_build_preserves_the_deploy_sim_adr_start(
    cfg_class: type[ProgramEnvCfg],
    advancement: bool,
    frozen: bool,
    start_at_max_adr: bool,
    initial: int,
    expected: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = resolve_presets(cfg_class())
    cfg.start_at_max_adr = start_at_max_adr
    cfg.starting_adr_increments = initial
    cfg.enable_adr_advancement = advancement
    if frozen:
        validate_program_cfg(cfg)
        record = cfg.to_dict()
        freeze(cfg)
    env = SimpleNamespace(cfg=cfg)
    calls = []

    def check_cfg_at_build(actual_env: SimpleNamespace, obs: RoleObs) -> None:
        assert actual_env is env
        # the registered cfg names the robot: its layouts travel with the build call
        assert obs is (KA_LIFT_STUDENT if cfg.cameras else KA_LIFT_TEACHER)
        assert actual_env.cfg.starting_adr_increments == expected
        assert actual_env.cfg.enable_adr_advancement is advancement
        calls.append(actual_env)

    # Run the actual cfg builder up to the engine/scene boundary, without
    # starting a simulator. The max flags must be resolved before that call.
    stub_program_builder(monkeypatch, "lift", check_cfg_at_build)
    stub_program_builder(monkeypatch, "lift_distill", check_cfg_at_build)
    cfg.build_program(env)

    assert calls == [env]
    assert cfg.starting_adr_increments == expected
    assert cfg.enable_adr_advancement is advancement
    if frozen:
        assert record["starting_adr_increments"] == expected
        assert record["enable_adr_advancement"] is advancement
