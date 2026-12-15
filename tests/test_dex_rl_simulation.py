"""Preserve saved environment settings across dex-rl runtime selection."""

from argparse import Namespace
from types import SimpleNamespace

import pytest
from dex_rl.utils import env as env_module
from dex_rl.utils import seed as seed_module
from dex_rl.utils.launch import setup_multi_gpu_args

from dextrah.training import dex_rl_simulation as simulation_module
from dextrah.training.dex_rl_simulation import (
    finalize_training_env_cfg,
    prepare_training_seed,
    resolve_env_cfg,
    seed_training_run,
    training_obs_groups,
)


def test_multi_gpu_resolves_env_on_the_rank_local_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCAL_RANK", "2")
    args = Namespace(device="cuda:0", gpu=None, multi_gpu=True, distributed=False)
    setup_multi_gpu_args(args)

    def parse(task: str, device: str, num_envs: int, *, task_overrides: list[str]):
        assert (task, num_envs, task_overrides) == ("External-Task", 2, [])
        return SimpleNamespace(sim=SimpleNamespace(device=device), seed=None)

    monkeypatch.setattr(env_module, "parse_isaac_env_cfg", parse)
    exp = SimpleNamespace(
        task="External-Task",
        device=args.device,
        num_envs=2,
        task_overrides=[],
        env=None,
        seed=7,
    )

    cfg = resolve_env_cfg(exp, [])

    assert args.distributed is True
    assert args.device == "cuda:2"
    assert cfg.sim.device == "cuda:2"


@pytest.mark.parametrize(
    "env_block,extra_args,expected_seed",
    [
        ({}, [], 9),
        ({"seed": 42}, [], 42),
        ({"seed": 42}, ["env.seed=55"], 55),
        ({}, ["env.seed=7"], 7),
    ],
)
def test_external_env_keeps_explicit_seed_through_rank_setup(
    monkeypatch: pytest.MonkeyPatch,
    env_block: dict,
    extra_args: list[str],
    expected_seed: int,
) -> None:
    cfg = SimpleNamespace(seed=None)
    monkeypatch.setattr(env_module, "parse_isaac_env_cfg", lambda *args, **kwargs: cfg)
    seeded = []
    monkeypatch.setattr(seed_module, "set_seed", lambda seed: seeded.append(seed) or seed)

    def unexpected_finalize(*args: object) -> None:
        pytest.fail("Plain external env cfg must not enter Dextrah finalization")

    monkeypatch.setattr("dextrah.envs.finalize_env_cfg", unexpected_finalize)
    exp = SimpleNamespace(
        task="External-Task",
        device="cpu",
        num_envs=2,
        task_overrides=[],
        env=env_block,
        obs_groups=None,
        seed=7,
    )

    prepare_training_seed(exp, rank_offset=2)
    resolved = resolve_env_cfg(exp, extra_args)
    finalize_training_env_cfg(resolved, exp, external_task=True)
    assert resolved is cfg
    assert cfg.seed == expected_seed

    seed_training_run(exp)

    assert exp.seed == 9
    assert seeded == [9]
    assert cfg.seed == expected_seed


def test_random_run_seed_is_resolved_before_cfg_finalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(simulation_module, "time", lambda: 123456.75)
    cfg = SimpleNamespace(seed=None)
    monkeypatch.setattr(env_module, "parse_isaac_env_cfg", lambda *args, **kwargs: cfg)
    finalized = []
    monkeypatch.setattr(
        "dextrah.envs.finalize_env_cfg",
        lambda resolved: finalized.append(resolved.seed),
    )
    seeded = []
    monkeypatch.setattr(seed_module, "set_seed", lambda seed: seeded.append(seed) or seed)
    exp = SimpleNamespace(
        task="Dextrah-Task",
        device="cpu",
        num_envs=2,
        task_overrides=[],
        env=None,
        obs_groups={"obs": ["proprio"]},
        seed=-1,
    )

    prepare_training_seed(exp, rank_offset=2)
    resolve_env_cfg(exp, [])
    finalize_training_env_cfg(cfg, exp, external_task=False)
    seed_training_run(exp)

    assert cfg.seed == 123458
    assert finalized == [123458]
    assert seeded == [123458]


@pytest.mark.parametrize("groups", [None, {"obs": ["proprio"]}])
def test_external_env_finalizes_only_with_groups(
    monkeypatch: pytest.MonkeyPatch, groups: dict | None
) -> None:
    finalized = []
    cfg = SimpleNamespace(finalize=lambda groups: finalized.append(groups))
    exp = SimpleNamespace(task="External-Task", obs_groups=groups)
    monkeypatch.setattr(env_module, "load_obs_groups", lambda task: None)

    finalize_training_env_cfg(cfg, exp, external_task=True)

    assert finalized == ([groups] if groups else [])


def test_external_env_uses_saved_observation_groups_when_cfg_has_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fallback = {"obs": ["proprio"]}
    env = SimpleNamespace(unwrapped=SimpleNamespace(cfg=SimpleNamespace()))
    exp = SimpleNamespace(task="External-Task", obs_groups=fallback)
    monkeypatch.setattr(
        env_module, "load_obs_groups", lambda task: pytest.fail("saved groups should win")
    )

    assert training_obs_groups(env, exp) is fallback


def test_external_env_loads_registered_observation_groups_when_unsaved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fallback = {"obs": ["camera"]}
    env = SimpleNamespace(unwrapped=SimpleNamespace(cfg=SimpleNamespace()))
    exp = SimpleNamespace(task="External-Task", obs_groups=None)
    monkeypatch.setattr(env_module, "load_obs_groups", lambda task: fallback)

    assert training_obs_groups(env, exp) is fallback


def test_finalized_env_groups_take_precedence_over_saved_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    finalized = {"obs": ["finalized"]}
    env = SimpleNamespace(unwrapped=SimpleNamespace(cfg=SimpleNamespace(obs_groups=finalized)))
    exp = SimpleNamespace(task="External-Task", obs_groups={"obs": ["saved"]})
    monkeypatch.setattr(
        env_module, "load_obs_groups", lambda task: pytest.fail("finalized groups should win")
    )

    assert training_obs_groups(env, exp) is finalized
