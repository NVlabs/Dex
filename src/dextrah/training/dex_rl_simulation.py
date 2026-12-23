"""Resolve dex-rl environments before selecting the simulation runtime."""

from __future__ import annotations

import os
from argparse import Namespace
from collections.abc import Mapping
from time import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dex_rl.config import TrainingRunConfig
    from dex_rl.utils.recovery import OwnRunRecovery
    from isaaclab.envs import DirectRLEnvCfg, ManagerBasedRLEnvCfg

    from dextrah.envs.program_env_cfg import ProgramEnvCfg
    from dextrah.training.asset_pins import RunAssets
    from dextrah.training.simulation_runtime import SimulationRuntime


def prepare_training_environment(
    args: Namespace,
    extra_args: list[str],
    env_hydra_args: list[str],
    runtime: SimulationRuntime,
    *,
    rank_offset: int,
    asset_roots: Mapping[str, str],
) -> tuple[
    TrainingRunConfig,
    DirectRLEnvCfg | ManagerBasedRLEnvCfg,
    bool,
    OwnRunRecovery | None,
    RunAssets,
]:
    """Register, resolve and finalize a task before distributed initialization.

    Runtime selection uses the task's own presets and resumed configuration.
    External modules must register without Kit; their env configs can declare
    ``requires_kit=True`` when finalization or environment construction needs it.
    Under ``--resume_own_wandb_run`` the verified bundle of the run's newest recovery
    manifest becomes ``args.resume`` before the recorded configuration is adopted; the
    lookup runs before the seed is resolved, so the requested seed is what it compares.
    The run's asset trees are checked and bound before the task's env config factory is first
    called (the ``env.*`` key check, then resolution), since it may read them: ``asset_roots``
    (``--asset_tree``) on a fresh run, the resumed checkpoint's pins on a resume (PBT's included).

    Returns:
        The training config, finalized env config, viewport-recording intent, the
        own-run recovery (``None`` without ``--resume_own_wandb_run``) and the bound trees.
    """
    from dex_rl.config import TrainingRunConfig
    from dex_rl.utils.checkpoint import resolve_checkpoint
    from dex_rl.utils.launch import (
        configure_training_cameras,
        evaluation_requires_viewport,
        register_task,
    )
    from dex_rl.utils.recovery import recover_own_run

    from dextrah.assets.trees import refuse_asset_tree_override
    from dextrah.training.asset_pins import bind_run_trees

    external_task = bool(args.task_module)
    if external_task:
        register_task(args.task, args.task_module)
    else:
        from dextrah.envs import register_task as register_dextrah_task

        # a dextrah task declares its dex-rl agent configs in its own gym registration;
        # dex-rl's bundled task configs are not attached to it
        register_dextrah_task(args.task)

    run_cfg = configure_training_cameras(args, extra_args)
    evaluation_uses_viewport = evaluation_requires_viewport(run_cfg)
    refuse_asset_tree_override(extra_args)
    exp = TrainingRunConfig.from_args(args, extra_args)
    exp.device = args.device
    agent_cfg = authored_agent_cfg(args)
    # The selected agent yaml's own env keys; exp.env also carries this launch's env.*
    # tokens and, on --resume, the recorded run's.
    agent_env_keys = authored_env_keys(agent_cfg)
    # Before prepare_training_seed: the bundle records rank 0's seed as requested, which a
    # rank offset or a seed drawn from the clock for -1 would no longer equal.
    own_run = recover_own_run(args, exp)
    # PBT pins contain donor weights, not the recipient's run configuration.
    if args.resume and not (exp.pbt and exp.pbt.get("enabled", False)):
        from dex_rl.utils.checkpoint import load_run_config_for_resume

        recorded = load_run_config_for_resume(args.resume)
        exp.adopt_recorded(recorded)
        if int(os.environ.get("RANK", "0")) == 0:
            print(
                f"[resume] adopted task overrides {exp.task_overrides} and env keys "
                f"{sorted(exp.env or {})} from {args.resume!r}; this launch's tokens won per key"
            )
    resumed_checkpoint = resolve_checkpoint(args.resume) if args.resume else None
    if external_task:
        run_assets = bind_run_trees(
            args.task,
            agent_cfg,
            asset_roots,
            resume_checkpoint=resumed_checkpoint,
            pinned_by="--asset_tree",
        )
    else:
        from dextrah.training.stage_source import prepare_task

        run_assets = prepare_task(
            args.task,
            agent_cfg=agent_cfg,
            asset_roots=asset_roots,
            resume_checkpoint=resumed_checkpoint,
            env_tokens=env_hydra_args,
        )
    prepare_training_seed(exp, rank_offset=rank_offset)
    cfg = resolve_env_cfg(exp, extra_args, authored_env_keys=agent_env_keys)
    if evaluation_uses_viewport:
        from dextrah.training.video.viewport_args import enable_viewport_capture

        enable_viewport_capture(args, cfg.sim)
    runtime.prepare(cfg, args)
    finalize_training_env_cfg(cfg, exp, external_task=external_task)
    # Validate the finalized config and reject undeclared Kit requirements.
    runtime.launch(cfg, args)
    return exp, cfg, evaluation_uses_viewport, own_run, run_assets


def authored_agent_cfg(args: Namespace) -> dict[str, Any]:
    """The selected agent yaml as authored.

    Read from the yaml itself — includes resolved, no launch token applied — through
    the selection ``TrainingRunConfig.from_args`` makes: ``--config_path``, else the
    task's dex-rl entry point for the algorithm's config family and modality.
    ``exp`` cannot tell: dex-rl records every ``env.<path>=<value>`` launch token
    into ``exp.env`` beside the yaml's keys, a token on an authored path replaces that
    key's value, and ``exp.yaml_constants()`` leaves out mapping-valued constants.
    """
    from dex_rl.algos.registry import get_algorithm_config_family
    from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg

    cfg = load_dex_rl_cfg(
        task_id=args.task,
        algorithm=get_algorithm_config_family(args.algorithm),
        config_path=getattr(args, "config_path", None),
        modality=getattr(args, "distill_modality", "vision"),
    )
    if cfg is None:
        raise ValueError(
            f"no dex-rl agent yaml resolves for task {args.task!r} (algorithm {args.algorithm!r})"
        )
    return cfg


def authored_env_keys(agent_cfg: Mapping[str, Any]) -> list[str]:
    """The dotted env paths an authored agent yaml's ``env:`` block sets."""
    from dex_rl.utils.dex_rl_cfg import flatten_env_block

    return sorted(flatten_env_block(agent_cfg.get("env")))


def resolve_env_cfg(
    exp: "TrainingRunConfig",
    extra_args: list[str],
    *,
    authored_env_keys: list[str] | None = None,
) -> "DirectRLEnvCfg":
    """Compose saved task selectors, env defaults, and CLI overrides before launch.

    ``authored_env_keys`` is :func:`authored_env_keys`'s answer; ``None`` (provenance
    not taken) reads every key of ``exp.env`` as authored — the strict side.

    Raises:
        ValueError: a program cfg meets keys the agent yaml's ``env:`` block authored —
            they would write env fields past ``validate_env_override_keys`` (which
            checks the ``env.*`` launch tokens alone); a program task's env is the
            task cfg plus those tokens.
    """
    from dex_rl.utils.dex_rl_cfg import apply_overrides, flatten_env_block
    from dex_rl.utils.env import apply_env_block, parse_isaac_env_cfg

    from dextrah.envs.program_env_cfg import ProgramEnvCfg

    cfg = parse_isaac_env_cfg(exp.task, exp.device, exp.num_envs, task_overrides=exp.task_overrides)
    cfg.seed = exp.seed
    if authored_env_keys is None:
        authored_env_keys = sorted(flatten_env_block(exp.env))
    if isinstance(cfg, ProgramEnvCfg):
        refuse_program_env_block(type(cfg).__name__, authored_env_keys)
    apply_env_block(cfg, exp.env)
    apply_overrides(cfg, extra_args, "env")
    return cfg


def refuse_program_env_block(cfg_class: str, authored_env_keys: list[str]) -> None:
    """Refuse agent-yaml ``env:`` keys on a program task.

    Args:
        cfg_class: The task's ``ProgramEnvCfg`` class name.
        authored_env_keys: :func:`authored_env_keys`'s answer.

    Raises:
        ValueError: the agent yaml's ``env:`` block authors keys — they would write env
            fields past ``validate_env_override_keys`` (which checks the ``env.*`` launch
            tokens alone); a program task's env is the task cfg plus those tokens.
    """
    if authored_env_keys:
        raise ValueError(
            f"the agent cfg's env: block sets {authored_env_keys} but "
            f"{cfg_class} is a ProgramEnvCfg: its env is the task cfg plus the env.* "
            f"launch overrides, which are checked against the cfg's declared and structural "
            f"fields — an env: block in the agent yaml would write past that check; "
            f"move each value to the recipe's hydra_args as env.<key>"
        )


def finalize_training_env_cfg(
    cfg: "DirectRLEnvCfg", exp: "TrainingRunConfig", *, external_task: bool
) -> None:
    """Preserve Dextrah's strict finalization and external tasks' optional hook."""
    if external_task:
        from dex_rl.utils.env import load_obs_groups

        obs_groups = exp.obs_groups or load_obs_groups(exp.task)
        if hasattr(cfg, "finalize") and obs_groups:
            cfg.finalize(obs_groups)
        return

    from dextrah.envs import finalize_env_cfg

    finalize_env_cfg(cfg)


def prepare_training_seed(exp: "TrainingRunConfig", rank_offset: int) -> None:
    """Resolve the run seed before env overrides and config finalization."""
    if exp.seed == -1:
        exp.seed = int(time())
    exp.seed += rank_offset


def seed_training_run(exp: "TrainingRunConfig") -> None:
    """Seed learner RNGs after runtime startup; the env seed is already resolved."""
    from dex_rl.utils.seed import set_seed

    exp.seed = set_seed(exp.seed)


def record_program_env_cfg(cfg: "ProgramEnvCfg") -> dict[str, Any]:
    """The run's record of a program cfg, taken immediately before ``gym.make``.

    The protocol's pre-record lifecycle: ``validate_program_cfg`` (the flag pin
    settled, every problem named at once), the record, then ``freeze`` so nothing
    writes to the cfg after the record was taken — the build assigns only the
    runtime fields.

    Returns:
        ``cfg.to_dict()`` as validated.
    """
    from dextrah.envs.program_env_cfg import freeze, validate_program_cfg

    validate_program_cfg(cfg)
    record = cfg.to_dict()
    freeze(cfg)
    return record


def training_obs_groups(env: object, exp: "TrainingRunConfig") -> dict | None:
    """Use the environment's finalized groups, falling back to the saved agent config."""
    from dex_rl.utils.env import load_obs_groups

    from dextrah.envs.program_env_cfg import ProgramEnvCfg

    if isinstance(env.unwrapped.cfg, ProgramEnvCfg):
        # A program cfg declares no obs_groups: the program's packers fix the
        # obs roles; the agent cfg names them, or EnvInfo reads the env's own.
        return exp.obs_groups
    return (
        getattr(env.unwrapped.cfg, "obs_groups", None)
        or exp.obs_groups
        or load_obs_groups(exp.task)
    )
