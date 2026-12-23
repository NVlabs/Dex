"""Environment override inheritance and train-time ``env.*`` key validation.

Isaac Lab's hydra registration applies ``env.*=`` scalars via plain
setattr before any strict checking, so an override naming a deleted or
misspelled field registers with NO error, lands in the dumped
env.yaml/wandb config looking honored, and only fails when the run's
saved env_hydra_args are replayed at deploy reconstruction (configclass
``from_dict`` KeyError) — after the GPU-days are spent. Validate every
key path against a PRISTINE cfg instance at training start instead.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any


def merge_inherited_overrides(inherited: list[str], explicit: list[str]) -> list[str]:
    """Replace inherited assignments with explicit ones before preset resolution.

    Native preset selectors reject conflicting values instead of applying
    Hydra's scalar last-wins rule. Remove shadowed defaults between sources,
    preserving duplicates within a source for the native parser to validate.
    Argparse flags are left alone; their own parser handles precedence.
    """
    explicit_keys = {
        token.partition("=")[0] for token in explicit if "=" in token and not token.startswith("--")
    }
    return [token for token in inherited if token.partition("=")[0] not in explicit_keys] + explicit


def env_override_key_problems(cfg: Any, env_hydra_args: Sequence[str]) -> list[str]:
    """The invalid ``env.*`` key paths among *env_hydra_args*.

    Each dotted path is walked on *cfg* (a pristine, preset-resolved task
    cfg): every segment must exist as a declared attribute (or dict key)
    of its parent. Non-``env.`` tokens (agent args, preset selectors, the
    whole-``env`` group) are ignored. On a ``ProgramEnvCfg`` a write into a
    structural field (the robot the artifact is built for) is refused: the
    whole-field write always, and a nested path unless the field is itself a
    cfg whose own fields — actuator gains, the active arms — stay launch
    knobs.
    """
    from dextrah.envs.program_env_cfg import ProgramEnvCfg

    structural: frozenset[str] = frozenset()
    if isinstance(cfg, ProgramEnvCfg):
        structural = cfg.structural_fields()
    problems = []
    for token in env_hydra_args:
        key, sep, _value = token.partition("=")
        if not sep:
            continue
        key = key.lstrip("+~-")
        if not key.startswith("env."):
            continue
        parts = key.split(".")[1:]
        if parts[0] in structural:
            # A cfg-typed structural field (robot_cfg, profile_cfg) keeps its
            # own declared fields as launch knobs. A data member — the program
            # name — is one value, so a path into it is refused like the
            # whole-field write.
            is_cfg = dataclasses.is_dataclass(getattr(cfg, parts[0]))
            if len(parts) == 1 or not is_cfg:
                if is_cfg:
                    remedy = "its own fields stay overridable"
                else:
                    remedy = "it has no fields of its own to override"
                problems.append(
                    f"{key}: {parts[0]} is structural — the trained artifact is "
                    f"built from the registered task's robot; replace it in the "
                    f"task cfg, not at launch ({remedy})"
                )
                continue
        obj: Any = cfg
        trail = "env"
        for part in parts:
            if isinstance(obj, dict):
                if part not in obj:
                    problems.append(f"{key}: {trail} has no key {part!r}")
                    break
                obj = obj[part]
            else:
                if not hasattr(obj, part):
                    problems.append(f"{key}: {type(obj).__name__} declares no field {part!r}")
                    break
                obj = getattr(obj, part)
            trail += f".{part}"
    return problems


def validate_env_override_keys(
    task: str, cfg_entry_point: str, env_hydra_args: Sequence[str]
) -> None:
    """Raise if any ``env.*`` override names a field the task cfg does
    not declare. Runs before training starts — the point where a
    silently-ignored override would otherwise cost the full run. It
    constructs the task's env cfg, which may read an asset tree, so the
    run's trees are bound before it is called.

    ``cfg_entry_point`` must name the registration kwarg holding the ENV
    cfg class — env.* overrides always target the env cfg, never a
    per-mode agent entry point (those are yaml-path strings; a wrong key
    fails loud here instead of validating against the wrong cfg)."""
    import gymnasium as gym

    from dextrah.compat.isaaclab_presets import resolve_active_presets
    from dextrah.deployment.artifacts import is_env_hydra_arg, split_env_hydra_args

    if not any(t.lstrip("+~-").startswith("env.") for t in env_hydra_args):
        return
    entry = gym.spec(task).kwargs[cfg_entry_point]
    if not callable(entry):
        raise TypeError(
            f"validate_env_override_keys: {cfg_entry_point!r} on task "
            f"{task!r} resolves to {entry!r}, not an env cfg class — pass "
            f"the env cfg registration kwarg ('env_cfg_entry_point'), not "
            f"an agent entry point"
        )
    env_tokens = [token for token in env_hydra_args if is_env_hydra_arg(token)]
    selected, overrides = split_env_hydra_args(env_tokens)
    pristine = entry()
    # Resolve the same active preset tree that Isaac Lab's register_task uses
    # before it applies scalar overrides. Its explicit keys include "env.".
    explicit: dict[str, str] = {}
    for token in overrides:
        key, _, value = token.partition("=")
        key = key.lstrip("+~-")
        if key.startswith("env."):
            explicit[key] = value
    cfgs = {"env": pristine}
    resolve_active_presets(cfgs, selected, explicit, strict_explicit=False)
    pristine = cfgs["env"]
    problems = env_override_key_problems(pristine, env_hydra_args)
    if problems:
        raise ValueError(
            "unknown env override key(s) — Isaac Lab's hydra path would "
            "setattr them silently (they would look honored in the "
            "dumped config and only fail at deploy replay):\n  " + "\n  ".join(problems)
        )
