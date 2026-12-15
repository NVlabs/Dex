"""dex_rl-side deployment artifacts of the program env.

``scripts/rl/train.py`` delegates its per-save checkpoint sidecar, its
rank-0 deployment-topology export and its ``--resume`` ADR restore here, so
the dex_rl <-> env contract points are unit-testable without a simulator
(fake envs carrying a built Program — see ``tests/test_dex_rl_artifacts.py``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from dextrah.deployment.artifacts import (
    DEPLOYMENT_PLAN_FILE,
    ENV_HYDRA_ARGS_FILE,
    is_env_hydra_arg,
)
from dextrah.deployment.checkpoint_metadata import (
    CheckpointMetadata,
    adr_increment_count,
    load_alongside,
    sidecar_path,
)
from dextrah.envs.dex_program_env import DexProgramEnv
from dextrah.envs.program_env_cfg import ProgramEnvCfg
from dextrah.program.obs_layout import (
    ObservationCatalog,
    ObservationRecord,
    check_observation_contract,
    observation_catalog,
    observation_contract_digest,
    validate_observation_catalog,
)

if TYPE_CHECKING:
    import gymnasium as gym
    from dex_rl.config import TrainingRunConfig
    from dex_tensors.engine import Program


def _env_hydra_value(value: object) -> str:
    """Serialize one env value without losing strings or infinite thresholds."""
    if isinstance(value, float) and math.isinf(value):
        # Both Isaac Lab's literal parser and OmegaConf's dotlist parser accept
        # this numeric overflow literal. JSON's Infinity is a string to them.
        return "1.0e999" if value > 0 else "-1.0e999"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_env_hydra_value(item) for item in value) + "]"
    if isinstance(value, dict):
        return (
            "{"
            + ", ".join(
                f"{json.dumps(key)}: {_env_hydra_value(item)}" for key, item in value.items()
            )
            + "}"
        )
    return json.dumps(value, allow_nan=False)


def deployment_env_hydra_args(exp: TrainingRunConfig, cli_args: list[str]) -> list[str]:
    """Record effective experiment/resume settings, with explicit CLI values last.

    The early CLI-only capture does not include a YAML experiment's env block
    or selectors adopted from a resumed run. Reuse dex-rl's env flattening and
    per-key merge so deployment reconstructs the same environment.
    """
    from dex_rl.utils.dex_rl_cfg import flatten_env_block, merge_task_overrides

    env_args = [
        f"env.{path}={_env_hydra_value(value)}"
        for path, value in flatten_env_block(exp.env).items()
    ]
    return merge_task_overrides(
        [token for token in exp.task_overrides if is_env_hydra_arg(token)],
        env_args,
        [token for token in cli_args if is_env_hydra_arg(token)],
    )


def checkpoint_metadata_for_env(unwrapped: gym.Env, task: str) -> CheckpointMetadata:
    """The per-checkpoint sidecar payload for a dex_rl save.

    Snapshots via ``from_program`` (ADR position, the plan's
    frozen-port values, and the plan digest) and records the completed structural
    observation contract.

    Args:
        unwrapped: the unwrapped training env.
        task: task id stamped into the sidecar.

    Raises:
        TypeError: the env is not a ``DexProgramEnv``.
    """
    if not isinstance(unwrapped, DexProgramEnv):
        raise TypeError(f"unknown env type {type(unwrapped).__name__}: expected a DexProgramEnv")
    if unwrapped.observation_contract is None:
        raise ValueError("checkpoint saving requires a completed training observation contract")
    meta = CheckpointMetadata.from_program(unwrapped.program, task=task)
    meta.obs_contract = observation_catalog(unwrapped.observation_contract)
    return meta


def check_checkpoint_obs_layouts(
    env_cfg: object,
    *,
    teacher: str | None,
    resume: str | None,
    policy: str | None,
    init_components: Sequence[str] | None = None,
    pbt_resume: bool = False,
) -> None:
    """Preflight structural metadata before construction, without claiming compatibility.

    External envs are outside the program observation contract. PBT restart pins
    carry their catalog in checkpoint extra state rather than a sidecar. All paths
    are local; the final runtime check is ``check_built_checkpoint_contracts``.
    Warm starts default to policy weights. Value statistics alone consume no
    observations, so their donor observation metadata is not read.
    """
    if not isinstance(env_cfg, ProgramEnvCfg):
        return
    for path, embedded in ((teacher, False), (resume, pbt_resume)):
        if path is not None:
            _checkpoint_observation_catalog(path, embedded=embedded)
    if policy is not None:
        from dex_rl.utils.checkpoint import validate_warm_start_components

        components = validate_warm_start_components(
            ("policy",) if init_components is None else init_components
        )
        if components != ("value_normalizer",):
            _checkpoint_observation_catalog(policy, embedded=False)


def _checkpoint_observation_catalog(path: str, *, embedded: bool) -> ObservationCatalog:
    if embedded:
        import torch

        # PBT pins use torch.save's zip format; inspecting their metadata need
        # not materialize the optimizer and model tensor storage.
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if not isinstance(state, dict) or not isinstance(state.get("extra_state"), dict):
            raise ValueError(f"checkpoint {path}: missing PBT extra_state observation contract")
        recorded = state["extra_state"].get("obs_contract")
    else:
        meta = load_alongside(path)
        recorded = None if meta is None else meta.obs_contract
    return validate_observation_catalog(recorded, source=f"checkpoint {path}")


def check_built_checkpoint_contracts(
    unwrapped: gym.Env,
    *,
    teacher: str | None,
    resume: str | None,
    policy: str | None,
    init_components: Sequence[str] | None,
    obs_groups: Mapping[str, Sequence[str]] | None = None,
    policy_role: str = "policy",
    pbt_resume: bool = False,
) -> None:
    """Check every consumed input against completed tensors before any model loads.

    Call after ``gym.make`` and before algorithm/player assembly or restore. A
    teacher consumes the build's teacher role as its policy; a resume consumes
    every role. Warm starts select policy/critic from dex-rl's component list;
    value statistics alone consume no observation role and need no donor
    observation metadata. External envs retain their own compatibility rules.
    ``obs_groups`` selects supplemental inputs; None
    uses each primary role's declared tensors. ``policy_role`` identifies the
    source role when playback uses the teacher observations as policy input.

    Raises:
        ValueError: Required metadata is absent or any consumed role differs.
    """
    if not isinstance(unwrapped, DexProgramEnv):
        return
    from dex_rl.utils.checkpoint import validate_warm_start_components

    components = validate_warm_start_components(
        ("policy",) if init_components is None else init_components
    )
    built = unwrapped.observation_contract
    if built is None:
        raise ValueError("checkpoint loading requires a completed training observation contract")
    teacher_inputs: dict[str, set[str]] = {}
    policy_inputs: dict[str, set[str]] = {}
    if teacher is not None:
        teacher_inputs = _consumed_inputs(built, "teacher", "teacher", obs_groups)
    if policy is not None:
        for component in components:
            if component == "policy":
                inputs = _consumed_inputs(built, policy_role, "obs", obs_groups)
            elif component == "critic":
                inputs = _consumed_inputs(built, "critic", "states", obs_groups)
            elif component == "value_normalizer":
                continue
            else:
                raise ValueError(f"unsupported checkpoint component {component!r}")
            for role, keys in inputs.items():
                policy_inputs.setdefault(role, set()).update(keys)
    if resume is not None:
        check_observation_contract(
            built,
            _checkpoint_observation_catalog(resume, embedded=pbt_resume),
            roles={role: role for role in built},
            source=f"checkpoint {resume}",
        )
    for path, selected in ((teacher, teacher_inputs), (policy, policy_inputs)):
        if path is None or not selected:
            continue
        recorded = _checkpoint_observation_catalog(path, embedded=False)
        roles = {role: "policy" if role == "teacher" else role for role in selected}
        _check_selected_inputs(built, recorded, selected, roles, source=f"checkpoint {path}")


def _consumed_inputs(
    built: ObservationRecord,
    primary_role: str,
    group: str,
    obs_groups: Mapping[str, Sequence[str]] | None,
) -> dict[str, set[str]]:
    if primary_role not in built:
        raise ValueError(f"consumer record missing observation role {primary_role!r}")
    primary_keys = {tensor["key"] for tensor in built[primary_role]["tensors"]}
    if obs_groups is None:
        keys = primary_keys
    else:
        if group not in obs_groups:
            raise ValueError(f"consumer config missing observation group {group!r}")
        keys = obs_groups[group]
    owners: dict[str, list[str]] = {}
    for role, contract in built.items():
        for tensor in contract["tensors"]:
            owners.setdefault(tensor["key"], []).append(role)
    selected: dict[str, set[str]] = {}
    for key in keys:
        if key in primary_keys:
            role = primary_role
        else:
            if key not in owners or len(owners[key]) != 1:
                raise ValueError(f"observation group {group!r}: no unique role for key {key!r}")
            role = owners[key][0]
        selected.setdefault(role, set()).add(key)
    if not selected:
        raise ValueError(f"observation group {group!r} consumes no observation roles")
    return selected


def _project_inputs(
    record: ObservationRecord, selected: Mapping[str, set[str]]
) -> ObservationRecord | None:
    projected: ObservationRecord = {}
    for role, keys in selected.items():
        if role not in record:
            return None
        tensors = [tensor for tensor in record[role]["tensors"] if tensor["key"] in keys]
        if len(tensors) != len(keys):
            return None
        projected[role] = {
            "emission": record[role]["emission"],
            "tensors": tensors,
        }
    return projected


def _check_selected_inputs(
    built: ObservationRecord,
    recorded: ObservationCatalog,
    selected: Mapping[str, set[str]],
    roles: Mapping[str, str],
    *,
    source: str,
) -> None:
    """Compare native named-input subsets without combining separate donor records.

    The caller validates the complete catalog first. Packed tensors remain one
    atomic input; only named tensors outside the configured groups are excluded.
    """
    saved_inputs: dict[str, set[str]] = {}
    for role, saved_role in roles.items():
        if built[role]["emission"] == "packed":
            saved_inputs[saved_role] = {saved_role}
        else:
            saved_inputs[saved_role] = selected[role]
    candidates: dict[str, ObservationRecord] = {}
    for candidate in recorded["records"].values():
        projected = _project_inputs(candidate, saved_inputs)
        if projected is not None:
            candidates[observation_contract_digest(projected)] = projected
    if not candidates:
        raise ValueError(f"{source}: no observation record contains consumed inputs {saved_inputs}")
    built_inputs = _project_inputs(built, selected)
    if built_inputs is None:
        raise ValueError(f"built observation contract lacks consumed inputs {selected}")
    check_observation_contract(
        built_inputs,
        ObservationCatalog(version=recorded["version"], records=candidates),
        roles=roles,
        source=source,
    )


def export_program_deployment_plan(program: Program, task: str, run_dir: str) -> str | None:
    """Validate and write the program's deployment plan into an existing run directory.

    Returns:
        The written path, or None for a task explicitly marked NO_DEPLOY.

    Raises:
        ValueError: The program's deployment declaration is missing or invalid.
    """
    payload = _deployment_plan_bytes(program, task)
    if payload is None:
        return None
    path = Path(run_dir) / DEPLOYMENT_PLAN_FILE
    path.write_bytes(payload)
    print(f"[deploy] Saved: {path}")
    return str(path)


def _deployment_plan_bytes(program: Program, task: str) -> bytes | None:
    """Validate and serialize the declared plan, retaining NO_DEPLOY's explicit skip."""
    from dextrah.program.deploy import (
        declared_plan,
        export_deployment_plan,
        validate_deployment,
    )

    plan_decl = declared_plan(program, task)
    if plan_decl is None:
        print(f"[deploy] task {task} is marked NO_DEPLOY — skipping the deployment-plan export")
        return None
    g = program.graph
    regions = validate_deployment(g, plan_decl)
    # export_deployment_plan validates every declared frozen port
    # resolvable — the training-start fail-fast
    plan = export_deployment_plan(g, program, plan_decl, regions)
    return json.dumps(plan, indent=1).encode("utf-8")


def deployment_files(
    unwrapped: gym.Env,
    *,
    task: str,
    env_hydra_args: Sequence[str],
) -> dict[str, bytes]:
    """Build placement-independent deployment files in their native wire formats.

    Args:
        unwrapped: Training env with its built program and finalized cfg.
        task: Task id used to validate the deployment declaration.
        env_hydra_args: Effective arguments from ``deployment_env_hydra_args``;
            includes experiment env settings, resumed selectors and CLI precedence.

    Returns:
        Run-relative filenames and bytes. NO_DEPLOY omits only the plan file.

    Raises:
        TypeError: The env cfg is not a ProgramEnvCfg.
        ValueError: The deployment declaration or manifest is invalid.
    """
    from dextrah.deployment.manifest import (
        DEPLOYMENT_MANIFEST_FILE,
        DEPLOYMENT_MANIFEST_VERSION,
        DeploymentManifest,
    )

    if not isinstance(unwrapped.cfg, ProgramEnvCfg):
        raise TypeError(
            f"unknown env type {type(unwrapped).__name__}: expected a "
            "program env (cfg is a ProgramEnvCfg)"
        )
    files = {}
    plan = _deployment_plan_bytes(unwrapped.program, task)
    if plan is not None:
        files[DEPLOYMENT_PLAN_FILE] = plan
    files[ENV_HYDRA_ARGS_FILE] = "".join(arg + "\n" for arg in env_hydra_args).encode("utf-8")
    manifest = DeploymentManifest(
        version=DEPLOYMENT_MANIFEST_VERSION,
        framework="dex_rl",
        policy_config="configs/dex_rl_exp.yaml",
        physics_dt=unwrapped.cfg.sim_dt,
        env_decimation=unwrapped.cfg.decimation,
    )
    files[DEPLOYMENT_MANIFEST_FILE] = manifest.to_bytes()
    return files


def restore_adr_state_from_checkpoint(
    unwrapped: gym.Env,
    checkpoint_path: str,
    *,
    allow_missing_adr_state: bool = False,
) -> int | None:
    """Seed the env's ADR curriculum from the resumed checkpoint's sidecar.

    dex-rl's ``--resume`` restores the learner (weights, optimizer, update
    counter, LR schedule) and knows nothing about the env, so without this a
    retried run restarts the curriculum at ``starting_adr_increments`` while
    the policy resumes trained — and finishes its budget below max ADR with no
    error. The level travels in the ``_meta.pkl`` sidecar every dextrah
    dex_rl checkpoint writes.

    Args:
        unwrapped: The live env (``env.unwrapped``).
        checkpoint_path: Local path of the checkpoint being resumed.
        allow_missing_adr_state: The run's ``--allow_missing_adr_state``
            opt-in, forwarded to a program env when the sidecar records no
            level: without it an ADR task refuses to resume with a restarted
            curriculum.

    Returns:
        The restored ADR increment, or ``None`` when the sidecar records no
        level (the checkpoint was saved by a run without ADR).

    Raises:
        TypeError: the env is not a ``DexProgramEnv``.
        FileNotFoundError: If the checkpoint has no metadata sidecar — the
            curriculum position of the resumed run is then unknown.
        ValueError: The sidecar's level is not an increment count (non-finite
            or non-integral), or a program env refuses it — none recorded on an
            ADR task without the opt-in, above the task's maximum, or nonzero
            on a task without ADR (``DexProgramEnv.validate_adr_state``).
    """
    if not isinstance(unwrapped, DexProgramEnv):
        raise TypeError(f"unknown env type {type(unwrapped).__name__}: expected a DexProgramEnv")
    metadata = load_alongside(checkpoint_path)
    if metadata is None:
        raise FileNotFoundError(
            f"no checkpoint-metadata sidecar beside {checkpoint_path} (expected "
            f"{sidecar_path(checkpoint_path)}) — the resumed run's ADR curriculum "
            "position is unknown. Every dextrah dex_rl checkpoint writes one; resume "
            "from a checkpoint that has it."
        )
    if metadata.adr_level is None:
        # The env decides what a missing level means: refuse, or the opt-in.
        unwrapped.set_adr_state(None, allow_missing=allow_missing_adr_state)
        return None
    adr_increment = adr_increment_count(
        metadata.adr_level,
        sidecar_path(checkpoint_path),
        "a resumed run restarts its ADR curriculum at the checkpoint's level",
    )
    unwrapped.set_adr_state({"adr_increment": adr_increment})
    return adr_increment
