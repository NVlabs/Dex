"""Resolve deployment artifacts (checkpoint, deployment plan, env args, configs).

Resolves a dex-rl run from its layout (training logs, wandb_downloads cache,
live wandb). Every resolver returns a ``ResolvedArtifacts`` dataclass — one
explicit schema, with ``None`` where a run genuinely lacks an artifact. A run
without a dex-rl run config (``dex_rl_exp.yaml``) is no deployable run: the
local layouts do not match it and live wandb resolution refuses it.

Camera enablement is intentionally absent from the resolved artifacts. The
deployment ``cameras`` configuration is its source of truth.

Public entry points:

    resolve_from_local_dir(run_dir)
    resolve_from_cache(wandb_run)
    resolve_from_wandb(wandb_run)
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from dextrah.deployment.checkpoint_metadata import sidecar_adr_increments, sidecar_path
from dextrah.deployment.manifest import (
    DEPLOYMENT_MANIFEST_FILE,
    DeploymentManifest,
)
from dextrah.deployment.yaml_utils import load_yaml_config

if TYPE_CHECKING:
    from dextrah.training.wandb_utils import WandbApiHandler


# The program path's name-form deployment plan, exported by train.py and
# uploaded to the run. Consumers look it up by this exact name.
DEPLOYMENT_PLAN_FILE = "deployment_plan.json"


def bind_checkpoint_trees(
    task: str,
    agent_cfg: Mapping[str, object],
    checkpoint: str | None,
    *,
    robot: bool,
) -> None:
    """Check the run's complete pin set, then bind only this consumer's trees.

    The task must already be registered. Replay and simulator processes read task
    trees; robot processes read only robot-marked task trees. Agent-only trees and
    input lineage never cause a fetch. Without a checkpoint, only a task declaring
    no trees can be built.

    Args:
        task: Registered task being reconstructed.
        agent_cfg: Recorded policy configuration, including its tree declarations.
        checkpoint: Local checkpoint, or None for a standalone tool with no run.
        robot: Whether this process reads only the task's robot-marked trees.

    Raises:
        AssetPinError: A declared pin is missing or a pin is undeclared.
        AssetTreeMismatchError: A selected tree does not match its checkpoint pin.
    """
    from dextrah.assets.trees import (
        agent_trees,
        bind_trees,
        check_declared,
        checkpoint_assets,
        task_trees,
    )

    declared = task_trees(task)
    recorded = checkpoint_assets(checkpoint) if checkpoint is not None else None
    pins = recorded.pins if recorded is not None else {}
    source = checkpoint if checkpoint is not None else "standalone process without a checkpoint"
    check_declared(
        set(declared) | set(agent_trees(agent_cfg)),
        pins,
        what=f"{source} asset_pins",
        missing_hint="supply a checkpoint that pins these trees; retrain, or replay on a "
        "checkout of its training commit",
    )
    selected = {tree: pins[tree] for tree, use in declared.items() if not robot or use.robot}
    bind_trees(selected, pinned_by=source)


def bind_deployment_trees(
    task: str | None,
    checkpoint: str | None,
    policy_config: str | None,
    *,
    robot: bool,
) -> None:
    """Register a deploy task and bind from its checkpoint and recorded policy config.

    Both paths are required together, including mock runs: a mock policy still
    constructs the trained task's assets. A standalone tool can omit both only
    while its task declares no trees.
    """
    from dextrah.envs import register_task

    if (checkpoint is None) != (policy_config is None):
        raise ValueError("asset binding requires both --checkpoint and --policy_config")
    agent_cfg = load_yaml_config(policy_config) if policy_config is not None else {}
    if policy_config is not None:
        recorded_task = agent_cfg["task"]
        if not isinstance(recorded_task, str) or not recorded_task:
            raise ValueError(f"{policy_config}: task must be a nonempty registered task name")
        if task is not None and task != recorded_task:
            raise ValueError(f"task {task!r} differs from {policy_config}'s task {recorded_task!r}")
        task = recorded_task
    if task is None:
        from dextrah.assets.trees import bind_trees

        bind_trees({}, pinned_by="standalone process without a checkpoint")
        return
    register_task(task)
    bind_checkpoint_trees(task, agent_cfg, checkpoint, robot=robot)


@dataclass
class ResolvedArtifacts:
    """A run's deployment artifacts — one explicit schema per resolver.

    Attributes:
        mode: the dex-rl ``algorithm`` the run trained (ppo / dagger / ...).
        checkpoint: path to the .pth.
        checkpoint_metadata: path to the CheckpointMetadata sidecar paired
            with the checkpoint (<ckpt>_meta.pkl), or None when an older
            run did not publish one. Deployment rejects missing metadata
            rather than guessing dynamic graph state.
        deployment_plan: path to the program path's deployment_plan.json,
            or None on a pre-plan run (the launcher refuses it).
        deployment_manifest: path to deployment_manifest.yaml (the run's
            training clock), or None when the run predates it; both
            launchers refuse such a run.
        env_hydra_args: list of "env.x=y" strings.
        env_hydra_args_path: the run's env_hydra_args.txt, or None when the
            run carries none. A program run without one is refused
            (``program_run``).
        task: gymnasium task ID.
        agent_cfg_path: the run's dex_rl_exp.yaml (the policy config).
        save_dir: base dir holding the artifacts.
    """

    mode: str
    checkpoint: str
    checkpoint_metadata: str | None
    deployment_plan: str | None
    env_hydra_args: list[str]
    task: str
    agent_cfg_path: str
    save_dir: str
    deployment_manifest: str | None = None
    env_hydra_args_path: str | None = None


def program_run(resolved: ResolvedArtifacts) -> ResolvedArtifacts:
    """Require everything a program run (one carrying a deployment plan) deploys from.

    The program path has no fallbacks: the checkpoint, its sidecar, the deployment
    manifest, ``env_hydra_args.txt`` (the run's env, which the sim and the robot rebuild)
    and ``dex_rl_exp.yaml`` must each be on disk.

    Raises:
        ValueError: naming every artifact the run lacks.
    """
    required = (
        ("checkpoint", resolved.checkpoint, resolved.checkpoint),
        ("checkpoint sidecar", resolved.checkpoint_metadata, sidecar_path(resolved.checkpoint)),
        (DEPLOYMENT_MANIFEST_FILE, resolved.deployment_manifest, DEPLOYMENT_MANIFEST_FILE),
        (ENV_HYDRA_ARGS_FILE, resolved.env_hydra_args_path, ENV_HYDRA_ARGS_FILE),
        ("dex_rl_exp.yaml", resolved.agent_cfg_path, "dex_rl_exp.yaml"),
    )
    missing = [
        f"{name} ({path or expected})"
        for name, path, expected in required
        if not path or not os.path.isfile(path)
    ]
    if missing:
        raise ValueError(
            f"[launch] the program run in {resolved.save_dir} (it carries "
            f"{DEPLOYMENT_PLAN_FILE}) lacks: {', '.join(missing)}. There is no fallback; fix "
            f"the cache or re-upload the artifact."
        )
    return resolved


def recorded_training_seed(resolved: ResolvedArtifacts) -> int:
    """Read the effective training seed from the resolved policy artifact.

    dex-rl applies its saved env block and CLI env overrides after the top-level
    seed. Preserve that order; unresolved values require a deployment seed.
    """
    agent_cfg = load_yaml_config(resolved.agent_cfg_path)
    seed = agent_cfg.get("seed")
    field = "seed"
    env_block = agent_cfg.get("env")
    if env_block is not None:
        if not isinstance(env_block, dict):
            raise ValueError(f"dex-rl env block in {resolved.agent_cfg_path} must be a mapping.")
        if "seed" in env_block:
            seed = env_block["seed"]
            field = "env.seed"
    seed_tokens = [
        token.lstrip("+")
        for token in resolved.env_hydra_args
        if token.lstrip("+").partition("=")[0] == "env.seed"
    ]
    if seed_tokens:
        from omegaconf import OmegaConf

        seed = OmegaConf.from_dotlist(seed_tokens)["env"]["seed"]
        field = "env.seed (env_hydra_args)"
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(
            f"Recorded training seed {field}={seed!r} in {resolved.agent_cfg_path} "
            "must be a resolved nonnegative integer; pass --seed explicitly "
            "when the run lacks an effective seed."
        )
    return seed


def is_distillation_run(resolved: ResolvedArtifacts) -> bool:
    """Whether the run trained a student (dex-rl's ``dagger`` algorithm)."""
    return resolved.mode == "dagger"


def student_replay_adr_level(resolved: ResolvedArtifacts, requested: int | None) -> int | None:
    """The ADR level a replay of a student run holds its curriculum at; ``None`` for any other run.

    A student trains pinned at its teacher's level with advancement off, a cfg write its
    ``env_hydra_args.txt`` does not record; its checkpoints' sidecars record that level. A
    replaying host pins it with ``replay_adr_pin`` and checks the built env with
    ``check_replay_adr_pin`` (``dextrah.training.teacher_adr``). The reader lives here, apart
    from those, because it decides by the run's artifacts (``is_distillation_run``), which the
    training module does not import.

    Args:
        resolved: the served run's artifacts.
        requested: the host's explicit level override, or ``None`` for the checkpoint
            sidecar's.

    Raises:
        FileNotFoundError, ValueError: a student without ``requested`` whose checkpoint has no
            sidecar, or one without an integral ``adr_level`` (``sidecar_adr_increments``).
    """
    if not is_distillation_run(resolved):
        return None
    if requested is not None:
        return requested
    return sidecar_adr_increments(
        sidecar_path(resolved.checkpoint),
        "a replayed distillation student holds the ADR level its checkpoint trained at",
    )


_ENV_PRESET_SELECTORS = {"physics", "presets", "renderer"}


def is_env_hydra_arg(token: str) -> bool:
    """Return whether a Hydra token affects the environment configuration."""
    key, separator, _value = token.partition("=")
    if not separator:
        return False
    if key.startswith("+") and key.lstrip("+") in _ENV_PRESET_SELECTORS:
        return False
    key = key.lstrip("-+")
    return key == "env" or key.startswith("env.") or key in _ENV_PRESET_SELECTORS


def split_env_hydra_args(tokens: list[str]) -> tuple[list[str], list[str]]:
    """Split saved environment arguments into preset names and env overrides.

    Args:
        tokens: Saved environment Hydra arguments.

    Returns:
        Selected preset names and ``env.*`` scalar overrides, in CLI order.

    Raises:
        ValueError: If a token does not affect the environment configuration.
    """
    selected_presets: list[str] = []
    env_overrides: list[str] = []
    invalid: list[str] = []
    for token in tokens:
        key, separator, value = token.partition("=")
        normalized_key = key.lstrip("-+")
        if not separator or not is_env_hydra_arg(token):
            invalid.append(token)
        elif normalized_key in _ENV_PRESET_SELECTORS:
            selected_presets.extend(name.strip() for name in value.split(",") if name.strip())
        else:
            env_overrides.append(token)
    if invalid:
        raise ValueError(f"env_hydra_args contain non-environment tokens: {invalid}.")
    return selected_presets, env_overrides


# The merged env overrides every training run publishes. Deployment and the
# next distillation stage read it back from the run under this exact name, so
# it is a constant rather than something a run can choose.
ENV_HYDRA_ARGS_FILE = "env_hydra_args.txt"


# ── dex_rl: shared helpers ────────────────────────────────────────────


def _read_hydra_args(path: str) -> list[str]:
    """Read env_hydra_args.txt at path. Returns [] if missing."""
    if not os.path.isfile(path):
        return []
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def _make_dex_rl_resolved(
    cfg_path: str,
    checkpoint: str,
    deployment_plan: str | None,
    env_hydra_args_path: str | None,
    save_dir: str,
    manifest_path: str | None = None,
) -> ResolvedArtifacts:
    """Build the resolved dict for a dex_rl run from its dex_rl_exp.yaml.

    The dex_rl ``algorithm`` (ppo/dagger) is exposed under ``mode``.

    Older dex-rl runs may lack checkpoint metadata because its
    CheckpointManager had no per-save hook. The resolver reports the paired
    sidecar when present; the launcher rejects its absence rather than
    guessing dynamic graph state.
    """
    exp_cfg = load_yaml_config(cfg_path)
    algorithm = exp_cfg.get("algorithm")
    task = exp_cfg.get("task")
    if not isinstance(algorithm, str) or not algorithm:
        raise ValueError(f"dex_rl config {cfg_path} lacks a valid algorithm.")
    if not isinstance(task, str) or not task:
        raise ValueError(f"dex_rl config {cfg_path} lacks a valid task.")
    if manifest_path is not None:
        manifest = DeploymentManifest.load(manifest_path)
        referenced_config = manifest.resolve_policy_config(save_dir)
        if os.path.abspath(referenced_config) != os.path.abspath(cfg_path):
            raise ValueError(
                f"Deployment manifest references {referenced_config}, but the "
                f"resolved dex_rl config is {cfg_path}."
            )
    metadata_path = sidecar_path(checkpoint)
    checkpoint_metadata = metadata_path if os.path.isfile(metadata_path) else None
    return ResolvedArtifacts(
        mode=algorithm,
        checkpoint=checkpoint,
        checkpoint_metadata=checkpoint_metadata,
        deployment_plan=deployment_plan,
        deployment_manifest=manifest_path,
        env_hydra_args=_read_hydra_args(env_hydra_args_path) if env_hydra_args_path else [],
        env_hydra_args_path=env_hydra_args_path,
        task=task,
        agent_cfg_path=cfg_path,
        save_dir=save_dir,
    )


# ── dex_rl: local layouts (one resolver per known layout) ─────────────


def _select_dex_rl_checkpoint(filenames: list[str], source: str) -> str | None:
    """Select one deployable checkpoint or reject an ambiguous directory."""
    latest = sorted(name for name in filenames if name.startswith("latest_"))
    if len(latest) == 1:
        return latest[0]
    if len(latest) > 1:
        raise ValueError(f"Multiple latest dex-rl checkpoints in {source}: {latest}.")

    periodic = sorted(name for name in filenames if name.startswith("last_"))
    if len(periodic) == 1:
        return periodic[0]
    if periodic:
        ranked: list[tuple[int, str]] = []
        for name in periodic:
            match = re.search(r"_ep_(\d+)(?:_|\.pth$)", name)
            if match is None:
                raise ValueError(
                    f"Cannot rank dex-rl periodic checkpoints in {source}; "
                    f"filename lacks _ep_N: {name!r}."
                )
            ranked.append((int(match.group(1)), name))
        newest_update = max(update for update, _ in ranked)
        newest = [name for update, name in ranked if update == newest_update]
        if len(newest) != 1:
            raise ValueError(
                f"Multiple dex-rl checkpoints at update {newest_update} in {source}: {newest}."
            )
        return newest[0]

    best = sorted(name for name in filenames if name.startswith("best_"))
    if len(best) == 1 and not best[0].startswith("best_adr"):
        return best[0]
    if best:
        raise ValueError(
            f"Ambiguous dex-rl best checkpoints in {source}: {best}. "
            "Deploy a latest checkpoint or select an ADR bucket explicitly."
        )
    if filenames:
        raise ValueError(
            f"No recognized dex-rl checkpoint in {source}; found {sorted(filenames)}. "
            "Expected latest_*, last_*_ep_N_*, or one unbucketed best_* file."
        )
    return None


def _resolve_dex_rl_train_logs(run_dir: str) -> ResolvedArtifacts | None:
    """Resolve dex_rl artifacts from a training-logs directory.

    Layout (created by ``scripts/rl/train.py``):
        <run_dir>/configs/dex_rl_exp.yaml
        <run_dir>/nn/latest_*.pth (preferred)
        <run_dir>/nn/last_*.pth   (numeric update fallback)
        <run_dir>/nn/best_*.pth   (unambiguous fallback)
        <run_dir>/deployment_plan.json
        <run_dir>/env_hydra_args.txt
    """
    cfg_path = os.path.join(run_dir, "configs", "dex_rl_exp.yaml")
    nn_dir = os.path.join(run_dir, "nn")
    if not (os.path.isfile(cfg_path) and os.path.isdir(nn_dir)):
        return None

    pths = [f for f in os.listdir(nn_dir) if f.endswith(".pth")]
    chosen = _select_dex_rl_checkpoint(pths, nn_dir)
    if chosen is None:
        return None
    checkpoint = os.path.join(nn_dir, chosen)

    plan_path = os.path.join(run_dir, DEPLOYMENT_PLAN_FILE)
    deployment_plan = plan_path if os.path.isfile(plan_path) else None

    args_path = os.path.join(run_dir, ENV_HYDRA_ARGS_FILE)
    env_hydra_args_path = args_path if os.path.isfile(args_path) else None
    manifest_candidate = os.path.join(run_dir, DEPLOYMENT_MANIFEST_FILE)
    manifest_path = manifest_candidate if os.path.isfile(manifest_candidate) else None

    print(f"[artifacts] Using dex_rl training logs from {run_dir}")
    return _make_dex_rl_resolved(
        cfg_path,
        checkpoint,
        deployment_plan,
        env_hydra_args_path,
        run_dir,
        manifest_path,
    )


def _resolve_dex_rl_wandb_cache(run_dir: str) -> ResolvedArtifacts | None:
    """Resolve dex_rl artifacts from a wandb_downloads cache directory.

    Layout (created by ``WandbApiHandler`` downloading dex_rl's
    ``wandb.save()``-uploaded files; the ``files/`` prefix comes from wandb):
        <run_dir>/files/dex_rl_exp.yaml
        <run_dir>/files/latest_<experiment_name>.pth
        <run_dir>/files/deployment_plan.json
        <run_dir>/files/env_hydra_args.txt
    """
    files_dir = os.path.join(run_dir, "files")
    cfg_path = os.path.join(files_dir, "dex_rl_exp.yaml")
    if not os.path.isfile(cfg_path):
        return None

    pths = [f for f in os.listdir(files_dir) if f.endswith(".pth")]
    chosen = _select_dex_rl_checkpoint(pths, files_dir)
    if chosen is None:
        return None
    checkpoint = os.path.join(files_dir, chosen)

    plan_path = os.path.join(files_dir, DEPLOYMENT_PLAN_FILE)
    deployment_plan = plan_path if os.path.isfile(plan_path) else None

    args_path = os.path.join(files_dir, ENV_HYDRA_ARGS_FILE)
    env_hydra_args_path = args_path if os.path.isfile(args_path) else None
    manifest_candidate = os.path.join(files_dir, DEPLOYMENT_MANIFEST_FILE)
    manifest_path = manifest_candidate if os.path.isfile(manifest_candidate) else None

    print(f"[artifacts] Using dex_rl wandb cache from {run_dir}")
    return _make_dex_rl_resolved(
        cfg_path,
        checkpoint,
        deployment_plan,
        env_hydra_args_path,
        files_dir,
        manifest_path,
    )


# ── dex_rl: live wandb ────────────────────────────────────────────────


def _find_dex_rl_cfg_wandb(handler: WandbApiHandler) -> Any | None:
    """Return wandb file object for dex_rl_exp.yaml, or None.

    dex_rl uploads it as ``configs/dex_rl_exp.yaml``; we match by basename.
    """
    for f in handler.run.files():
        if os.path.basename(f.name) == "dex_rl_exp.yaml":
            return f
    return None


def _download_wandb_file_by_basename(handler: WandbApiHandler, basename: str) -> str | None:
    """Download a file from a wandb run by basename. Returns local path or None."""
    matches = [f for f in handler.run.files() if os.path.basename(f.name) == basename]
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError(f"Ambiguous wandb artifact {basename!r}: {[f.name for f in matches]}")
    f = matches[0]
    f.download(root=handler.save_dir, replace=True)
    return os.path.join(handler.save_dir, f.name)


def _resolve_dex_rl_wandb(handler: WandbApiHandler, dex_rl_cfg_file: Any) -> ResolvedArtifacts:
    """Resolve dex_rl artifacts from a live wandb run.

    Downloads ``dex_rl_exp.yaml``, the ``latest_*`` checkpoint, the
    deployment plan, and env hydra args. All matched by basename (dex_rl
    uploads under ``configs/`` and ``nn/``).
    """
    dex_rl_cfg_file.download(root=handler.save_dir, replace=True)
    cfg_path = os.path.join(handler.save_dir, dex_rl_cfg_file.name)
    exp_cfg = load_yaml_config(cfg_path)

    # dex_rl WandbLogger.save_checkpoint uploads as 'nn/latest_{experiment_name}.pth'
    target = f"latest_{exp_cfg.get('experiment_name', '')}.pth"
    checkpoint = _download_wandb_file_by_basename(handler, target)
    if checkpoint is None:
        raise ValueError(f"No dex_rl checkpoint '{target}' found in run files.")
    metadata_target = f"{os.path.splitext(target)[0]}_meta.pkl"
    _download_wandb_file_by_basename(handler, metadata_target)

    deployment_plan = _download_wandb_file_by_basename(handler, DEPLOYMENT_PLAN_FILE)

    args_path = _download_wandb_file_by_basename(handler, ENV_HYDRA_ARGS_FILE)
    manifest_path = _download_wandb_file_by_basename(handler, DEPLOYMENT_MANIFEST_FILE)

    print("[artifacts] Resolved dex_rl artifacts from wandb")
    return _make_dex_rl_resolved(
        cfg_path,
        checkpoint,
        deployment_plan,
        args_path,
        handler.save_dir,
        manifest_path,
    )


def control_timing_from_manifest(manifest_fields: dict[str, Any]) -> tuple[float, int]:
    """Training clock from the run's deployment manifest: (physics_dt, env_decimation).

    Every deploy rate derives from these two numbers — SHM tick rate is
    ``1/physics_dt``, the control clock is ``1/(env_decimation * physics_dt)``.
    They are correctness parameters (a wrong value silently changes robot
    dynamics), so a manifest that lacks them raises.
    """
    try:
        manifest = DeploymentManifest(**manifest_fields)
    except TypeError as error:
        raise ValueError(
            "control_timing_from_manifest: invalid dex-rl deployment manifest."
        ) from error
    return manifest.physics_dt, manifest.env_decimation


# ── Public dispatchers ────────────────────────────────────────────────


def resolve_from_local_dir(run_dir: str) -> ResolvedArtifacts | None:
    """Resolve artifacts from a local directory.

    Tries each known dex-rl layout in order. Each resolver expects one
    canonical layout and returns None if the directory doesn't match.
    """
    if not os.path.isdir(run_dir):
        return None
    return _resolve_dex_rl_train_logs(run_dir) or _resolve_dex_rl_wandb_cache(run_dir)


def resolve_from_cache(wandb_run: str) -> ResolvedArtifacts | None:
    """Resolve from a local wandb_downloads cache (matches the wandb run name)."""
    if ":" in wandb_run:
        run_ref = wandb_run.split(":", 1)[1]
    else:
        run_ref = wandb_run
    run_name = run_ref.rsplit("/", 1)[-1]
    return resolve_from_local_dir(os.path.join("wandb_downloads", run_name))


def resolve_from_wandb(wandb_run: str) -> ResolvedArtifacts:
    """Resolve a dex-rl run's artifacts from wandb.

    Raises:
        ValueError: the run carries no dex-rl run config (``dex_rl_exp.yaml``).
    """
    from dextrah.training.wandb_utils import WandbApiHandler

    handler = WandbApiHandler(wandb_run)
    dex_rl_cfg_file = _find_dex_rl_cfg_wandb(handler)
    if dex_rl_cfg_file is None:
        raise ValueError(
            f"wandb run {wandb_run!r} carries no dex-rl run config (dex_rl_exp.yaml): "
            "only dex-rl runs deploy."
        )
    return _resolve_dex_rl_wandb(handler, dex_rl_cfg_file)
