"""Train a dextrah task with dex_rl (PPO, DAgger, SAC or TD3).

Wraps the dex_rl training loop with dex's env registration
and saves deployment artifacts (deployment_plan.json, env_hydra_args.txt).

Usage:
    # PPO teacher
    python scripts/rl/train.py --algorithm ppo \
        --task Dextrah-KukaAllegro-Pose-Lift-Program \
        --num_envs 4096 --wandb

    # Vision DAgger student
    python scripts/rl/train.py --algorithm dagger \
        --task Dextrah-KukaAllegro-Pose-Lift-Distill-Program \
        --teacher_ckpt wandb:<entity>/<project>/<RUN_ID> \
        --num_envs 192 --wandb
"""

# Runtime bootstrap must precede task/config imports that can load native USD.
# ruff: noqa: E402

from __future__ import annotations

import hashlib
import importlib
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dextrah.training.simulation_runtime import SimulationRuntime

simulation_runtime = SimulationRuntime()

from dex_rl.utils.compat import patch_scipy

patch_scipy()  # noqa: E702

if TYPE_CHECKING:
    import gymnasium as gym
    from dex_rl.utils.logger import CompositeLogger

from dex_rl.utils.launch import (
    add_camera_arg,
    setup_multi_gpu_args,
    validate_train_args,
)
from isaaclab.app import add_launcher_args

from dextrah.assets.trees import parse_asset_tree_flags
from dextrah.deployment.artifacts import ENV_HYDRA_ARGS_FILE, is_env_hydra_arg  # noqa: E402
from dextrah.training.dex_rl_config_snapshot import (
    build_wandb_config_sections,
    save_config_sections,
)
from dextrah.training.stage_source import (
    env_cfg_finalizer,
    refuse_required_markers,
    train_parser,
)

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = train_parser()
add_launcher_args(parser)
add_camera_arg(parser)
args_cli, extra_args = parser.parse_known_args()
# An external task module may register the algorithm it trains with, which the
# validation below looks up; such modules register without Kit.
if args_cli.task_module:
    importlib.import_module(args_cli.task_module)
# Validate before registering the selected task in main().
validate_train_args(args_cli, extra_args, parser)

# A recipe may declare a flag or override required with the ??? marker; the
# marker arrives here verbatim. Reject before the expensive app launch.
refuse_required_markers(args_cli, extra_args)

_asset_roots = parse_asset_tree_flags(args_cli.asset_tree)

setup_multi_gpu_args(args_cli)
_is_multi_gpu = getattr(args_cli, "multi_gpu", False)

# Keep CLI provenance for explicit ADR detection and validation. The artifact
# writer combines these with the effective experiment and resumed settings.
_env_hydra_args = [arg for arg in extra_args if is_env_hydra_arg(arg)]

sys.argv = [sys.argv[0]]

# ---------------------------------------------------------------------------
# Training imports (Kit bootstrap, when needed, runs before these on re-exec)
# ---------------------------------------------------------------------------

import torch
from dex_rl.algos.dagger import DAgger  # noqa: F401
from dex_rl.algos.off_policy import OffPolicy  # noqa: F401

# Importing PPO/DAgger/OffPolicy (SAC, TD3) triggers their registration in dex_rl.algos.registry.
from dex_rl.algos.ppo import PPO  # noqa: F401
from dex_rl.algos.registry import algorithm_requires_teacher
from dex_rl.collectors import LocalCollector
from dex_rl.config import TrainingRunConfig
from dex_rl.utils.checkpoint import checkpoint_attachment_path, resolve_checkpoint
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.env import EnvInfo, TrainingEnv, final_keys_from_declarations
from dex_rl.utils.logger import with_runtime_metadata
from dex_rl.utils.training import run_sync_training
from dex_rl.utils.training_control import TrainingController

from dextrah.training.asset_inputs import (
    INIT_POLICY,
    TEACHER,
    consume_inputs,
    consumed_refs,
    rank_zero_agreement,
)
from dextrah.training.asset_pins import (
    AssetPinController,
    AssetPinState,
    record_asset_pins_in_wandb,
)

# ---------------------------------------------------------------------------
# Deployment artifacts (dex specific)
# ---------------------------------------------------------------------------


def _make_save_deployment_artifacts(
    env: gym.Env,
    exp: TrainingRunConfig,
    wandb_config_sections: dict[str, dict[str, Any]],
    recipe_yaml: str | None,
    snapshot_yaml: str | None,
    asset_pins: dict[str, str],
) -> Callable[[str, CompositeLogger], None]:
    """Build the rank-0 metadata callback for ``run_sync_training``.

    Closes over ``env`` and the provenance paths so the function passed to
    ``run_sync_training`` matches its ``(run_dir, logger)`` signature.
    Saves the exact resolved configs, the deployment plan
    (deployment_plan.json), manifest, and environment arguments, then uploads the training recipe
    if provided. The bound asset pins go to the wandb run's config for search.
    """

    def _cb(run_dir: str, logger: CompositeLogger) -> None:
        record_asset_pins_in_wandb(asset_pins)
        from dextrah.training.dex_rl_artifacts import deployment_env_hydra_args, deployment_files

        for config_path in save_config_sections(run_dir, wandb_config_sections):
            print(f"[config] Saved: {config_path}")
            logger.save_file(config_path, dest_subdir="configs")

        env_hydra_args = deployment_env_hydra_args(exp, _env_hydra_args)
        files = deployment_files(env.unwrapped, task=exp.task, env_hydra_args=env_hydra_args)
        paths = []
        for name, payload in files.items():
            path = os.path.join(run_dir, name)
            with open(path, "wb") as file:
                file.write(payload)
            count = f" ({len(env_hydra_args)} args)" if name == ENV_HYDRA_ARGS_FILE else ""
            print(f"[deploy] Saved: {path}{count}")
            paths.append(path)
        for path in paths:
            logger.save_file(path)

        # Upload the training recipe so the run can be reproduced.
        if recipe_yaml is not None:
            if os.path.isfile(recipe_yaml):
                logger.save_file(recipe_yaml)
            else:
                print(f"[WARN] --recipe_yaml={recipe_yaml} not found, skipping upload")

        # Upload the workspace snapshot if the launcher provided one.
        if snapshot_yaml is not None:
            if os.path.isfile(snapshot_yaml):
                logger.save_file(snapshot_yaml)
            else:
                print(f"[WARN] --snapshot_yaml={snapshot_yaml} not found, skipping upload")

    return _cb


def _make_checkpoint_attachment_writer(
    env: gym.Env,
    task: str,
) -> Callable[[str], dict[str, str]]:
    """Build the dex-rl checkpoint sidecar writer for the live env.

    Snapshots via ``CheckpointMetadata.from_program`` (ADR + frozen ports +
    plan digest) in ``dextrah.training.dex_rl_artifacts``.
    """
    unwrapped = env.unwrapped

    def _write(checkpoint_path: str) -> dict[str, str]:
        from dextrah.training.dex_rl_artifacts import (
            checkpoint_metadata_for_env,
        )

        metadata_path = checkpoint_attachment_path(checkpoint_path, "_meta.pkl")
        metadata = checkpoint_metadata_for_env(unwrapped, task)
        metadata.save(metadata_path)
        return {"_meta.pkl": metadata_path}

    return _write


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _mark_run_completed() -> None:
    """Tell the outer launcher that this rank's entrypoint returned normally."""
    from dextrah.training.launch import COMPLETED_FILE_ENV

    completed_file = os.environ.get(COMPLETED_FILE_ENV)
    if completed_file:
        rank = int(os.environ["RANK"]) if _is_multi_gpu else 0
        Path(f"{completed_file}.{rank}").touch()


def main(input_snapshot_dir: Path) -> None:
    import gymnasium as gym
    from isaaclab.utils import has_kit

    from dextrah.training.dex_rl_simulation import (
        prepare_training_environment,
        seed_training_run,
        training_obs_groups,
    )

    exp, env_cfg, evaluation_uses_viewport, own_run, run_assets = prepare_training_environment(
        args_cli,
        extra_args,
        _env_hydra_args,
        simulation_runtime,
        rank_offset=int(os.environ.get("RANK", "0")) if _is_multi_gpu else 0,
        asset_roots=_asset_roots,
    )
    pbt_enabled = bool(exp.pbt and exp.pbt.get("enabled", False))
    renderer_type = getattr(getattr(env_cfg, "renderer_cfg", None), "renderer_type", "auto")
    print(
        f"[INFO] Simulation runtime: kit={has_kit()}, "
        f"physics={env_cfg.sim.physics.__class__.__name__}, "
        f"renderer={renderer_type}",
        flush=True,
    )

    # ── Distributed ──────────────────────────────────────────────────────
    if _is_multi_gpu:
        dist_ctx = DistributedContext.from_env(
            device=f"cuda:{args_cli.gpu}" if args_cli.gpu is not None else None
        )
    else:
        device = env_cfg.sim.device
        if device.startswith("cuda"):
            torch.cuda.set_device(device)
        dist_ctx = DistributedContext(device=device)

    # ── Config ───────────────────────────────────────────────────────────
    exp.device = dist_ctx.device
    seed_training_run(exp)

    # ── Consumed inputs ──────────────────────────────────────────────────
    # Each checkpoint the run consumes (a teacher its algorithm consumes, the init policy) is
    # resolved once, identified by its bytes and agreed across ranks before the env exists; the
    # algorithm is assembled from a copy of the resolved exp naming those files, so it loads the
    # bytes the lineage records, while the recorded run config keeps the refs. A stage chain
    # hands its BC stage's --teacher_ckpt to every stage; a stage whose algorithm consumes no
    # teacher neither resolves nor records it.
    consumed = consume_inputs(
        consumed_refs(
            teacher_ckpt=exp.teacher_ckpt,
            init_policy_ckpt=exp.init_policy_ckpt,
            consumes_teacher=algorithm_requires_teacher(exp.algorithm),
        ),
        run_pins=run_assets.pins,
        resume=run_assets.resume,
        resolve=lambda ref: resolve_checkpoint(ref, dist_ctx=dist_ctx),
        agree=rank_zero_agreement(dist_ctx),
        snapshot_dir=input_snapshot_dir,
    )
    asset_state = AssetPinState(pins=run_assets.pins, lineage=consumed.lineage)

    # ── Environment ──────────────────────────────────────────────────────
    if exp.teacher_ckpt and TEACHER not in consumed.files:
        print(
            f"[INFO] {exp.algorithm} consumes no teacher; not pinning the curriculum "
            "to the teacher checkpoint's level"
        )

    resumed_checkpoint = (
        resolve_checkpoint(args_cli.resume, dist_ctx=dist_ctx) if args_cli.resume else None
    )
    if evaluation_uses_viewport and dist_ctx.is_rank0:
        from dextrah.training.video.observer import (
            apply_evaluation_viewport_config,
        )

        apply_evaluation_viewport_config(
            env_cfg,
            exp.evaluation.video.viewport,
            num_envs=exp.num_envs,
        )
    # Record the finalized declarative config before gym.make mutates fields
    # such as observation_space into runtime Gym objects.
    finalized_env_cfg = env_cfg_finalizer(
        consumed=consumed,
        checkpoint=resumed_checkpoint,
        env_tokens=_env_hydra_args,
        fleet_synchronised=True,
        init_components=exp.init_components,
        pbt_resume=pbt_enabled,
    )(env_cfg)
    env = gym.make(exp.task, cfg=env_cfg)
    simulation_runtime.callback(env.close)
    obs_groups = training_obs_groups(env, exp)
    from dextrah.training.dex_rl_artifacts import check_built_checkpoint_contracts

    check_built_checkpoint_contracts(
        env.unwrapped,
        teacher=consumed.files.get(TEACHER),
        resume=resumed_checkpoint,
        policy=consumed.files.get(INIT_POLICY),
        init_components=exp.init_components,
        obs_groups=obs_groups,
        pbt_resume=pbt_enabled,
    )
    exp.set_env_info(EnvInfo.from_env(env, obs_groups)).resolve_env_info()

    # Native resumes restore ADR from the sidecar on every rank. PBT's observer
    # restores embedded extra_state.env_state alongside the learner and checks
    # the run fingerprint before training; its shared pins have no sidecar.
    if args_cli.resume and not pbt_enabled:
        from dextrah.training.dex_rl_artifacts import restore_adr_state_from_checkpoint

        restored = restore_adr_state_from_checkpoint(
            env.unwrapped,
            resumed_checkpoint,
            allow_missing_adr_state=args_cli.allow_missing_adr_state,
        )
        if dist_ctx.is_rank0:
            if restored is None:
                # Also the --allow_missing_adr_state case: the env has said
                # above how its curriculum starts.
                print(
                    f"[resume] the sidecar beside {resumed_checkpoint} records no "
                    "ADR level; nothing restored"
                )
            else:
                print(
                    f"[resume] ADR curriculum restored from {resumed_checkpoint}: "
                    f"increment {restored}"
                )

    wandb_config_sections = build_wandb_config_sections(
        with_runtime_metadata(
            exp.to_dict(),
            world_size=dist_ctx.world_size,
            num_envs_per_process=exp.num_envs,
        ),
        finalized_env_cfg,
    )

    # ── Algorithm ────────────────────────────────────────────────────────
    from dex_rl.algos.registry import assemble_algorithm, assemble_buffer

    algo = assemble_algorithm(
        exp.algorithm,
        exp=consumed.algorithm_config(exp),
        dist_ctx=dist_ctx,
    )
    buffer = assemble_buffer(
        exp.algorithm,
        exp=exp,
        device=dist_ctx.device,
        decision_horizon=algo.decision_horizon,
    )
    algo.bind_buffer(buffer)

    # Assembly fills algorithm defaults; preserve the authored snapshot and
    # copy back only the sizes whose explicit null requested bind-time resolution.
    for name, resolved in (("algo_cfg", exp.algo_cfg), ("critic", exp.critic)):
        captured = wandb_config_sections["agent"][name]
        if captured is not None and "minibatch_size" in captured:
            if captured["minibatch_size"] is None:
                captured["minibatch_size"] = resolved["minibatch_size"]

    # ── Collector ────────────────────────────────────────────────────────
    from dex_rl.algos.sapg import SAPG

    collector = LocalCollector(
        TrainingEnv(
            env,
            obs_groups=obs_groups,
            clip_obs=exp.clip_observations,
            clip_actions=exp.clip_actions,
            passthrough_keys=algo.collection_passthrough_keys,
            pack_policy_obs=exp.pack_policy_obs,
            # A bootstrapped target reads the observation a truncated episode ended on, so the
            # env emits final_<key> for each key the algorithm's buffer declares.
            final_keys=final_keys_from_declarations(algo.buffer.timestep_keys),
        ),
        policy=algo.rollout_policy,
        buffer=algo.buffer,
        rollout_horizon=exp.rollout_horizon,
        num_envs=exp.num_envs,
        reward_normalizer=algo.reward_normalizer,
        seq_length=algo.decision_seq_length,
        snapshot_stride=algo.rollout_policy.decision_snapshot_stride,
        metric_env_mask=(
            algo.ladder.local_block_ids == algo.ladder.num_global_blocks - 1
            if isinstance(algo, SAPG)
            else None
        ),
        discount=algo.gamma,
    )

    training_controller: TrainingController = AssetPinController(asset_state)
    checkpoint_selection_store = None
    if pbt_enabled:
        from dextrah.training.pbt.population import make_pbt_observer

        pbt_compatibility_config = exp.to_dict()
        pbt_compatibility_config["env_hydra_args"] = list(_env_hydra_args)
        pbt_compatibility_config["distributed_world_size"] = dist_ctx.world_size
        pbt_compatibility_config["obs_contract"] = env.unwrapped.observation_contract
        snapshot_sha256 = None
        if args_cli.snapshot_yaml is not None and os.path.isfile(args_cli.snapshot_yaml):
            with open(args_cli.snapshot_yaml, "rb") as snapshot_stream:
                snapshot_sha256 = hashlib.file_digest(snapshot_stream, "sha256").hexdigest()
        pbt_compatibility_config["workspace_snapshot_sha256"] = snapshot_sha256
        training_controller = checkpoint_selection_store = make_pbt_observer(
            pbt_config=exp.pbt,
            env=env,
            algo=algo,
            collector=collector,
            dist_ctx=dist_ctx,
            experiment_name=exp.experiment_name,
            resolved_config=pbt_compatibility_config,
            asset_state=asset_state,
        )

    evaluation_observer = None
    if dist_ctx.is_rank0:
        from dextrah.training.video.observer import (
            make_evaluation_video_observer,
        )

        evaluation_observer = make_evaluation_video_observer(env, exp)

    # ── Train ────────────────────────────────────────────────────────────
    run_sync_training(
        env=env,
        algo=algo,
        collector=collector,
        exp=exp,
        dist_ctx=dist_ctx,
        args=args_cli,
        own_run=own_run,
        log_dir_root=args_cli.log_dir_root,
        wandb_config_sections=wandb_config_sections,
        on_save_metadata=_make_save_deployment_artifacts(
            env,
            exp,
            wandb_config_sections,
            recipe_yaml=args_cli.recipe_yaml,
            snapshot_yaml=args_cli.snapshot_yaml,
            asset_pins=run_assets.pins,
        ),
        checkpoint_attachment_writer=_make_checkpoint_attachment_writer(
            env,
            exp.task,
        ),
        evaluation_observer=evaluation_observer,
        training_controller=training_controller,
        checkpoint_selection_store=checkpoint_selection_store,
    )


if __name__ == "__main__":
    # The private input copies are removed before Kit's fast shutdown can end the process.
    with simulation_runtime, tempfile.TemporaryDirectory(prefix="dex_rl_inputs_") as inputs:
        main(Path(inputs))
        # Kit fast shutdown can terminate the process in the context's __exit__.
        # The supervisor also requires exit zero, so teardown failures still fail.
        _mark_run_completed()
