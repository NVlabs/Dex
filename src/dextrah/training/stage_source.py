"""A recipe stage as a training source, and the preparation every training host runs around ``gym.make``.

``resolve_stage`` turns ``(recipe, stage, inputs, tokens)`` into the stage's training spec through
the native launcher's own command (``launch.build_command``) and ``scripts/rl/train.py``'s parser,
so another host reuses the recipe's training settings. Run identity and mount provisioning
belong to that host. Native training shares ``prepare_task`` and ``env_cfg_finalizer``
with other hosts: registration, layout checks, the ADR pin and the
validate → record → freeze lifecycle.

Functions both hosts call take the values they read, keyword-only: a direct ``train.py`` launch
has flags, not a recipe.

Isaac-free at import: ``train.py`` imports this module ahead of the simulation runtime, so the
task, cfg and dex-rl imports are local to the functions that need them.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dextrah.assets.trees import refuse_asset_tree_override
from dextrah.training.errors import RecipeError
from dextrah.training.launch import (
    RECIPE_DIR,
    REPO_ROOT,
    build_command,
    load_recipe,
    recipe_path,
    validate_stage_passthrough,
)
from dextrah.training.required_values import REQUIRED_MARKER

if TYPE_CHECKING:
    from isaaclab.envs import DirectRLEnvCfg, ManagerBasedRLEnvCfg

    from dextrah.envs.program_env_cfg import ProgramEnvCfg
    from dextrah.training.asset_inputs import ConsumedInputs
    from dextrah.training.asset_pins import RunAssets

# The checkpoint flags a source fills (a recipe states them ``???``) or a chain hands off.
INPUT_FLAGS = ("teacher_ckpt", "init_policy_ckpt")
# Rendered by the native launcher for its own process layout and run identity; a host
# other than the launcher owns these, so they are dropped from the rendering and refused
# in the passthrough.
HOST_OWNED_FLAGS = (
    "multi_gpu",
    "log_dir_root",
    "wandb_run_id",
    "wandb_group",
    "recipe_yaml",
    "snapshot_yaml",
    "seed",
    "experiment_name",
    "wandb_project",
    "wandb_tags",
)
# The host reads these facts from the recipe at construction. An override here
# would validate different facts from those the host builds with.
_CONSTRUCTION_FLAGS = ("task", "config_path", "num_envs", "asset_tree")
_CARRIED_FLAGS = (
    "algorithm",
    "distill_modality",
    *INPUT_FLAGS,
)
# The native train script, in the launcher's rendered command.
_TRAIN_SCRIPT = "scripts/rl/train.py"


@dataclass(frozen=True)
class StageSource:
    """One recipe stage resolved for a training host.

    Attributes:
        algorithm, distill_modality: The parsed training algorithm and teacher modality.
        tokens: The hydra tokens ``train.py``'s parser leaves, in native order.
        inputs: ``teacher_ckpt`` / ``init_policy_ckpt`` refs the stage launches with.
    """

    algorithm: str
    distill_modality: str
    tokens: tuple[str, ...]
    inputs: Mapping[str, str]


def train_parser() -> argparse.ArgumentParser:
    """``scripts/rl/train.py``'s argument parser, without Isaac Lab's launcher arguments.

    ``train.py`` adds ``add_launcher_args`` and ``add_camera_arg`` to it before parsing.
    """
    from dex_rl.utils.launch import build_train_parser

    from dextrah.assets.trees import ASSET_TREE_FLAG

    parser = build_train_parser(description="Train dextrah task with dex_rl")
    parser.add_argument(
        "--recipe_yaml",
        type=str,
        default=None,
        help="Path to the training recipe used to launch this run. Uploaded to wandb for reference.",
    )
    parser.add_argument(
        "--snapshot_yaml",
        type=str,
        default=None,
        help="Path to the workspace snapshot recording the "
        "run's repo SHAs. Uploaded to wandb for reference.",
    )
    parser.add_argument(
        "--log_dir_root",
        type=str,
        default="logs/dex_rl",
        help="Parent of this run's log dir. The recipe launcher scopes each stage of a "
        "chain to its own root so checkpoint hand-off and retries stay per stage.",
    )
    parser.add_argument(
        "--allow_missing_adr_state",
        action="store_true",
        help="With --resume on a program task that runs an ADR curriculum: accept a "
        "checkpoint whose sidecar records no ADR level, restarting the curriculum at the "
        "env's starting_adr_increments while the policy weights resume trained. Refused "
        "without this flag.",
    )
    parser.add_argument(
        f"--{ASSET_TREE_FLAG}",
        action="append",
        default=[],
        metavar="TREE=ROOT",
        help="Pin a store asset tree this run declares to its commit-pinned root (repeat per tree). "
        "Every tree the task and agent config declare is named; the recipe launcher renders these "
        "from the recipe's assets: section. A resume takes the pins from its checkpoint, and a "
        "root given must equal the checkpoint's.",
    )
    # Training runs log to W&B by default (disable per-run with --no-wandb) under
    # --wandb_entity, else WANDB_ENTITY (an OSMO job sets the site profile's), else the
    # account's default entity. The project has no default — recipes declare it ??? so every
    # launch chooses one.
    parser.set_defaults(wandb_enabled=True)
    return parser


def refuse_required_markers(args: argparse.Namespace, extra_args: Sequence[str]) -> None:
    """Refuse a flag or override still at the required-value marker (``???``).

    Raises:
        ValueError: naming the first flag or override left at the marker.
    """
    for flag_name, flag_value in vars(args).items():
        if flag_value == REQUIRED_MARKER:
            raise ValueError(f"--{flag_name} is required for this run — pass --{flag_name}=<value>")
    for extra_arg in extra_args:
        if extra_arg.endswith(f"={REQUIRED_MARKER}"):
            raise ValueError(
                f"{extra_arg.split('=')[0]} is required for this run — pass a value for it"
            )


def resolve_stage(
    recipe_yaml: str | Path,
    stage: str | None,
    *,
    inputs: Mapping[str, str],
    tokens: Sequence[str] = (),
) -> StageSource:
    """Resolve one stage of a program recipe as the native launcher would launch it.

    The passthrough (``--flag=ref`` per ``inputs`` entry, then ``tokens``, as after ``--``
    natively) meets the launcher's standalone-stage guard ``validate_stage_passthrough``:
    the passthrough supplies any checkpoint the stage declares as a handoff.
    ``build_command`` renders the stage (its flags, hydra args and the last-wins merge of
    the passthrough). The train-script arguments are parsed with ``train_parser()``,
    exactly, without abbreviations.

    Task registration and ID validation run in ``prepare_task`` on the worker;
    resolution reads the agent yaml without importing the simulator's task registry.
    The host owns seed, run name, W&B identity and mount provisioning: authored identity
    flags are omitted, and explicit identity passthrough is refused. Task, agent path,
    environment count and asset roots come from ``load_recipe``; their passthrough
    overrides are refused. Resolution checks task non-emptiness, agent-path containment
    and asset-root versions, and reads the authored agent configuration to refuse PBT.

    Args:
        recipe_yaml: A recipe under ``configs/train/`` (repo-relative or absolute).
        stage: The stage key of a chain recipe; None for a flat recipe.
        inputs: ``teacher_ckpt`` / ``init_policy_ckpt`` refs (local paths or ``wandb:`` URIs).
        tokens: Further passthrough tokens (flags or hydra overrides); trailing ones win.

    Raises:
        RecipeError: the recipe is not a program recipe; ``inputs`` names another flag;
            the passthrough overrides a construction fact, carries a host-owned flag
            or fails the launcher's guard; a
            required handoff input is missing; any checkpoint input is empty;
            an unknown flag, or a flag a
            StageSource does not carry at a non-default value (``--resume`` and
            ``--task_module`` among them); no
            ``--config_path`` or one outside the repo; an empty ``--task``; the effective
            agent configuration enables PBT or omits ``enabled`` from a stated PBT block.
        ValueError: a flag or override is left at ``???``; DAgger without ``--teacher_ckpt``.
    """
    from dex_rl.algos.dagger import DAgger  # noqa: F401  (registers the algorithm)
    from dex_rl.algos.ppo import PPO  # noqa: F401  (registers the algorithm)
    from dex_rl.algos.registry import algorithm_requires_teacher

    from dextrah.assets.trees import parse_asset_tree_flags

    # Contained before it is parsed: a file outside the committed recipes is never read.
    path = recipe_path(str(recipe_yaml))
    if not path.resolve().is_relative_to(RECIPE_DIR.resolve()):
        raise RecipeError(
            f"{path}: a stage source names a committed program recipe under "
            f"{RECIPE_DIR.relative_to(REPO_ROOT)}/"
        )
    recipe = load_recipe(str(path))
    unknown_inputs = sorted(set(inputs) - set(INPUT_FLAGS))
    if unknown_inputs:
        raise RecipeError(
            f"inputs {unknown_inputs}: a stage source's inputs are {list(INPUT_FLAGS)}"
        )
    passthrough = [f"--{flag}={ref}" for flag, ref in inputs.items()] + list(tokens)
    # Check dashed caller keys before filtering authored identity flags;
    # plain keys wait until parsing separates them from checkpoint values.
    _refuse_source_overrides(
        {token.split("=", 1)[0][2:] for token in passthrough if token.startswith("--")}
    )
    host_owned = {f"--{flag}" for flag in HOST_OWNED_FLAGS}
    target = recipe.single_stage if stage is None else recipe.stage(stage)
    validate_stage_passthrough(recipe, passthrough, stage)
    command = build_command(recipe, 1, passthrough, stage=target)
    rendered = command[command.index(_TRAIN_SCRIPT) + 1 :]
    rendered = [token for token in rendered if token.split("=", 1)[0] not in host_owned]
    parser = train_parser()
    # An abbreviation would otherwise admit a misspelled flag as another one.
    parser.allow_abbrev = False
    args, extras = parser.parse_known_args(rendered)
    unknown = [token for token in extras if token.startswith("-")]
    if unknown:
        raise RecipeError(f"{recipe.path}: unknown train.py flags {unknown}")
    # Parse first so a checkpoint value such as 'task=teacher.pth' is not an override.
    _refuse_source_overrides({token.split("=", 1)[0].lstrip("+~") for token in extras})
    refuse_required_markers(args, extras)
    for flag in INPUT_FLAGS:
        if getattr(args, flag) == "":
            stage_context = "" if stage is None else f" stage {stage!r}"
            raise RecipeError(
                f"{recipe.path}{stage_context}: expected a non-empty --{flag} checkpoint reference; "
                "got an empty value"
            )
    uncarried = sorted(
        dest
        for dest, value in vars(args).items()
        if dest not in (*_CARRIED_FLAGS, *_CONSTRUCTION_FLAGS) and value != parser.get_default(dest)
    )
    if uncarried:
        raise RecipeError(
            f"{recipe.path}: {uncarried} set, which a stage source does not carry "
            f"(it carries {sorted(_CARRIED_FLAGS)})"
        )
    for flag in ("task", "config_path"):
        if getattr(args, flag) is None:
            raise RecipeError(f"{recipe.path}: --{flag} is required for a stage source")
    if not args.task:
        raise RecipeError(f"{recipe.path}: --task must be non-empty")
    agent_config = Path(args.config_path)
    if agent_config.is_absolute() or not (REPO_ROOT / agent_config).resolve().is_relative_to(
        REPO_ROOT.resolve()
    ):
        raise RecipeError(
            f"--config_path={args.config_path}: a stage source names a repo-relative agent yaml "
            "inside the repository; absolute paths and paths escaping the repository are refused"
        )
    if algorithm_requires_teacher(args.algorithm) and not args.teacher_ckpt:
        raise ValueError(f"--teacher_ckpt is required for --algorithm {args.algorithm}")
    refuse_asset_tree_override(extras)
    _refuse_pbt(args, extras, agent_config)
    # Validate versions even though the host reads the roots from the authored recipe.
    parse_asset_tree_flags(args.asset_tree)

    stage_inputs = {
        flag: getattr(args, flag) for flag in INPUT_FLAGS if getattr(args, flag) is not None
    }
    return StageSource(
        algorithm=args.algorithm,
        distill_modality=args.distill_modality,
        tokens=tuple(extras),
        inputs=stage_inputs,
    )


def _refuse_source_overrides(keys: set[str]) -> None:
    """Refuse overrides of facts the host owns, in CLI or Hydra spelling."""
    owned = sorted(set(HOST_OWNED_FLAGS) & keys)
    if owned:
        raise RecipeError(f"{owned}: host-owned flags, not part of a stage source")
    construction = sorted(set(_CONSTRUCTION_FLAGS) & keys)
    if construction:
        raise RecipeError(
            f"{construction}: recipe construction facts cannot be overridden in stage passthrough"
        )


def _refuse_pbt(args: argparse.Namespace, extras: list[str], agent_config: Path) -> None:
    """Refuse enabled or incomplete PBT in the effective agent configuration.

    Includes and tokens resolve as in ``train.py``. An absent PBT block is accepted;
    a stated block must name ``enabled``, and true is refused.
    """
    from dex_rl.config import TrainingRunConfig

    selected = argparse.Namespace(**{**vars(args), "config_path": str(REPO_ROOT / agent_config)})
    exp = TrainingRunConfig.from_args(selected, extras)
    if exp.pbt is None:
        return
    if "enabled" not in exp.pbt:
        raise RecipeError(f"{args.config_path}: pbt.enabled is required in a PBT block")
    if exp.pbt["enabled"]:
        raise RecipeError(
            f"{args.config_path}: pbt.enabled — population-based training is not a stage source "
            "(it runs through the native launcher's --pbt)"
        )


def prepare_task(
    task: str,
    *,
    agent_cfg: Mapping[str, Any],
    asset_roots: Mapping[str, str],
    resume_checkpoint: str | None,
    env_tokens: Sequence[str],
) -> RunAssets:
    """Register a dextrah task, bind its trees and check its environment configuration.

    Trees must be bound before the env-key check calls the cfg factory.

    Args:
        task: The gym id.
        agent_cfg: The authored agent yaml, includes resolved, without launch overrides.
        asset_roots: The launch's versioned tree roots.
        resume_checkpoint: The local resumed checkpoint, or None on a fresh run.
        env_tokens: The run's ``env.*`` launch tokens.

    Raises:
        ValueError: an unknown task, invalid tree binding, undeclared ``env.*`` key or
            authored ``env:`` block.
    """
    import gymnasium as gym

    from dextrah.envs import register_task
    from dextrah.training.asset_pins import bind_run_trees
    from dextrah.training.dex_rl_simulation import authored_env_keys, refuse_program_env_block
    from dextrah.training.env_overrides import validate_env_override_keys

    # Workers can enter here without the native launcher's earlier agent-selection registration.
    register_task(task)
    run_assets = bind_run_trees(
        task, agent_cfg, asset_roots, resume_checkpoint=resume_checkpoint, pinned_by="--asset_tree"
    )
    validate_env_override_keys(task, "env_cfg_entry_point", env_tokens)
    cfg_class = gym.spec(task).kwargs["env_cfg_entry_point"]
    refuse_program_env_block(cfg_class.__name__, authored_env_keys(agent_cfg))
    return run_assets


def env_cfg_finalizer(
    *,
    consumed: ConsumedInputs,
    checkpoint: str | None,
    env_tokens: Sequence[str],
    fleet_synchronised: bool,
    init_components: Sequence[str] | None = None,
    pbt_resume: bool = False,
) -> Callable[[DirectRLEnvCfg | ManagerBasedRLEnvCfg], dict[str, Any]]:
    """The pre-``gym.make`` step: metadata preflight, ADR pin, validate → record → freeze.

    The returned function takes the env cfg every override has reached, immediately before
    ``gym.make``, and returns the run's raw record of it:

    - checkpoints supplying observation-consuming weights have their structural
      observation catalogs validated; value-statistics-only warm starts need none;
    - students freeze at the consumed teacher's sidecar level or at the explicit ADR start
      in ``env_tokens``; native resume restores live ADR after environment construction;
    - a build whose curriculum still advances (``progress_dependent``) is refused unless the
      host synchronises it across its fleet (natively every rank, ``Program.sync_multi_gpu``);
    - a program cfg is validated, recorded and frozen (``record_program_env_cfg``); an external
      task's cfg (natively ``--task_module``) is recorded with ``to_dict``.

    After construction, hosts must call ``check_built_checkpoint_contracts`` with
    the live env and consumed components before assembling or restoring a model.
    The preflight alone establishes no compatibility. ``pbt_resume`` selects the
    embedded catalog in a PBT restart pin, which has no sidecar.
    ``init_components`` selects warm-start components, defaulting to policy weights.

    Raises:
        ValueError: invalid metadata, a pin outside the curriculum, or a progress-dependent
            build on an unsynchronised fleet.
        TypeError: an external task's cfg on an unsynchronised fleet.
    """
    from dextrah.training.asset_inputs import INIT_POLICY, TEACHER

    teacher = consumed.files.get(TEACHER)
    policy = consumed.files.get(INIT_POLICY)

    def finalize(env_cfg: DirectRLEnvCfg | ManagerBasedRLEnvCfg) -> dict[str, Any]:
        from dextrah.envs.program_env_cfg import ProgramEnvCfg
        from dextrah.training.dex_rl_artifacts import check_checkpoint_obs_layouts
        from dextrah.training.dex_rl_simulation import record_program_env_cfg
        from dextrah.training.teacher_adr import pin_student_adr

        check_checkpoint_obs_layouts(
            env_cfg,
            teacher=teacher,
            resume=checkpoint,
            policy=policy,
            init_components=init_components,
            pbt_resume=pbt_resume,
        )
        if teacher is not None:
            pin_student_adr(env_cfg, teacher, env_tokens)
        if not isinstance(env_cfg, ProgramEnvCfg):
            if not fleet_synchronised:
                raise TypeError(
                    f"{type(env_cfg).__name__} is not a ProgramEnvCfg: an external task trains "
                    "only on a synchronised fleet (native train.py)"
                )
            return env_cfg.to_dict()
        if not fleet_synchronised:
            advancing = progress_dependent(env_cfg)
            if advancing:
                raise ValueError(
                    f"{type(env_cfg).__name__}: {advancing} advance during training, which only "
                    "a fleet that synchronises its curricula supports; pin the stage's "
                    "curriculum or train it natively"
                )
        return record_program_env_cfg(env_cfg)

    return finalize


def progress_dependent(env_cfg: ProgramEnvCfg) -> list[str]:
    """The curricula of ``env_cfg`` that advance while it trains, by name; empty when none does.

    The two progress states a program holds are the ADR stepper's level and each curriculum
    track's level (the ``sync_multi_gpu`` holders ``Program.sync_multi_gpu`` drives). Every
    annealing schedule (gravity, goal path and tolerance, observation and reward annealing,
    each ADR range) reads the ADR level or a track's fraction, never a step count, so it
    advances exactly when the entry naming its driver is listed.

    The ADR stepper advances, or follows a track, while ``enable_adr`` and
    ``enable_adr_advancement`` hold. A track is listed unless it starts at its last increment;
    one held below that (``hold_level``) is still listed, so the answer never under-reports.
    """
    advancing = []
    if env_cfg.enable_adr and env_cfg.enable_adr_advancement:
        advancing.append(
            "ADR advancement (enable_adr_advancement: every ADR range and annealing schedule)"
        )
    for name, track in env_cfg.curriculum_tracks().items():
        if track["starting_increments"] < track["num_increments"]:
            advancing.append(
                f"curriculum track {name} (starting_increments {track['starting_increments']} "
                f"< num_increments {track['num_increments']})"
            )
    return advancing
