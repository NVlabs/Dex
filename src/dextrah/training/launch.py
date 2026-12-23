"""The one training CLI: submit a recipe to OSMO (default) or run it locally.

A recipe is a literal experiment definition — to change an experiment, edit the
yaml (or add a new one). Every recipe trains through this repository's
``scripts/rl/train.py``, which wraps dex-rl's training loop; the recipes live under
``configs/train/``.
``hydra_args`` holds the hydra overrides, ``mounts`` (optional) lists cluster
data the job needs, ``assets`` (optional) pins each store tree the run reads
to an immutable dataset commit and folder, and every other top-level key is an argparse flag for
the entrypoint, in order:

    mounts:                        # cluster only: OSMO input URL:<repo>/path
      - swift://.../<data>/:dex/<path>
    assets:                        # tree name: immutable HF root (--asset_tree=<tree>=<root>)
      scene: hf://datasets/<org>/<repo>@<40-hex-commit>/objects/scene
    algorithm: dagger              # training flags (--algorithm=dagger, ...)
    task: Dextrah-KukaAllegro-Pose-Lift-Distill-Program
    config_path: src/dextrah/envs/kuka_allegro/lift/agents/dex_rl_dagger_cfg.yaml
    num_envs: 192
    teacher_ckpt: ???
    hydra_args:                    # flat dotted hydra overrides, in order
      rollout_horizon: 1
      algo_cfg.minibatch_size: 192

Usage — the default mode submits to the OSMO cluster; ``--local`` runs the
recipe on this machine. Ablation overrides after ``--`` are identical in both
modes, so a locally-tested command submits by dropping ``--local`` and adding
``--profile``/``--workflow_name`` (and ``--local`` on a full submit command warns
and runs locally — handy for switching back):

    # cluster (default)
    python -m dextrah.training.launch --profile configs/local/osmo.toml --workflow_name <label> \\
        --num_gpus 8 --recipe_yaml configs/train/<task>/<name>.yaml \\
        [--pool P] [--priority P] [--cpu N] [--memory SIZE] [--storage SIZE] \\
        [--exec_timeout DURATION] \\
        [--mount swift://bucket/path/:<repo>/path ...] \\
        [--seeds N | --pbt --pbt_root <shared mount> [--pbt_policy_idx I]] \\
        [--retries N] [--dry-run] [-- passthrough...]

    # local run
    python -m dextrah.training.launch --local --num_gpus 1 \\
        --recipe_yaml configs/train/lift/kuka_allegro_lift_teacher.yaml \\
        -- --wandb_project=<project>

    # local sanity run (--smoke implies --local: 2 iterations, 48 envs,
    # wandb off, the minibatch keys shrunk — read off the recipe and its
    # agent yaml; trailing overrides still win)
    python -m dextrah.training.launch --smoke --num_gpus 1 \\
        --recipe_yaml configs/train/lift/kuka_allegro_lift_teacher.yaml

``--num_gpus`` is typed once: when submitting it provisions the node AND sizes
torchrun; locally it sizes torchrun (>1 launches via torch.distributed.run
with multi-GPU enabled, 1 runs plain single-process python).

Submission goes through ``dextrah.osmo`` with a site profile (``--profile``):

- The **local** recipe file is shipped with the job (base64, decoded by the
  in-container launch), so recipe edits take effect as they are. The code is
  this checkout's pushed HEAD and the deps.toml repos at commits pinned at
  submission, cloned into Isaac Lab's public image when the job starts; the
  submission refuses unpushed code and uncommitted edits (other than the
  recipe's). The shipped recipe is uploaded to wandb, so what ran is always
  recorded.
- The workflow name is used verbatim (OSMO requires it to start with a
  letter and disambiguates resubmissions itself with a ``-N`` suffix);
  ``--seeds N`` submits N identical jobs suffixed ``-seed_<i>``.
- ``--pbt`` submits one job per policy — the population size comes from the
  recipe's ``pbt.num_policies``. It appends each job's policy identity and
  the shared workspace under ``--pbt_root`` on the cluster's shared filesystem
  (README.md, "PBT shared mount").
  A nonnegative seed (recipe or trailing --seed) is a population base:
  policy i uses base + i * num_gpus; dex-rl then adds its rank.
  ``--pbt_policy_idx I`` resubmits a single crashed policy.

Rendering: each ``hydra_args`` entry becomes ``key=value`` with the key
verbatim, so ``+``/``++`` prefixes (hydra append/force semantics) and escaped
dots are simply part of the key. For flags, ``true`` emits a bare flag
(store_true style) and ``false``/``null`` omits it — flags that take a
true/false VALUE must use the strings ``'true'``/``'false'`` instead. Booleans render lowercase, lists compact
(``[a,b]``), and an empty string renders an empty right-hand side
(``--flag=``).

A value of ``???`` (OmegaConf's mandatory-value convention) declares a
required-at-launch key. The launcher renders it verbatim like any other
value — a trailing override fills it by hydra last-wins; if left unfilled it
survives composition as ``???`` and the training entrypoint aborts before
training starts (see ``src/dextrah/training/required_values.py``). Declarations
live in the agent yaml that owns the key; a ``???`` recipe value behaves
identically.

Asset trees: each ``assets:`` root pins a dataset, full commit and folder. Before training, a
local launch fetches every tree, except for a single run that may resume
(training takes the checkpoint's pins; a whole chain is always fetched first);
the training process binds and checks
them against its task's and agent's declarations. A tree is pinned or
mounted, never both. A job whose stages read trees or consume a checkpoint
bundle gets a writable tree cache. ``--hf_token`` additionally mounts the ``hf-token`` OSMO
credential for authenticated Hugging Face reads; submitting refuses an unregistered credential.
``--asset_tree=<tree>=<root>`` after ``--`` wins last-wins like any passthrough
flag: it replaces the recipe's root in every stage pinning that tree; a chain
refuses a tree no stage pins.

Stage chains: a recipe with ``stages:`` runs two or more training runs back
to back in one job — one launch, one OSMO task, one pool/resource request.
Every top-level key other than ``mounts``/``stages`` is the job-level body
each stage inherits; a stage adds keys or overrides with a different value
(restating an inherited value raises). A stage's ``assets:`` adds trees to
the job-level map, and every stage that names a tree names the same root. Document order is execution order.
From the second stage on, ``handoff: <flag>`` names the flag the launcher
fills with the previous stage's terminal checkpoint, read from the marker
dex-rl's ``mark_complete`` writes under the stage's launcher-owned train dir
(``logs/dex_rl/<recipe stem>/<stage>/``). Under OSMO each stage is its own
W&B run, ``<workflow id>-<stage>``, grouped by workflow id. Crash retries are
scoped per stage; a stage that exhausts them aborts the chain. ``--stage
NAME`` re-runs one stage alone with the input supplied after ``--``.

Everything after ``--`` is appended to the training command verbatim; later
argparse flags and hydra overrides win over recipe values, so per-run tweaks
need no launcher support. Local training runs under the same interpreter as
the launcher. The recipe path is passed to training as ``--recipe_yaml`` —
and the workspace snapshot (when the workspace root has one, i.e. in an OSMO
job) as ``--snapshot_yaml`` — so both are uploaded to wandb for
provenance: config from the recipe, code SHAs from the snapshot.
"""

import argparse
import base64
import importlib
import os
import posixpath
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

import yaml

from dextrah.assets import ASSET_TREE_FLAG
from dextrah.checkout import check_launch_checkout, checkout_root
from dextrah.osmo import SubmitError
from dextrah.osmo.profile import load_profile
from dextrah.osmo.submit import Job, Submission
from dextrah.osmo.submit import submit as submit_to_osmo
from dextrah.osmo.workflow import command_line, overlapping, parse_link
from dextrah.training.env_overrides import merge_inherited_overrides
from dextrah.training.errors import RecipeError
from dextrah.training.pbt.restart_supervisor import (
    PbtSupervisor,
    checkpoint_is_complete,
    compare_pbt_progress,
    normalize_pbt_command,
    pbt_command_progress,
    pbt_disabled,
    pbt_restart_progress,
    release_restart_pin,
    validate_pbt_restart_request,
    validated_restart_pin,
)

REPO_ROOT = checkout_root()
RECIPE_DIR = REPO_ROOT / "configs" / "train"

# Hydra keys --smoke shrinks to the smoke env count, matched on their last segment.
# micro_batch_size cuts a minibatch into equal parts, so it shrinks with it: at the smoke's
# size a minibatch is one part.
_SMOKE_SHRINK_KEYS = ("minibatch_size", "micro_batch_size", "batch_size")
# Recipe keys the launcher consumes itself; everything else renders as a flag.
_RECIPE_KEYS = ("hydra_args", "mounts", "stages", "assets")
# Keys inside a ``stages:`` entry that are not training flags.
_STAGE_KEYS = ("hydra_args", "handoff", "assets")


@dataclass(frozen=True)
class OsmoCredential:
    """An OSMO generic credential a job mounts; each payload key becomes a file in ``directory``.

    Attributes:
        name: The registered credential's name.
        directory: Where the job mounts it.
        variable: The environment variable through which the job's fetch finds it.
        file: The payload file ``variable`` names.
    """

    name: str
    directory: str
    variable: str
    file: str

    @property
    def environment(self) -> tuple[str, ...]:
        """The job's ``NAME=value`` assignment pointing ``variable`` into the mount."""
        return (f"{self.variable}={self.directory}/{self.file}",)


# huggingface_hub reads the opt-in token file HF_TOKEN_PATH names.
_HF_CREDENTIAL = OsmoCredential(
    "hf-token",
    "/tmp/hf-token",
    "HF_TOKEN_PATH",
    "token",
)
# A job reading any store root gets a writable tree cache.
_ASSET_CACHE_ENVIRONMENT = ("HF_HUB_CACHE=/tmp/huggingface-hub",)
# Training flags naming a checkpoint the run consumes; a store root there is a
# checkpoint bundle the job fetches.
_INPUT_FLAGS = ("teacher_ckpt", "init_policy_ckpt")
# Written by dex-rl's CheckpointManager.mark_complete beside the checkpoints;
# holds the terminal checkpoint's basename. Its absence means the stage
# never reached normal completion (an interrupted run also exits 0).
_FINAL_CHECKPOINT_MARKER = "final_checkpoint.txt"
_RESUME_FLAG = "--resume"
_RESUME_FLAGS = (_RESUME_FLAG, "--resume_own_wandb_run")
# Generated by the launcher from --num_gpus / the recipe path — a recipe
# carrying them would silently fight the launch structure.
_LAUNCHER_OWNED_FLAGS = (
    "num_gpu",
    "num_gpus",
    "multi_gpu",
    "recipe_yaml",
    "snapshot_yaml",
    # A chain stage's train dir is the hand-off contract (see run_local).
    "log_dir_root",
)
# Restart contract with the PBT observer (src/dextrah/training/pbt/population.py):
# run_training points this env var at a per-job file; the observer writes a
# mutation restart request there and exits every rank cleanly, and
# run_training relaunches with the mutated params. exec-ing the replacement
# inside a torch.distributed.run worker is not survivable — the elastic agent
# kills it when the sibling ranks exit — so the restart round-trips through
# the launcher instead.
PBT_RESTART_FILE_ENV = "DEXTRAH_PBT_RESTART_FILE"
# PBT selection ranks a policy against more than two valid objectives, so a
# population has at least three policies; --pbt submission and the trainer's
# pbt config both refuse fewer.
MIN_PBT_POLICIES = 3
# Each training rank touches ``<prefix>.<rank>`` only after ``main`` returns normally.
# Isaac Sim's fast-shutdown path can otherwise turn an unhandled worker
# exception into process exit code 0, which would make OSMO report a crashed
# workflow as COMPLETED. Every run is held to it.
COMPLETED_FILE_ENV = "DEXTRAH_RUN_COMPLETED_FILE"
# The one script every recipe stage trains on; its ``__main__`` touches the sentinel.
TRAINING_ENTRYPOINT = "scripts/rl/train.py"

# Mixed-generation GPU hosts require deterministic CUDA ordering and NCCL's
# non-cuMem allocator for reliable collectives. The launcher owns these values
# so inherited shell settings cannot silently select the failing path.
_TRAINING_ENVIRONMENT: dict[str, str] = {
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "NCCL_CUMEM_ENABLE": "0",
}

# Meaningful only when submitting; --local warns and ignores them so a submit
# command from shell history reruns locally by just appending --local.
_SUBMIT_ONLY_FLAGS = (
    "profile",
    "workflow_name",
    "allow_dirty",
    # Resource flags: None takes the site profile's value.
    "pool",
    "priority",
    "cpu",
    "memory",
    "storage",
    "exec_timeout",
    "mount",
    "seeds",
    "pbt",
    "pbt_root",
    "pbt_policy_idx",
    "dep_commit",
)


@dataclass
class Stage:
    """One training run of a recipe: its flags and hydra overrides, merged
    with the job-level body. ``name`` is ``None`` for a flat recipe; a chain
    stage carries the ``stages:`` key it was declared under and, from the
    second stage on, the flag the launcher fills with the previous stage's
    terminal checkpoint (``handoff``)."""

    name: str | None
    cli_args: dict[str, object]
    hydra_args: dict[str, object]
    # Tree name -> immutable HF root: the job-level ``assets:`` map updated tree
    # by tree with the stage's own.
    assets: dict[str, str]
    handoff: str | None = None


@dataclass
class Recipe:
    path: Path
    # In execution order. One unnamed stage for a flat recipe; a ``stages:``
    # chain has two or more named stages that run back to back in one job.
    stages: list[Stage]
    # ``URL:PATH`` OSMO mounts the cluster job needs (dextrah.osmo inputs);
    # ignored locally, where the assets are expected in place.
    mounts: list[str]

    @property
    def is_chain(self) -> bool:
        return len(self.stages) > 1

    def assets_of(self, stage_name: str | None) -> dict[str, str]:
        """The trees a launch reads -> their roots: one stage's, or every stage's.

        Every stage names the same root for a tree (checked at load).
        """
        if stage_name is not None:
            return self.stage(stage_name).assets
        return {tree: root for stage in self.stages for tree, root in stage.assets.items()}

    @property
    def single_stage(self) -> Stage:
        if self.is_chain:
            raise RecipeError(
                f"{self.path}: a stages: recipe has no single command — address a "
                f"stage ({[stage.name for stage in self.stages]})"
            )
        return self.stages[0]

    @property
    def cli_args(self) -> dict[str, object]:
        return self.single_stage.cli_args

    @property
    def hydra_args(self) -> dict[str, object]:
        return self.single_stage.hydra_args

    def stage(self, name: str) -> Stage:
        for stage in self.stages:
            if stage.name == name:
                return stage
        raise RecipeError(
            f"{self.path}: no stage {name!r}; stages are {[stage.name for stage in self.stages]}"
        )


def validate_mount(mount: object, source: str) -> str:
    """Check ``mount`` is ``URL:PATH``, the shape the OSMO job links (``dextrah.osmo.workflow``).

    A relative PATH resolves under the container's workspace root (``<repo>/...``), so recipes
    never spell out where the workspace lives.

    Args:
        mount: Candidate ``scheme://host/...:path`` string.
        source: Where it came from, for the error message.

    Returns:
        The validated mount string.

    Raises:
        RecipeError: If the mount is not a string of that shape.
    """
    if not isinstance(mount, str):
        raise RecipeError(f"{source}: mounts must be URL:PATH strings, got {mount!r}")
    try:
        parse_link(mount, f"{source}: mount")
    except SubmitError as e:
        raise RecipeError(str(e)) from None
    return mount


def _mount_destination_conflict(
    mounts: list[str],
) -> tuple[str, str, str, str] | None:
    """Return the first pair of equal or nested mount destinations."""
    pair = overlapping([parse_link(mount, "mount") for mount in mounts])
    if pair is None:
        return None
    first, second = pair
    return first.destination, second.destination, str(first), str(second)


def _describe_mount_conflict(
    conflict: tuple[str, str, str, str],
) -> str:
    first_destination, second_destination, first, second = conflict
    if first_destination == second_destination:
        destination = f"duplicate mount destination {first_destination!r}"
    else:
        destination = (
            f"overlapping mount destinations {first_destination!r} and {second_destination!r}"
        )
    return f"{destination}: {first!r} and {second!r}"


def recipe_path(spec: str) -> Path:
    """The recipe file ``spec`` names: an absolute path, or one relative to the repo root."""
    path = Path(spec)
    return path if path.is_absolute() else REPO_ROOT / path


def load_recipe(spec: str) -> Recipe:
    path = recipe_path(spec)
    if not path.is_file():
        available = sorted(str(p.relative_to(REPO_ROOT)) for p in RECIPE_DIR.rglob("*.yaml"))
        raise RecipeError(f"recipe not found: {path}\navailable:\n  " + "\n  ".join(available))

    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise RecipeError(f"{path}: recipe must be a mapping")
    raw_mounts = raw.get("mounts", [])
    if not isinstance(raw_mounts, list):
        raise RecipeError(f"{path}: mounts must be a list of URL:PATH strings")
    if "handoff" in raw:
        raise RecipeError(
            f"{path}: handoff is a stage key — it names the flag a later "
            "stage receives from the previous one"
        )

    job_body = {key: value for key, value in raw.items() if key not in _RECIPE_KEYS}
    job_assets = _asset_roots(str(path), raw["assets"]) if "assets" in raw else {}
    raw_stages = raw.get("stages")
    if raw_stages is None:
        if "hydra_args" not in raw:
            raise RecipeError(f"{path}: missing key 'hydra_args'")
        job_hydra = _hydra_mapping(path, raw["hydra_args"], "hydra_args")
        stages = [_parse_stage(path, None, job_body, job_hydra, job_assets, {}, first=True)]
    else:
        if not isinstance(raw_stages, dict) or len(raw_stages) < 2:
            raise RecipeError(f"{path}: stages must be a mapping of two or more stage bodies")
        job_hydra = _hydra_mapping(path, raw.get("hydra_args", {}), "hydra_args")
        stages = []
        for index, (name, body) in enumerate(raw_stages.items()):
            if not isinstance(body, dict):
                raise RecipeError(f"{path}: stage {name!r} must be a mapping")
            stages.append(
                _parse_stage(
                    path, str(name), job_body, job_hydra, job_assets, body, first=index == 0
                )
            )
    _check_one_root_per_tree(path, stages)

    mounts = [validate_mount(mount, str(path)) for mount in raw_mounts]
    conflict = _mount_destination_conflict(mounts)
    if conflict is not None:
        raise RecipeError(f"{path}: {_describe_mount_conflict(conflict)}")
    recipe = Recipe(
        path=path,
        stages=stages,
        mounts=mounts,
    )
    check_assets_not_mounted(recipe.assets_of(None), mounts, str(path))
    return recipe


def _asset_roots(where: str, value: object) -> dict[str, str]:
    """One ``assets:`` map: tree name -> immutable HF root."""
    if not isinstance(value, dict) or not value:
        raise RecipeError(f"{where}: assets must map each tree name to its immutable HF root")
    # fabrics-sim parses roots; imported only for a recipe that names trees.
    from dextrah.assets.trees import (
        TREE_NAME_RULE,
        AssetPinError,
        check_pinned_root,
        is_tree_name,
    )

    roots = {}
    for tree, root in value.items():
        # The rendered --asset_tree flag is refused by training for any other name.
        if not is_tree_name(tree):
            raise RecipeError(
                f"{where}: assets keys are tree names ({TREE_NAME_RULE}), got {tree!r}"
            )
        try:
            roots[tree] = check_pinned_root(root, f"{where}: assets.{tree}")
        except AssetPinError as error:
            raise RecipeError(str(error)) from None
    return roots


def _check_one_root_per_tree(path: Path, stages: list[Stage]) -> None:
    """Refuse a chain whose stages name different roots for one tree.

    A later stage consumes the earlier one's checkpoint, whose pins must agree
    with its own; refusing here fails the chain before its first stage trains.
    """
    named: dict[str, tuple[str | None, str]] = {}
    for stage in stages:
        for tree, root in stage.assets.items():
            if tree not in named:
                named[tree] = (stage.name, root)
                continue
            first_stage, first_root = named[tree]
            if root != first_root:
                raise RecipeError(
                    f"{path}: assets.{tree}: stage {first_stage!r} pins {first_root}, stage "
                    f"{stage.name!r} pins {root}; a chain reads one version of a tree"
                )


def check_assets_not_mounted(assets: dict[str, str], mounts: list[str], where: str) -> None:
    """Refuse a tree that is both pinned under ``assets:`` and mounted.

    A tree has one read path: a mount whose source or destination ends in the
    tree's name, or whose source holds the pinned folder or lies within it,
    would be a second copy beside the pinned one.
    """
    for mount in mounts:
        source, _, destination = mount.rpartition(":")
        source = source.rstrip("/")
        names = {posixpath.basename(source), posixpath.basename(destination.rstrip("/"))}
        for tree, root in assets.items():
            overlaps = source == root or (
                source.startswith(f"{root}/") or root.startswith(f"{source}/")
            )
            if tree in names or overlaps:
                raise RecipeError(
                    f"{where}: assets.{tree} ({root}) is also mounted ({mount!r}); a tree is "
                    "either pinned under assets: or mounted, never both"
                )


def _hydra_mapping(path: Path, value: object, where: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise RecipeError(f"{path}: {where} must be a mapping")
    return dict(value)


def _parse_stage(
    path: Path,
    name: str | None,
    job_body: dict[str, object],
    job_hydra: dict[str, object],
    job_assets: dict[str, str],
    body: dict[str, object],
    *,
    first: bool,
) -> Stage:
    """Merge one ``stages:`` entry over the job-level body and validate it.

    The job-level body (task, num_envs, env domain overrides, ...) is stated
    once and inherited by every stage. A stage adds keys or overrides with a
    different value; restating an inherited value is noise and raises.
    ``execution order = document order``.
    """
    where = f"{path}" if name is None else f"{path}: stage {name!r}"
    for key in ("mounts", "stages"):
        if key in body:
            raise RecipeError(f"{where}: {key} is job-level — declare it once at the top")
    handoff = body.get("handoff")
    if first and handoff is not None:
        raise RecipeError(f"{where}: the first stage has no previous stage to hand off from")
    if not first and not (isinstance(handoff, str) and re.fullmatch(r"[A-Za-z][\w-]*", handoff)):
        raise RecipeError(
            f"{where}: every stage after the first needs handoff: <flag> — the bare name of "
            "the training flag (init_policy_ckpt, no leading dashes) that the launcher fills with "
            f"the previous stage's terminal checkpoint; got {handoff!r}"
        )
    stage_cli = {key: value for key, value in body.items() if key not in _STAGE_KEYS}
    stage_hydra = _hydra_mapping(path, body.get("hydra_args", {}), f"stage {name!r} hydra_args")
    stage_assets = _asset_roots(where, body["assets"]) if "assets" in body else {}
    for key, value in stage_cli.items():
        if key in job_body and job_body[key] == value:
            raise RecipeError(f"{where}: {key}={value!r} restates the job-level value")
    for key, value in stage_hydra.items():
        if key in job_hydra and job_hydra[key] == value:
            raise RecipeError(f"{where}: {key}={value!r} restates the job-level value")
    for tree, root in stage_assets.items():
        if job_assets.get(tree) == root:
            raise RecipeError(f"{where}: assets.{tree}={root} restates the job-level value")
    cli_args = {**job_body, **stage_cli}
    hydra_args = {**job_hydra, **stage_hydra}
    assets = {**job_assets, **stage_assets}
    if handoff is not None and handoff in cli_args:
        raise RecipeError(
            f"{where}: {handoff} is the handoff flag — the launcher fills it, the recipe "
            "must not set it"
        )
    if name is not None and _RESUME_FLAG.lstrip("-") in cli_args:
        # As in validate_stage_passthrough: dex-rl prefers --resume over the hand-off, and every
        # launch of the chain would resume.
        raise RecipeError(
            f"{where}: resume would override the launcher's hand-off on every launch of the "
            f"chain; resume one stage with --stage NAME -- {_RESUME_FLAG}=..."
        )
    if name is not None and "experiment_name" not in stage_cli:
        raise RecipeError(
            f"{where}: experiment_name is required per stage — it names the stage's run "
            "dir and W&B checkpoint uploads, so a job-level value would give every stage "
            "the same run dir (dex-rl's default is the bare 'dex_rl')"
        )
    for key, value in cli_args.items():
        if key in _LAUNCHER_OWNED_FLAGS:
            raise RecipeError(
                f"{where}: {key} is launcher-owned — it is generated from "
                "--num_gpus / the recipe path"
            )
        if key == ASSET_TREE_FLAG:
            raise RecipeError(
                f"{where}: {key} is rendered from assets: — name each tree there with its "
                "immutable HF root"
            )
        if isinstance(value, dict):
            raise RecipeError(
                f"{where}: {key} is a mapping — training flags are scalar "
                "top-level keys; hydra overrides go under hydra_args"
            )
    for key, value in hydra_args.items():
        if key.lstrip("+") == ASSET_TREE_FLAG:
            raise RecipeError(
                f"{where}: hydra_args: {key} is rendered from assets: — name each tree there "
                "with its immutable HF root"
            )
        if isinstance(value, dict):
            raise RecipeError(
                f"{where}: hydra_args is flat — write dotted keys "
                f"(e.g. {key}.<subkey>: value), not nested mappings"
            )
    return Stage(
        name=name, cli_args=cli_args, hydra_args=hydra_args, assets=assets, handoff=handoff
    )


def render_value(value: object) -> str:
    if value is None:
        raise RecipeError("null values are not renderable — delete the line instead")
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return "[" + ",".join(render_value(item) for item in value) + "]"
    return str(value)


def render_cli_args(cli_args: dict[str, object]) -> list[str]:
    rendered = []
    for key, value in cli_args.items():
        if value is None or value is False:
            continue
        if value is True:
            rendered.append(f"--{key}")
        else:
            rendered.append(f"--{key}={render_value(value)}")
    return rendered


def render_hydra_args(overrides: dict[str, object]) -> list[str]:
    return [f"{key}={render_value(value)}" for key, value in overrides.items()]


def render_asset_trees(assets: dict[str, str]) -> list[str]:
    return [f"--{ASSET_TREE_FLAG}={tree}={root}" for tree, root in assets.items()]


def apply_passthrough_assets(
    recipe: Recipe, passthrough: list[str], stage_name: str | None
) -> tuple[Recipe, list[str]]:
    """Move the ``--asset_tree`` flags after ``--`` into the stages' ``assets`` maps.

    Args after ``--`` win last-wins: a tree named there replaces the recipe's root in every
    stage that pins it, and only there, since a stage's task declares only the trees it pins.
    A tree no stage pins is added to a single-stage recipe; in a chain no stage is known to
    read it, so it is refused here, before any stage trains, and so is a tree the stage run
    alone (``--stage``) does not pin. Training takes each tree once, so the flags are rendered
    from the merged map, never appended after the recipe's.

    Args:
        recipe: The loaded recipe.
        passthrough: The args after ``--``.
        stage_name: The ``--stage`` run alone, or ``None`` for the whole recipe.

    Returns:
        The recipe with those pins, and the passthrough without the flags.

    Raises:
        RecipeError: For a malformed or unpinned root, a tree the recipe mounts, or a
            tree no stage of a chain (or not the ``--stage`` run alone) pins.
    """
    from dextrah.assets.trees import AssetPinError, check_pinned_root, split_asset_tree_value

    overrides: dict[str, str] = {}
    remaining: list[str] = []
    tokens = iter(passthrough)
    for token in tokens:
        if token == f"--{ASSET_TREE_FLAG}":
            value = next(tokens, "")
        elif token.startswith(f"--{ASSET_TREE_FLAG}="):
            value = token.partition("=")[2]
        else:
            remaining.append(token)
            continue
        try:
            tree, root = split_asset_tree_value(value)
            overrides[tree] = check_pinned_root(root, f"-- --{ASSET_TREE_FLAG} {tree}")
        except AssetPinError as error:
            raise RecipeError(str(error)) from None
    if not overrides:
        return recipe, remaining
    check_assets_not_mounted(overrides, recipe.mounts, f"-- --{ASSET_TREE_FLAG}")
    if not recipe.is_chain:
        stage = recipe.single_stage
        stage = replace(stage, assets={**stage.assets, **overrides})
        return replace(recipe, stages=[stage]), remaining
    pinned = recipe.assets_of(stage_name)
    unpinned = [tree for tree in overrides if tree not in pinned]
    if unpinned and stage_name is not None:
        raise RecipeError(
            f"-- --{ASSET_TREE_FLAG}: stage {stage_name!r} of {recipe.path} does not pin "
            f"{unpinned}; it is the only stage this launch runs"
        )
    if unpinned:
        raise RecipeError(
            f"-- --{ASSET_TREE_FLAG}: no stage of {recipe.path} pins {unpinned}; a chain "
            "overrides a tree only in the stages that pin it (add it to a stage's assets:)"
        )
    stages = []
    for stage in recipe.stages:
        assets = {tree: overrides.get(tree, root) for tree, root in stage.assets.items()}
        stages.append(replace(stage, assets=assets))
    return replace(recipe, stages=stages), remaining


def passthrough_inputs(passthrough: list[str]) -> dict[str, str]:
    """The ``--teacher_ckpt``/``--init_policy_ckpt`` values the passthrough sets, each flag's
    last occurrence in its ``=`` or spaced form, as training's argparse reads them.

    Raises:
        SubmitError: A flag is a strict prefix of a checkpoint flag, which training's argparse
            expands to it or rejects as ambiguous and this scan would miss, or a checkpoint flag
            ends the passthrough without a value.
    """
    values: dict[str, str] = {}
    tokens = iter(passthrough)
    for token in tokens:
        name, separator, value = token.partition("=")
        if not name.startswith("--"):
            continue
        flag = name[2:]
        expansions = [full for full in _INPUT_FLAGS if full != flag and full.startswith(flag)]
        # A bare `--` is the separator, not an abbreviation: every flag starts with "".
        if flag and expansions:
            spelled = " or ".join(f"--{full}" for full in expansions)
            raise SubmitError(
                f"{name} abbreviates {spelled} or is ambiguous with it in training's argparse: "
                "spell the checkpoint flag in full"
            )
        if flag not in _INPUT_FLAGS:
            continue
        if not separator:
            spaced = next(tokens, None)
            if spaced is None:
                raise SubmitError(f"{name} ends the passthrough without a value")
            value = spaced
        values[flag] = value
    return values


def consumed_bundles(recipe: Recipe, passthrough: list[str]) -> list[str]:
    """The checkpoint bundles a job consumes: for each stage and each of ``--teacher_ckpt`` and
    ``--init_policy_ckpt``, the passthrough's value when it sets the flag, else the stage's own,
    kept when it names a store root. The passthrough reaches every stage's command line after
    the stage's arguments, so its value wins there and also reaches a stage that sets none.

    Raises:
        SubmitError: As ``passthrough_inputs``, or a bundle is not a pinned root, named by its
            flag; as ``check_pinned_root``, only a value ``parse_pin`` screened is repeated.
    """
    from dextrah.assets.trees import AssetPinError, check_pinned_root, is_bundle_ref

    trailing = passthrough_inputs(passthrough)
    bundles = []
    for stage in recipe.stages:
        for flag in _INPUT_FLAGS:
            ref = trailing[flag] if flag in trailing else stage.cli_args.get(flag)
            if not (isinstance(ref, str) and is_bundle_ref(ref)):
                continue
            try:
                bundles.append(check_pinned_root(ref, f"--{flag}"))
            except AssetPinError as error:
                raise SubmitError(str(error)) from None
    return bundles


def job_store_roots(recipe: Recipe, passthrough: list[str]) -> list[str]:
    """The store roots a job reads: every stage's trees (a ``--stage`` job reads its chain's,
    though that stage may read none) and its consumed bundles."""
    return [*recipe.assets_of(None).values(), *consumed_bundles(recipe, passthrough)]


def job_credentials(roots: list[str], hf_token: bool) -> list[OsmoCredential]:
    """The optional HF token for a job reading asset roots, mounted once when requested.

    Every root here already passed ``check_pinned_root``, so repeating one is safe.

    Raises:
        SubmitError: A root's scheme is not a store scheme.
    """
    for root in roots:
        scheme = urlsplit(root).scheme
        if scheme != "hf":
            raise SubmitError(f"{root}: {scheme!r} is not a store scheme (hf)")
    return [_HF_CREDENTIAL] if roots and hf_token else []


def _dotted_keys(mapping: dict[str, object], prefix: str = "") -> list[str]:
    """Every leaf of a nested mapping as a dotted hydra key, in document order."""
    keys: list[str] = []
    for key, value in mapping.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, dict):
            keys.extend(_dotted_keys(value, f"{dotted}."))
        else:
            keys.append(dotted)
    return keys


def program_agent_yaml(recipe: Recipe, stage: Stage) -> Path:
    """The agent yaml a program recipe stage names under ``config_path``.

    dex-rl alone falls back to the task's registered ``dex_rl_entry_point_cfg``
    when ``--config_path`` is absent; the launcher consults no registry, so a
    recipe states the file — --smoke reads its minibatch keys off it — and
    the committed tree is held to that in ``tests/test_training_launch.py``. A missing key,
    ``None`` or an empty string is refused: the last two render no usable flag.
    """
    config_path = stage.cli_args.get("config_path")
    if not isinstance(config_path, str) or not config_path:
        where = recipe.path if stage.name is None else f"{recipe.path}: stage {stage.name!r}"
        raise RecipeError(
            f"{where}: a program recipe names its agent yaml under config_path (--smoke reads "
            "the minibatch keys off it and does not consult the task's dex_rl_entry_point_cfg), "
            f"got {config_path!r}"
        )
    path = Path(config_path)
    return path if path.is_absolute() else REPO_ROOT / path


def _agent_yaml_shrink_keys(recipe: Recipe, stage: Stage) -> list[str]:
    """The smoke keys a program stage's agent yaml spells: its minibatch-like
    keys and its PPO critic warm-up, ``policy_update_after``.

    A program recipe need not name either at all — its overrides may only
    move a value the agent yaml declares, never restate one
    (``tests/program/test_recipes.py``) — so the launcher reads the key names
    off the yaml through dex-rl's loader, ``_include`` presets resolved. Every
    spelled key is returned; ``smoke_overrides`` writes a key the recipe moves
    once, from its recipe loop, and drops it from this result. A yaml that
    spells no minibatch-like key has nothing to shrink:
    dex-rl retains its dataclass default for a missing minibatch;
    a key the yaml spells as null is still
    seen by name and shrunk. A yaml with no ``policy_update_after`` trains
    the actor from the first update and has nothing to zero.
    The imports are local to this one path — a program smoke is a local run
    by definition — so the rest of the launcher stays on the stdlib and PyYAML.
    """
    import dex_rl  # noqa: F401 — registers the dexrl: include scheme
    from neural_blocks.utils.yaml_load import load_yaml

    config_path = program_agent_yaml(recipe, stage)
    agent_cfg = load_yaml(config_path)
    if not isinstance(agent_cfg, dict):
        raise RecipeError(f"{recipe.path}: agent yaml {config_path} must be a mapping")
    smoke_keys = (*_SMOKE_SHRINK_KEYS, "policy_update_after")
    return [key for key in _dotted_keys(agent_cfg) if key.split(".")[-1] in smoke_keys]


def smoke_overrides(recipe: Recipe, stage: Stage | None = None) -> list[str]:
    """Trailing overrides that shrink a recipe to a fast local sanity run.

    The minibatch-like keys are read off the recipe rather than hardcoded, so
    a recipe that gains one is still shrunk (running one at full size would
    OOM a single GPU), and each is written as the smoke env count; a
    ``policy_update_after`` key is written as 0, so the smoke updates the
    actor (dex-rl's PPO refuses a critic-only warm-up as long as the run).
    The keys of both kinds are read off the stage's agent yaml as well, with
    the same values, since the recipe need not name them (a key it does move
    is written once, from the recipe). Emitted before the user passthrough,
    so an explicit trailing override still wins.
    """
    stage = stage or recipe.single_stage
    hydra_args = stage.hydra_args
    hydra_keys = {key.lstrip("+"): key for key in hydra_args}

    def smoke_key(source_key: str) -> str:
        canonical_key = source_key.lstrip("+")
        return f"++{canonical_key}" if source_key.startswith("+") else canonical_key

    overrides = [
        f"algo_cfg.num_updates={SMOKE_ITERS}",
        "--no-wandb",
        "--wandb_project=smoke",
        f"--num_envs={SMOKE_ENVS}",
    ]

    for key in hydra_args:
        canonical_key = key.lstrip("+")
        if canonical_key.split(".")[-1] in _SMOKE_SHRINK_KEYS:
            overrides.append(f"{smoke_key(key)}={SMOKE_ENVS}")
        elif canonical_key.split(".")[-1] == "policy_update_after":
            # A critic-only warm-up would eat both smoke updates and leave the
            # policy-update path unexercised.
            overrides.append(f"{smoke_key(key)}=0")
    # A key the recipe moves was written above; the yaml's other keys here.
    for key in _agent_yaml_shrink_keys(recipe, stage):
        if key not in hydra_keys:
            value = 0 if key.split(".")[-1] == "policy_update_after" else SMOKE_ENVS
            overrides.append(f"{key}={value}")
    return overrides


def build_command(
    recipe: Recipe,
    num_gpus: int,
    passthrough: list[str],
    snapshot: Path | None = None,
    smoke: bool = False,
    stage: Stage | None = None,
    handoff_value: str | None = None,
) -> list[str]:
    """The training command for ``recipe`` (its single stage, or ``stage``).

    A chain stage additionally gets its launcher-owned train dir, its W&B
    identity under OSMO (``<workflow id>-<stage>``, grouped by workflow id)
    and, when given, the previous stage's terminal checkpoint on its
    ``handoff`` flag — all before the passthrough, so an explicit trailing
    flag still wins by argparse last-wins.
    """
    stage = stage or recipe.single_stage
    cmd = [sys.executable]
    if num_gpus > 1:
        cmd += ["-m", "torch.distributed.run", "--nnodes=1", f"--nproc_per_node={num_gpus}"]

    cmd.append(TRAINING_ENTRYPOINT)
    cmd += render_cli_args(stage.cli_args)
    cmd += render_asset_trees(stage.assets)
    if num_gpus > 1:
        cmd.append("--multi_gpu")
    cmd += render_hydra_args(stage.hydra_args)

    if stage.name is not None:
        cmd.append(f"--log_dir_root={stage_log_root(recipe, stage).relative_to(REPO_ROOT)}")
        workflow_id = os.environ.get("OSMO_WORKFLOW_ID")
        if workflow_id:
            cmd.append(f"--wandb_run_id={workflow_id}-{stage.name}")
            cmd.append(f"--wandb_group={workflow_id}")
        if handoff_value is not None:
            cmd.append(f"--{stage.handoff}={handoff_value}")
    trailing_overrides = smoke_overrides(recipe, stage) if smoke else []
    cmd = merge_inherited_overrides(cmd, trailing_overrides + passthrough)
    cmd.append(f"--recipe_yaml={recipe.path}")
    if snapshot is not None:
        cmd.append(f"--snapshot_yaml={snapshot}")
    if any(token == "--resume" or token.startswith("--resume=") for token in cmd):
        from dex_rl.algos.registry import get_algorithm_class
        from dex_rl.utils.launch import build_train_parser

        selected, _ = build_train_parser().parse_known_args(cmd)
        # An external task module may register the algorithm the recipe names.
        if selected.task_module:
            importlib.import_module(selected.task_module)
        cls = get_algorithm_class(selected.algorithm)
        if num_gpus > 1 and not getattr(cls, "supports_distributed_resume", True):
            raise RecipeError(
                f"Distributed {selected.algorithm} training resume is unsupported; "
                "drop --resume or start a new run with --init_policy_ckpt <ckpt>."
            )
    return cmd


def stage_log_root(recipe: Recipe, stage: Stage) -> Path:
    """The train dir the launcher owns for one chain stage.

    Structural ownership: the stage writes only under this root, so the
    hand-off and the crash-retry lookup never parse run-dir names or trust
    timestamps across stages.
    """
    return REPO_ROOT / "logs" / "dex_rl" / recipe.path.stem / str(stage.name)


def terminal_checkpoint(stage_root: Path, since: float) -> str:
    """The checkpoint a completed stage hands to the next one.

    Exit code 0 does not mean the stage completed (an interrupted dex-rl run
    also exits 0), so the terminal checkpoint is read from the marker
    dex-rl's ``mark_complete`` writes, never guessed from the newest file.
    Exactly one marker newer than the stage start must exist under the
    stage's own train dir (a crash-retried stage leaves one run dir per
    attempt; only the completed attempt writes a marker).

    Raises:
        RuntimeError: if no marker, several markers, or a missing or
            incomplete checkpoint was found.
    """
    markers = [
        marker
        for marker in stage_root.glob(f"**/nn/{_FINAL_CHECKPOINT_MARKER}")
        if marker.stat().st_mtime > since
    ]
    if len(markers) != 1:
        found = ", ".join(str(marker) for marker in markers) or "none"
        raise RuntimeError(
            f"stage exited 0 but {len(markers)} terminal-checkpoint markers were found "
            f"under {stage_root} (expected exactly one): {found}. A stage that exits "
            "without reaching mark_complete did not complete."
        )
    checkpoint = markers[0].parent / markers[0].read_text(encoding="utf-8").strip()
    if not checkpoint.is_file():
        raise RuntimeError(f"terminal checkpoint named by {markers[0]} is missing: {checkpoint}")
    if not checkpoint_is_complete(checkpoint):
        raise RuntimeError(f"terminal checkpoint is not a complete archive: {checkpoint}")
    return str(checkpoint)


def job_dirs(cmd: list[str]) -> list[Path]:
    """The PBT workspace directory overrides carried by the built command."""
    dirs = []
    if pbt_disabled(cmd):
        return dirs
    for token in cmd:
        key, sep, value = token.partition("=")
        if sep and key.lstrip("+") == "pbt.workspace":
            path = Path(value)
            if not path.is_absolute():
                path = REPO_ROOT / path
            dirs.append(path)
    return dirs


def prepare_job_dirs(cmd: list[str]) -> None:
    """Create the per-job directories before launching training.

    Per-user roots on the cluster's shared PBT mounts start out root-owned, so
    a plain makedirs fails there; fall back to a non-interactive sudo (the
    deploy container's dev user has it).

    Raises:
        RecipeError: if a directory is still missing or unwritable.
    """
    for path in job_dirs(cmd):
        try:
            os.makedirs(path, exist_ok=True)
        except PermissionError:
            subprocess.run(
                [
                    "sudo",
                    "-n",
                    "install",
                    "-d",
                    "-m",
                    "0775",
                    "-o",
                    str(os.getuid()),
                    "-g",
                    str(os.getgid()),
                    str(path),
                ],
                check=False,
            )
        if not os.access(path, os.W_OK):
            raise RecipeError(f"job directory is not writable: {path}")


def latest_checkpoint(
    since: float,
    root: Path | None = None,
    *,
    accept: Callable[[Path], bool] | None = None,
) -> str | None:
    """Newest complete checkpoint this job saved, if any.

    Current dex-rl checkpoints are PyTorch ZIP archives under a cwd-relative
    ``.../<run>/nn/`` train dir below ``--log_dir_root`` (default
    ``logs/dex_rl``; a chain stage gets ``logs/dex_rl/<recipe stem>/<stage>/``).
    ``root`` scopes the search to one such train dir (default: every ``logs/``
    train dir).
    Checkpoints older than ``since`` belong to previous runs in this checkout
    and must not be resumed from. Interrupted writes are skipped; unreadable or
    unknown-format candidates raise instead of silently changing resume state.
    ``accept`` restricts ownership before checkpoint validation and selection.
    """
    checkpoints: list[tuple[int, str, Path]] = []
    search_root = REPO_ROOT / "logs" if root is None else root
    for path in search_root.glob("**/nn/last_*.pth"):
        stat = path.stat()
        if stat.st_mtime > since:
            checkpoints.append((stat.st_mtime_ns, str(path), path))
    for _, _, path in sorted(checkpoints, reverse=True):
        if accept is not None and not accept(path):
            continue
        if checkpoint_is_complete(path):
            return str(path)
    return None


RETRY_DELAY_S = 30
DEFAULT_CLUSTER_RETRIES = 10
# --smoke scale: enough to exercise every code path, small enough for one GPU.
SMOKE_ITERS = 2
SMOKE_ENVS = 48


def consume_pbt_restart(restart_file: str) -> dict[str, object] | None:
    """Read and remove the PBT observer's mutation restart request, if any."""
    if not os.path.exists(restart_file):
        return None
    try:
        with open(restart_file) as fobj:
            request = yaml.safe_load(fobj)
    finally:
        # Consume unconditionally: an unreadable request must not survive to
        # re-fail every subsequent relaunch.
        os.remove(restart_file)
    if not isinstance(request, dict):
        raise RecipeError(f"PBT restart request must be a mapping, got {type(request).__name__}")
    return request


def _drop_superseded(cmd: list[str], superseded: set[str]) -> list[str]:
    """Remove replaced overrides, including both spellings of valued CLI flags."""
    rebuilt = []
    paired_value_flags = {flag for flag in superseded if flag.startswith("--")}
    index = 0
    while index < len(cmd):
        token = cmd[index]
        if token in paired_value_flags:
            if index + 1 >= len(cmd):
                raise RecipeError(f"PBT restart found {token} without a value")
            index += 2
            continue
        if token.split("=", 1)[0].lstrip("+") not in superseded:
            rebuilt.append(token)
        index += 1
    return rebuilt


def _pbt_child_command(cmd: list[str], wandb_run_id: str | None) -> list[str]:
    """Send the authoritative recipient identity through exactly one CLI flag."""
    if wandb_run_id is None:
        return cmd
    return [*_drop_superseded(cmd, {"--wandb_run_id"}), f"--wandb_run_id={wandb_run_id}"]


def pbt_restart_command(cmd: list[str], request: dict[str, object]) -> list[str]:
    """The relaunch command for a PBT mutation restart.

    Restores the donor learner under the recipient's durable lineage: drops
    every override the request supersedes (mutated params, experiment name,
    prior resume flag, PBT clocks), then appends the donor checkpoint, the
    donor's learner clock, a separate recipient-local restart serial and the
    mutated values.
    """
    validate_pbt_restart_request(request)
    new_params: dict[str, object] = request["new_params"]  # type: ignore[assignment]
    pbt_state = cast(dict[str, object], request["pbt_state"])
    rebuilt = _drop_superseded(
        cmd,
        {
            "--resume",
            "--experiment_name",
            "pbt.generation",
            "pbt.population_steps",
            "pbt.parent_policy_idx",
            "pbt.exploit_token",
            "pbt.training_update",
            "pbt.restart_serial",
            *new_params,
        },
    )
    rebuilt.append(f"--experiment_name={request['experiment_name']}")
    rebuilt.append(f"--resume={request['checkpoint']}")
    restart_serial = pbt_state["restart_serial"]
    rebuilt.append(f"pbt.restart_serial={render_value(restart_serial)}")
    for key in (
        "generation",
        "population_steps",
        "parent_policy_idx",
        "exploit_token",
        "training_update",
    ):
        if key not in pbt_state:
            raise RecipeError(f"PBT restart request is missing pbt_state.{key}")
        value = pbt_state[key]
        rebuilt.append(f"pbt.{key}={'null' if value is None else render_value(value)}")
    for param, value in new_params.items():
        rebuilt.append(f"{param}={value}")
    return _pbt_child_command(rebuilt, cast(str | None, request.get("wandb_run_id")))


def _node_rank_count(cmd: list[str]) -> int:
    """Read the expected ranks from ``build_command``'s torchrun arguments."""
    if cmd[1:3] != ["-m", "torch.distributed.run"]:
        return 1
    entrypoint = cmd.index(TRAINING_ENTRYPOINT)
    torchrun_args = dict(token.split("=", 1) for token in cmd[3:entrypoint])
    rank_count = int(torchrun_args["--nproc_per_node"])
    if rank_count < 1:
        raise RecipeError("training requires at least one rank")
    return rank_count


def _checkpoint_root(cmd: list[str]) -> Path:
    """Read the child log root with argparse's paired/equals and last-wins rules."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--log_dir_root", default="logs/dex_rl")
    args, _ = parser.parse_known_args(cmd)
    return REPO_ROOT / Path(args.log_dir_root)


def run_training(cmd: list[str], retries: int, *, checkpoint_root: Path | None = None) -> int:
    """Run the training command, retrying crashed runs from the last checkpoint.

    Each crash retry appends ``--resume`` with the newest complete
    ``last_*.pth`` (argparse last-wins), or relaunches as-is when nothing was
    saved yet. Supervised PBT retries also reconcile shared checkpoints and
    retain the newest learner progress in the current lineage. A PBT mutation
    restart request (written by the PBT observer before it exits) relaunches
    immediately with the mutated params and does not consume a retry; each
    exploit resets the crash budget for the new lineage.
    ``checkpoint_root`` scopes retry lookup to one chain stage train dir.
    SIGINT exits stop immediately with status 130, before handling PBT requests
    or crash retries. A launcher-side ``KeyboardInterrupt`` propagates.

    Raises:
        RuntimeError: if training failed and preparing its retry then failed;
            the exception retains the training return code and chains the
            recovery error.
    """
    cmd = normalize_pbt_command(cmd)
    checkpoint_since = time.time()
    supervisor = PbtSupervisor(cmd)
    if supervisor.enabled and any(token.split("=", 1)[0] == "--wandb_run_name" for token in cmd):
        raise RecipeError(
            "Supervised PBT does not support --wandb_run_name: "
            "the persisted --wandb_run_id also supplies the run name on relaunch"
        )
    with (
        tempfile.TemporaryDirectory(prefix="dextrah_pbt_restart_") as restart_dir,
        supervisor,
    ):
        if supervisor.completed:
            print(
                "[launch] PBT policy already completed in the shared "
                f"workspace: {supervisor.policy_dir}",
                flush=True,
            )
            return 0
        restart_file = str(
            supervisor.restart_file if supervisor.enabled else Path(restart_dir) / "restart.yaml"
        )
        completed_prefix = Path(restart_dir) / "run_completed"
        env = {
            **os.environ,
            **_TRAINING_ENVIRONMENT,
            PBT_RESTART_FILE_ENV: restart_file,
        }
        env[COMPLETED_FILE_ENV] = str(completed_prefix)
        completed_files = [
            Path(f"{completed_prefix}.{rank}") for rank in range(_node_rank_count(cmd))
        ]
        # PYTORCH_CUDA_ALLOC_CONF is OPT-IN only: the launcher sets NO
        # allocator default — a caller with a strong, explicit reason
        # exports it themselves. Known tradeoffs of
        # expandable_segments:True, kept as documentation:
        # + torch's pool releases fragmented blocks instead of hoarding
        #   them, leaving headroom for renderer allocation spikes (NVTT
        #   texture staging OOM'd 320x240 distill runs while torch held
        #   multi-GB of fragmented reserve);
        # - dex_rl jobs share CUDA storage across processes
        #   (rollout<->learner GPUPolicyManager) and expandable segments
        #   swap torch's cross-process IPC from cudaIpcMemHandle to pidfd
        #   handles, which OSMO pod seccomp blocks (pidfd_getfd);
        # - it has been observed breaking distillation runs operationally.
        # Startup-visible so perf/fragmentation diffs vs older runs are
        # attributable to the allocator mode.
        print(
            "[launch] allocator: "
            f"{env.get('PYTORCH_CUDA_ALLOC_CONF', 'torch default')}"
            + (" (from caller env)" if "PYTORCH_CUDA_ALLOC_CONF" in os.environ else ""),
            flush=True,
        )
        original = cmd
        base = cmd
        current = cmd
        attempt = 0
        last_pbt_progress = pbt_command_progress(original)
        if supervisor.active_request is not None:
            recovered_progress = pbt_restart_progress(supervisor.active_request)
            relation = compare_pbt_progress(
                recovered_progress,
                last_pbt_progress,
            )
            if relation is None or relation < 0:
                raise RuntimeError(
                    "Durable PBT state does not supersede the command state: "
                    f"command={last_pbt_progress}, durable={recovered_progress}"
                )
            last_pbt_progress = recovered_progress
            base = pbt_restart_command(original, supervisor.active_request)
            current = base
            checkpoint_since = time.time()
            print(
                "[launch] recovered durable PBT restart from "
                f"{supervisor.active_request['checkpoint']}",
                flush=True,
            )

        pending_before_launch = supervisor.pending_request()
        while True:
            if pending_before_launch is not None:
                # The prior launcher died after the observer committed its
                # request but before the parent made it durable. Process that
                # request before starting another child.
                request = pending_before_launch
                pending_before_launch = None
                returncode = 0
            else:
                for completed_file in completed_files:
                    completed_file.unlink(missing_ok=True)
                child_cmd = current
                if supervisor.wandb_run_id is not None:
                    # Identity can be durable before the first checkpoint exists.
                    child_cmd = _pbt_child_command(current, supervisor.wandb_run_id)
                returncode = subprocess.run(child_cmd, cwd=REPO_ROOT, env=env).returncode
                if returncode in (-signal.SIGINT, 128 + signal.SIGINT):
                    # Cancellation takes precedence over a queued donor restart.
                    return 128 + signal.SIGINT
                supervisor.refresh_wandb_identity()
                request = (
                    supervisor.pending_request()
                    if supervisor.enabled
                    else consume_pbt_restart(restart_file)
                )
            if request is not None:
                new_pbt_pin = validated_restart_pin(base, request["checkpoint"])
                try:
                    validate_pbt_restart_request(request)
                    requested_progress = pbt_restart_progress(request)
                    restart_serial = requested_progress[0]
                    old_restart_serial = last_pbt_progress[0]
                    if restart_serial <= old_restart_serial:
                        raise RuntimeError(
                            "PBT requested a non-increasing restart_serial: "
                            f"previous={old_restart_serial}, "
                            f"requested={restart_serial}"
                        )
                    rebuilt = pbt_restart_command(original, request)
                except Exception:
                    if not supervisor.enabled:
                        release_restart_pin(new_pbt_pin)
                    raise
                if supervisor.enabled:
                    supervisor.commit(request, new_pbt_pin)
                last_pbt_progress = requested_progress
                base = rebuilt
                current = base
                attempt = 0
                # Any checkpoint from before the exploit belongs to the old
                # recipient state. A crash immediately after donor restore
                # must retry from the still-pinned donor, not silently append
                # an older local checkpoint that wins argparse last-value
                # resolution and undoes the exploit.
                checkpoint_since = time.time()
                print(f"[launch] PBT mutation restart from {request['checkpoint']}")
                continue
            if returncode == 0:
                missing_ranks = [
                    rank for rank, path in enumerate(completed_files) if not path.is_file()
                ]
                if missing_ranks:
                    print(
                        "[launch] training exited 0 WITHOUT completion sentinels "
                        f"from ranks {missing_ranks}; a lower layer swallowed a worker crash. "
                        "Treating as FAILURE.",
                        flush=True,
                    )
                    returncode = 1
            if returncode == 0:
                supervisor.complete()
                return returncode
            if attempt >= retries:
                return returncode
            attempt += 1
            try:
                recovered = None
                previous_request = supervisor.active_request
                if supervisor.enabled:
                    resume = latest_checkpoint(
                        since=checkpoint_since,
                        root=checkpoint_root or _checkpoint_root(current),
                        accept=lambda path: supervisor.is_local_recovery_candidate(
                            path, restart_serial=last_pbt_progress[0]
                        ),
                    )
                    recovered = supervisor.refresh_recovery(
                        local_checkpoint=resume,
                        current_progress=last_pbt_progress,
                    )
                else:
                    resume = latest_checkpoint(since=checkpoint_since, root=checkpoint_root)
                if recovered is not None:
                    base = pbt_restart_command(original, recovered)
                    current = base
                    last_pbt_progress = pbt_restart_progress(recovered)
                    if recovered != previous_request:
                        checkpoint_since = time.time()
                    resume = str(recovered["checkpoint"])
                else:
                    current = base + ([f"{_RESUME_FLAG}={resume}"] if resume else [])
            except (OSError, RecipeError) as error:
                raise RuntimeError(
                    f"training exited {returncode}; preparing the requested retry also failed: "
                    f"{error}"
                ) from error
            source = f"from {resume}" if resume else "from scratch"
            print(f"[launch] training exited {returncode}; retry {attempt}/{retries} {source}")
            time.sleep(RETRY_DELAY_S)


def pbt_num_policies(recipe: Recipe) -> int:
    expected_key = "pbt.num_policies"
    declarations = [
        (key, value) for key, value in recipe.hydra_args.items() if key.lstrip("+") == expected_key
    ]
    if not declarations:
        raise SubmitError(
            f"{recipe.path}: --pbt requires {expected_key} in the recipe's hydra_args"
        )
    if len(declarations) != 1:
        raise SubmitError(
            f"{recipe.path}: --pbt requires exactly one normalized {expected_key} "
            f"declaration, got {[key for key, _ in declarations]}"
        )
    _, value = declarations[0]
    if isinstance(value, bool) or not isinstance(value, int) or value < MIN_PBT_POLICIES:
        raise SubmitError(
            f"{recipe.path}: {expected_key} must be an integer >= {MIN_PBT_POLICIES}, got {value!r}"
        )
    return value


def _reject_pbt_structural_passthrough(passthrough: list[str]) -> None:
    """Keep submission fan-out and the runtime population contract identical."""
    forbidden = {
        "pbt.enabled",
        "pbt.backend",
        "pbt.num_policies",
        "pbt.policy_idx",
        "pbt.workspace",
        "pbt.population_id",
        "pbt.generation",
        "pbt.population_steps",
        "pbt.parent_policy_idx",
        "pbt.exploit_token",
        "pbt.training_update",
        "pbt.restart_serial",
    }

    def normalized_target(token: str) -> str | None:
        lhs, separator, _ = token.partition("=")
        lhs = lhs.lstrip("+")
        if lhs.startswith("~"):
            lhs = lhs[1:]
        elif not separator:
            return None
        # Hydra package selectors are not meaningful for this structured
        # runtime block, but normalizing them prevents an alternate spelling
        # from bypassing the fan-out guard.
        return lhs.split("@", 1)[0]

    conflicts = sorted(
        {
            target
            for token in passthrough
            if (target := normalized_target(token)) is not None
            and (target == "pbt" or target in forbidden)
        }
    )
    if conflicts:
        raise SubmitError(
            "PBT structural overrides cannot be supplied after '--' because "
            "fan-out is resolved from the recipe before per-policy identity is "
            f"injected: {conflicts}. Edit the recipe instead."
        )


def build_cluster_command(
    recipe_b64: str,
    recipe_name: str,
    num_gpus: int,
    retries: int,
    passthrough: list[str],
    stage: str | None = None,
    environment: tuple[str, ...] = (),
) -> list[str]:
    """The command the cluster job runs: this CLI again, in local mode.

    The recipe travels as base64 (the local file ships with the job) with its
    filename alongside, so the run's provenance upload is identifiable. The
    interpreter is plain ``python`` from the container's PATH, not
    ``sys.executable`` — it runs in the image, not the submitting machine's
    venv. ``environment`` holds ``VAR=value`` tokens the job's entrypoint
    sets for the command.
    """
    cmd = [
        *environment,
        "python",
        "-m",
        "dextrah.training.launch",
        "--local",
        f"--recipe_b64={recipe_b64}",
        f"--recipe_name={recipe_name}",
        "--num_gpus",
        str(num_gpus),
    ]
    # Carry zero too: the re-entered local CLI must never infer cluster policy.
    cmd += ["--retries", str(retries)]
    if stage is not None:
        cmd += ["--stage", stage]
    if passthrough:
        cmd += ["--", *passthrough]
    return cmd


def submission_mounts(args: argparse.Namespace, recipe: Recipe) -> list[str]:
    """The recipe's mounts, then ``--mount``s, with no two destinations equal or nested."""
    mounts = recipe.mounts + (args.mount or [])
    conflict = _mount_destination_conflict(mounts)
    if conflict is not None:
        message = _describe_mount_conflict(conflict)
        if conflict[2] in recipe.mounts or conflict[3] in recipe.mounts:
            message += "; CLI mounts may not shadow recipe-owned inputs"
        raise SubmitError(message)
    return mounts


def build_jobs(
    args: argparse.Namespace, recipe: Recipe, recipe_b64: str, environment: tuple[str, ...]
) -> list[tuple[str, list[str]]]:
    """One ``(workflow name, command)`` per job: the recipe's job, or one per PBT policy."""
    if not args.pbt:
        command = build_cluster_command(
            recipe_b64,
            recipe.path.name,
            args.num_gpus,
            args.retries,
            args.passthrough,
            stage=args.stage,
            environment=environment,
        )
        return [(args.workflow_name, command)]

    num_policies = pbt_num_policies(recipe)
    if args.pbt_policy_idx is None:
        policies = list(range(num_policies))
    elif 0 <= args.pbt_policy_idx < num_policies:
        policies = [args.pbt_policy_idx]
    else:
        raise SubmitError(
            f"--pbt_policy_idx {args.pbt_policy_idx} out of range: the recipe declares "
            f"pbt.num_policies={num_policies}"
        )
    seed_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    seed_parser.add_argument(
        "--seed", type=int, default=recipe.single_stage.cli_args.get("seed", -1)
    )
    seed_args, _ = seed_parser.parse_known_args(args.passthrough)
    base_seed = seed_args.seed
    jobs = []
    for i in policies:
        # Appended after the user passthrough so the per-job identity is
        # authoritative (hydra last-wins).
        job_name = f"{args.workflow_name}-policy_{i}"
        identity = [
            "pbt.enabled=true",
            "pbt.backend=filesystem",
            f"pbt.num_policies={num_policies}",
            f"pbt.policy_idx={i}",
            f"pbt.population_id={args.workflow_name}",
            f"pbt.workspace={args.pbt_root}/pbt_shared",
            f"--experiment_name={job_name}",
        ]
        if base_seed >= 0:
            # dex-rl adds the rank; reserve one disjoint block per policy.
            identity.append(f"--seed={base_seed + i * args.num_gpus}")
        jobs.append(
            (
                job_name,
                build_cluster_command(
                    recipe_b64,
                    recipe.path.name,
                    args.num_gpus,
                    args.retries,
                    args.passthrough + identity,
                    environment=environment,
                ),
            )
        )
    return jobs


def may_resume(recipe: Recipe, stage_name: str | None, passthrough: list[str]) -> bool:
    """Whether the one training a flat recipe or ``--stage`` runs may resume a checkpoint:
    ``--resume`` or ``--resume_own_wandb_run`` after ``--`` or rendered from a recipe key."""
    stages = [recipe.stage(stage_name)] if stage_name is not None else recipe.stages
    tokens = list(passthrough)
    for stage in stages:
        tokens += render_cli_args(stage.cli_args)
    return any(token.split("=", 1)[0] in _RESUME_FLAGS for token in tokens)


def fetch_asset_trees(assets: dict[str, str], *, pinned_by: str) -> None:
    """Fetch the declared roots before a chain's first stage starts training."""
    from dextrah.assets.trees import bind_trees

    bind_trees(assets, pinned_by=pinned_by)
    for tree, root in assets.items():
        print(f"[launch] assets.{tree}: {root} fetched")


def run_local(args: argparse.Namespace, passthrough: list[str]) -> int:
    """Run the recipe's training command on this machine."""
    ignored = []
    for flag in _SUBMIT_ONLY_FLAGS:
        value = getattr(args, flag)
        # --pbt is store_true (never None); the rest are value flags where
        # falsy values like --pbt_policy_idx 0 or --seeds 0 still count as provided.
        if value is True or (not isinstance(value, bool) and value is not None):
            ignored.append(f"--{flag}")
    if ignored:
        print(f"[launch] --local: ignoring submission flags {', '.join(ignored)}")

    if args.recipe_b64 is not None:
        # Decoded to a real file so everything downstream — load_recipe and
        # the --recipe_yaml provenance upload — works on a path as usual. It
        # keeps the recipe's own name: the upload is what records which
        # experiment ran, and a bare tempfile name says nothing. Own directory
        # so concurrent jobs on one node cannot collide.
        decoded = Path(tempfile.mkdtemp()) / args.recipe_name
        decoded.write_bytes(base64.b64decode(args.recipe_b64))
        recipe = load_recipe(str(decoded))
    else:
        recipe = load_recipe(args.recipe_yaml)
    recipe, passthrough = apply_passthrough_assets(recipe, passthrough, args.stage)
    if args.retries is None:
        args.retries = 0
    # The workspace snapshot (the OSMO job's image and clone commits) sits at
    # the workspace root; absent on standalone checkouts.
    snapshot = REPO_ROOT.parent / "workspace-snapshot.yaml"
    validate_stage_passthrough(recipe, passthrough, args.stage)
    if args.stage is not None:
        stages = [recipe.stage(args.stage)]
    elif recipe.is_chain:
        stages = recipe.stages
    else:
        stages = [None]
    assets = recipe.assets_of(args.stage)
    if assets and not args.dry_run:
        # A resume binds its checkpoint's pins, and training refuses a differing root before
        # fetching it; a fetch here would replace that refusal with the store's error. A whole
        # chain refuses --resume, as a flag or a recipe key, and is always fetched first: under
        # own-run recovery a later stage's tree problem must not wait until the earlier stages
        # have trained.
        whole_chain = recipe.is_chain and args.stage is None
        if whole_chain or not may_resume(recipe, args.stage, passthrough):
            fetch_asset_trees(assets, pinned_by=str(recipe.path))

    handoff_value: str | None = None
    stage_start = 0.0
    for index, stage in enumerate(stages):
        if index > 0:
            handoff_value = (
                f"<terminal checkpoint of stage {stages[index - 1].name}>"
                if args.dry_run
                else terminal_checkpoint(
                    stage_log_root(recipe, stages[index - 1]), since=stage_start
                )
            )
            print(f"[launch] hand-off: --{stage.handoff}={handoff_value}")
        cmd = build_command(
            recipe,
            num_gpus=args.num_gpus,
            passthrough=passthrough,
            snapshot=snapshot if snapshot.is_file() else None,
            smoke=args.smoke,
            stage=stage,
            handoff_value=handoff_value,
        )
        print(shlex.join(cmd))
        if args.dry_run:
            continue
        prepare_job_dirs(cmd)
        stage_start = time.time()
        returncode = run_training(
            cmd,
            retries=args.retries,
            checkpoint_root=stage_log_root(recipe, stage) if stage is not None else None,
        )
        if returncode != 0:
            return returncode
    return 0


def validate_stage_passthrough(
    recipe: Recipe, passthrough: list[str], stage_name: str | None
) -> None:
    """Keep the launcher-owned flags launcher-owned on the command line too.

    The passthrough reaches every stage. In chain mode a handoff flag or
    ``--resume`` there would silently fight the launcher-filled hand-off
    (argparse last-wins; dex-rl ignores ``--init_policy_ckpt`` under
    ``--resume``), and ``--log_dir_root`` would move the stage train dirs the
    hand-off and retry lookup read. With ``--stage`` the passthrough must
    supply that stage's input instead: its handoff flag, or ``--resume``.

    Raises:
        RecipeError: on a violation, or ``--stage`` on a flat recipe.
    """
    keys = {token.split("=", 1)[0] for token in passthrough}
    if recipe.is_chain and "--log_dir_root" in keys:
        raise RecipeError(
            "--log_dir_root is launcher-owned on a stages: recipe — the stage train dir "
            "logs/dex_rl/<recipe stem>/<stage> is the hand-off and retry contract"
        )
    if stage_name is None:
        if recipe.is_chain and _RESUME_FLAG in keys:
            raise RecipeError(
                f"{_RESUME_FLAG} would reach every stage of the chain and override the "
                f"launcher's hand-off; resume one stage with --stage NAME -- {_RESUME_FLAG}=..."
            )
        for stage in recipe.stages:
            if stage.handoff is not None and f"--{stage.handoff}" in keys:
                raise RecipeError(
                    f"--{stage.handoff} is filled by the launcher from the previous stage; "
                    f"to run stage {stage.name!r} alone with your own value, pass --stage "
                    f"{stage.name}"
                )
        return
    if not recipe.is_chain:
        raise RecipeError(f"{recipe.path}: --stage applies to stages: recipes only")
    stage = recipe.stage(stage_name)
    if stage.handoff is None:
        return
    accepted = (f"--{stage.handoff}", _RESUME_FLAG)
    if not any(flag in keys for flag in accepted):
        raise RecipeError(
            f"--stage {stage_name}: pass one of {accepted} after -- (the launcher fills "
            f"--{stage.handoff} only when running the whole chain)"
        )


def _check_profile_submission(args: argparse.Namespace) -> None:
    """The flags a submission through dextrah.osmo needs."""
    missing = [f"--{flag}" for flag in ("profile", "workflow_name") if getattr(args, flag) is None]
    if missing:
        raise SubmitError(
            f"submitting requires {' and '.join(missing)} — pass --local to run on this "
            "machine instead of submitting"
        )


def submit(args: argparse.Namespace, passthrough: list[str]) -> int:
    """Submit the recipe to OSMO through dextrah.osmo, on Isaac Lab's public image."""
    if args.recipe_b64 is not None:
        raise SubmitError(
            "--recipe_b64 only applies with --local — submitting ships the "
            "local --recipe_yaml itself"
        )
    _check_profile_submission(args)
    if args.pbt and args.seeds is not None:
        raise SubmitError(
            "--pbt and --seeds are mutually exclusive (a PBT population is one job per policy)"
        )
    if args.pbt and args.pbt_root is None:
        raise SubmitError(
            "--pbt requires --pbt_root (a shared-filesystem path; README.md, PBT shared mount)"
        )
    if not args.pbt and (args.pbt_root is not None or args.pbt_policy_idx is not None):
        raise SubmitError("--pbt_root/--pbt_policy_idx only apply with --pbt")
    for mount in args.mount or []:
        # Checked here so a whole PBT fan-out fails before its first job and the old URL-only
        # form gets a hint.
        validate_mount(mount, "--mount")

    # The job's own launch applies the passthrough's tree flags again; here they decide the
    # asset seam and fail a bad root before anything is queued.
    recipe, _ = apply_passthrough_assets(load_recipe(args.recipe_yaml), passthrough, args.stage)
    if args.retries is None:
        args.retries = DEFAULT_CLUSTER_RETRIES
    validate_stage_passthrough(recipe, passthrough, args.stage)
    if args.pbt:
        _reject_pbt_structural_passthrough(passthrough)
    recipe_b64 = base64.b64encode(recipe.path.read_bytes()).decode()
    args.passthrough = passthrough
    return submit_to_osmo(build_submission(args, recipe, recipe_b64), dry_run=args.dry_run)


def _dep_commits(values: list[str]) -> dict[str, str]:
    """--dep_commit NAME=COMMIT values as {name: commit}; dextrah.osmo checks the two."""
    commits: dict[str, str] = {}
    for value in values:
        name, sep, commit = value.partition("=")
        if not sep or not name or name in commits:
            raise SubmitError(f"--dep_commit {value!r}: give NAME=COMMIT, once per repo")
        commits[name] = commit
    return commits


def build_submission(args: argparse.Namespace, recipe: Recipe, recipe_b64: str) -> Submission:
    """The ``dextrah.osmo`` submission of every job, with the site profile ``--profile`` names."""
    # Keyed on the recipe, not the --stage selection: the credentials are harmless for a stage
    # that reads no tree.
    check_assets_not_mounted(recipe.assets_of(None), args.mount or [], "--mount")
    environment: tuple[str, ...] = ()
    credential_mounts: dict[str, str] = {}
    roots = job_store_roots(recipe, args.passthrough)
    for credential in job_credentials(roots, args.hf_token):
        credential_mounts[credential.name] = credential.directory
        environment += credential.environment
    if roots:
        environment += _ASSET_CACHE_ENVIRONMENT
    return Submission(
        profile=load_profile(args.profile),
        checkout=REPO_ROOT,
        jobs=[
            Job(name=name, command=command_line(command))
            for name, command in build_jobs(args, recipe, recipe_b64, environment)
        ],
        num_gpus=args.num_gpus,
        pool=args.pool,
        priority=args.priority,
        cpu=args.cpu,
        memory=args.memory,
        storage=args.storage,
        mounts=[parse_link(mount, "mount") for mount in submission_mounts(args, recipe)],
        credential_mounts=credential_mounts,
        seeds=1 if args.seeds is None else args.seeds,
        exec_timeout=args.exec_timeout,
        # The recipe travels with the job, so its own edits run.
        shipped=[recipe.path],
        allow_dirty=args.allow_dirty,
        dep_commits=_dep_commits(args.dep_commit or []),
        # A resubmitted policy joins its population, whose jobs cloned their dependencies when
        # it was submitted: PBT refuses a peer whose workspace snapshot differs.
        require_dep_commits=args.pbt_policy_idx is not None,
    )


def build_parser() -> argparse.ArgumentParser:
    """The launcher's command line, without the arguments after ``--``."""
    parser = argparse.ArgumentParser(
        prog="python -m dextrah.training.launch",
        description="Submit a configs/train recipe to OSMO (default), or run it "
        "on this machine with --local.",
        epilog="Arguments after -- pass through to the training command verbatim "
        "(argparse flags or hydra overrides; trailing overrides win).",
    )
    recipe_source = parser.add_mutually_exclusive_group(required=True)
    recipe_source.add_argument(
        "--recipe_yaml",
        help="recipe path relative to the repo root (or absolute); when "
        "submitting, the LOCAL file is shipped with the job",
    )
    # Generated by the submit path, never typed: the recipe file's bytes,
    # base64-encoded so the whole yaml survives as one argv token through the
    # job's command line and entry.sh's eval. The in-container launch decodes
    # it back to a file, so config comes from the submitting checkout while
    # code comes from the pushed HEAD the job clones.
    recipe_source.add_argument("--recipe_b64", help=argparse.SUPPRESS)
    parser.add_argument("--recipe_name", help=argparse.SUPPRESS)
    parser.add_argument(
        "--num_gpus",
        type=int,
        required=True,
        help="GPU count — provisions the node when submitting, and sizes "
        "torchrun (1 = plain single-process python)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=None,
        help="after the first process launch, retry a crash up to N times "
        "from the newest complete checkpoint "
        f"(cluster default: {DEFAULT_CLUSTER_RETRIES}; local: 0)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the submit/training commands without running anything",
    )
    parser.add_argument(
        "--stage",
        help="run one stage of a stages: recipe by itself; pass its handoff flag (or "
        "--resume) after -- to supply the input the launcher would otherwise hand over",
    )

    local_group = parser.add_argument_group("local run")
    local_group.add_argument(
        "--local",
        action="store_true",
        help="run training on this machine instead of submitting to OSMO",
    )
    local_group.add_argument(
        "--smoke",
        action="store_true",
        help=f"sanity run on this machine (implies --local): {SMOKE_ITERS} "
        f"iterations at {SMOKE_ENVS} envs with wandb off",
    )

    submit_group = parser.add_argument_group(
        "cluster submission (default mode)",
        "The job runs Isaac Lab's public image, with this checkout's pushed HEAD and the "
        "deps.toml repos cloned into it at start (dextrah.osmo, configured by --profile).",
    )
    submit_group.add_argument(
        "--profile",
        help="the site profile: pool, image repository, W&B entity, credentials "
        "(configs/osmo/dex.toml for the example site)",
    )
    submit_group.add_argument(
        "--hf_token",
        action="store_true",
        help="mount the registered hf-token OSMO credential for jobs reading HF assets or "
        "checkpoint bundles (public data needs no token)",
    )
    submit_group.add_argument(
        "--allow_dirty",
        action="store_true",
        help="submit although tracked files have uncommitted edits, which the job does "
        "not run (it clones the pushed HEAD; the recipe ships itself)",
    )
    submit_group.add_argument(
        "--workflow_name",
        help="OSMO workflow name, used verbatim (must start with a letter)",
    )
    for flag, kind, help_text in (
        ("--pool", str, "OSMO pool"),
        ("--priority", str, "OSMO priority"),
        ("--cpu", int, "CPU count"),
        ("--memory", str, "memory size, e.g. 200Gi"),
        ("--storage", str, "storage size, e.g. 400Gi"),
    ):
        submit_group.add_argument(flag, type=kind, help=f"{help_text} (default: the profile's)")
    submit_group.add_argument(
        "--exec_timeout",
        help="the run's maximum duration, e.g. 8h; past it OSMO fails the workflow "
        "(default: the pool's)",
    )
    submit_group.add_argument(
        "--mount",
        action="append",
        metavar="URL:PATH",
        help="stage a SwiftStack URL as an OSMO input and link it at container PATH "
        "(<repo>/... resolves under the workspace root; repeatable; after the recipe's "
        "own mounts)",
    )
    submit_group.add_argument(
        "--seeds", type=int, help="submit N identical jobs suffixed -seed_<i>"
    )
    submit_group.add_argument(
        "--pbt",
        action="store_true",
        help="one job per policy (population size from the recipe's pbt.num_policies)",
    )
    submit_group.add_argument(
        "--pbt_root",
        help="shared-filesystem directory for the PBT workspace and "
        "per-policy run dirs; PBT requires coherent cross-host advisory locking "
        "(README.md, PBT shared mount; locking: docs/manual/reference-cluster.md)",
    )
    submit_group.add_argument(
        "--pbt_policy_idx", type=int, help="submit only this policy index (PBT resubmission)"
    )
    submit_group.add_argument(
        "--dep_commit",
        action="append",
        metavar="NAME=COMMIT",
        help="clone deps.toml repo NAME at COMMIT instead of what its ref names now; a "
        "resubmitted PBT policy (--pbt_policy_idx) passes one for every repo that tracks a "
        "branch, from its population's submission summary or workspace-snapshot.yaml",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    passthrough: list[str] = []
    if "--" in argv:
        split = argv.index("--")
        argv, passthrough = argv[:split], argv[split + 1 :]

    parser = build_parser()
    args = parser.parse_args(argv)

    # Generated as a pair by the submit path; one without the other means a
    # hand-built command.
    if (args.recipe_b64 is None) != (args.recipe_name is None):
        parser.error("--recipe_b64 and --recipe_name are generated together; pass both or neither")

    if args.num_gpus < 1:
        raise RecipeError(f"--num_gpus must be positive, got {args.num_gpus}")
    if args.retries is not None and args.retries < 0:
        raise RecipeError(f"--retries must be non-negative, got {args.retries}")

    # A smoke run is a local sanity check by definition — there is nothing it
    # could mean on the cluster, so it selects local mode on its own.
    is_local = args.local or args.smoke
    if is_local:
        return run_local(args, passthrough)
    return submit(args, passthrough)


if __name__ == "__main__":
    check_launch_checkout(Path.cwd())
    sys.exit(main())
