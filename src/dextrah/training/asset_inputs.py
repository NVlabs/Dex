"""The checkpoints a run consumes, one identity each, and the asset lineage they leave.

A run's inputs are the teacher (only when its algorithm consumes one; a stage chain hands its
``--teacher_ckpt`` to every stage) and the init policy. A resumed checkpoint is the run itself, not
an input. :func:`consume_inputs` resolves each input once in this process, copies it with the files
read beside it (its metadata sidecar, which holds a teacher's ADR level, and its run config, which
holds a teacher's architecture) into a directory private to the process and identifies it by one
sha256 over that copy: the algorithm then loads the copy, every process of the run must hold the
same bytes, and a resume must find the bytes its run started from. A ref names a file that can
change under it (a bare wandb run ref resolves to the run's ``latest_*.pth``, which wandb overwrites
while that run trains; a resolved download is shared by every process on a node), so a ref is only a
label and a resolved path is never loaded.

A ref that is an immutable HF root (``hf://datasets/<repo>@<commit>/teachers/<name>``) names a checkpoint
bundle: a tree holding one run directory's files, ``nn/<name>.pth`` with its metadata sidecar and
``configs/dex_rl_exp.yaml``. It is fetched like any tree, never bound, and its lineage entry
records the bundle's root under ``checkpoint.bundle``; the bundle is never a pin of the run.

An input's own ``asset_pins`` must agree with the run's on every tree both pin; the trees only the
input pins are recorded in ``asset_lineage`` and never fetched, bound or checked.

Every host that consumes inputs calls :func:`consume_inputs` before its env exists, supplying how its
processes agree on one identity (``train.py``: rank 0's, broadcast).
"""

import copy
import hashlib
import os
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dex_rl.utils.distributed import DistributedContext, distributed_phase
from fabrics_sim.utils.robot_trees import tree_dir

from dextrah.assets.tree_paths import TREE_REFERENCE_PREFIX, tree_path
from dextrah.assets.trees import (
    BUNDLE_KEY,
    AssetPinError,
    CheckpointAssets,
    check_pinned_root,
    checkpoint_assets,
    is_bundle_ref,
    pins_state,
)
from dextrah.deployment.checkpoint_metadata import sidecar_path

if TYPE_CHECKING:
    from dex_rl.config import TrainingRunConfig

TEACHER = "teacher"
INIT_POLICY = "init_policy"
ROLES = (TEACHER, INIT_POLICY)
# dex-rl reads a checkpoint's run config (a teacher's architecture) at this path from the
# checkpoint's own directory.
_RUN_CONFIG = Path("..", "configs", "dex_rl_exp.yaml")
_CHECKPOINT_SUFFIX = ".pth"


@dataclass(frozen=True)
class InputIdentity:
    """One consumed checkpoint's identity.

    Attributes:
        file: The resolved checkpoint's file name.
        sha256: :func:`snapshot_sha256` of the private copy: the checkpoint's bytes and those of
            the sidecar and run config read beside it.
    """

    file: str
    sha256: str


@dataclass(frozen=True)
class _Resolved:
    """One input as this process holds it: its private copy, and the pin of the store-hosted
    bundle it came from (``None`` for any other ref)."""

    file: str
    bundle: str | None


IdentityAgreement = Callable[[Callable[[], dict[str, InputIdentity]]], dict[str, InputIdentity]]
"""Given how this process identifies its inputs (resolving and copying them first), run it exactly
once and return the run's ``{role: identity}`` (one process's, the same on every process). Raises on
every process when any process fails to identify its inputs, or holds another sha256, naming both
digests."""


@dataclass(frozen=True)
class ResumeAssets:
    """The asset state of the checkpoint a run resumes.

    Attributes:
        checkpoint: The resumed checkpoint, named in errors.
        assets: Its recorded state; ``None`` for a checkpoint written before runs recorded pins.
    """

    checkpoint: str
    assets: CheckpointAssets | None


@dataclass(frozen=True)
class ConsumedInputs:
    """What :func:`consume_inputs` resolved.

    Attributes:
        files: Role -> this process's private copy of the resolved input, which it must load.
        lineage: The run's ``asset_lineage``: role -> ``{"checkpoint": {"ref", "file", "sha256"},
            "asset_pins", "asset_lineage"}``, ``sha256`` being the input's
            :attr:`InputIdentity.sha256`; ``checkpoint`` adds ``bundle: <root>`` for an input
            fetched from an HF-hosted bundle.
    """

    files: dict[str, str]
    lineage: dict[str, Any]

    def algorithm_config(self, exp: "TrainingRunConfig") -> "TrainingRunConfig":
        """A runtime copy naming private checkpoints and bound background images.

        ``exp`` keeps the refs, which the run records. Call it where the algorithm is assembled:
        env resolution rebinds attributes on ``exp`` (``env_info``, the resolved specs) that a copy
        taken earlier would not see.
        """
        algorithm_exp = copy.copy(exp)
        if TEACHER in self.files:
            algorithm_exp.teacher_ckpt = self.files[TEACHER]
        if INIT_POLICY in self.files:
            algorithm_exp.init_policy_ckpt = self.files[INIT_POLICY]
        embedding = runtime_embedding(exp.embedding)
        if embedding is not None:
            algorithm_exp.embedding = embedding
        return algorithm_exp


def runtime_embedding(embedding: dict[str, Any] | None) -> dict[str, Any] | None:
    """A copy of a run's ``embedding`` whose enabled background directory, an ``asset-tree://``
    reference, names the bound tree's path; ``None`` when ``embedding`` needs no change.

    Raises:
        ValueError: If the reference is malformed or would escape its tree.
        AssetPinError: If the referenced tree is not configured in this process.
    """
    if embedding is None or "augmentation" not in embedding:
        return None
    background = embedding["augmentation"]["background"]
    if not background["enabled"]:
        return None
    directory = background["dir"]
    if not (isinstance(directory, str) and directory.startswith(TREE_REFERENCE_PREFIX)):
        return None
    runtime = copy.deepcopy(embedding)
    runtime["augmentation"]["background"]["dir"] = str(tree_path(directory))
    return runtime


def consumed_refs(
    *, teacher_ckpt: str | None, init_policy_ckpt: str | None, consumes_teacher: bool
) -> dict[str, str]:
    """Role -> ref of the inputs a run consumes; a teacher its algorithm does not consume is none."""
    refs = {}
    if teacher_ckpt and consumes_teacher:
        refs[TEACHER] = teacher_ckpt
    if init_policy_ckpt:
        refs[INIT_POLICY] = init_policy_ckpt
    return refs


def consume_inputs(
    refs: Mapping[str, str],
    *,
    run_pins: Mapping[str, str],
    resume: ResumeAssets | None,
    resolve: Callable[[str], str],
    agree: IdentityAgreement,
    snapshot_dir: Path,
) -> ConsumedInputs:
    """Resolve each consumed input once, identify it and apply the post-training input rules.

    Args:
        refs: Role -> ref, from :func:`consumed_refs`.
        run_pins: The trees this run bound.
        resume: The resumed checkpoint's asset state, or ``None`` when the run is not a resume.
        resolve: Ref -> local file (dex-rl's ``resolve_checkpoint``), for every ref that is not a
            store root.
        agree: How this host's processes agree on one identity per input.
        snapshot_dir: An empty directory private to this process, alive while the run loads its
            inputs; each input is copied under ``<snapshot_dir>/<role>/``.

    Returns:
        The files to load and the run's ``asset_lineage``. A resume records the resumed
        checkpoint's entries, so the identity stays the one the run started from, the entry of
        an init policy the resume does not name (:func:`check_resumed_identity`) included.

    Raises:
        AssetPinError: If a process holds other bytes than the run's identity, a resume's input
            bytes changed or its lineage is missing, an input pins a shared tree differently, or a
            store root is unpinned or is not a checkpoint bundle.
        RuntimeError: From :func:`rank_zero_agreement`, on every other rank when one rank fails to
            resolve or copy its inputs (that rank raises its own error).
    """
    # ``agree`` runs ``identify`` exactly once, so a rank-local failure is agreed before any
    # collective. ``identify`` fills ``resolved`` with this process's copies: only their identities
    # cross ranks.
    resolved: dict[str, _Resolved] = {}

    def identify() -> dict[str, InputIdentity]:
        for role in ROLES:
            if role in refs:
                resolved[role] = resolve_input(refs[role], resolve, snapshot_dir / role)
        return {
            role: InputIdentity(Path(held.file).name, snapshot_sha256(held.file))
            for role, held in resolved.items()
        }

    identities = agree(identify)
    files = {role: held.file for role, held in resolved.items()}
    lineage = {}
    if resume is not None:
        check_resumed_identity(refs, identities, resume)
        # A resume keeps every entry its run started from: those of the inputs it consumes
        # (their bytes just matched) and an init policy it no longer names.
        if resume.assets is not None:
            lineage = dict(resume.assets.lineage)
    for role, path in files.items():
        recorded = checkpoint_assets(path)
        input_pins = recorded.pins if recorded is not None else {}
        check_shared_trees(run_pins, input_pins, role=role, ref=refs[role])
        if role in lineage:
            continue
        identity = {
            "ref": refs[role],
            "file": identities[role].file,
            "sha256": identities[role].sha256,
        }
        if resolved[role].bundle is not None:
            identity[BUNDLE_KEY] = resolved[role].bundle
        lineage[role] = {
            "checkpoint": identity,
            "asset_pins": pins_state(input_pins),
            "asset_lineage": recorded.lineage if recorded is not None else {},
        }
    return ConsumedInputs(files=files, lineage=lineage)


def rank_zero_agreement(dist_ctx: DistributedContext) -> IdentityAgreement:
    """The run's identity is rank 0's; a rank that fails to identify its inputs, consumes other
    roles, or holds other bytes (naming both digests) refuses, and every other rank refuses with
    it."""

    def agree(identify: Callable[[], dict[str, InputIdentity]]) -> dict[str, InputIdentity]:
        # A rank that fails here would never reach the broadcast the others wait in, so the
        # failure (interrupts included) is agreed first and every rank raises instead of hanging.
        with distributed_phase(dist_ctx, "asset input resolution"):
            local = identify()
        run = dist_ctx.broadcast_object(local)
        # Other roles are a difference like other bytes: it joins the same vote, so no rank
        # raises alone while the others wait in it.
        if set(local) != set(run):
            differing = [
                f"rank {dist_ctx.global_rank} consumes {sorted(local)}, rank 0 consumes "
                f"{sorted(run)}"
            ]
        else:
            differing = [
                f"the {role} on rank {dist_ctx.global_rank} is {local[role].file} "
                f"(sha256 {local[role].sha256}), rank 0's is {run[role].file} "
                f"(sha256 {run[role].sha256})"
                for role in sorted(run)
                if local[role].sha256 != run[role].sha256
            ]
        if dist_ctx.any_bool(bool(differing)):
            raise AssetPinError(
                "; ".join(differing)
                if differing
                else f"rank {dist_ctx.global_rank}: another rank consumes other inputs than "
                "rank 0, or other bytes for one (that rank names them)"
            )
        return run

    return agree


def resolve_input(ref: str, resolve: Callable[[str], str], directory: Path) -> _Resolved:
    """Copy the checkpoint ``ref`` names into ``directory``, with the files read beside it.

    An HF root is a checkpoint bundle, fetched at its immutable commit and copied from the
    Hub cache. Every other ref goes through ``resolve``.
    """
    if not is_bundle_ref(ref):
        return _Resolved(snapshot_checkpoint(resolve(ref), directory), bundle=None)
    check_pinned_root(ref, "a checkpoint bundle")
    folder = tree_dir(ref)
    checkpoints = sorted(folder.glob(f"nn/*{_CHECKPOINT_SUFFIX}"))
    if len(checkpoints) != 1:
        raise AssetPinError(
            f"{ref} is not a checkpoint bundle: a bundle holds exactly one "
            f"nn/<name>{_CHECKPOINT_SUFFIX} (with its sidecar and configs/dex_rl_exp.yaml), "
            f"found {[str(path.relative_to(folder)) for path in checkpoints]}"
        )
    checkpoint = str(checkpoints[0])
    missing = [
        os.path.relpath(path, folder)
        for path in (
            sidecar_path(checkpoint),
            os.path.normpath(checkpoints[0].parent / _RUN_CONFIG),
        )
        if not os.path.isfile(path)
    ]
    if missing:
        raise AssetPinError(
            f"{ref} is not a checkpoint bundle: {checkpoints[0].name} comes without {missing}, "
            "which a bundle holds beside it"
        )
    return _Resolved(snapshot_checkpoint(checkpoint, directory), bundle=ref)


def snapshot_checkpoint(path: str, directory: Path) -> str:
    """Copy a resolved checkpoint, with the files read beside it, into ``directory``.

    The resolved file can be a shared download that another process replaces at any time, so the
    run hashes and loads only this copy. The checkpoint's metadata sidecar and its run config are
    copied in the same layout when present, so whatever reads them beside the checkpoint reads
    the copies. A replacement while the three are copied can still pair files of two versions.

    Returns:
        The copied checkpoint, ``<directory>/nn/<file name>``.
    """
    source = Path(os.path.abspath(path))
    snapshot = directory / "nn" / source.name
    snapshot.parent.mkdir(parents=True)
    shutil.copyfile(source, snapshot)
    if os.path.isfile(sidecar_path(str(source))):
        shutil.copyfile(sidecar_path(str(source)), sidecar_path(str(snapshot)))
    run_config = source.parent / _RUN_CONFIG
    if run_config.is_file():
        (snapshot.parent / _RUN_CONFIG).parent.mkdir()
        shutil.copyfile(run_config, snapshot.parent / _RUN_CONFIG)
    return str(snapshot)


def snapshot_sha256(checkpoint: str) -> str:
    """One sha256 over a checkpoint and the files read beside it.

    Each present file enters as ``<role>\\0<its sha256>\\n``, its role ``checkpoint``, ``sidecar``
    or ``run_config``, so a sidecar or run config that differs, appears or goes missing changes the
    digest, and a file name never does.
    """
    beside = {
        "checkpoint": Path(checkpoint),
        "sidecar": Path(sidecar_path(checkpoint)),
        "run_config": Path(checkpoint).parent / _RUN_CONFIG,
    }
    digest = hashlib.sha256()
    for role, path in beside.items():
        if path.is_file():
            digest.update(f"{role}\0{_file_sha256(path)}\n".encode())
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_resumed_identity(
    refs: Mapping[str, str], identities: Mapping[str, InputIdentity], resume: ResumeAssets
) -> None:
    """Refuse a resume whose consumed inputs are not the bytes its run started from.

    The init policy only warm-starts a run; a resume restores its full state over it, so a
    resume need not name it again (``--stage <name> -- --resume=...``). A teacher is read for
    the whole run and must be named.

    Raises:
        AssetPinError: If the resumed checkpoint records no lineage while the run consumes an
            input, the run consumes an input its lineage does not record, its lineage records a
            teacher the run does not consume, or an input's sha256 changed.
    """
    if resume.assets is None:
        if refs:
            raise AssetPinError(
                f"--resume {resume.checkpoint} records no asset_lineage (it was written before "
                f"runs recorded their inputs), so asset_lineage.{', asset_lineage.'.join(refs)} "
                "is missing: no identity of the bytes it trained on exists. Resume it on a "
                "checkout of its training commit, or restart the run"
            )
        return
    recorded = resume.assets.lineage
    problems = []
    for role in ROLES:
        if role in refs and role not in recorded:
            problems.append(f"it records no asset_lineage.{role} for the {role} {refs[role]}")
        elif role == TEACHER and role in recorded and role not in refs:
            problems.append(f"it records asset_lineage.{role}, which this run does not consume")
        elif role in refs:
            started = recorded[role]["checkpoint"]["sha256"]
            if identities[role].sha256 != started:
                problems.append(
                    f"the {role} {refs[role]} now resolves to {identities[role].file} "
                    f"(sha256 {identities[role].sha256}), but the run started from "
                    f"{recorded[role]['checkpoint']['file']} (sha256 {started})"
                )
    if unknown := sorted(set(recorded) - set(ROLES)):
        problems.append(f"it records asset_lineage entries {unknown}, which no run consumes")
    if problems:
        raise AssetPinError(f"--resume {resume.checkpoint}: " + "; ".join(problems))


def check_shared_trees(
    run_pins: Mapping[str, str], input_pins: Mapping[str, str], *, role: str, ref: str
) -> None:
    """Refuse an input that pins a tree the run also pins at another root.

    Raises:
        AssetPinError: Naming each such tree, the input and both pins.
    """
    differing = [
        f"{tree}: the run pins {run_pins[tree]}, the {role} pins {input_pins[tree]}"
        for tree in sorted(set(run_pins) & set(input_pins))
        if run_pins[tree] != input_pins[tree]
    ]
    if differing:
        raise AssetPinError(
            f"the {role} {ref} was trained on other versions of trees this run reads; move the "
            "recipe and the input together, or retrain the input: " + "; ".join(differing)
        )
