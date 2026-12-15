"""A training run's asset pins: bound before its env, written into every checkpoint, checked on resume.

A run binds exactly its declared trees (:func:`dextrah.assets.trees.run_trees`). A fresh run takes
each immutable HF root from ``--asset_tree``, except a tree
fabrics-sim pins, which takes fabrics-sim's pin (:func:`dextrah.assets.trees.fabrics_tree_pins`)
and which ``--asset_tree`` never names. A resume takes every pin from the resumed checkpoint's
``asset_pins``, and an ``--asset_tree`` given must name the same root. Every checkpoint ``train.py`` writes carries ``extra_state.asset_pins`` (exactly the
bound trees) and ``extra_state.asset_lineage`` (one entry per consumed input,
:mod:`dextrah.training.asset_inputs`); dex-rl's host restore repeats the check
(:class:`AssetPinController`, and PBT's observer through :class:`AssetPinState`).
"""

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from dex_rl.utils.training_control import ControlResult, RolloutInfo, TrainingController

from dextrah.assets.trees import (
    ASSET_LINEAGE_KEY,
    ASSET_PINS_KEY,
    AssetPinError,
    bind_trees,
    check_declared,
    check_lineage,
    checkpoint_assets,
    fabrics_tree_pins,
    pins_from_state,
    pins_state,
    run_trees,
)
from dextrah.training.asset_inputs import ResumeAssets


@dataclass(frozen=True)
class RunAssets:
    """The trees a training run bound, and the resumed checkpoint's asset state.

    Attributes:
        pins: Exactly the run's declared trees, bound in this process.
        resume: The resumed checkpoint's asset state; ``None`` when the run is not a resume.
    """

    pins: dict[str, str]
    resume: ResumeAssets | None


def bind_run_trees(
    task_id: str,
    agent_cfg: Mapping[str, object],
    asset_roots: Mapping[str, str],
    *,
    resume_checkpoint: str | None,
    pinned_by: str,
) -> RunAssets:
    """Check the run's pins against its declared trees and bind them, before its env cfg exists.

    Args:
        task_id: The registered task.
        agent_cfg: The run's agent config (its top-level constants carry ``asset_trees``).
        asset_roots: ``--asset_tree`` roots, ``{tree: root}``.
        resume_checkpoint: The local resumed checkpoint file, or ``None``.
        pinned_by: What the roots come from on a fresh run (the recipe), named in errors.

    Raises:
        AssetPinError: If the roots name a tree fabrics-sim pins, the roots and fabrics-sim's pins
            or the resumed pins are not exactly the declared trees, or an ``--asset_tree`` root
            differs from the resumed pin.
    """
    declared = run_trees(task_id, agent_cfg)
    fabrics_pins = fabrics_tree_pins(declared)
    if restated := sorted(asset_roots.keys() & fabrics_pins.keys()):
        raise AssetPinError(
            f"--asset_tree names {', '.join(restated)}, which fabrics-sim's tree table pins; "
            "remove it from the recipe's assets: section"
        )
    if resume_checkpoint is None:
        check_declared(
            declared.keys() - fabrics_pins.keys(),
            asset_roots,
            what="--asset_tree",
            missing_hint="the recipe's assets: section names each tree the task and agent declare "
            "that fabrics-sim does not pin",
        )
        pins = {**asset_roots, **fabrics_pins}
        bind_trees(pins, pinned_by=pinned_by)
        return RunAssets(pins=pins, resume=None)

    recorded = checkpoint_assets(resume_checkpoint)
    pins = recorded.pins if recorded is not None else {}
    check_declared(
        declared,
        pins,
        what=f"--resume {resume_checkpoint} {ASSET_PINS_KEY}",
        missing_hint="it was trained before the tree was pinned and cannot be checked against it "
        "— retrain, or resume it on a checkout of its training commit",
    )
    if undeclared := sorted(asset_roots.keys() - declared.keys()):
        raise AssetPinError(
            f"--asset_tree names {', '.join(undeclared)}, which the run does not declare"
        )
    if differing := [
        f"{tree}: --asset_tree names {root}, the checkpoint pins {_pin_text(pins[tree])}"
        for tree, root in sorted(asset_roots.items())
        if root != pins[tree]
    ]:
        raise AssetPinError(
            f"--resume {resume_checkpoint} is pinned to other roots: " + "; ".join(differing)
        )
    bind_trees(pins, pinned_by=resume_checkpoint)
    return RunAssets(pins=pins, resume=ResumeAssets(resume_checkpoint, recorded))


@dataclass(frozen=True)
class AssetPinState:
    """The asset state every checkpoint of a run carries.

    Attributes:
        pins: The trees the run bound.
        lineage: The run's ``asset_lineage``.
    """

    pins: dict[str, str]
    lineage: dict[str, Any]

    def extra_state(self) -> dict[str, Any]:
        """The checkpoint's ``asset_pins`` and ``asset_lineage`` keys."""
        return {
            ASSET_PINS_KEY: pins_state(self.pins),
            ASSET_LINEAGE_KEY: copy.deepcopy(self.lineage),
        }

    def check_restored(self, extra_state: Mapping[str, Any] | None) -> None:
        """Refuse restored host state whose pins or input identities are not this run's.

        A checkpoint written before runs recorded pins (no ``extra_state``, or one without
        ``asset_pins``) restores as no pins and no lineage.

        Raises:
            AssetPinError: Naming each differing tree and input with both values.
        """
        if extra_state is None or ASSET_PINS_KEY not in extra_state:
            restored_pins, restored_lineage = {}, {}
        else:
            restored_pins = pins_from_state(extra_state[ASSET_PINS_KEY], source="restored state")
            restored_lineage = extra_state[ASSET_LINEAGE_KEY]
            check_lineage(restored_lineage, source="restored state", key=ASSET_LINEAGE_KEY)
        problems = [
            f"{ASSET_PINS_KEY}.{tree}: restored {_pin_text(restored_pins.get(tree))}, "
            f"bound {_pin_text(self.pins.get(tree))}"
            for tree in sorted(restored_pins.keys() | self.pins.keys())
            if restored_pins.get(tree) != self.pins.get(tree)
        ]
        problems += [
            f"{ASSET_LINEAGE_KEY}.{role}: restored {_input_text(restored_lineage.get(role))}, "
            f"this run {_input_text(self.lineage.get(role))}"
            for role in sorted(restored_lineage.keys() | self.lineage.keys())
            if _input_sha256(restored_lineage.get(role)) != _input_sha256(self.lineage.get(role))
        ]
        if problems:
            raise AssetPinError(
                "the restored checkpoint's asset state is not this run's: " + "; ".join(problems)
            )


def _pin_text(pin: str | None) -> str:
    return "nothing" if pin is None else pin


def _input_sha256(entry: Mapping[str, Any] | None) -> str | None:
    return None if entry is None else entry["checkpoint"]["sha256"]


def _input_text(entry: Mapping[str, Any] | None) -> str:
    if entry is None:
        return "nothing"
    return f"{entry['checkpoint']['file']} (sha256 {entry['checkpoint']['sha256']})"


class AssetPinController(TrainingController):
    """Writes the run's asset state into every checkpoint of a non-PBT run and checks it on
    resume; it never stops training."""

    def __init__(self, state: AssetPinState) -> None:
        self.state = state

    def after_rollout(self, rollout: RolloutInfo) -> ControlResult:
        return ControlResult()

    def checkpoint_extra_state(self) -> dict[str, Any]:
        return self.state.extra_state()

    def restore_checkpoint_extra_state(self, state: dict[str, Any] | None) -> None:
        self.state.check_restored(state)


def record_asset_pins_in_wandb(pins: Mapping[str, str]) -> None:
    """Add ``assets.<tree>`` immutable roots to the active wandb run's
    config, for search; the checkpoint stays authoritative. No-op when wandb is off.

    Only the historical ``{root, manifest_sha256}`` record of these same roots, written before
    roots were plain strings, may be rewritten in the current form. wandb refuses any other
    change, such as a reused run id bound to different roots.
    """
    import wandb

    if wandb.run is not None:
        state = pins_state(pins)
        recorded = wandb.run.config.get("assets")
        wandb.run.config.update(
            {"assets": state}, allow_val_change=_is_historical_record_of(recorded, state)
        )


def _is_historical_record_of(recorded: Mapping[str, Any] | None, state: Mapping[str, str]) -> bool:
    if recorded is None or recorded.keys() != state.keys():
        return False
    for tree, entry in recorded.items():
        if not isinstance(entry, Mapping) or entry["root"] != state[tree]:
            return False
    return True
