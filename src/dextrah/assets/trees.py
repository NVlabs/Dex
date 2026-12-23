"""The immutable HF roots a run reads and records in its checkpoints.

A program task declares the store trees it reads in its ``TaskEntry``
(``asset_trees={"<tree>": TreeUse(robot=...)}``), which its gym registration carries as the
``asset_trees`` kwarg; ``robot`` marks a tree its deployed robot process also reads, every other
tree is read only in the simulator. An agent config declares
the trees its algorithm reads (``asset_trees: [<tree>, ...]`` at its top level; dex-rl records
the list in the run's ``dex_rl_exp.yaml`` like any other top-level constant); those are read only
in training's algorithm assembly. A run's declared trees are the union of its task's and its agent
config's. A recipe names each declared tree's dataset, full commit and folder (``assets:``), rendered as
``--asset_tree=<tree>=<root>``, except a tree fabrics-sim pins: its robot models and world
primitives (``fabrics_sim.utils.robot_trees``), which fabrics-sim's readers open by name and whose
pins move with them, are pinned by fabrics-sim's table, never restated in a recipe. A checkpoint
records ``{tree: root}`` under ``extra_state.asset_pins``. Historical HF records with a
manifest digest are read by their immutable root.

``fabrics_sim.utils.robot_trees.tree_dir`` fetches through Hugging Face's cache, whose files it
trusts as written (``hf cache verify`` checks them against the Hub). An entry point
sets the run's plain name-to-root mapping; readers ask ``tree_root(name)``. Fabrics-sim reads
its own table, so its checkpoint pins must agree with the installed checkout.

Torch- and Isaac-free, so the recipe launcher can import it.
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fabrics_sim.utils.robot_trees import parse_pin, robot_tree_pins, tree_dir
from huggingface_hub.errors import RepositoryNotFoundError

from dextrah.assets import ASSET_TREE_FLAG

TASK_TREES_KWARG = "asset_trees"
AGENT_TREES_KEY = "asset_trees"
ASSET_PINS_KEY = "asset_pins"
ASSET_LINEAGE_KEY = "asset_lineage"
_EXTRA_STATE_KEY = "extra_state"
_LINEAGE_ENTRY_KEYS = frozenset({"checkpoint", ASSET_PINS_KEY, ASSET_LINEAGE_KEY})
_IDENTITY_KEYS = frozenset({"ref", "file", "sha256"})
# A consumed input fetched from a store-hosted checkpoint bundle also records the bundle's pin.
BUNDLE_KEY = "bundle"
_SHA256 = re.compile(r"[0-9a-f]{64}")
# One path segment that is neither '.' nor '..', so a root pasted without its name never passes.
_TREE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
TREE_NAME_RULE = "starts with a letter or digit; the rest are letters, digits, '_', '.' or '-'"
_PIN_KEYS = frozenset({"root", "manifest_sha256"})
_RETIRED_SCHEMES = ("swift://", "s3://")
_run_pins: dict[str, str] = {}


class AssetPinError(ValueError):
    """A run's declared trees, its recipe's roots and a checkpoint's pins disagree."""


def refuse_asset_tree_override(tokens: Sequence[str]) -> None:
    """Refuse launch overrides of the agent's authored tree declaration.

    Trees are bound from the authored yaml; a token would change only the recorded
    declaration, which replay and deployment check against the checkpoint's pins.

    Raises:
        AssetPinError: a token overrides ``asset_trees``.
    """
    if any(token.partition("=")[0] == AGENT_TREES_KEY for token in tokens):
        raise AssetPinError(
            f"{AGENT_TREES_KEY} is the agent yaml's declaration of the trees its algorithm reads; "
            "a launch token cannot override it"
        )


@dataclass(frozen=True)
class TreeUse:
    """How a task reads one declared tree.

    Attributes:
        robot: The deployed robot process reads it too (the robot tree's USD, URDF and collision
            spheres); otherwise only the simulator does.
    """

    robot: bool

    def __post_init__(self) -> None:
        if not isinstance(self.robot, bool):
            raise TypeError(f"TreeUse.robot must be a bool, got {self.robot!r}")


def task_trees(task_id: str) -> dict[str, TreeUse]:
    """The trees task ``task_id`` declares in its gym registration; a task that names none reads
    no store tree. The task must already be registered.

    Raises:
        TypeError: If the declaration is not a mapping of tree names to ``TreeUse``.
    """
    import gymnasium as gym

    kwargs = gym.spec(task_id).kwargs
    if TASK_TREES_KWARG not in kwargs:
        return {}
    declared = kwargs[TASK_TREES_KWARG]
    if not isinstance(declared, Mapping) or not all(
        isinstance(tree, str) and tree and isinstance(use, TreeUse)
        for tree, use in declared.items()
    ):
        raise TypeError(
            f"{task_id}: {TASK_TREES_KWARG} must map tree names to TreeUse, got {declared!r}"
        )
    return dict(declared)


def agent_trees(agent_cfg: Mapping[str, object]) -> list[str]:
    """The trees an agent config (or a run's recorded ``dex_rl_exp.yaml``) declares; one that
    names none reads no store tree.

    Raises:
        TypeError: If ``asset_trees`` is not a list of distinct tree names.
    """
    if AGENT_TREES_KEY not in agent_cfg:
        return []
    declared = agent_cfg[AGENT_TREES_KEY]
    if (
        not isinstance(declared, list)
        or not all(isinstance(tree, str) and tree for tree in declared)
        or len(set(declared)) != len(declared)
    ):
        raise TypeError(
            f"{AGENT_TREES_KEY} must be a list of distinct tree names, got {declared!r}"
        )
    return list(declared)


def run_trees(task_id: str, agent_cfg: Mapping[str, object]) -> dict[str, TreeUse]:
    """A run's declared trees: its task's, and its agent config's (read only in training).

    A tree both declare (a vision student's textures read by sim nodes and backgrounds read by
    algorithm assembly) is one tree, its ``robot`` mark the task's.
    """
    return {
        **{tree: TreeUse(robot=False) for tree in agent_trees(agent_cfg)},
        **task_trees(task_id),
    }


def fabrics_tree_pins(declared: Iterable[str]) -> dict[str, str]:
    """The pins fabrics-sim's tree table holds for those of the ``declared`` trees it names.

    Raises:
        ValueError: If fabrics-sim's table is malformed.
    """
    table = robot_tree_pins()
    return {tree: table[tree] for tree in declared if tree in table}


def is_tree_name(tree: object) -> bool:
    """Whether ``tree`` is a tree name: a string of ``TREE_NAME_RULE``."""
    return isinstance(tree, str) and _TREE_NAME.fullmatch(tree) is not None


def parse_asset_tree_flags(values: Iterable[str]) -> dict[str, str]:
    """Read ``--asset_tree=<tree>=<root>`` values into ``{tree: root}``.

    Raises:
        AssetPinError: If a value is not ``<tree>=<root>``, a tree is named twice, or a root is not
            an immutable HF root.
    """
    roots: dict[str, str] = {}
    for value in values:
        tree, root = split_asset_tree_value(value)
        if tree in roots:
            raise AssetPinError(f"--{ASSET_TREE_FLAG} names tree {tree} twice")
        roots[tree] = check_pinned_root(root, f"--{ASSET_TREE_FLAG} {tree}")
    return roots


def split_asset_tree_value(value: str) -> tuple[str, str]:
    """Split one ``--asset_tree`` value ``<tree>=<root>`` into its tree and root.

    Raises:
        AssetPinError: If the value is not ``<tree>=<root>`` with ``<tree>`` a tree name
            (:func:`is_tree_name`). The message never repeats the value, because a root can hold a
            credential, and a root with an ``=`` in it splits there.
    """
    tree, _, root = value.partition("=")
    if not is_tree_name(tree) or not root:
        raise AssetPinError(
            f"--{ASSET_TREE_FLAG} takes <tree>=<root>, <tree> {TREE_NAME_RULE}; the value is not "
            "repeated here because it may hold a secret"
        )
    return tree, root


def is_bundle_ref(ref: str) -> bool:
    """Whether a consumed checkpoint ref names a store root (a checkpoint bundle), not a local
    file or a wandb ref."""
    return "://" in ref


def check_pinned_root(root: str, label: str) -> str:
    """Validate a dataset, full commit and folder without fetching or echoing malformed input.

    Raises:
        AssetPinError: The root is not an immutable Hugging Face dataset pin.
    """
    try:
        parse_pin(root)
    except ValueError as error:
        raise AssetPinError(f"{label}: {error}") from None
    return root


def check_declared(
    declared: Iterable[str], named: Iterable[str], *, what: str, missing_hint: str
) -> None:
    """Refuse unless ``named`` is exactly the ``declared`` trees, naming each missing and extra one.

    Args:
        declared: The run's declared trees.
        named: The trees a recipe, flag set or checkpoint names.
        what: What names them, in the message (``"--asset_tree"``, ``"<ckpt> asset_pins"``).
        missing_hint: Appended after the missing trees (how to supply them).

    Raises:
        AssetPinError: If any declared tree is missing or any named tree is undeclared.
    """
    declared, named = set(declared), set(named)
    problems = []
    if missing := sorted(declared - named):
        problems.append(f"{what} names no {', '.join(missing)} (declared); {missing_hint}")
    if extra := sorted(named - declared):
        problems.append(f"{what} names {', '.join(extra)}, which the run does not declare")
    if problems:
        raise AssetPinError("; ".join(problems))


def bind_trees(pins: Mapping[str, str], *, pinned_by: str) -> None:
    """Fetch the run's trees, then replace its plain name-to-pin mapping.

    Validate all identities before fetching. Fabrics-sim readers use their own table, so its
    trees must match that checkout. A refusal leaves the previous run's mapping intact.

    Raises:
        AssetPinError: A pin is malformed or differs from fabrics-sim's table.
    """
    table = robot_tree_pins()
    for tree, root in pins.items():
        check_pinned_root(root, f"{pinned_by}: {tree}")
        if tree in table and root != table[tree]:
            raise AssetPinError(
                f"{pinned_by}: {tree} pins {root}, fabrics-sim pins {table[tree]}; "
                "resume on a checkout of its training commit"
            )
    for root in pins.values():
        tree_dir(root)
    _run_pins.clear()
    _run_pins.update(pins)


def tree_root(tree: str) -> Path:
    """Resolve a tree the entry point declared for this run.

    Raises:
        AssetPinError: The run has no pin for the tree.
    """
    if tree not in _run_pins:
        raise AssetPinError(
            f"asset tree {tree} is not bound in this run; the entry point must bind it"
        )
    return tree_dir(_run_pins[tree])


def pinned_file(reference: str) -> Path:
    """The local file ``<root>/<file>`` of a folder a record pins itself.

    A run's trees are named by its recipe before its env cfg exists. A record selected with
    that cfg (a preset) states its own root instead, and its file is fetched through the same
    cache when first read.

    Args:
        reference: An immutable HF root followed by one file name.

    Raises:
        AssetPinError: The root is not an immutable HF dataset pin, this login cannot read
            its dataset, or its folder holds no such file.
    """
    root, _, name = reference.rpartition("/")
    check_pinned_root(root, "pinned file")
    try:
        folder = tree_dir(root)
    except RepositoryNotFoundError:
        raise AssetPinError(
            f"{root} is not readable with this Hugging Face login: a private dataset needs "
            "an account with access to it and `hf auth login` or HF_TOKEN"
        ) from None
    path = folder / name
    if not path.is_file():
        raise AssetPinError(f"{root} holds no file {name}")
    return path


def pins_state(pins: Mapping[str, str]) -> dict[str, str]:
    """The portable checkpoint form: ``{tree: hf://datasets/repo@commit/folder}``."""
    return dict(sorted(pins.items()))


def pins_from_state(state: object, *, source: str) -> dict[str, str]:
    """Read root strings, or historical HF records carrying a manifest digest.

    Raises:
        AssetPinError: The record is malformed or uses a retired storage backend.
    """
    if not isinstance(state, Mapping):
        raise AssetPinError(f"{source}: {ASSET_PINS_KEY} must be a mapping")
    table = robot_tree_pins()
    pins = {}
    for tree, entry in state.items():
        if not is_tree_name(tree):
            raise AssetPinError(f"{source}: {ASSET_PINS_KEY} has an invalid tree name")
        current = table[tree] if tree in table else "the current recipe's assets entry"
        pins[tree] = pin_from_entry(
            entry, label=f"{source}: {ASSET_PINS_KEY}.{tree}", current=current
        )
    return pins


def pin_from_entry(entry: object, *, label: str, current: str) -> str:
    """Read a root string or a historical ``{root, manifest_sha256}`` HF entry.

    The immutable commit remains the content identity of a historical record.

    Args:
        entry: The recorded root or historical record.
        label: Names the entry in a refusal.
        current: Where today's pin of the entry is, named when a retired store is refused.

    Raises:
        AssetPinError: The entry is malformed, uses a retired store or has no immutable HF root.
    """
    if isinstance(entry, Mapping) and set(entry) == _PIN_KEYS:
        digest = entry["manifest_sha256"]
        if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
            raise AssetPinError(f"{label}: historical manifest_sha256 must be 64 lowercase hex")
        entry = entry["root"]
    if not isinstance(entry, str):
        raise AssetPinError(f"{label} must be an HF root string or a historical pin record")
    if entry.startswith(_RETIRED_SCHEMES):
        raise AssetPinError(
            f"{label} uses retired storage; current pin: {current}; "
            "retrain, or resume on the training commit"
        )
    return check_pinned_root(entry, label)


@dataclass(frozen=True)
class CheckpointAssets:
    """The asset state a checkpoint records.

    Attributes:
        pins: The trees its run bound.
        lineage: Its ``asset_lineage``: one entry per input the run consumed.
    """

    pins: dict[str, str]
    lineage: dict[str, Any]


def checkpoint_assets(checkpoint: str) -> CheckpointAssets | None:
    """The asset state of the local checkpoint file ``checkpoint``.

    Returns:
        ``None`` for a checkpoint written before runs recorded pins (no ``extra_state``, or one
        without ``asset_pins``): no pins and no lineage.

    Raises:
        AssetPinError: If the recorded state is malformed.
    """
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if _EXTRA_STATE_KEY not in state or ASSET_PINS_KEY not in state[_EXTRA_STATE_KEY]:
        return None
    extra = state[_EXTRA_STATE_KEY]
    if ASSET_LINEAGE_KEY not in extra:
        raise AssetPinError(
            f"{checkpoint}: {_EXTRA_STATE_KEY} has {ASSET_PINS_KEY} but no {ASSET_LINEAGE_KEY}"
        )
    check_lineage(extra[ASSET_LINEAGE_KEY], source=checkpoint, key=ASSET_LINEAGE_KEY)
    return CheckpointAssets(
        pins=pins_from_state(extra[ASSET_PINS_KEY], source=checkpoint),
        lineage=extra[ASSET_LINEAGE_KEY],
    )


def check_lineage(lineage: object, *, source: str, key: str) -> None:
    """Refuse an ``asset_lineage`` any of whose entries, nested ones included, lacks the identity
    ``{"checkpoint": {"ref", "file", "sha256"}, "asset_pins", "asset_lineage"}``; an input fetched
    from an HF-hosted bundle adds ``checkpoint.bundle: <root>``.

    Raises:
        AssetPinError: Naming ``source`` and the entry's key path.
    """
    if not isinstance(lineage, Mapping):
        raise AssetPinError(f"{source}: {key} must be a mapping, got {lineage!r}")
    for role, entry in lineage.items():
        path = f"{key}.{role}"
        if not isinstance(entry, Mapping) or set(entry) != _LINEAGE_ENTRY_KEYS:
            raise AssetPinError(
                f"{source}: {path} must be exactly {sorted(_LINEAGE_ENTRY_KEYS)}, got {entry!r}"
            )
        identity = entry["checkpoint"]
        if (
            not isinstance(identity, Mapping)
            or set(identity) - {BUNDLE_KEY} != _IDENTITY_KEYS
            or not all(
                isinstance(identity[field], str) and identity[field] for field in _IDENTITY_KEYS
            )
            or not _SHA256.fullmatch(identity["sha256"])
        ):
            raise AssetPinError(
                f"{source}: {path}.checkpoint must be {sorted(_IDENTITY_KEYS)} with a hex sha256, "
                f"and {BUNDLE_KEY!r} for a store-hosted bundle, got {identity!r}"
            )
        if BUNDLE_KEY in identity:
            pin_from_entry(
                identity[BUNDLE_KEY],
                label=f"{source}: {path}.checkpoint.{BUNDLE_KEY}",
                current="the current recipe's checkpoint bundle",
            )
        pins_from_state(entry[ASSET_PINS_KEY], source=f"{source} {path}")
        check_lineage(entry[ASSET_LINEAGE_KEY], source=source, key=f"{path}.{ASSET_LINEAGE_KEY}")
