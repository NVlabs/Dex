"""Resolve portable cfg references through the run's immutable HF pins.

A cfg spells a file in a tree as ``tree_reference(tree, relative)``; a cfg check calls
``check_file_reference``; a reader resolves any cfg value with ``local_path`` and a file
it names itself with ``tree_file``.
"""

import os
from pathlib import Path

from dextrah.assets.trees import tree_root

# A value in this scheme is a tree reference, malformed or not: checking and resolving both
# refuse a malformed one rather than treat it as a local path.
TREE_SCHEME = "asset-tree:"
TREE_REFERENCE_PREFIX = f"{TREE_SCHEME}//"

# The trees the program scene and sensor readers read by name. A task that builds such a
# reader declares the tree (``TaskEntry.asset_trees``); its entry point binds it.
KUKA_ALLEGRO_USD_TREE = "kuka_allegro_usd"
VISDEX_OBJECTS_TREE = "visdex_objects"
CUBE_ASSETS_TREE = "cube_assets"
SCENE_OBJECTS_TREE = "scene_objects"
DISTILLATION_TEXTURES_TREE = "distillation_textures"
RIZON_SHARPA_TACTILE_TREE = "rizon_sharpa_tactile"
FMB_OBJECTS_TREE = "fmb_objects"
REST_POSES_TREE = "rest_poses"
LW_TEST_TUBE_TREE = "lw_test_tube_insertion_rl"
BOOKSHELF_SHOE_TREE = "bookshelf_design12_s09_shoe_placement_rl"
MOTOR_ROTOR_TREE = "micro_motor_rotor_stator_insertion_rl"
PLUG_SOCKET_TREE = "plug_socket_insertion_rl"
# fabrics-sim's world primitives: a fabric world's boxes load their collision mesh from it.
# fabrics-sim pins it (``dextrah.assets.trees.fabrics_tree_pins``), as it pins each robot tree.
FABRICS_OBJECTS_TREE = "fabrics_objects"


def tree_reference(tree: str, relative: str) -> str:
    """The portable cfg reference ``asset-tree://<tree>/<relative>``, resolved by ``tree_path``.

    Args:
        tree: A tree name (one path segment).
        relative: A nonempty normalized POSIX path inside the tree.

    Raises:
        ValueError: The tree name holds a ``/``, or the reference is malformed or would
            escape the tree.
    """
    if "/" in tree:
        raise ValueError(f"tree name {tree!r} holds a '/'")
    reference = f"{TREE_REFERENCE_PREFIX}{tree}/{relative}"
    split_tree_reference(reference)
    return reference


def split_tree_reference(reference: str) -> tuple[str, str]:
    """Split ``asset-tree://<tree>/<relpath>`` into its tree and path without resolving it.

    Args:
        reference: A tree name followed by a nonempty normalized POSIX relative path.

    Raises:
        ValueError: The reference is malformed or would escape the tree.
    """
    if not reference.startswith(TREE_REFERENCE_PREFIX):
        raise ValueError(f"expected {TREE_REFERENCE_PREFIX}<tree>/<relpath>, got {reference!r}")
    tree, separator, relative = reference[len(TREE_REFERENCE_PREFIX) :].partition("/")
    # An empty, "." or ".." segment covers an empty, absolute, unnormalized or escaping relpath.
    if (
        tree in ("", ".", "..")
        or not separator
        or any(
            character in reference[len(TREE_REFERENCE_PREFIX) :]
            for character in ("\\", "?", "#", "\x00")
        )
        or any(part in ("", ".", "..") for part in relative.split("/"))
    ):
        raise ValueError(f"invalid asset tree reference {reference!r}")
    return tree, relative


def check_file_reference(value: str, what: str) -> None:
    """Check a cfg file field without resolving a tree the run has not bound yet.

    A tree reference is checked lexically; its file is read once the entry point binds
    the tree. Any other value must name an existing local file.

    Args:
        value: An ``asset-tree://`` reference or a local file path.
        what: The field the value comes from, for the error message.

    Raises:
        ValueError: A tree reference is malformed.
        FileNotFoundError: A local path names no file.
    """
    if value.startswith(TREE_SCHEME):
        try:
            split_tree_reference(value)
        except ValueError as error:
            raise ValueError(f"{what}: {error}") from error
    elif not os.path.isfile(value):
        raise FileNotFoundError(f"{what}: no file at {value!r}")


def tree_path(reference: str) -> Path:
    """Resolve ``asset-tree://<tree>/<relpath>`` without changing the recorded cfg.

    Args:
        reference: A tree name followed by a nonempty normalized POSIX relative path.

    Raises:
        ValueError: The reference is malformed or would escape the tree.
        AssetPinError: The entry point did not configure the named tree.
    """
    tree, relative = split_tree_reference(reference)
    return tree_root(tree) / relative


def tree_file(tree: str, relative: str) -> Path:
    """``tree_path`` of ``asset-tree://<tree>/<relative>``."""
    return tree_path(tree_reference(tree, relative))


def local_path(value: str) -> str:
    """Resolve tree references and preserve paths handled by the simulator.

    Args:
        value: An ``asset-tree://`` reference, filesystem path or simulator URI
            (for example ``omniverse://``). Only the tree scheme is interpreted here.

    Returns:
        The bound tree's local path, or the original non-tree value.

    Raises:
        ValueError: An asset-tree reference is malformed.
        AssetPinError: The named tree is not configured.
    """
    if value.startswith(TREE_SCHEME):
        return str(tree_path(value))
    return value
