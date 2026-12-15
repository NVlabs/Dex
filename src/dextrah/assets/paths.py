"""Filesystem roots of the assets this package reads at runtime."""

import os

import dextrah
from dextrah.checkout import PACKAGE_IN_CHECKOUT

DEXTRAH_ROOT = os.path.dirname(dextrah.__file__)


def _escapes_package(inside: str) -> bool:
    """Whether ``inside``, a normalized path below a package directory, names a file outside
    the package: ``..`` past it, or a second ``/`` making the rest absolute."""
    return os.path.isabs(inside) or inside.split(os.sep)[0] == ".."


def package_file(path: str) -> str:
    """``path`` with a repo-relative spelling of a package file resolved inside the package.

    Recipes name package files from the checkout root (``src/dextrah/...``), and a run replays
    such values from its ``env_hydra_args.txt`` spelled for the layout it trained under: a run
    recorded with the package at the checkout root spells ``dextrah/...``, accepted for as long
    as such runs are deployed. Either spelling names the same file inside the package, wherever
    the process runs; any other path is returned unchanged.

    Raises:
        ValueError: ``path`` has a package prefix but leaves the package (``..``, or a second
            ``/`` making the rest absolute).
    """
    for prefix in (f"{PACKAGE_IN_CHECKOUT.as_posix()}/", f"{PACKAGE_IN_CHECKOUT.name}/"):
        if path.startswith(prefix):
            inside = os.path.normpath(path[len(prefix) :])
            if _escapes_package(inside):
                raise ValueError(f"{path!r} names no file inside the package")
            return os.path.join(DEXTRAH_ROOT, inside)
    return path
