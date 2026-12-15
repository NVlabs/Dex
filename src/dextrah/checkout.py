"""The checkout the running code was imported from, and the rules built on it:
``checkout_root`` is a plain accessor; ``check_launch_checkout`` refuses a launch that would
read another checkout's (or no checkout's) code, recipes and configs; and
``check_dex_tensors_beside_dextrah``, which importing ``dextrah`` runs, refuses an engine that is
not the one shipped with this ``dextrah``."""

import importlib.util
from pathlib import Path

import dextrah

# The one spelling of the src/ layout: the root climb, the launch gate and assets.paths.package_file
# derive from it, so a layout change edits only this line.
PACKAGE_IN_CHECKOUT = Path("src", "dextrah")


def _package_dir() -> Path:
    return Path(dextrah.__file__).resolve().parent


def checkout_root() -> Path:
    """The root of the checkout ``dextrah`` was imported from: the package is
    ``<root>/src/dextrah`` in a source install (editable, or ``src/`` on PYTHONPATH), which is
    how every launcher and the training images run. For any other install the result names no
    checkout; ``check_launch_checkout`` refuses a launch there."""
    # One level up per part of the package's path in the checkout; parents[0] is the first.
    return _package_dir().parents[len(PACKAGE_IN_CHECKOUT.parts) - 1]


def check_dex_tensors_beside_dextrah() -> None:
    """Refuse a process whose ``dex_tensors`` is not the one that ships with its ``dextrah``.

    The engine ships next to the nodes that run on it: ``dex_tensors`` is the sibling package
    directory of the imported ``dextrah`` (``src/`` in a checkout, ``site-packages/`` in an
    install). Another copy earlier on ``sys.path`` (a separately installed dex-tensors, or a
    dex-tensors checkout on PYTHONPATH, as older robot images and dev containers set it) would run
    its engine under these nodes.

    Raises:
        ImportError: ``dex_tensors`` resolves anywhere but next to the imported ``dextrah``.
    """
    # Resolved like ``found``: a symlinked src/dex_tensors is this checkout's copy, not another one.
    own = (_package_dir().parent / "dex_tensors" / "__init__.py").resolve()
    spec = importlib.util.find_spec("dex_tensors")
    if spec is None or spec.origin is None:
        raise ImportError(
            f"dex_tensors is not importable as a package; it ships with this dextrah at "
            f"{own.parent}, which an install must include (pyproject.toml packages)."
        )
    found = Path(spec.origin).resolve()
    if found != own:
        raise ImportError(
            f"dex_tensors is imported from {found}, not from {own.parent}, the copy that ships "
            "with this dextrah. Remove the other copy: `pip uninstall dex-tensors` if it was "
            "installed, or its directory from PYTHONPATH."
        )


def check_launch_checkout(cwd: Path) -> None:
    """Refuse a launch that would not read the checkout it was started for.

    A launcher resolves recipes, configs and caches against ``checkout_root()``, so ``dextrah``
    must come from a checkout's ``src/``. And ``python -m`` puts the working directory first on
    ``sys.path``, but a checkout's root holds no package (it is under ``src/``), so a launch from
    a worktree or a second checkout imports the installed checkout instead and would use code
    and files the caller did not mean.

    Args:
        cwd: The directory the launch was started from.

    Raises:
        SystemExit: ``dextrah`` is not imported from a checkout's ``src/``, or ``cwd`` holds
            ``src/dextrah/__init__.py`` and is not the checkout ``dextrah`` was imported from.
    """
    package = _package_dir()
    root = checkout_root()
    if package != root / PACKAGE_IN_CHECKOUT:
        raise SystemExit(
            f"dextrah is imported from {package}, not from a dex checkout's src/; "
            "a launcher needs a source checkout (`pip install -e <checkout>`, or "
            "PYTHONPATH=<checkout>/src)."
        )
    if not (cwd / PACKAGE_IN_CHECKOUT / "__init__.py").is_file() or cwd.samefile(root):
        return
    cwd = cwd.resolve()
    raise SystemExit(
        f"{cwd} is a dex checkout, but dextrah was imported from {root}, whose "
        f"code, recipes and configs this launch would use. Launch from that checkout, or put "
        f"this one first: PYTHONPATH={cwd / PACKAGE_IN_CHECKOUT.parent}."
    )
