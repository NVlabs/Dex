"""Program-builder registry: the one sanctioned crossing from cold to hot.

The hot zone (``dextrah.tasks``) may import the cold
framework freely; cold code must NEVER import the hot zone — that one-way
arrow is what makes whole-subtree snapshot reload (hot code push) sound by
construction: nothing outside the subtree can hold a stale binding to code
inside it. The crossing happens here instead, by NAME at graph-BUILD time:

- hot builders self-register at import via ``register_program_builder``;
- cold callers (env cfgs, GraphHost) call ``get_program_builder(name)``
  when they BUILD, never caching the callable at cfg-import time — a
  cached callable would silently pin pre-push code and break swap
  freshness (enforced by tests/test_hot_cold_contract.py).

Snapshot semantics: a hot-code-push loader imports the entire task
subtree as a fresh versioned package (``dexhot_<commithash>``); the
builders re-register the same names as they import. Re-registration
REPLACES silently — that is the loader's normal path, not a collision
(a debug log records the churn for ledger forensics). Boot uses the same
mechanism: the first lookup of an unregistered name imports the installed
task package once, so the graph is always built from exactly one version
of the behavior layer.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


_INSTALLED_TASK_PACKAGE = "dextrah.tasks"
_SNAPSHOT_PREFIX = "dexhot_"


def _is_snapshot_module(module: str) -> bool:
    return module.startswith(_SNAPSHOT_PREFIX)


@dataclass(frozen=True)
class BuilderRegistration:
    """What /behavior/status and the swap ledger report about a builder:
    ``module`` distinguishes an installed-tree registration from a
    snapshot (``dexhot_<hash>...``) one."""

    name: str
    module: str
    qualname: str
    builder: Callable[..., Any]


_REGISTRY: dict[str, BuilderRegistration] = {}


def register_program_builder(name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator: register a program builder under ``name``.

    Replaces silently on re-registration — every snapshot load re-imports
    the hot subtree and the builders re-register their names.
    """

    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        prev = _REGISTRY.get(name)
        # Downgrade guard: an INSTALLED-tree registration never replaces
        # a live snapshot one. Without this, any code path that imports
        # the installed task package after a push (e.g. the boot fallback
        # below on a typo'd lookup) would silently revert every builder
        # while the ledger still reports dexhot_<hash> — the exact
        # silent-staleness class hot code push exists to kill. Deliberate
        # reverts push an older-hash snapshot; they never come from the
        # installed tree.
        if (
            prev is not None
            and _is_snapshot_module(prev.module)
            and not _is_snapshot_module(fn.__module__)
        ):
            logger.warning(
                "ignoring installed-tree registration of program builder "
                "%r from %s: snapshot registration %s stays active "
                "(revert by pushing an older snapshot)",
                name,
                fn.__module__,
                prev.module,
            )
            return fn
        _REGISTRY[name] = BuilderRegistration(
            name=name, module=fn.__module__, qualname=fn.__qualname__, builder=fn
        )
        if prev is not None and prev.module != fn.__module__:
            logger.debug("program builder %r replaced: %s -> %s", name, prev.module, fn.__module__)
        return fn

    return deco


def _load_installed_task_package() -> None:
    import importlib

    importlib.import_module(_INSTALLED_TASK_PACKAGE)


def get_program_builder(name: str) -> Callable[..., Any]:
    """Resolve a builder by name — call at graph-BUILD time only.

    An unregistered name triggers the one-time boot import of the
    installed task package (the same registration path a snapshot load
    uses); a name still missing after that is a hard error, never a
    dynamic resolution.
    """
    if name not in _REGISTRY:
        _load_installed_task_package()
    try:
        return _REGISTRY[name].builder
    except KeyError:
        raise KeyError(
            f"no program builder registered under {name!r} (registered: {sorted(_REGISTRY)})"
        ) from None


def get_registration_info(name: str) -> BuilderRegistration:
    """Provenance for the ledger: which module (installed tree vs a
    dexhot_<hash> snapshot) the current registration came from."""
    if name not in _REGISTRY:
        _load_installed_task_package()
    return _REGISTRY[name]


def registered_builders() -> dict[str, BuilderRegistration]:
    return dict(_REGISTRY)


def snapshot_registry() -> dict[str, BuilderRegistration]:
    """A copy of the live registrations, for a transactional snapshot load:
    the loader (snapshot.load_snapshot_dir) puts it back with
    :func:`restore_registry` when an import fails part-way or the loaded
    tree turns out not to own every live builder name, and the host
    (GraphHost.swap) puts the copy it took before a push back when the
    graph built from the pushed layer fails."""
    return dict(_REGISTRY)


def restore_registry(saved: dict[str, BuilderRegistration]) -> None:
    """Replace the live registrations with ``saved`` wholesale. Direct
    surgery on purpose: the decorator's downgrade guard refuses to put an
    installed-tree builder back over a snapshot one, which is exactly what
    an aborted load has to do, and only a wholesale replace drops a name
    the aborted layer introduced."""
    _REGISTRY.clear()
    _REGISTRY.update(saved)
