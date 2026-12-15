"""Snapshot loader for hot code push: ``dexhot_<hash>`` versioned packages.

The agent-as-trainer flow (see the hot-code-push design note): an agent
commits a fix to the hot zone (``src/dextrah/tasks/``), pushes
the commit, and a live worker loads the ENTIRE hot subtree at that commit
as one fresh versioned package — ``dexhot_<hash12>.task``. The builders
re-register through :mod:`.registry` as the package imports, so the next
graph rebuild (a behavior swap) is built from exactly that commit's
behavior layer. Whole-subtree loading is deliberate: a diff-based load
would leave non-diffed modules holding import-time bindings to old
helpers — the silent mixed-version graph this design exists to kill.

Three invariants this module enforces or relies on:

- **Refusal check** (:func:`refusal_check`): the pushed commit's changes
  relative to the worker's base commit must touch ONLY the hot prefix.
  A cold-code change means checkpoint + relaunch; the push tool refuses
  loudly rather than judging. Safety is a path check, not judgment.
- **Provenance**: the snapshot package is NAMED by the commit
  (``dexhot_<hash12>``), so every re-registered builder's ``__module__``
  carries the hash into the registry, the swap ledger, and wandb. The
  loader never imports the installed task package, and the registry's
  downgrade guard keeps an installed-tree import from silently reverting
  a live snapshot.
- **Import shape** (tests/test_hot_cold_contract.py): intra-subtree
  imports are relative (they resolve within the snapshot); hot->cold
  imports are absolute (they resolve to the installed cold framework —
  one live version of the cold world, shared by all snapshots).

Materialized snapshot trees must OUTLIVE the process's use of them:
warp's codegen reads kernel source via ``inspect.getsource``, which
resolves through the module's ``__file__``. Never delete a snapshot dir
while a graph built from it may still (re)compile.

WARP TRIPWIRE: no hot module imports warp today (torch-only). If a hot module ever defines ``@wp.kernel``, warp's
kernel/module caching keyed on module identity meets the dexhot renaming
UNTESTED — that day needs a deliberate test, not an assumption.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import types
from dataclasses import dataclass, field
from pathlib import Path

from .registry import BuilderRegistration, registered_builders, restore_registry, snapshot_registry

HOT_PREFIX = "src/dextrah/tasks/"
_SNAPSHOT_PKG_FMT = "dexhot_{tag}"
_TAG_LEN = 12


class SnapshotRefused(RuntimeError):
    """The pushed commit cannot be hot-loaded (cold code changed, commit
    unknown, tree malformed) — the caller falls back to checkpoint +
    relaunch, never to a partial load."""


@dataclass
class SnapshotReport:
    """What the swap ledger records about a code push."""

    commit: str
    tag: str
    package: str
    task_dir: str
    builders: dict[str, str] = field(default_factory=dict)  # name -> module

    def as_event(self) -> dict:
        return {"commit": self.commit, "package": self.package, "builders": dict(self.builders)}


def _git(checkout_dir: str | Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=str(checkout_dir), capture_output=True, text=True)
    if proc.returncode != 0:
        raise SnapshotRefused(
            f"git {' '.join(args)} failed in {checkout_dir}: {proc.stderr.strip()[:500]}"
        )
    return proc.stdout


def resolve_commit(checkout_dir: str | Path, commit: str, fetch: bool = True) -> str:
    """Full sha for ``commit`` in ``checkout_dir``, fetching it from
    ``origin`` if it is not yet local."""
    try:
        return _git(checkout_dir, "rev-parse", "--verify", f"{commit}^{{commit}}").strip()
    except SnapshotRefused:
        if not fetch:
            raise
    _git(checkout_dir, "fetch", "origin", commit)
    return _git(checkout_dir, "rev-parse", "--verify", f"{commit}^{{commit}}").strip()


def refusal_check(checkout_dir: str | Path, base_commit: str, commit: str) -> None:
    """Refuse unless ``commit`` DESCENDS from ``base_commit`` and every
    change it introduces lies under :data:`HOT_PREFIX`.

    The ancestry requirement makes "a push includes what's running" an
    invariant, not a convention: the snapshot is the whole hot tree AT
    the pushed commit, so a commit that doesn't contain the base would
    silently OMIT hot changes the base already has (and its hot code was
    written against merge-base's cold interfaces, not the base's). A
    deliberate revert re-pushes a layer that was already live (exempt by
    construction via the restore path); an agent reverting by hand
    revert-commits on top of the base — better provenance anyway.
    """
    proc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", base_commit, commit],
        cwd=str(checkout_dir),
        capture_output=True,
        text=True,
    )
    if proc.returncode == 1:
        raise SnapshotRefused(
            f"pushed commit {commit[:12]} does not contain the worker's "
            f"base {base_commit[:12]} — rebase onto the base and re-push"
        )
    if proc.returncode != 0:
        raise SnapshotRefused(
            f"ancestry check of {commit[:12]} vs base {base_commit[:12]} "
            f"failed: {proc.stderr.strip()[:300]}"
        )
    names = _git(checkout_dir, "diff", "--name-only", f"{base_commit}...{commit}").splitlines()
    cold = sorted(n for n in names if n and not n.startswith(HOT_PREFIX))
    if cold:
        raise SnapshotRefused(
            "cold code changed, relaunch required — pushed commit "
            f"{commit[:12]} touches {len(cold)} file(s) outside "
            f"{HOT_PREFIX}: {cold[:10]}"
        )


def materialize(checkout_dir: str | Path, commit: str, dest_root: str | Path | None = None) -> Path:
    """Extract the hot subtree at ``commit`` into a fresh directory and
    return the path of the extracted ``task/`` package dir."""
    tag = commit[:_TAG_LEN]
    if dest_root is None:
        dest_root = tempfile.mkdtemp(prefix=f"dexhot_{tag}_")
    dest_root = Path(dest_root)
    dest_root.mkdir(parents=True, exist_ok=True)
    import shlex

    proc = subprocess.run(
        f"git archive {shlex.quote(commit)} -- "
        f"{shlex.quote(HOT_PREFIX.rstrip('/'))} "
        f"| tar -x -C {shlex.quote(str(dest_root))}",
        cwd=str(checkout_dir),
        shell=True,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise SnapshotRefused(f"materialize of {commit[:12]} failed: {proc.stderr.strip()[:500]}")
    task_dir = dest_root / HOT_PREFIX.rstrip("/")
    if not (task_dir / "__init__.py").is_file():
        raise SnapshotRefused(
            f"materialized tree at {commit[:12]} has no "
            f"{HOT_PREFIX}__init__.py — malformed hot subtree"
        )
    return task_dir


def load_snapshot_dir(task_dir: str | Path, tag: str) -> SnapshotReport:
    """Import ``task_dir`` as the versioned package ``dexhot_<tag>.task``.

    Re-loading an existing tag rebuilds fresh module objects and replaces
    the ``sys.modules`` entries — that is the deliberate-revert path
    (push an older hash again); old module objects garbage-collect with
    the graphs built from them.
    """
    task_dir = Path(task_dir)
    pkg = _SNAPSHOT_PKG_FMT.format(tag=tag)
    before = {n: r.module for n, r in registered_builders().items()}
    saved = snapshot_registry()

    def _roll_back() -> None:
        # A half-imported snapshot must not linger, in sys.modules OR in the
        # builder registry: the task modules register their builders as a
        # side effect of importing, so a failure after the first module has
        # already replaced live registrations with code from a snapshot
        # that never finished loading. Put the registry back exactly as it
        # was and drop the package so a retry (or the next push) starts
        # from the last VALID layer, not from a mix.
        restore_registry(saved)
        for k in [k for k in sys.modules if k == pkg or k.startswith(pkg + ".")]:
            del sys.modules[k]

    # a re-load of an existing tag rebuilds the WHOLE subtree: a cached child module would be
    # served from sys.modules without running its registration decorators, so the tag would
    # import "successfully" and register nothing (and the rollback would then restore a registry
    # that belongs to the snapshot it was replacing)
    for k in [k for k in sys.modules if k == pkg or k.startswith(pkg + ".")]:
        del sys.modules[k]
    parent = types.ModuleType(pkg)
    parent.__path__ = [str(task_dir.parent)]
    sys.modules[pkg] = parent

    name = f"{pkg}.task"
    spec = importlib.util.spec_from_file_location(
        name, task_dir / "__init__.py", submodule_search_locations=[str(task_dir)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        _roll_back()
        raise
    parent.task = module

    after = registered_builders()
    fresh = {n: r.module for n, r in after.items() if r.module.startswith(pkg + ".")}
    if not fresh:
        _roll_back()
        raise SnapshotRefused(
            f"snapshot {pkg} imported but registered no builders "
            f"(before: {sorted(before)}, after: "
            f"{sorted(r.module for r in after.values())})"
        )
    # The snapshot is the WHOLE hot subtree at one commit, so it must own
    # every builder name that was live before it: a name still pointing at
    # an older layer (or the installed tree) means the pushed tree dropped
    # or failed to register that builder, and a later spec-only swap would
    # build it from stale code next to the new one. Refuse, and leave the
    # previous layer intact.
    stale = {
        n: r.module for n, r in after.items() if n in before and not r.module.startswith(pkg + ".")
    }
    if stale:
        _roll_back()
        raise SnapshotRefused(
            f"snapshot {pkg} registered {sorted(fresh)} but left "
            f"{len(stale)} builder(s) on older code: "
            f"{ {n: m for n, m in sorted(stale.items())} } — the pushed "
            "hot tree must register every live builder name"
        )
    return SnapshotReport(commit=tag, tag=tag, package=pkg, task_dir=str(task_dir), builders=fresh)


def unload_superseded(keep_tag: str | None) -> list[str]:
    """Drop sys.modules entries of dexhot snapshots OTHER than
    ``keep_tag`` — call only after a swap has fully succeeded (new graph
    live, old program detached), so no superseded snapshot's code can run
    again. Live objects hold their own class refs; dropping the module
    NAME frees nothing prematurely, it just stops a long push campaign
    from accreting dead behavior layers in sys.modules. Materialized
    snapshot DIRS are never deleted (see the warp source-file note above).
    """
    keep = _SNAPSHOT_PKG_FMT.format(tag=keep_tag) if keep_tag else None
    dropped = []
    for name in list(sys.modules):
        if not name.startswith("dexhot_"):
            continue
        root = name.split(".", 1)[0]
        if keep is not None and root == keep:
            continue
        del sys.modules[name]
        dropped.append(name)
    return sorted(dropped)


def rollback_push(
    saved_registry: dict[str, BuilderRegistration], live_commit: str | None
) -> list[str]:
    """Undo a push whose graph BUILD failed after :func:`load_snapshot_dir`
    succeeded: the live graph still runs the layer the registry held
    before the push, so that captured registry goes back wholesale and
    the rejected snapshot's modules are dropped. Restoring the capture,
    rather than re-loading the live commit, is what removes a builder
    NAME the rejected tree introduced: a re-load would find that name
    still on the rejected code, refuse (the tree it loads does not own
    it), and hand the rejected registry straight back. Pure dict and
    sys.modules surgery — nothing here can fail and mask the build error.
    Returns the unloaded module names.
    """
    restore_registry(saved_registry)
    return unload_superseded(live_commit[:_TAG_LEN] if live_commit else None)


def push_snapshot(
    checkout_dir: str | Path, commit: str, base_commit: str, fetch: bool = True
) -> SnapshotReport:
    """The whole push: resolve, refuse-or-allow, materialize, load."""
    full = resolve_commit(checkout_dir, commit, fetch=fetch)
    refusal_check(checkout_dir, base_commit, full)
    task_dir = materialize(checkout_dir, full)
    report = load_snapshot_dir(task_dir, tag=full[:_TAG_LEN])
    report.commit = full
    return report
