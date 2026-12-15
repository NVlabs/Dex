"""Snapshot loader (hot code push) — CPU tests.

Two dependency tiers, mirroring test_hot_cold_contract.py:

- The git-facing pieces (refusal check, materialize, commit resolution)
  run against a throwaway tmp git repo — no dextrah imports, dependency
  free.
- The load/registry pieces import the real task package (torch etc.) and
  load the repo's OWN hot subtree under fake snapshot tags — asserting
  re-registration, provenance, push-over-push, deliberate revert, and
  sys.modules hygiene.
"""

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
HOT_PREFIX = "src/dextrah/tasks/"


# ── git-facing tier (dependency-free) ────────────────────────────────────


def _sh(cwd, *cmd):
    subprocess.run(cmd, cwd=str(cwd), check=True, capture_output=True)


@pytest.fixture()
def tmp_repo(tmp_path):
    repo = tmp_path / "repo"
    hot = repo / HOT_PREFIX
    hot.mkdir(parents=True)
    (hot / "__init__.py").write_text("")
    (hot / "nodes.py").write_text("WEIGHT = 1.0\n")
    (repo / "cold.py").write_text("COLD = True\n")
    _sh(repo, "git", "init", "-q")
    _sh(repo, "git", "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    _sh(repo, "git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "base")
    return repo


def _commit_all(repo, msg):
    _sh(repo, "git", "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    _sh(repo, "git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", msg)
    out = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


def _head(repo):
    out = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


def test_refusal_passes_hot_only_change(tmp_repo):
    from dextrah.program.snapshot import refusal_check

    base = _head(tmp_repo)
    (tmp_repo / HOT_PREFIX / "nodes.py").write_text("WEIGHT = 2.0\n")
    fix = _commit_all(tmp_repo, "hot fix")
    refusal_check(tmp_repo, base, fix)  # must not raise


def test_refusal_rejects_cold_change(tmp_repo):
    from dextrah.program.snapshot import SnapshotRefused, refusal_check

    base = _head(tmp_repo)
    (tmp_repo / HOT_PREFIX / "nodes.py").write_text("WEIGHT = 2.0\n")
    (tmp_repo / "cold.py").write_text("COLD = False\n")
    fix = _commit_all(tmp_repo, "mixed fix")
    with pytest.raises(SnapshotRefused, match="cold code changed"):
        refusal_check(tmp_repo, base, fix)
    # cold-only must refuse too — nothing hot to load
    (tmp_repo / "cold.py").write_text("COLD = None\n")
    cold_only = _commit_all(tmp_repo, "cold only")
    with pytest.raises(SnapshotRefused, match="cold code changed"):
        refusal_check(tmp_repo, base, cold_only)


def test_refusal_requires_descendant_of_base(tmp_repo):
    """A push must CONTAIN the worker's base: a stale branch (base moved
    on after it diverged) would silently omit hot changes the base
    already has — refuse and demand a rebase."""
    from dextrah.program.snapshot import SnapshotRefused, refusal_check

    _sh(tmp_repo, "git", "checkout", "-q", "-b", "agent-fix")
    (tmp_repo / HOT_PREFIX / "nodes.py").write_text("WEIGHT = 3.0\n")
    fix = _commit_all(tmp_repo, "hot fix on branch")
    _sh(tmp_repo, "git", "checkout", "-q", "-")
    (tmp_repo / HOT_PREFIX / "nodes.py").write_text("WEIGHT = 9.0\n")
    moved_base = _commit_all(tmp_repo, "hot moved on base line")
    with pytest.raises(SnapshotRefused, match="does not contain"):
        refusal_check(tmp_repo, moved_base, fix)
    # rebased equivalent (descendant of the moved base) passes
    _sh(tmp_repo, "git", "checkout", "-q", "-b", "agent-fix-rebased")
    (tmp_repo / HOT_PREFIX / "nodes.py").write_text("WEIGHT = 3.0\n")
    rebased = _commit_all(tmp_repo, "hot fix rebased")
    refusal_check(tmp_repo, moved_base, rebased)  # must not raise


def test_dirty_hot_zone_disables_pushes(tmp_repo):
    """Uncommitted hot-zone edits at boot make the base stamp unsound —
    GraphHost must record no base (pushes refuse) instead of stamping a
    HEAD the worker is not actually running."""
    from dextrah.envs.graph_host import GraphHost

    host = GraphHost(env=object(), code_checkout_dir=str(tmp_repo))
    assert host.code_base_commit == _head(tmp_repo)  # clean: stamped
    (tmp_repo / HOT_PREFIX / "nodes.py").write_text("WEIGHT = 7.0\n")
    dirty_host = GraphHost(env=object(), code_checkout_dir=str(tmp_repo))
    assert dirty_host.code_base_commit is None
    ev = dirty_host.swap(
        {"builder": "Dextrah-KukaAllegro-Cspace-Lift-Program", "code": {"commit": "0" * 40}}
    )
    assert ev["status"] == "rejected"
    assert "no base commit" in ev["reason"]
    _sh(tmp_repo, "git", "checkout", "-q", "--", ".")


def test_materialize_extracts_hot_subtree_only(tmp_repo):
    from dextrah.program.snapshot import materialize

    (tmp_repo / HOT_PREFIX / "nodes.py").write_text("WEIGHT = 2.0\n")
    fix = _commit_all(tmp_repo, "hot fix")
    task_dir = materialize(tmp_repo, fix)
    assert (task_dir / "nodes.py").read_text() == "WEIGHT = 2.0\n"
    assert (task_dir / "__init__.py").is_file()
    root = task_dir.parents[len(Path(HOT_PREFIX).parts) - 2]
    assert not (root / "cold.py").exists()


def test_resolve_commit_unknown_refuses(tmp_repo):
    from dextrah.program.snapshot import SnapshotRefused, resolve_commit

    with pytest.raises(SnapshotRefused):
        resolve_commit(tmp_repo, "0" * 40, fetch=False)


# ── load/registry tier (imports the real task package) ───────────────────


@pytest.fixture()
def snapshot_cleanup():
    """Save/restore the registry around a snapshot-loading test. Restore
    is DIRECT dict surgery: the downgrade guard (correctly) refuses to
    re-register installed builders over leftover dexhot ones, and the
    installed task package is already in sys.modules so a boot re-import
    is a no-op — the decorator path cannot clean up after these tests.
    """
    from dextrah.program import registry
    from dextrah.program.snapshot import unload_superseded

    registry.get_program_builder("lift")  # ensure installed baseline
    saved = dict(registry._REGISTRY)
    yield
    unload_superseded(None)
    registry._REGISTRY.clear()
    registry._REGISTRY.update(saved)


def test_load_repo_task_as_snapshot(snapshot_cleanup):
    from dextrah.program import registry
    from dextrah.program.snapshot import load_snapshot_dir

    report = load_snapshot_dir(REPO / HOT_PREFIX, tag="feedfacecafe")
    assert report.package == "dexhot_feedfacecafe"
    assert {"lift", "lift_distill", "insertion"} <= set(report.builders)
    info = registry.get_registration_info("lift")
    assert info.module == "dexhot_feedfacecafe.task.lift"
    # intra-subtree relative imports resolved WITHIN the snapshot
    lift_mod = sys.modules["dexhot_feedfacecafe.task.lift"]
    assert lift_mod.ExpRewardNodeCfg.__module__.startswith("dexhot_feedfacecafe.task.")
    # hot->cold absolute imports resolved to the ONE installed cold world
    from dextrah.program import bases

    assert (
        sys.modules["dexhot_feedfacecafe.task.nodes.randomization"].ComputeNode is bases.ComputeNode
    )


def test_push_over_push_and_revert(snapshot_cleanup):
    from dextrah.program import registry
    from dextrah.program.snapshot import load_snapshot_dir, unload_superseded

    load_snapshot_dir(REPO / HOT_PREFIX, tag="aaaaaaaaaaaa")
    load_snapshot_dir(REPO / HOT_PREFIX, tag="bbbbbbbbbbbb")
    assert registry.get_registration_info("lift").module == "dexhot_bbbbbbbbbbbb.task.lift"
    dropped = unload_superseded("bbbbbbbbbbbb")
    assert any(d.startswith("dexhot_aaaaaaaaaaaa") for d in dropped)
    assert "dexhot_bbbbbbbbbbbb.task" in sys.modules
    # deliberate revert: pushing the older tag again re-registers it
    load_snapshot_dir(REPO / HOT_PREFIX, tag="aaaaaaaaaaaa")
    assert registry.get_registration_info("lift").module == "dexhot_aaaaaaaaaaaa.task.lift"


def test_failed_snapshot_import_leaves_no_modules(tmp_repo):
    from dextrah.program.snapshot import load_snapshot_dir

    hot = tmp_repo / HOT_PREFIX
    (hot / "__init__.py").write_text("from . import broken  # noqa\n")
    (hot / "broken.py").write_text("raise RuntimeError('boom')\n")
    with pytest.raises(RuntimeError, match="boom"):
        load_snapshot_dir(hot, tag="deaddeaddead")
    assert not [k for k in sys.modules if k.startswith("dexhot_deaddead")]


def _hot_tree_registering(tmp_repo, body: str) -> Path:
    """A throwaway hot subtree whose __init__ registers builders through the
    installed registry (an absolute hot->cold import, as real task modules
    do) and then runs ``body``."""
    hot = tmp_repo / HOT_PREFIX
    (hot / "__init__.py").write_text(
        "from dextrah.program.registry import register_program_builder\n"
        "@register_program_builder('lift')\n"
        "def build_lift(*a, **k):\n"
        "    return 'snapshot lift'\n" + body
    )
    return hot


def test_failed_snapshot_import_restores_the_registry(tmp_repo, snapshot_cleanup):
    """A task module that registers a builder
    and then fails must not leave that registration live — the registry
    goes back to the last VALID layer, exactly as it was."""
    from dextrah.program import registry
    from dextrah.program.snapshot import load_snapshot_dir

    before = registry.registered_builders()
    hot = _hot_tree_registering(tmp_repo, "raise RuntimeError('boom after registering')\n")
    with pytest.raises(RuntimeError, match="boom after registering"):
        load_snapshot_dir(hot, tag="badbadbadbad")
    assert registry.registered_builders() == before
    assert registry.get_registration_info("lift").module == before["lift"].module
    assert not [k for k in sys.modules if k.startswith("dexhot_badbadbad")]


def test_partial_snapshot_is_refused_and_leaves_the_previous_layer(tmp_repo, snapshot_cleanup):
    """A hot tree that registers SOME builders but leaves others on older
    code would make a later spec-only swap build from a mix of layers: it is
    refused and nothing of it stays registered."""
    from dextrah.program import registry
    from dextrah.program.snapshot import SnapshotRefused, load_snapshot_dir

    before = registry.registered_builders()
    assert {"lift", "insertion"} <= set(before)
    hot = _hot_tree_registering(tmp_repo, "")  # registers only 'lift'
    with pytest.raises(SnapshotRefused, match="older code"):
        load_snapshot_dir(hot, tag="aaaabbbbcccc")
    assert registry.registered_builders() == before
    assert not [k for k in sys.modules if k.startswith("dexhot_aaaabbbb")]


def test_reloading_a_tag_rebuilds_its_subtree_and_its_registrations(snapshot_cleanup):
    """A -> B -> A: the reload of A must import fresh module objects for the WHOLE subtree so the
    registration decorators run again; a cached child module would register nothing and the
    refused reload would then restore B's registry under a live A graph."""
    import sys

    from dextrah.program.snapshot import load_snapshot_dir, registered_builders

    a = load_snapshot_dir(REPO / HOT_PREFIX, tag="aaaaaaaaaaaa")
    first = {k: v for k, v in sys.modules.items() if k.startswith(a.package + ".")}
    load_snapshot_dir(REPO / HOT_PREFIX, tag="bbbbbbbbbbbb")
    again = load_snapshot_dir(REPO / HOT_PREFIX, tag="aaaaaaaaaaaa")
    assert again.builders and all(m.startswith(a.package + ".") for m in again.builders.values())
    assert all(r.module.startswith(a.package + ".") for r in registered_builders().values())
    second = {k: v for k, v in sys.modules.items() if k.startswith(a.package + ".")}
    assert set(second) >= set(first) and all(second[k] is not first[k] for k in first)


# ── GraphHost push transaction: rollback after a failed build ─────────────


def _hot_tree_registering_names(hot: Path, names: list[str], marker: str) -> None:
    """A throwaway hot subtree whose __init__ registers one builder per name,
    each returning ``"<marker> <name>"``."""
    lines = ["from dextrah.program.registry import register_program_builder", ""]
    for i, name in enumerate(names):
        lines += [
            f"@register_program_builder({name!r})",
            f"def build_{i}(*a, **k):",
            f"    return {marker + ' ' + name!r}",
            "",
        ]
    (hot / "__init__.py").write_text("\n".join(lines))


def _stub_swap_revive_leg(monkeypatch) -> None:
    """swap() re-points Isaac Lab's stage context and consults the omni
    timeline before it builds; off a worker neither exists, so stand them
    in with a live stage pointer and a playing timeline."""
    import types

    stage_utils = types.SimpleNamespace(get_current_stage=lambda: object())
    sim_utils = types.ModuleType("isaaclab.sim.utils")
    sim_utils.stage = stage_utils
    omni = types.ModuleType("omni")
    omni.timeline = types.ModuleType("omni.timeline")
    omni.timeline.get_timeline_interface = lambda: types.SimpleNamespace(is_playing=lambda: True)
    for name, module in (
        ("isaaclab", types.ModuleType("isaaclab")),
        ("isaaclab.sim", types.ModuleType("isaaclab.sim")),
        ("isaaclab.sim.utils", sim_utils),
        ("isaaclab.sim.utils.stage", stage_utils),
        ("omni", omni),
        ("omni.timeline", omni.timeline),
    ):
        monkeypatch.setitem(sys.modules, name, module)


def _swap_env():
    from types import SimpleNamespace

    cfg = SimpleNamespace(
        cameras={},
        sim=SimpleNamespace(physics=None),
        renderer_cfg=None,
        spawns_objects_per_env=lambda: False,
    )
    return SimpleNamespace(
        num_envs=4, device="cpu", cfg=cfg, program_task=None, scene=SimpleNamespace(stage=object())
    )


class _ProbeCfg:
    """A swap's env cfg: enough for the swap's env-spec guard, with a build
    leg that records which registered ``lift`` code it resolves and then
    fails. No gym id names it; the test points the host's id resolver at it."""

    resolved = None
    PROGRAM = "lift"  # the program the probe resolves (the host records it before building)

    def __init__(self):
        from types import SimpleNamespace

        self.scene = SimpleNamespace(num_envs=4)
        self.cameras = {}
        self.sim = SimpleNamespace(physics=None)
        self.renderer_cfg = None
        self.physics_reset_dwell = 0

    def spawns_objects_per_env(self) -> bool:
        return False

    def build_program(self, env):
        from dextrah.program.registry import get_program_builder

        _ProbeCfg.resolved = get_program_builder(self.PROGRAM)
        raise RuntimeError("build boom")


@pytest.mark.parametrize("live_layer", ["installed", "snapshot"])
def test_failed_build_after_a_push_that_adds_a_builder_restores_the_pre_push_registry(
    tmp_repo, snapshot_cleanup, monkeypatch, live_layer
):
    """A -> B (every builder A had plus a new name; B's build fails) -> rollback:
    the registry is A's exactly, B's name is gone, B's modules are unloaded,
    and the next spec-only swap resolves A's code."""
    from dextrah.envs import graph_host
    from dextrah.program import registry
    from dextrah.program.snapshot import push_snapshot

    names = sorted(registry.registered_builders())
    hot = tmp_repo / HOT_PREFIX
    _hot_tree_registering_names(hot, names, "A")
    a = _commit_all(tmp_repo, "A: every live builder")
    host = graph_host.GraphHost(env=_swap_env(), code_checkout_dir=str(tmp_repo))
    monkeypatch.setattr(graph_host, "env_cfg_class", lambda task_id: _ProbeCfg)
    assert host.code_base_commit == a
    if live_layer == "snapshot":
        host.active_code_commit = push_snapshot(tmp_repo, a, a).commit
        assert registry.get_registration_info("lift").module == f"dexhot_{a[:12]}.task"
    _hot_tree_registering_names(hot, names + ["extra"], "B")
    b = _commit_all(tmp_repo, "B: adds a builder")
    _stub_swap_revive_leg(monkeypatch)
    before = registry.registered_builders()

    with pytest.raises(RuntimeError, match="build boom"):
        host.swap({"builder": "probe", "code": {"commit": b}})
    assert _ProbeCfg.resolved.__module__ == f"dexhot_{b[:12]}.task"  # the failed build ran B
    assert "extra" not in registry.registered_builders(), host.swap_events[-1]
    assert registry.registered_builders() == before
    assert not [k for k in sys.modules if k.startswith(f"dexhot_{b[:12]}")]
    assert host.active_code_commit == a
    event = host.swap_events[-1]
    assert event["code_restored"] == a and "code_restore_failed" not in event

    with pytest.raises(RuntimeError, match="build boom"):
        host.swap({"builder": "probe"})
    assert _ProbeCfg.resolved is before["lift"].builder
