"""Node state carry + adopt seeding (the behavior-swap continuity layer).

Program.state_dict()/load_state_dict() move opaque per-node blobs between
an outgoing and an incoming graph (duck-typed get_state/set_state, keyed
by node name); Program.setup(seed="adopt") seeds node state by READING the
live world instead of resetting into it, with a hard gate on scene nodes
(the bind_scene set) that don't implement adopt().
"""

from dataclasses import dataclass
from typing import NamedTuple

import pytest
import torch

from dex_tensors.engine import (
    AuditError,
    GraphError,
    IdempotentStatefulNode,
    Node,
    NodeCfg,
    OutTensor,
    ProgressiveStatefulNode,
    Tick,
    build,
    external,
)


class World:
    """Stands in for the sim: mutable state the nodes read/write."""

    def __init__(self, q=1.0):
        self.q = torch.full((3,), float(q))
        self.spawn_writes = 0
        self.target_writes = 0  # what an entry hook writes (joint targets)


class SpawnSourceNode(IdempotentStatefulNode):
    """A scene-source stand-in: reset WRITES the world (respawn), adopt
    READS it. setup_scene marks it a scene node (the adopt gate's set)."""

    requires_env = True

    def __init__(self, cfg, env):
        self.world = env
        self.q = OutTensor()
        self.adopts = 0

    def setup_scene(self):
        pass

    def bind_scene(self):
        pass

    def reset(self, env_ids=None):
        self.world.q = torch.zeros(3)  # the respawn write
        self.world.spawn_writes += 1
        self.q = self.world.q.clone()

    def adopt(self):
        self.adopts += 1
        self.q = self.world.q.clone()  # read-only seeding


@dataclass(kw_only=True)
class SpawnSourceCfg(NodeCfg):
    class_type = SpawnSourceNode


class NoAdoptSourceNode(IdempotentStatefulNode):
    """A scene node WITHOUT adopt(): must be rejected by seed='adopt'."""

    requires_env = True

    def __init__(self, cfg, env):
        self.world = env
        self.q = OutTensor()

    def setup_scene(self):
        pass

    def bind_scene(self):
        pass

    def reset(self, env_ids=None):
        self.q = torch.zeros(3)


@dataclass(kw_only=True)
class NoAdoptSourceCfg(NodeCfg):
    class_type = NoAdoptSourceNode


class StaticSceneNode(Node):
    """A stateless scene node: authors stage geometry in setup_scene() but
    owns no state — nothing to adopt, and forbidden an adopt() anyway."""

    requires_env = True

    def __init__(self, cfg, env, *, x):
        self.world = env
        self.x = x
        self.out = OutTensor()

    def setup_scene(self):
        pass

    def compute(self):
        self.out = self.x + 1.0


@dataclass(kw_only=True)
class StaticSceneCfg(NodeCfg):
    class_type = StaticSceneNode


class LadderNode(IdempotentStatefulNode):
    """Carryable logical state (the ADR-stepper shape): a counter plus a
    baseline, restored onto a fresh instance via set_state."""

    def __init__(self, cfg):
        self.level = OutTensor()
        self._counter = 0
        self._baseline = {"lo": 0.0, "hi": 1.0}

    def reset(self, env_ids=None):
        self.level = torch.tensor(float(self._counter))

    def advance(self):
        self._counter += 1

    def get_state(self):
        return {"counter": self._counter, "baseline": dict(self._baseline)}

    def set_state(self, blob):
        self._counter = int(blob["counter"])
        self._baseline = dict(blob["baseline"])
        self.level = torch.tensor(float(self._counter))


@dataclass(kw_only=True)
class LadderCfg(NodeCfg):
    class_type = LadderNode


class DerivedNode(IdempotentStatefulNode):
    """Derived-from-upstream state (the ADR-value-provider shape):
    get_state is a marker; set_state recomputes from the (already
    restored) upstream — exercises load order."""

    def __init__(self, cfg, *, level):
        self.level = level
        self.doubled = OutTensor()

    def reset(self, env_ids=None):
        self.doubled = self.level * 2.0

    def get_state(self):
        return {}

    def set_state(self, blob):
        self.reset(None)


@dataclass(kw_only=True)
class DerivedCfg(NodeCfg):
    class_type = DerivedNode


class PlainNode(IdempotentStatefulNode):
    """No hooks at all: fallback territory."""

    def __init__(self, cfg):
        self.v = OutTensor()
        self.resets = 0

    def reset(self, env_ids=None):
        self.resets += 1
        self.v = torch.ones(2)


@dataclass(kw_only=True)
class PlainCfg(NodeCfg):
    class_type = PlainNode


class ReaderNode(Node):
    """Stateless memo over a seeded output (the resolving read the adopt /
    set_state propagation must reach)."""

    def __init__(self, cfg, *, x):
        self.x = x
        self.out = OutTensor()
        self.computes = 0

    def compute(self):
        self.computes += 1
        self.out = self.x * 2.0


@dataclass(kw_only=True)
class ReaderCfg(NodeCfg):
    class_type = ReaderNode


class FilterNode(ProgressiveStatefulNode):
    """A progressive node for the cycle audit."""

    def __init__(self, cfg, *, u):
        self.u = u
        self.q = OutTensor()

    def reset(self, env_ids=None):
        self.q = torch.zeros(3)

    def step(self):
        self.q = 0.5 * self.q + 0.5 * self.u


@dataclass(kw_only=True)
class FilterCfg(NodeCfg):
    class_type = FilterNode


def _build(world, source_cfg=SpawnSourceCfg):
    with build("g") as g:
        src = source_cfg().make(world, name="src")
        ladder = LadderCfg().make(name="ladder")
        derived = DerivedCfg().make(name="derived", level=ladder.level)
        plain = PlainCfg().make(name="plain")
    return g.program(), (src, ladder, derived, plain)


class AccPair(NamedTuple):
    acc: torch.Tensor
    n: int


class SlotStateNode(IdempotentStatefulNode):
    """get_state returns its OWNED OUTPUT as-is (and inside dict / list /
    namedtuple containers): a reference into a graph slot that detach()
    destroys."""

    def __init__(self, cfg):
        self.acc = OutTensor()
        self.independent = torch.zeros(2)

    def reset(self, env_ids=None):
        self.acc = torch.arange(3.0)

    def get_state(self):
        return {
            "acc": self.acc,
            "nested": [self.acc, {"again": self.acc}],
            "pair": AccPair(self.acc, 3),
            "own": self.independent,
            "n": 3,
        }

    def set_state(self, blob):
        self.acc = blob["acc"].clone()


@dataclass(kw_only=True)
class SlotStateCfg(NodeCfg):
    class_type = SlotStateNode


class TestStateDict:
    def test_slot_backed_blobs_survive_detach(self):
        """state_dict() snapshots tensors that live in graph slot storage
        (directly or inside dict / list / namedtuple), leaves independent
        tensors and plain values alone, and the saved state is intact
        after detach()."""
        with build("g") as g:
            node = SlotStateCfg().make(name="slotty")
        prog = g.program()
        prog.setup()
        blobs = prog.state_dict()
        acc = blobs["slotty"]["acc"]
        slot = prog.buffer("slotty.acc")
        assert (
            torch.equal(acc, slot)
            and acc.untyped_storage().data_ptr() != slot.untyped_storage().data_ptr()
        )
        nested = blobs["slotty"]["nested"]
        assert (
            isinstance(nested, list)
            and nested[1]["again"].untyped_storage().data_ptr() != slot.untyped_storage().data_ptr()
        )
        pair = blobs["slotty"]["pair"]
        assert isinstance(pair, AccPair) and pair.n == 3
        assert pair.acc.untyped_storage().data_ptr() != slot.untyped_storage().data_ptr()
        assert blobs["slotty"]["own"] is node.independent  # not slot storage: passed through
        assert blobs["slotty"]["n"] == 3
        prog.detach()  # zeroes the slot storage
        assert slot.untyped_storage().nbytes() == 0
        with pytest.raises(RuntimeError):
            _ = slot[0].item()
        assert torch.equal(acc, torch.arange(3.0))  # the carried copy is whole
        assert torch.equal(nested[0], acc) and torch.equal(nested[1]["again"], acc)
        assert torch.equal(pair.acc, acc)
        # and it loads onto a fresh program of the same shape
        with build("g2") as g2:
            node2 = SlotStateCfg().make(name="slotty")
        prog2 = g2.program()
        prog2.setup()
        prog2.load_state_dict(blobs)
        assert torch.equal(node2.acc, torch.arange(3.0))

    def test_collects_only_get_state_nodes(self):
        world = World()
        prog, (src, ladder, derived, plain) = _build(world)
        prog.setup()
        ladder.advance()
        blobs = prog.state_dict()
        assert set(blobs) == {"ladder", "derived"}
        assert blobs["ladder"]["counter"] == 1

    def test_load_applies_and_reports_skipped(self):
        world = World()
        prog, (src, ladder, derived, plain) = _build(world)
        prog.setup()
        report = prog.load_state_dict(
            {
                "ladder": {"counter": 7, "baseline": {"lo": 0.1, "hi": 0.9}},
                "derived": {},
                "renamed_away": {"x": 1},  # no such node: skipped, not fatal
                "plain": {"v": 0},  # node without set_state: skipped
            }
        )
        assert report["applied"] == ["ladder", "derived"]
        assert report["skipped"] == ["plain", "renamed_away"]
        assert ladder._counter == 7
        assert ladder._baseline == {"lo": 0.1, "hi": 0.9}

    def test_load_order_lets_derived_see_restored_upstream(self):
        world = World()
        prog, (src, ladder, derived, plain) = _build(world)
        prog.setup()
        prog.load_state_dict(
            {
                "ladder": {"counter": 5, "baseline": {"lo": 0.0, "hi": 1.0}},
                "derived": {},
            }
        )
        assert float(prog.buffer("derived.doubled").item()) == 10.0

    def test_roundtrip_across_rebuild(self):
        world = World()
        prog_a, (_, ladder_a, _, _) = _build(world)
        prog_a.setup()
        ladder_a.advance()
        ladder_a.advance()
        carried = prog_a.state_dict()

        prog_b, (_, ladder_b, _, _) = _build(world)
        prog_b.setup(seed="adopt")
        assert ladder_b._counter == 0  # fresh until restored
        prog_b.load_state_dict(carried)
        assert ladder_b._counter == 2
        assert float(prog_b.buffer("ladder.level").item()) == 2.0


class TestAdoptSeeding:
    def test_reset_seed_respawns_world(self):
        world = World(q=5.0)
        prog, _ = _build(world)
        prog.setup()  # default seed="reset"
        assert world.spawn_writes == 2  # both seeding passes wrote
        assert torch.all(world.q == 0)

    def test_adopt_seed_leaves_world_untouched(self):
        world = World(q=5.0)
        prog, (src, *_rest) = _build(world)
        prog.setup(seed="adopt")
        assert world.spawn_writes == 0  # never respawned
        assert torch.all(world.q == 5.0)
        assert src.adopts == 2  # both seeding passes adopted
        assert torch.all(prog.buffer("src.q") == 5.0)

    def test_adopt_falls_back_to_reset_for_hookless_nodes(self):
        world = World()
        prog, (src, ladder, derived, plain) = _build(world)
        prog.setup(seed="adopt")
        assert plain.resets == 2  # fallback ran both passes

    def test_adopt_gate_rejects_scene_node_without_adopt(self):
        world = World()
        prog, _ = _build(world, source_cfg=NoAdoptSourceCfg)
        with pytest.raises(GraphError, match="adopt"):
            prog.setup(seed="adopt")
        prog.setup()  # reset path still fine

    def test_adopt_gate_skips_a_stateless_scene_node(self):
        """The gate asks adopt() only of the kinds the adopt pass seeds; a
        stateless scene node is in the scene set but owns no state, so
        demanding adopt() from it would be unsatisfiable (the kind check
        forbids defining one)."""
        world = World(q=5.0)
        with build("g") as g:
            src = SpawnSourceCfg().make(world, name="src")
            static = StaticSceneCfg().make(world, x=src.q, name="static")
        prog = g.program()
        assert [s.node for s in prog._scene_states()] == [src, static]
        prog.setup(seed="adopt")
        assert torch.all(static.out == 6.0)  # resolving read: computed, not adopted

    def test_unknown_seed_mode_rejected(self):
        world = World()
        prog, _ = _build(world)
        with pytest.raises(GraphError, match="seed"):
            prog.setup(seed="carry")


class TestDryCycleWrites:
    """setup() runs the real entry hooks; seed='adopt' keeps the SEEDING
    passes read-only but the dry cycle between them writes whatever the
    hooks write. entries=() opts out; a strict subset narrows the audit."""

    def _program(self, world):
        with build("g") as g:
            src = SpawnSourceCfg().make(world, name="src")
            tick = Tick()
            filt = FilterCfg().make(u=src.q, name="filt")

        def pre_physics_step():
            world.target_writes += 1  # the sim write a hook makes
            filt.step()

        def apply_action():
            tick.step()

        prog = g.program(
            pre_physics_step=pre_physics_step, apply_action=apply_action, expected_steps={tick: 2}
        )
        return prog, src, tick, filt

    def test_default_entries_write_the_world_once(self):
        world = World(q=5.0)
        prog, src, *_ = self._program(world)
        prog.setup(seed="adopt", warmup_repeats={"apply_action": 2})
        assert world.spawn_writes == 0  # seeding never respawned
        assert world.target_writes == 1  # the dry cycle's hook did write
        assert src.adopts == 2

    def test_empty_entries_opt_out_runs_no_hook_and_seeds_once(self):
        world = World(q=5.0)
        prog, src, *_ = self._program(world)
        returns = prog.setup(seed="adopt", entries=())
        assert world.target_writes == 0
        assert world.spawn_writes == 0
        assert src.adopts == 1
        assert returns == {}
        assert torch.all(prog.buffer("src.q") == 5.0)

    def test_empty_entries_opt_out_still_validates_external_wiring(self):
        """The wiring check is not part of the dry cycle: a live-read
        external without a value fails the opt-out setup too, before the
        swap rather than mid-cycle."""
        with build("g") as g:
            u = external("u")  # no shape, never set
            _f = FilterCfg().make(u=u, name="filt")
        prog = g.program(pre_physics_step=lambda: _f.step())
        with pytest.raises(GraphError, match="external 'u' has no value"):
            prog.setup(entries=())
        u.set(torch.ones(3))
        assert prog.setup(entries=()) == {}

    def test_setup_results_are_per_call(self):
        """warmup_returns reports only what THIS call ran: a full cycle's
        values do not survive into a later opt-out or subset call, and the
        counters an opt-out leaves behind are zero."""
        world = World()
        prog, _src, tick, _filt = self._program(world)
        full = prog.setup(warmup_repeats={"apply_action": 2})
        assert set(full) == {"pre_physics_step", "apply_action"}
        assert prog.setup(entries=()) == {} and prog.warmup_returns == {}
        subset = prog.setup(entries=["pre_physics_step"])
        assert set(subset) == {"pre_physics_step"}
        tick_state = prog._g._by_node[tick]
        tick.step()  # a count the opt-out must clear
        assert tick_state.step_count == 1
        prog.setup(entries=())
        assert tick_state.step_count == 0

    def _program_with_switch(self, world):
        """Like _program, but pre_physics_step's filter step can be turned
        off: a hook that forgets to step a node it owns (the freeze)."""
        with build("g") as g:
            src = SpawnSourceCfg().make(world, name="src")
            tick = Tick()
            filt = FilterCfg().make(u=src.q, name="filt")
        switch = {"step_filter": True}

        def pre_physics_step():
            world.target_writes += 1
            if switch["step_filter"]:
                filt.step()

        def apply_action():
            tick.step()

        prog = g.program(
            pre_physics_step=pre_physics_step, apply_action=apply_action, expected_steps={tick: 2}
        )
        return prog, switch

    def test_partial_entries_exempt_only_nodes_an_omitted_entry_owns(self):
        """Ownership recorded by a full dry cycle: the omitted entry's node
        (tick, expected 2) is exempt; the run entry's own nodes are held to
        their count — a zero IS reported."""
        world = World()
        prog, switch = self._program_with_switch(world)
        prog.setup(warmup_repeats={"apply_action": 2})  # full: records owners
        assert prog._entry_owners == {"filt": {"pre_physics_step": 1}, "Tick": {"apply_action": 2}}
        prog.setup(entries=["pre_physics_step"])  # tick exempt
        switch["step_filter"] = False  # the hook forgets filt
        with pytest.raises(AuditError, match=r"filt: 0 step\(s\)"):
            prog.setup(entries=["pre_physics_step"])
        # a double-advance is wrong whoever owns the node
        prog2, _ = self._program_with_switch(World())
        prog2.setup(warmup_repeats={"apply_action": 2})
        with pytest.raises(AuditError, match="Tick: 1"):
            prog2.setup(entries=["apply_action"])
        prog2.setup(entries=["apply_action"], warmup_repeats={"apply_action": 2})

    def test_partial_entries_exempt_an_undercount_the_omitted_entry_explains(self):
        """A progressive node stepped by BOTH a run entry and an omitted one (expected 2) ends a
        restricted cycle at 1: once ownership is recorded the shortfall is the omitted entry's
        step, not a freeze; without ownership, or when every owner ran, it is still reported."""
        world = World()
        with build("g") as g:
            SpawnSourceCfg().make(world, name="src")
            tick = Tick()

        def pre_physics_step():
            world.target_writes += 1
            tick.step()

        def apply_action():
            tick.step()

        prog = g.program(
            pre_physics_step=pre_physics_step, apply_action=apply_action, expected_steps={tick: 2}
        )
        with pytest.raises(AuditError, match="Tick: 1 step"):
            prog.setup(entries=["pre_physics_step"])  # ownership unknown: reported
        prog.setup()  # full cycle: owners recorded
        assert prog._entry_owners["Tick"] == {"pre_physics_step": 1, "apply_action": 1}
        prog.setup(entries=["pre_physics_step"])  # the omitted entry explains the 1
        with pytest.raises(AuditError, match="Tick: 3 step"):
            prog.setup(warmup_repeats={"apply_action": 2})  # an overcount is wrong whoever owns it

    def test_partial_entries_hold_the_run_entry_to_its_recorded_share(self):
        """Expected 3 = 1 from pre_physics_step + 2 from apply_action (warmup_repeats). A restricted
        cycle on apply_action alone that steps the Tick ONCE is a forgotten step, not the omitted
        entry's shortfall: the run entry owes its recorded 2."""
        world = World()
        with build("g") as g:
            SpawnSourceCfg().make(world, name="src")
            tick = Tick()

        def pre_physics_step():
            world.target_writes += 1
            tick.step()

        def apply_action():
            tick.step()

        prog = g.program(
            pre_physics_step=pre_physics_step, apply_action=apply_action, expected_steps={tick: 3}
        )
        prog.setup(warmup_repeats={"apply_action": 2})
        assert prog._entry_owners["Tick"] == {"pre_physics_step": 1, "apply_action": 2}
        with pytest.raises(AuditError, match=r"Tick: 1 step\(s\).*stepped it 2 time"):
            prog.setup(entries=["apply_action"])
        prog.setup(entries=["apply_action"], warmup_repeats={"apply_action": 2})
        prog.setup(entries=["pre_physics_step"])

    def test_setup_with_every_entry_named_is_the_full_cycle(self):
        world = World()
        prog, switch = self._program_with_switch(world)
        prog.setup(entries=["pre_physics_step", "apply_action"], warmup_repeats={"apply_action": 2})
        assert prog._entry_owners == {"filt": {"pre_physics_step": 1}, "Tick": {"apply_action": 2}}

    def test_entry_steps_attribution_survives_later_setups(self):
        """graph.entry_steps() is the deployment plan's source and accumulates
        across every cycle: an opt-out, a strict subset and a second full
        setup on the same graph leave the full cycle's attribution complete."""
        prog, *_ = self._program(World())
        g = prog._g
        full = {"pre_physics_step": {"filt"}, "apply_action": {"Tick"}}
        prog.setup(warmup_repeats={"apply_action": 2})
        assert g.entry_steps() == full
        prog.setup(entries=())
        assert g.entry_steps() == full
        prog.setup(entries=["pre_physics_step"])
        assert g.entry_steps() == full
        prog.setup(warmup_repeats={"apply_action": 2})
        assert g.entry_steps() == full

    def test_rejected_setup_leaves_attribution_and_counters_alone(self):
        """A setup() refused by its argument validation ran no hook, so the
        published attribution and the stepped counters stay as they were."""
        world = World()
        prog, _src, tick, _filt = self._program(world)
        g = prog._g
        prog.setup(warmup_repeats={"apply_action": 2})
        full = g.entry_steps()
        with pytest.raises(GraphError, match="allow_frozen"):
            prog.setup(entries=["pre_physics_step"], allow_frozen=["nope"])
        with pytest.raises(GraphError, match="unknown"):
            prog.setup(entries=["nope"])
        assert g.entry_steps() == full
        assert g._by_node[tick].step_count == 0
        assert world.target_writes == 1

    def test_entry_owners_are_this_cycles_counts(self):
        """The ownership map is per cycle while the published attribution
        accumulates: a second full cycle, after a live entry call and an
        opt-out, records the single-cycle shares rather than the running
        totals, and the restricted audit still holds the run entry to them."""
        prog, *_ = self._program(World())
        g = prog._g
        owners = {"filt": {"pre_physics_step": 1}, "Tick": {"apply_action": 2}}
        prog.setup(warmup_repeats={"apply_action": 2})
        assert prog._entry_owners == owners
        prog.apply_action()  # a live step: published attribution only
        prog.setup(entries=())
        assert g.entry_steps() == {"pre_physics_step": {"filt"}, "apply_action": {"Tick"}}
        prog.setup(warmup_repeats={"apply_action": 2})
        assert prog._entry_owners == owners
        with pytest.raises(AuditError, match=r"Tick: 1 step\(s\).*stepped it 2 time"):
            prog.setup(entries=["apply_action"])

    def test_partial_entries_without_ownership_fail_on_a_zero_count(self):
        """A FRESH program with a strict subset (the deploy-build shape, which
        never runs a full cycle): nothing is known about the omitted
        entries, so a zero-count node is an unproven freeze and FAILS; the
        caller's allow_frozen= is the only way past it."""
        world = World()
        prog, *_ = self._program(world)
        with pytest.raises(AuditError, match=r"Tick: 0 step\(s\).*allow_frozen"):
            prog.setup(entries=["pre_physics_step"])
        prog.setup(entries=["pre_physics_step"], allow_frozen=["Tick"])
        assert world.target_writes == 2
        # the run entry's own double-advance is still caught
        prog2, *_ = self._program(World())
        with pytest.raises(AuditError, match="Tick: 1"):
            prog2.setup(entries=["apply_action"])

    def test_allow_frozen_declares_the_omitted_entry_nodes(self):
        """The caller's static declaration (the deploy member knowledge)
        exempts the named nodes only; a frozen node the run entry owns
        still raises once ownership is known; unknown names are rejected."""
        prog, switch = self._program_with_switch(World())
        prog.setup(entries=["pre_physics_step"], allow_frozen=["Tick"])
        with pytest.raises(GraphError, match="allow_frozen"):
            prog.setup(entries=["pre_physics_step"], allow_frozen=["nope"])
        # a declared name does not cover a node the run entry owns
        prog.setup(warmup_repeats={"apply_action": 2})
        switch["step_filter"] = False
        with pytest.raises(AuditError, match=r"filt: 0 step\(s\)"):
            prog.setup(entries=["pre_physics_step"], allow_frozen=["Tick"])


class TestSeedPropagation:
    """The adopt and set_state stage branches invalidate downstream memos
    (a resolving read recomputes from the new seed)."""

    def test_adopt_seed_reaches_a_stateless_reader(self):
        world = World(q=5.0)
        with build("g") as g:
            src = SpawnSourceCfg().make(world, name="src")
            reader = ReaderCfg().make(x=src.q, name="reader")
        prog = g.program()
        prog.setup(seed="adopt")
        assert torch.all(reader.out == 10.0)
        world.q = torch.full((3,), 8.0)
        prog.setup(seed="adopt", entries=())  # re-adopt the changed world
        assert torch.all(reader.out == 16.0)
        assert reader.computes == 2

    def test_set_state_reaches_a_stateless_reader(self):
        with build("g") as g:
            ladder = LadderCfg().make(name="ladder")
            reader = ReaderCfg().make(x=ladder.level, name="reader")
        prog = g.program()
        prog.setup()
        assert float(reader.out.item()) == 0.0
        prog.load_state_dict({"ladder": {"counter": 5, "baseline": {"lo": 0.0, "hi": 1.0}}})
        assert float(reader.out.item()) == 10.0
        assert reader.computes == 2


class TestKindContract:
    def test_stateless_node_cannot_carry_state(self):
        from dex_tensors.engine import Node

        class SneakyNode(Node):
            def __init__(self, cfg, *, x):
                self.x = x
                self.out = OutTensor()

            def compute(self):
                self.out = self.x * 1.0

            def get_state(self):
                return {"hidden": 1}

        @dataclass(kw_only=True)
        class SneakyCfg(NodeCfg):
            class_type = SneakyNode

        with pytest.raises(GraphError, match="get_state"):
            with build("g"):
                from dex_tensors.engine import external

                u = external("u", shape=(2,))
                SneakyCfg().make(x=u)
