"""Engine core semantics: node kinds, local-member authoring,
capture/finalize, Feedback, the dirty rule, lazy refresh, Tick, Program.

These mirror the execution rules in the ``engine/_graph.py`` module docstring:
  1. transitions are stepped, never scheduled;
  2. syncs are refreshed, lazily;
  3. reads never transition state;
  4. dirty propagates through stateless memos, into idempotent state, and
     stops at progressive state.
"""

from dataclasses import dataclass

import pytest
import torch
from dex_tensors.engine import (
    AuditError,
    CycleError,
    Feedback,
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

# ── test nodes ──────────────────────────────────────────────────────────────


class AddNode(Node):
    """out = a + b, with a compute counter for memoization tests."""

    def __init__(self, cfg, *, a, b):
        self.a = a
        self.b = b
        self.out = OutTensor()
        self.n_computes = 0

    def compute(self):
        self.n_computes += 1
        self.out = self.a + self.b


@dataclass(kw_only=True)
class AddCfg(NodeCfg):
    class_type = AddNode


class ScaleNode(Node):
    def __init__(self, cfg, *, x):
        self.x = x
        self.out = OutTensor()
        self.n_computes = 0

    def compute(self):
        self.n_computes += 1
        self.out = self.x * self.cfg.gain


@dataclass(kw_only=True)
class ScaleCfg(NodeCfg):
    class_type = ScaleNode
    gain: float = 2.0


class FilterNode(ProgressiveStatefulNode):
    """q' = (1-a) q + a u — non-idempotent: the canonical transition."""

    def __init__(self, cfg, *, u):
        self.u = u
        self.q = OutTensor()

    def reset(self, env_ids=None):
        self.q = torch.zeros(3)

    def step(self):
        a = self.cfg.alpha
        self.q = (1 - a) * self.q + a * self.u


@dataclass(kw_only=True)
class FilterCfg(NodeCfg):
    class_type = FilterNode
    alpha: float


class MirrorNode(IdempotentStatefulNode):
    """A source: owned state mirrors an external object (the 'sim').
    requires_env exercises the scene/privileged construction path — the
    fake world plays the role of env."""

    requires_env = True

    def __init__(self, cfg, env):
        self.world = env
        self.q = OutTensor()
        self.n_refreshes = 0

    def reset(self, env_ids=None):
        self.q = self.world.q.clone()

    def refresh(self):
        self.n_refreshes += 1
        self.q = self.world.q


@dataclass(kw_only=True)
class MirrorCfg(NodeCfg):
    class_type = MirrorNode


class SensorNode(IdempotentStatefulNode):
    """A camera-like source: reset repositions the sensor but does NOT
    seed the frame — only refresh() reads it. Declares refresh_after_reset
    so a refresh pending at reset time survives instead of being cancelled
    (a cancelled one would serve the pre-reset frame to every reader)."""

    requires_env = True
    refresh_after_reset = True

    def __init__(self, cfg, env):
        self.world = env
        self.frame = OutTensor()
        self.n_refreshes = 0

    def reset(self, env_ids=None):
        pass  # repositions the sensor; frames untouched

    def refresh(self):
        self.n_refreshes += 1
        self.frame = self.world.q


@dataclass(kw_only=True)
class SensorCfg(NodeCfg):
    class_type = SensorNode


class HeldNode(IdempotentStatefulNode):
    """Held: reset-only, constant between resets (no refresh())."""

    def __init__(self, cfg):
        self.value = OutTensor()

    def reset(self, env_ids=None):
        self.value = torch.full((2,), float(self.cfg.level))


@dataclass(kw_only=True)
class HeldCfg(NodeCfg):
    class_type = HeldNode
    level: int


class LastActionsNode(IdempotentStatefulNode):
    """Idempotent mirror of an external input (page-3 example)."""

    def __init__(self, cfg, *, action):
        self.action = action
        self.last_actions = OutTensor()

    def reset(self, env_ids=None):
        self.last_actions = torch.zeros(3)

    def refresh(self):
        self.last_actions = self.action


@dataclass(kw_only=True)
class LastActionsCfg(NodeCfg):
    class_type = LastActionsNode


class World:
    """Fake sim object for MirrorNode."""

    def __init__(self):
        self.q = torch.zeros(3)


# ── capture & construction ──────────────────────────────────────────────────


class TestCaptureAndConstruction:
    def test_node_outside_build_raises(self):
        with pytest.raises(GraphError, match="no active build"):
            Tick()

    def test_tick_default_name_is_class_name(self):
        with build("g") as g:
            first = Tick()
            second = Tick()
        assert g.nodes["Tick"] is first
        assert g.nodes["Tick#2"] is second

    def test_tick_name_argument_registers_under_it(self):
        with build("g") as g:
            clock = Tick(name="clock")
            ref = clock.tick
        assert g.nodes["clock"] is clock
        assert "Tick" not in g.nodes
        assert g.ref_key(ref) == "clock.tick"

    def test_tick_name_equal_to_default_is_accepted(self):
        with build("g") as g:
            tick = Tick(name="Tick")
        assert g.nodes["Tick"] is tick

    def test_tick_name_collision_raises(self):
        with pytest.raises(GraphError, match="already in use"):
            with build("g"):
                Tick(name="clock")
                Tick(name="clock")

    def test_tick_name_must_be_a_non_empty_str(self):
        with pytest.raises(GraphError, match="non-empty str"):
            with build("g"):
                Tick(name="")
        with pytest.raises(GraphError, match="non-empty str"):
            with build("g"):
                Tick(name=3)

    def test_tick_rejects_a_positional_argument(self):
        # a cfg-made Tick would hand the cfg object in as the first positional
        @dataclass(kw_only=True)
        class TickCfg(NodeCfg):
            class_type = Tick

        with pytest.raises(TypeError, match="positional"):
            with build("g"):
                TickCfg().make()

    def test_make_name_equal_to_class_name_is_accepted(self):
        with build("g") as g:
            u = external("u", shape=(3,))
            add = AddCfg().make(a=u, b=u, name="AddNode")
        assert g.nodes["AddNode"] is add

    def test_env_rejected_on_deployable(self):
        with pytest.raises(GraphError, match="must not receive env"):
            with build("g"):
                u = external("u", shape=(3,))
                AddCfg().make(object(), a=u, b=u)

    def test_env_required_on_privileged(self):
        class PrivNode(Node):
            requires_env = True

            def __init__(self, cfg, env):
                self.out = OutTensor()

            def compute(self):
                self.out = torch.zeros(1)

        @dataclass(kw_only=True)
        class PrivCfg(NodeCfg):
            class_type = PrivNode

        with pytest.raises(GraphError, match="requires env"):
            with build("g"):
                PrivCfg().make()

    def test_kind_method_validation(self):
        class BadStateless(Node):
            def __init__(self, cfg):
                self.out = OutTensor()

            def compute(self):
                pass

            def step(self):
                pass

        with pytest.raises(GraphError, match="must not define step"):
            with build("g"):
                BadStateless(None)

        class BadProgressive(ProgressiveStatefulNode):
            def __init__(self, cfg):
                self.q = OutTensor()

            def reset(self, env_ids=None):
                pass

            # no step()

        with pytest.raises(GraphError, match="must define step"):
            with build("g"):
                BadProgressive(None)

        class BadIdempotent(IdempotentStatefulNode):
            def __init__(self, cfg):
                self.q = OutTensor()

            def reset(self, env_ids=None):
                pass

            def compute(self):
                pass

        with pytest.raises(GraphError, match="must not define compute"):
            with build("g"):
                BadIdempotent(None)

    def test_auto_and_explicit_names(self):
        with build("g") as g:
            u = external("u", shape=(3,))
            n1 = AddCfg().make(a=u, b=u)
            n2 = AddCfg().make(a=u, b=u)
            n3 = AddCfg().make(a=u, b=u, name="adder")
        names = set(g.nodes)
        # simple assignments derive the node name from the LHS variable
        assert {"n1", "n2", "adder"} <= names
        assert g.nodes["adder"] is n3
        assert n1 is not n2

    def test_assignment_derived_names(self):
        with build("g") as g:
            u = external("u", shape=(3,))
            spread_over_lines = AddCfg().make(
                a=u,
                b=u,
            )
        assert "spread_over_lines" in g.nodes

    def test_derived_name_through_return_wrapper(self):
        def helper(u):
            return AddCfg().make(a=u, b=u)

        with build("g") as g:
            u = external("u", shape=(3,))
            from_helper = helper(u)
        assert "from_helper" in g.nodes

    def test_attribute_target_derives_name(self):
        # building nodes as attributes of a bundle object names them from
        # the attribute — the core/attachment authoring idiom
        class Bundle:
            def __init__(self, u):
                self.on_self = AddCfg().make(a=u, b=u)

        from types import SimpleNamespace

        with build("g") as g:
            u = external("u", shape=(3,))
            core = SimpleNamespace()
            core.on_namespace = AddCfg().make(a=u, b=u)
            bundle = Bundle(u)
        assert "on_namespace" in g.nodes
        assert g.nodes["on_namespace"] is core.on_namespace
        assert "on_self" in g.nodes
        assert g.nodes["on_self"] is bundle.on_self

    def test_derived_name_collision_uniquified(self):
        with build("g") as g:
            u = external("u", shape=(3,))
            nodes = []
            for _ in range(2):
                h = AddCfg().make(a=u, b=u)
                nodes.append(h)
        assert {"h", "h#2"} <= set(g.nodes)

    def test_no_assignment_falls_back_to_class_name(self):
        with build("g") as g:
            u = external("u", shape=(3,))
            nodes = []
            nodes.append(AddCfg().make(a=u, b=u))
        assert "AddNode" in g.nodes

    def test_reads_during_capture(self):
        with pytest.raises(GraphError, match="not readable during capture"):
            with build("g"):
                u = external("u", shape=(3,))
                n = AddCfg().make(a=u, b=u)
                _ = n.a  # inputs never resolve during capture

    def test_output_ref_during_capture_wires(self):
        with build("g"):
            u = external("u", shape=(3,))
            n1 = AddCfg().make(a=u, b=u)
            n2 = AddCfg().make(a=n1.out, b=u)  # n1.out is a TensorRef here
        assert n2 is not None

    def test_finalize_freezes_construction(self):
        with build("g") as g:
            pass
        with pytest.raises(GraphError, match="finalized"):
            g._register_node(object(), Tick)


# ── stateless: pull, memo, invalidation, strict copy ────────────────────────


class TestStateless:
    def _graph(self):
        with build("g") as g:
            u = external("u", shape=(3,))
            add = AddCfg().make(a=u, b=u, name="add")
            scale = ScaleCfg(gain=2.0).make(x=add.out, name="scale")
        return g, u, add, scale

    def test_pull_on_demand_and_memo(self):
        g, u, add, scale = self._graph()
        u.set(torch.ones(3))
        assert torch.equal(scale.out, torch.full((3,), 4.0))
        assert add.n_computes == 1 and scale.n_computes == 1
        _ = scale.out  # memo hit — nothing recomputes
        assert add.n_computes == 1 and scale.n_computes == 1

    def test_external_write_invalidates_transitively(self):
        g, u, add, scale = self._graph()
        u.set(torch.ones(3))
        _ = scale.out
        u.set(torch.full((3,), 2.0))
        assert torch.equal(scale.out, torch.full((3,), 8.0))
        assert add.n_computes == 2 and scale.n_computes == 2

    def test_unread_is_never_computed(self):
        g, u, add, scale = self._graph()
        u.set(torch.ones(3))
        _ = add.out
        assert scale.n_computes == 0  # laziness: nothing pulled it

    def test_strict_copy_shape_mismatch(self):
        class BadShape(Node):
            def __init__(self, cfg, *, x):
                self.x = x
                self.out = OutTensor()
                self.grow = False

            def compute(self):
                width = 4 if self.grow else 3
                self.out = torch.zeros(width)

        @dataclass(kw_only=True)
        class BadShapeCfg(NodeCfg):
            class_type = BadShape

        with build("g") as g:
            u = external("u", shape=(3,))
            n = BadShapeCfg().make(x=u)
        u.set(torch.ones(3))
        _ = n.out
        n.grow = True
        u.set(torch.zeros(3))  # invalidate so compute reruns
        with pytest.raises(GraphError, match="strict-copy"):
            _ = n.out

    def test_buffer_identity_preserved(self):
        g, u, add, scale = self._graph()
        u.set(torch.ones(3))
        buf1 = add.out
        u.set(torch.full((3,), 5.0))
        buf2 = add.out
        assert buf1 is buf2  # SHM / capture-friendly: same storage

    def test_stateless_cycle_raises(self):
        with build("g"):
            u = external("u", shape=(3,))
            fb = Feedback(allow_stateless=True)
            n1 = AddCfg().make(a=u, b=fb, name="n1")
            n2 = AddCfg().make(a=n1.out, b=u, name="n2")
            fb.connect(n2.out)
        u.set(torch.ones(3))
        with pytest.raises(CycleError, match="cycle"):
            _ = n1.out


# ── progressive: explicit transitions only ──────────────────────────────────


class TestProgressive:
    def _graph(self, alpha=0.5):
        with build("g") as g:
            u = external("u", shape=(3,))
            filt = FilterCfg(alpha=alpha).make(u=u, name="filt")
            reader = ScaleCfg(gain=1.0).make(x=filt.q, name="reader")
        return g, u, filt, reader

    def test_reads_never_step(self):
        g, u, filt, reader = self._graph()
        g.reset()
        u.set(torch.ones(3))
        for _ in range(5):
            _ = reader.out
            _ = filt.q
        assert torch.equal(filt.q, torch.zeros(3))  # still the seed

    def test_step_transitions_and_invalidates_downstream(self):
        g, u, filt, reader = self._graph(alpha=0.5)
        g.reset()
        u.set(torch.ones(3))
        assert torch.equal(reader.out, torch.zeros(3))
        filt.step()
        assert torch.equal(filt.q, torch.full((3,), 0.5))
        assert torch.equal(reader.out, torch.full((3,), 0.5))  # recomputed

    def test_upstream_write_does_not_transition(self):
        g, u, filt, reader = self._graph()
        g.reset()
        u.set(torch.ones(3))
        u.set(torch.full((3,), 9.0))  # dirty cascade stops at progressive state
        assert torch.equal(filt.q, torch.zeros(3))

    def test_own_read_is_pre_step_value(self):
        """The Gauss-Seidel rule: inside step(), self.q is the previous value."""
        seen = {}

        class Probe(ProgressiveStatefulNode):
            def __init__(self, cfg, *, u):
                self.u = u
                self.q = OutTensor()

            def reset(self, env_ids=None):
                self.q = torch.zeros(1)

            def step(self):
                seen["pre"] = self.q.clone()
                self.q = self.q + self.u

        @dataclass(kw_only=True)
        class ProbeCfg(NodeCfg):
            class_type = Probe

        with build("g") as g:
            u = external("u", shape=(1,))
            p = ProbeCfg().make(u=u)
        g.reset()
        u.set(torch.ones(1))
        p.step()
        p.step()
        assert torch.equal(seen["pre"], torch.ones(1))  # second step saw q=1
        assert torch.equal(p.q, torch.full((1,), 2.0))

    def test_feedback_cycle_through_state(self):
        """action_map <-> integrator: the load-bearing cycle, no CycleError."""

        class ActionMap(Node):
            def __init__(self, cfg, *, action, prev_q):
                self.action = action
                self.prev_q = prev_q
                self.target = OutTensor()

            def compute(self):
                self.target = self.prev_q + self.action

        @dataclass(kw_only=True)
        class ActionMapCfg(NodeCfg):
            class_type = ActionMap

        with build("g") as g:
            u = external("u", shape=(3,))
            q_fb = Feedback()
            amap = ActionMapCfg().make(action=u, prev_q=q_fb, name="amap")
            filt = FilterCfg(alpha=1.0).make(u=amap.target, name="filt")
            q_fb.connect(filt.q)
        g.reset()
        u.set(torch.ones(3))
        filt.step()  # target = 0 + 1; q = 1
        assert torch.equal(filt.q, torch.ones(3))
        filt.step()  # target = 1 + 1; q = 2
        assert torch.equal(filt.q, torch.full((3,), 2.0))

    def test_read_before_reset_raises(self):
        g, u, filt, reader = self._graph()
        with pytest.raises(GraphError, match="reset"):
            _ = filt.q


# ── idempotent: lazy refresh, tick, held ────────────────────────────────────


class TestIdempotent:
    def _graph(self):
        world = World()
        with build("g") as g:
            tick = Tick()
            mirror = MirrorCfg().make(world, name="mirror", refresh_on=tick.tick)
            reader = ScaleCfg(gain=1.0).make(x=mirror.q, name="reader")
        return g, world, tick, mirror, reader

    def test_lazy_refresh_on_tick(self):
        g, world, tick, mirror, reader = self._graph()
        g.reset()
        assert mirror.n_refreshes == 0
        world.q = torch.ones(3)  # the sim moves...
        assert torch.equal(mirror.q, torch.zeros(3))  # ...but no tick yet: memo
        tick.step()
        assert mirror.n_refreshes == 0  # still lazy — nothing read it
        assert torch.equal(reader.out, torch.ones(3))  # read → refresh → fresh
        assert mirror.n_refreshes == 1
        _ = reader.out  # memo: no second refresh
        assert mirror.n_refreshes == 1

    def test_double_bump_single_refresh(self):
        g, world, tick, mirror, reader = self._graph()
        g.reset()
        tick.step()
        tick.step()
        _ = mirror.q
        assert mirror.n_refreshes == 1  # extra bumps coalesce; refresh is lazy

    def test_unread_source_never_refreshes(self):
        g, world, tick, mirror, reader = self._graph()
        g.reset()
        for _ in range(3):
            tick.step()
        assert mirror.n_refreshes == 0

    def test_refresh_rides_external_write(self):
        with build("g") as g:
            action = external("action", shape=(3,))
            last = LastActionsCfg().make(action=action, name="last")
        g.reset()
        action.set(torch.full((3,), 7.0))
        assert torch.equal(last.last_actions, torch.full((3,), 7.0))

    def test_held_is_constant_between_resets(self):
        with build("g") as g:
            held = HeldCfg(level=3).make(name="held")
        g.reset()
        assert torch.equal(held.value, torch.full((2,), 3.0))
        held.cfg.level = 9
        assert torch.equal(held.value, torch.full((2,), 3.0))  # still held
        g.reset()
        assert torch.equal(held.value, torch.full((2,), 9.0))

    def test_refresh_on_requires_idempotent_with_refresh(self):
        with pytest.raises(GraphError, match="refresh_on"):
            with build("g"):
                tick = Tick()
                u = external("u", shape=(3,))
                FilterCfg(alpha=0.5).make(u=u, refresh_on=tick.tick)

    def test_reset_clears_refresh_needed(self):
        g, world, tick, mirror, reader = self._graph()
        g.reset()
        world.q = torch.ones(3)
        tick.step()  # mirror is now refresh-needed
        g.reset()  # ...but reset re-seeds and CLEARS it
        assert torch.equal(mirror.q, torch.ones(3))  # the seed (from world)
        assert mirror.n_refreshes == 0

    def _sensor_graph(self):
        world = World()
        with build("g") as g:
            tick = Tick()
            sensor = SensorCfg().make(world, name="sensor", refresh_on=tick.tick)
        return g, world, tick, sensor

    def test_pending_refresh_survives_reset_when_declared(self):
        # The stale-camera bug: reset repositions the sensor without seeding
        # frames; cancelling the tick-scheduled refresh would serve the
        # PRE-reset frame to every reader on any step that resets an env.
        g, world, tick, sensor = self._sensor_graph()
        g.reset()
        tick.step()
        assert torch.equal(sensor.frame, torch.zeros(3))  # seed read
        world.q = torch.ones(3)  # sim rendered a new frame...
        tick.step()  # ...refresh scheduled...
        g.reset()  # ...and a reset lands the same step
        assert torch.equal(sensor.frame, torch.ones(3))  # fresh, not stale
        assert sensor.n_refreshes == 2

    def test_sensor_refreshes_stay_lazy_and_coalesced(self):
        # refresh_after_reset must not break laziness: upstream resets and
        # tick bumps may re-schedule, but nothing runs until a read, and
        # any number of pending schedules coalesce into ONE refresh.
        g, world, tick, sensor = self._sensor_graph()
        g.reset()
        tick.step()
        g.reset()
        tick.step()
        assert sensor.n_refreshes == 0  # scheduled twice, ran never
        _ = sensor.frame
        assert sensor.n_refreshes == 1  # one read → one refresh
        _ = sensor.frame
        assert sensor.n_refreshes == 1  # memo holds between schedules


# ── Feedback: finalize checks ───────────────────────────────────────────────


class TestFeedback:
    def test_unconnected_feedback_fails_finalize(self):
        with pytest.raises(GraphError, match="unconnected Feedback"):
            with build("g"):
                u = external("u", shape=(3,))
                fb = Feedback()
                AddCfg().make(a=u, b=fb)

    def test_double_connect_raises(self):
        with pytest.raises(GraphError, match="exactly once"):
            with build("g"):
                u = external("u", shape=(3,))
                fb = Feedback()
                filt = FilterCfg(alpha=0.5).make(u=u)
                fb.connect(filt.q)
                fb.connect(filt.q)

    def test_feedback_to_stateless_fails(self):
        with pytest.raises(GraphError, match="feedback => owned"):
            with build("g"):
                u = external("u", shape=(3,))
                fb = Feedback()
                n1 = AddCfg().make(a=u, b=fb)
                n2 = AddCfg().make(a=u, b=u)
                fb.connect(n2.out)

    def test_allow_stateless_escape_hatch(self):
        with build("g") as g:
            u = external("u", shape=(3,))
            fb = Feedback(allow_stateless=True)
            n1 = AddCfg().make(a=u, b=fb, name="n1")
            n2 = AddCfg().make(a=u, b=u, name="n2")
            fb.connect(n2.out)
        assert "n1" in g.nodes


# ── Program: entries, attribution, audits ───────────────────────────────────


class TestProgram:
    def _program(self):
        with build("g") as g:
            u = external("u", shape=(3,))
            tick = Tick()
            filt = FilterCfg(alpha=0.5).make(u=u, name="filt")
            reader = ScaleCfg(gain=1.0).make(x=filt.q, name="reader")

        def pre_physics_step(a):
            u.set(a)
            filt.step()

        def apply_action():
            tick.step()

        def get_observations():
            return reader.out

        program = g.program(
            pre_physics_step=pre_physics_step,
            apply_action=apply_action,
            get_dones=None,
            get_observations=get_observations,
            expected_steps={tick: 2},
        )
        return g, program, u, tick, filt

    def test_cycle_complete_passes(self):
        g, program, u, tick, filt = self._program()
        program.reset()
        program.pre_physics_step(torch.ones(3))
        program.apply_action()
        program.apply_action()  # decimation = 2
        program.get_observations()
        program.assert_cycle_complete()

    def test_buffer_reads_without_resolving(self):
        g, program, u, tick, filt = self._program()
        program.reset()
        program.pre_physics_step(torch.ones(3))
        obs = program.get_observations()
        reader = g.nodes["reader"]
        n_computes = reader.n_computes
        assert torch.equal(program.buffer("reader.out"), obs)
        assert torch.equal(program.buffer("u"), torch.ones(3))
        program.buffer("filt.q")
        # raw reads never advance or recompute anything
        assert reader.n_computes == n_computes
        with pytest.raises(GraphError, match="no external"):
            program.buffer("nonexistent")
        with pytest.raises(GraphError, match="no node named"):
            program.buffer("nonexistent.attr")

    def test_freeze_is_caught(self):
        g, program, u, tick, filt = self._program()
        program.reset()
        program.pre_physics_step(torch.ones(3))
        program.apply_action()  # only one of the expected two tick steps
        with pytest.raises(AuditError, match="Tick"):
            program.assert_cycle_complete()

    def test_double_advance_is_caught(self):
        g, program, u, tick, filt = self._program()
        program.reset()
        program.pre_physics_step(torch.ones(3))
        filt.step()  # the double advance
        program.apply_action()
        program.apply_action()
        with pytest.raises(AuditError, match="filt: 2"):
            program.assert_cycle_complete()

    def test_none_entry_is_noop(self):
        g, program, *_ = self._program()
        assert program.get_dones() is None

    def test_entry_attribution_records_reads(self):
        g, program, u, tick, filt = self._program()
        program.reset()
        program.pre_physics_step(torch.ones(3))
        program.apply_action()
        program.apply_action()
        program.get_observations()
        reads = g.entry_reads()
        assert any("filt.q" in r for r in reads.get("get_observations", ()))

    def test_idempotence_check_catches_misfiled_node(self):
        class SneakyCounter(IdempotentStatefulNode):
            def __init__(self, cfg):
                self.count = OutTensor()

            def reset(self, env_ids=None):
                self.count = torch.zeros(1)

            def refresh(self):
                self.count = self.count + 1  # NOT idempotent

        @dataclass(kw_only=True)
        class SneakyCfg(NodeCfg):
            class_type = SneakyCounter

        with build("g") as g:
            tick = Tick()
            SneakyCfg().make(name="sneaky", refresh_on=tick.tick)
        program = g.program(step=None)
        program.reset()
        with pytest.raises(AuditError, match="not idempotent"):
            program.check_idempotent_refreshes()

    def test_idempotence_check_passes_honest_sync(self):
        world = World()
        with build("g") as g:
            tick = Tick()
            MirrorCfg().make(world, name="mirror", refresh_on=tick.tick)
        program = g.program(step=None)
        program.reset()
        program.check_idempotent_refreshes()  # no raise


# ── end to end: the page-1 tutorial env, miniaturized ───────────────────────


class TestReachTutorial:
    def test_three_cycles(self):
        world = World()

        class TargetNode(IdempotentStatefulNode):
            def __init__(self, cfg):
                self.q_target = OutTensor()

            def reset(self, env_ids=None):
                self.q_target = torch.full((3,), 0.5)

        @dataclass(kw_only=True)
        class TargetCfg(NodeCfg):
            class_type = TargetNode

        class ErrorNode(Node):
            def __init__(self, cfg, *, q, q_target):
                self.q = q
                self.q_target = q_target
                self.error = OutTensor()

            def compute(self):
                self.error = torch.norm(self.q - self.q_target, dim=-1, keepdim=True)

        @dataclass(kw_only=True)
        class ErrorCfg(NodeCfg):
            class_type = ErrorNode

        with build("reach") as g:
            actions = external("policy_actions", shape=(3,))
            sim_tick = Tick()
            articulation = MirrorCfg().make(world, name="articulation", refresh_on=sim_tick.tick)
            target = TargetCfg().make(name="target")
            error = ErrorCfg().make(q=articulation.q, q_target=target.q_target, name="error")
            last_cmd_fb = Feedback()
            obs = AddCfg().make(
                a=last_cmd_fb, b=last_cmd_fb, name="obs"
            )  # trivial packer over the feedback
            command = FilterCfg(alpha=0.5).make(u=actions, name="command")
            last_cmd_fb.connect(command.q)

        def pre_physics_step(a):
            actions.set(a)
            command.step()
            world.q = command.q.clone()  # "the robot tracks perfectly"

        def apply_action():
            sim_tick.step()

        def get_rewards():
            return -error.error

        program = g.program(
            pre_physics_step=pre_physics_step, apply_action=apply_action, get_rewards=get_rewards
        )
        program.reset()

        rewards = []
        for _ in range(3):
            program.pre_physics_step(torch.full((3,), 0.5))  # act toward target
            program.apply_action()
            rewards.append(program.get_rewards().item())
            program.assert_cycle_complete()

        # command converges to 0.5, so |q - q_target| -> 0: reward improves
        assert rewards[0] < rewards[1] < rewards[2]
        assert rewards[2] > -0.2
        # feedback read reflects the stepped command
        assert torch.equal(obs.out, 2 * command.q)


# ── setup_scene, dry-cycle setup ────────────────────────────────────────────


class FakeScene:
    def __init__(self, log):
        self.log = log

    def clone_environments(self, copy_from_source=True):
        self.log.append("clone")


class TestProgramSetup:
    def _program(self, sample_in_reset=False):
        world = World()

        class SceneA(IdempotentStatefulNode):
            requires_env = True
            post_clone_setup = False

            def __init__(self, cfg, env):
                self.env = env
                self.q = OutTensor()

            def reset(self, env_ids=None):
                self.q = torch.rand(3) if sample_in_reset else torch.zeros(3)

            def setup_scene(self):
                self.env.log.append("pre")

        @dataclass(kw_only=True)
        class SceneACfg(NodeCfg):
            class_type = SceneA

        class SceneB(IdempotentStatefulNode):
            requires_env = True
            post_clone_setup = True

            def __init__(self, cfg, env):
                self.env = env
                self.p = OutTensor()

            def reset(self, env_ids=None):
                self.p = torch.zeros(1)

            def setup_scene(self):
                self.env.log.append("post")

        @dataclass(kw_only=True)
        class SceneBCfg(NodeCfg):
            class_type = SceneB

        log = []
        scene = FakeScene(log)
        with build("g") as g:
            u = external("u", shape=(3,))
            tick = Tick()
            a = SceneACfg().make(scene, name="a")
            SceneBCfg().make(scene, name="b")
            filt = FilterCfg(alpha=0.5).make(u=u, name="filt")
            obs = ScaleCfg(gain=1.0).make(x=filt.q, name="obs")

        def pre_physics_step(act):
            u.set(act)
            filt.step()

        def apply_action():
            tick.step()

        def get_observations():
            return obs.out

        program = g.program(
            pre_physics_step=pre_physics_step,
            apply_action=apply_action,
            get_observations=get_observations,
            expected_steps={tick: 2},
        )
        return g, program, scene, log, filt

    def test_setup_scene_order(self):
        g, program, scene, log, filt = self._program()
        program.setup_scene(scene)
        assert log == ["pre", "clone", "post"]

    def test_dry_cycle_runs_and_validates(self):
        g, program, *_ = self._program()
        returns = program.setup(
            warmup_args={"pre_physics_step": (torch.ones(3),)}, warmup_repeats={"apply_action": 2}
        )
        assert torch.equal(returns["get_observations"], torch.full((3,), 0.5))
        # post-setup: state re-seeded as if the dry cycle never happened
        assert torch.equal(g.nodes["filt"].q, torch.zeros(3))

    def test_dry_cycle_catches_incomplete_program(self):
        g, program, *_ = self._program()
        # apply_action only once — the tick expects two steps per cycle
        with pytest.raises(AuditError, match="Tick"):
            program.setup(
                warmup_args={"pre_physics_step": (torch.ones(3),)},
                warmup_repeats={"apply_action": 1},
            )

    def test_rng_guard(self):
        torch.manual_seed(1234)
        expected = torch.rand(4)
        torch.manual_seed(1234)
        g, program, *_ = self._program(sample_in_reset=True)
        program.setup(
            warmup_args={"pre_physics_step": (torch.ones(3),)}, warmup_repeats={"apply_action": 2}
        )
        assert torch.equal(torch.rand(4), expected)  # stream untouched

    def test_unset_unshaped_external_fails_setup(self):
        with build("g") as g:
            u = external("u")  # no shape, never set
            AddCfg().make(a=u, b=u, name="add")
        program = g.program(step=None)
        with pytest.raises(GraphError, match="no value for the dry cycle"):
            program.setup()

    def test_entry_name_collision_rejected(self):
        with build("g") as g:
            pass
        with pytest.raises(GraphError, match="collides"):
            g.program(reset=lambda: None)

    def test_entry_name_collision_covers_late_attrs(self):
        # _expected is assigned in __init__ too — the guard must see every
        # instance attribute, not just the ones set before the entry loop
        with build("g") as g:
            pass
        with pytest.raises(GraphError, match="collides"):
            g.program(_expected=lambda: None)


# ── introspection ───────────────────────────────────────────────────────────


class TestIntrospection:
    def _graph(self):
        with build("g") as g:
            u = external("u", shape=(3,))
            fb = Feedback()
            obs = AddCfg().make(a=u, b=fb, name="obs")
            filt = FilterCfg(alpha=0.5).make(u=u, name="filt")
            fb.connect(filt.q)
            dead = AddCfg().make(a=u, b=u, name="dead")
        return g, u, obs, filt, dead

    def test_wiring_dump(self):
        g, *_ = self._graph()
        text = g.wiring()
        assert "obs  [stateless]" in text
        assert "b <- feedback -> filt.q" in text
        assert "filt  [progressive]" in text
        assert "externals: u" in text

    def test_trace(self):
        g, *_ = self._graph()
        text = g.trace("obs.out")
        assert text.splitlines()[0].startswith("obs.out")
        assert "feedback — not descended" in text
        assert "external u" in text

    def test_dead_output_scan(self):
        g, u, obs, filt, dead = self._graph()
        # Before anything reads obs.out, it is dead too — the scan is honest.
        assert "dead output: obs.out" in g.check_wiring()
        # Real usage: reads happen under Program entries (the dry cycle), and
        # entry-attributed reads mark outputs live.
        program = g.program(get_obs=lambda: obs.out)
        program.reset()
        u.set(torch.ones(3))
        program.get_obs()
        report = g.check_wiring()
        assert "dead output: dead.out" in report
        assert "obs.out" not in report

    def test_never_dirtied_refresh_warning(self):
        class Orphan(IdempotentStatefulNode):
            def __init__(self, cfg):
                self.q = OutTensor()

            def reset(self, env_ids=None):
                self.q = torch.zeros(1)

            def refresh(self):
                self.q = torch.zeros(1)

        @dataclass(kw_only=True)
        class OrphanCfg(NodeCfg):
            class_type = Orphan

        with build("g") as g:
            OrphanCfg().make(name="orphan")
        assert any("never refresh" in w for w in g.warnings)
        assert "orphan" in g.check_wiring()


class TestPin:
    """pin(ref, tensor): the capture-mode override (a tracer's wrapped
    tensors flow through member reads; deployment-plan cuts become settable without
    resolving sim-side upstream)."""

    def _build(self):
        with build("g") as g:
            u = external("u", shape=(3,))
            v = external("v", shape=(3,))
            add = AddCfg().make(a=u, b=v, name="add")
            add_out = add.out  # TensorRef (capture phase)
            scale = ScaleCfg().make(x=add.out, name="scale")
        return g, u, v, add, add_out, scale

    def test_pin_skips_producer_and_feeds_readers(self):
        g, u, v, add, add_out, scale = self._build()
        u.set(torch.ones(3))
        v.set(torch.ones(3))
        assert torch.equal(scale.out, torch.full((3,), 4.0))
        n = add.n_computes
        g.pin(add_out, torch.full((3,), 5.0))
        assert torch.equal(scale.out, torch.full((3,), 10.0))
        u.set(torch.zeros(3))  # dirties add — but pinned
        assert torch.equal(scale.out, torch.full((3,), 10.0))
        assert add.n_computes == n  # producer never ran

    def test_pin_preserves_object_identity(self):
        class Probe(Node):
            def __init__(self, cfg, *, x):
                self.x = x
                self.out = OutTensor()
                self.seen = None

            def compute(self):
                self.seen = self.x
                self.out = self.x * 1.0

        @dataclass(kw_only=True)
        class ProbeCfg(NodeCfg):
            class_type = Probe

        with build("g") as g:
            src = ScaleCfg().make(x=external("u", shape=(3,)), name="src")
            src_out = src.out
            probe = ProbeCfg().make(x=src.out, name="probe")
        wrapped = torch.arange(3.0)  # stands in for a traced tensor
        g.pin(src_out, wrapped)
        probe.out
        assert probe.seen is wrapped  # the OBJECT, not a copy

    def test_unpin_restores_real_buffer(self):
        g, u, v, add, add_out, scale = self._build()
        u.set(torch.ones(3))
        v.set(torch.ones(3))
        g.pin(add_out, torch.full((3,), 5.0))
        assert torch.equal(scale.out, torch.full((3,), 10.0))
        g.unpin(add_out)
        assert torch.equal(scale.out, torch.full((3,), 4.0))

    def test_pin_external_identity_and_set_conflict(self):
        g, u, v, add, add_out, scale = self._build()
        v.set(torch.zeros(3))
        wrapped = torch.ones(3)
        g.pin(u, wrapped)
        assert torch.equal(scale.out, torch.full((3,), 2.0))
        with pytest.raises(GraphError, match="pinned"):
            u.set(torch.zeros(3))
        g.unpin(u)
        u.set(torch.zeros(3))  # works again
        assert torch.equal(scale.out, torch.zeros(3))

    def test_pin_bypasses_producer_that_cannot_run(self):
        class Sim(Node):
            """Stands in for a sim-side node absent at deployment."""

            def __init__(self, cfg):
                self.out = OutTensor()

            def compute(self):
                raise RuntimeError("sim-side compute must never run")

        @dataclass(kw_only=True)
        class SimCfg(NodeCfg):
            class_type = Sim

        with build("g") as g:
            sim = SimCfg().make(name="sim")
            sim_out = sim.out
            scale = ScaleCfg().make(x=sim.out, name="scale")
        g.pin(sim_out, torch.ones(3))
        assert torch.equal(scale.out, torch.full((3,), 2.0))

    def test_own_stage_writes_land_under_the_pin(self):
        with build("g") as g:
            u = external("u", shape=(3,))
            filt = FilterCfg(alpha=0.5).make(u=u, name="filt")
            filt_q = filt.q
        g.reset()
        u.set(torch.ones(3))
        g.pin(filt_q, torch.full((3,), 9.0))
        filt.step()  # real buffer: 0.5
        assert torch.equal(filt.q, torch.full((3,), 9.0))  # readers see pin
        g.unpin(filt_q)
        assert torch.equal(filt.q, torch.full((3,), 0.5))  # stepped underneath

    def test_pin_errors(self):
        from dex_tensors.engine import pin as engine_pin

        with build("g") as g:
            u = external("u", shape=(3,))
            add = AddCfg().make(a=u, b=u, name="add")
            add_out = add.out
            with pytest.raises(GraphError, match="finalize"):
                g.pin(add_out, torch.ones(3))  # capture phase
        with pytest.raises(GraphError, match="expects a tensor"):
            g.pin(add_out, 3.0)
        u.set(torch.ones(3))
        add.out  # allocate the buffer
        with pytest.raises(GraphError):
            g.pin(add_out, torch.ones(5))  # shape mismatch
        with pytest.raises(GraphError, match="not pinned"):
            g.unpin(add_out)
        # module-level helper finds the graph from the ref
        engine_pin(add_out, torch.zeros(3))
        assert torch.equal(add.out, torch.zeros(3))
