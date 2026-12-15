"""``Program.release_buffers()``: the public release of a finished program.

After release every buffer the engine allocated is gone — node slot buffers
(pre-allocated at declaration or allocated by the first write), external
input buffers, the dry cycle's ``warmup_returns`` — the program refuses to
compute with one clear message (and so do the graph, node handles and
externals underneath it: nothing re-allocates behind ``released``), a second
release is a no-op, and the introspection surface (entry names, node names,
wiring, observation refs) still works. CPU only; no Kit.
"""

import gc
import weakref
from dataclasses import dataclass

import pytest
import torch

from dex_tensors.engine import (
    GraphError,
    IdempotentStatefulNode,
    Node,
    NodeCfg,
    OutTensor,
    ProgressiveStatefulNode,
    TensorRef,
    Tick,
    build,
    external,
)


class FilterNode(ProgressiveStatefulNode):
    """Owned state allocated by the first write (no declared shape)."""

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


class MirrorNode(IdempotentStatefulNode):
    """Owned state pre-allocated at declaration (``OutTensor(shape=)``)."""

    def __init__(self, cfg, *, action):
        self.action = action
        self.last = OutTensor(shape=(3,))

    def reset(self, env_ids=None):
        self.last = torch.zeros(3)

    def refresh(self):
        self.last = self.action


@dataclass(kw_only=True)
class MirrorCfg(NodeCfg):
    class_type = MirrorNode


class ScaleNode(Node):
    def __init__(self, cfg, *, x):
        self.x = x
        self.out = OutTensor()

    def compute(self):
        self.out = self.x * 2.0


@dataclass(kw_only=True)
class ScaleCfg(NodeCfg):
    class_type = ScaleNode


# every engine-allocated buffer of the program below, by name-form key
BUFFER_KEYS = ("filt.q", "mirror.last", "reader.out", "Tick.tick", "u", "v")


def _program():
    with build("rel") as g:
        u = external("u", shape=(3,))  # declared shape: allocated at build
        v = external("v")  # unshaped: allocated by set()
        tick = Tick()
        filt = FilterCfg().make(u=u, name="filt")
        mirror = MirrorCfg().make(action=u, name="mirror", refresh_on=tick.tick)
        reader = ScaleCfg().make(x=filt.q, name="reader")

    def pre_physics_step(action):
        u.set(action)
        v.set(action)
        filt.step()

    def apply_action():
        tick.step()

    def get_observations():
        return {"policy": {"q": reader.out, "last": mirror.last}}

    program = g.program(
        pre_physics_step=pre_physics_step,
        apply_action=apply_action,
        get_dones=None,
        get_observations=get_observations,
    )
    return g, program


def _setup(program):
    # an unshaped external needs a value before the dry cycle; the return
    # value is dropped on purpose — it aliases the slot buffers
    program.graph.ref("v").set(torch.zeros(3))
    program.setup(warmup_args={"pre_physics_step": (torch.ones(3),)})


def _buffer_refs(program, keys):
    # weak references only — the test must not keep the buffers alive itself
    return {key: weakref.ref(program.buffer(key)) for key in keys}


class TestReleaseFrees:
    def test_release_clears_every_sharing_program_warmup(self) -> None:
        with build("siblings") as graph:
            source = external("source", shape=(3,))
            pinned = external("pinned", shape=(3,))
        owned = torch.full((3,), 7.0)
        graph.pin(pinned, owned)
        first = graph.program(read=source.read, pinned=pinned.read)
        sibling = graph.program(read=source.read, pinned=pinned.read)
        first.setup()
        sibling.setup()
        tensor_ref = weakref.ref(first.warmup_returns["read"])
        assert sibling.warmup_returns["read"] is tensor_ref()

        first.release_buffers()
        gc.collect()

        assert first.released and sibling.released
        assert first.warmup_returns == sibling.warmup_returns == {}
        assert tensor_ref() is None
        assert pinned.read() is owned
        assert torch.equal(owned, torch.full((3,), 7.0))
        with pytest.raises(GraphError, match="released"):
            sibling.read()

    def test_graph_does_not_keep_dropped_programs_alive(self) -> None:
        with build("dropped_program") as graph:
            source = external("source", shape=(3,))
        first = graph.program(read=source.read)
        sibling = graph.program(read=source.read)
        sibling.setup()
        sibling_ref = weakref.ref(sibling)
        del sibling
        gc.collect()
        assert sibling_ref() is None
        first.release_buffers()

    def test_caller_held_sibling_warmup_result_survives(self) -> None:
        with build("held_warmup") as graph:
            source = external("source", shape=(3,))
        first = graph.program(read=source.read)
        sibling = graph.program(read=source.read)
        first.setup()
        held = sibling.setup()
        first.release_buffers()
        assert first.warmup_returns == sibling.warmup_returns == {}
        assert torch.equal(held["read"], torch.zeros(3))

    def test_every_engine_and_node_buffer_is_gone(self):
        _g, program = _program()
        _setup(program)
        refs = _buffer_refs(program, BUFFER_KEYS)
        dead_before = [key for key, ref in refs.items() if ref() is None]
        assert dead_before == []

        program.release_buffers()
        gc.collect()

        alive_after = [key for key, ref in refs.items() if ref() is not None]
        assert alive_after == []
        assert program.warmup_returns == {}
        assert program.released

    def test_release_before_setup_frees_the_declared_buffers(self):
        _g, program = _program()
        # only the declared-shape slot and external exist before any stage ran
        refs = _buffer_refs(program, ("mirror.last", "u"))

        program.release_buffers()
        gc.collect()

        alive_after = [key for key, ref in refs.items() if ref() is not None]
        assert alive_after == []
        assert program.released

    def test_caller_held_tensor_survives_release(self):
        _g, program = _program()
        _setup(program)
        # one real step leaves filt.q at a value a zeroing release could not
        # fake: 0.5 * 0 + 0.5 * 1
        program.pre_physics_step(torch.ones(3))
        held = program.buffer("filt.q")
        assert torch.equal(held, torch.full((3,), 0.5))

        program.release_buffers()
        gc.collect()

        # release drops the engine's references only — never frees or wipes
        # storage under a tensor somebody else still holds
        assert torch.equal(held, torch.full((3,), 0.5))

    def test_pinned_tensor_is_left_to_its_owner(self):
        g, program = _program()
        _setup(program)
        owned = torch.full((3,), 7.0)
        g.pin(g.ref("u"), owned)

        program.release_buffers()
        gc.collect()

        # the pin is the caller's object: release must leave it in place, not
        # just leave its contents alone
        assert g.ref("u").read() is owned
        assert torch.equal(owned, torch.full((3,), 7.0))


class TestReleasedProgramRefusesToCompute:
    MSG = "program 'rel' is released"

    def test_entries_raise(self):
        _g, program = _program()
        _setup(program)
        program.release_buffers()
        with pytest.raises(GraphError, match=self.MSG):
            program.pre_physics_step(torch.ones(3))
        with pytest.raises(GraphError, match=self.MSG):
            program.apply_action()
        with pytest.raises(GraphError, match=self.MSG):
            program.get_observations()

    def test_reset_and_setup_raise(self):
        _g, program = _program()
        _setup(program)
        program.release_buffers()
        with pytest.raises(GraphError, match=self.MSG):
            program.reset()
        with pytest.raises(GraphError, match=self.MSG):
            program.setup(warmup_args={"pre_physics_step": (torch.ones(3),)})

    def test_buffer_read_raises(self):
        _g, program = _program()
        _setup(program)
        program.release_buffers()
        with pytest.raises(GraphError, match=self.MSG):
            program.buffer("filt.q")
        with pytest.raises(GraphError, match=self.MSG):
            program.buffer("u")

    @pytest.mark.parametrize("with_hook", [False, True])
    def test_setup_scene_refuses_before_hooks_and_clone(self, with_hook: bool) -> None:
        events: list[str] = []

        class SceneNode(Node):
            def __init__(self, cfg: NodeCfg) -> None:
                pass

            def compute(self) -> None:
                pass

            def setup_scene(self) -> None:
                events.append("setup_scene")

        @dataclass(kw_only=True)
        class SceneCfg(NodeCfg):
            class_type = SceneNode

        with build("rel") as graph:
            if with_hook:
                SceneCfg().make(name="scene")
            Tick()
        program = graph.program()

        def clone(nodes: list[Node]) -> None:
            events.append("clone")

        nodes = program.setup_scene(scene=None, clone=clone)
        expected = ["setup_scene", "clone"] if with_hook else ["clone"]
        assert events == expected
        assert len(nodes) == int(with_hook)
        program.release_buffers()

        with pytest.raises(GraphError, match=self.MSG + r".*setup_scene\(\) cannot run"):
            program.setup_scene(scene=None, clone=clone)
        assert events == expected

    def test_idempotence_audit_raises(self):
        _g, program = _program()
        _setup(program)
        program.release_buffers()
        with pytest.raises(GraphError, match=self.MSG):
            program.check_idempotent_refreshes()

    def test_cycle_audit_and_multi_gpu_sync_raise(self):
        # the first driver call of a cycle: unguarded, the audit would report
        # a freeze ("a hook forgot the step") instead of the release, and the
        # sync would issue collectives from a released rank
        _g, program = _program()
        _setup(program)
        program.release_buffers()
        with pytest.raises(GraphError, match=self.MSG):
            program.assert_cycle_complete()
        with pytest.raises(GraphError, match=self.MSG):
            program.sync_multi_gpu()

    def test_message_names_the_operation(self):
        _g, program = _program()
        _setup(program)
        program.release_buffers()
        with pytest.raises(GraphError, match=r"reset\(\) cannot run"):
            program.reset()
        with pytest.raises(GraphError, match=r"entry apply_action\(\) cannot run"):
            program.apply_action()

    def test_declared_noop_entry_stays_a_noop(self):
        _g, program = _program()
        _setup(program)
        program.release_buffers()
        assert program.get_dones() is None


class TestReleaseIsIdempotentAndInspectable:
    def test_second_release_is_a_noop(self):
        _g, program = _program()
        _setup(program)
        program.release_buffers()
        program.release_buffers()
        assert program.released
        assert program.warmup_returns == {}
        with pytest.raises(GraphError, match="released"):
            program.buffer("filt.q")

    def test_not_released_until_called(self):
        _g, program = _program()
        assert not program.released
        with pytest.raises(AttributeError):
            program.released = True

    def test_inspection_survives_release(self):
        g, program = _program()
        _setup(program)
        program.release_buffers()

        assert program.entry_names == [
            "pre_physics_step",
            "apply_action",
            "get_dones",
            "get_observations",
        ]
        assert set(g.nodes) == {"Tick", "filt", "mirror", "reader"}
        assert program.graph is g
        assert "filt  [progressive] FilterNode" in g.wiring()
        assert "reader.out  [stateless]" in g.trace("reader.out")
        assert g.readers_of("filt") == {"reader"}
        assert program.deployment_plan is None

        obs = program.observation_refs()
        assert set(obs) == {"policy"}
        assert isinstance(obs["policy"]["q"], TensorRef)
        assert g.ref_key(obs["policy"]["q"]) == "reader.out"
        assert g.ref_key(obs["policy"]["last"]) == "mirror.last"


class TestReleasedGraphRefuses:
    """The latch lives on the graph, not on the Program: a caller that kept
    a node handle or an external, or reaches one through ``program.graph``,
    is refused the same way. Nothing re-allocates behind ``released``."""

    MSG = "graph 'rel' is released"

    def test_external_set_and_write_raise(self):
        g, program = _program()
        _setup(program)
        program.release_buffers()
        with pytest.raises(GraphError, match=self.MSG):
            g.ref("v").set(torch.zeros(3))
        with pytest.raises(GraphError, match=self.MSG):
            g.ref("u").write_(torch.zeros(3))
        # the refused set() did not grow the external's buffer back
        with pytest.raises(GraphError, match=self.MSG):
            g.buffer("v")

    def test_external_read_raises_but_a_pin_is_still_the_callers(self):
        g, program = _program()
        _setup(program)
        owned = torch.full((3,), 7.0)
        g.pin(g.ref("u"), owned)
        program.release_buffers()
        with pytest.raises(GraphError, match=self.MSG):
            g.ref("v").read()
        assert g.ref("u").read() is owned

    def test_pinned_node_output_still_reads_through_the_graph(self):
        g, program = _program()
        _setup(program)
        owned = torch.full((3,), 7.0)
        g.pin(g.ref("mirror.last"), owned)
        program.release_buffers()
        # a pin is the caller's object: the graph hands it back, while the
        # Program surface refuses every key
        assert g.buffer("mirror.last") is owned
        with pytest.raises(GraphError, match="program 'rel' is released"):
            program.buffer("mirror.last")

    def test_graph_reset_raises(self):
        g, program = _program()
        _setup(program)
        program.release_buffers()
        with pytest.raises(GraphError, match=self.MSG):
            g.reset()
        # no owned slot was re-seeded by the refused reset
        with pytest.raises(GraphError, match=self.MSG):
            g.buffer("filt.q")

    @pytest.mark.parametrize("key", ["u", "mirror.last"])
    @pytest.mark.parametrize(
        ("shape", "dtype"),
        [((3,), torch.float32), ((7, 5), torch.float32), ((3,), torch.float64)],
        ids=["matching", "wrong_shape", "wrong_dtype"],
    )
    def test_new_pin_raises_after_release(
        self, key: str, shape: tuple[int, ...], dtype: torch.dtype
    ) -> None:
        graph, program = _program()
        _setup(program)
        ref = graph.ref(key)
        program.release_buffers()

        with pytest.raises(GraphError, match=self.MSG + r".*pin\(\) cannot run"):
            graph.pin(ref, torch.ones(shape, dtype=dtype))
        with pytest.raises(GraphError, match=self.MSG):
            graph.buffer(key)

    @pytest.mark.parametrize("key", ["u", "mirror.last"])
    def test_existing_pin_cannot_be_replaced_but_can_be_removed(self, key: str) -> None:
        graph, program = _program()
        _setup(program)
        ref = graph.ref(key)
        owned = torch.full((3,), 7.0)
        graph.pin(ref, owned)
        program.release_buffers()
        assert graph.buffer(key) is owned

        with pytest.raises(GraphError, match=self.MSG + r".*pin\(\) cannot run"):
            graph.pin(ref, torch.zeros(3))
        assert graph.buffer(key) is owned
        graph.unpin(ref)
        with pytest.raises(GraphError, match=self.MSG):
            graph.buffer(key)

    def test_handle_reads_and_stages_raise(self):
        g, program = _program()
        _setup(program)
        program.release_buffers()
        filt = g.nodes["filt"]
        with pytest.raises(GraphError, match=self.MSG):
            filt.q
        with pytest.raises(GraphError, match=self.MSG):
            g.nodes["reader"].out
        with pytest.raises(GraphError, match=self.MSG):
            filt.step()

    def test_graph_buffer_read_raises(self):
        g, program = _program()
        _setup(program)
        program.release_buffers()
        with pytest.raises(GraphError, match=self.MSG):
            g.buffer("mirror.last")
        with pytest.raises(GraphError, match=self.MSG):
            g.buffer("u")

    def test_message_names_the_operation(self):
        g, program = _program()
        _setup(program)
        program.release_buffers()
        with pytest.raises(GraphError, match=r"external 'v'\.set\(\) cannot run"):
            g.ref("v").set(torch.zeros(3))
        with pytest.raises(GraphError, match=r"filt\.step\(\) cannot run"):
            g.nodes["filt"].step()
        # a stale stateless read reaches the stage guard first; a progressive
        # read has no stage to run and reaches the read guard
        with pytest.raises(GraphError, match=r"reader\.compute\(\) cannot run"):
            g.nodes["reader"].out
        with pytest.raises(GraphError, match=r"reading filt\.q cannot run"):
            g.nodes["filt"].q

    def test_released_flag_is_the_graphs(self):
        g, program = _program()
        _setup(program)
        assert not g.released
        program.release_buffers()
        assert g.released
        assert program.released
        with pytest.raises(AttributeError):
            g.released = False
