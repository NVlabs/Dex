"""Program.bind_scene() / Program.detach(): the live-stage swap path.

bind_scene() rebinds a freshly built program to an already-authored stage:
every scene node (a node with setup_scene) must implement bind_scene, and a
bind may seed owned state with reset-seed write semantics. detach() gives
every node its detach() hook, then releases the swapped-out program through
the one buffer teardown (release_buffers(), latched) and returns its slot
storage.
"""

from dataclasses import dataclass

import pytest
import torch

from dex_tensors.engine import GraphError, IdempotentStatefulNode, Node, NodeCfg, OutTensor, build


class Stage:
    """Stands in for the live stage: an entity the scene node binds to."""

    def __init__(self, q=3.0):
        self.q = torch.full((2,), float(q))
        self.authored = 0


class BindableSceneNode(IdempotentStatefulNode):
    requires_env = True

    def __init__(self, cfg, env):
        self.stage = env
        self.q = OutTensor()
        self.binds = 0
        self.detached = 0

    def setup_scene(self):
        self.stage.authored += 1

    def bind_scene(self):
        self.binds += 1
        self.q = self.stage.q.clone()  # seed owned state from the stage

    def reset(self, env_ids=None):
        self.q = torch.zeros(2)

    def detach(self):
        self.detached += 1
        # a hook may read its own output on the way out (copy a last
        # value, release a resource built on it): the buffers are alive
        self.last_q = self.q.clone()


@dataclass(kw_only=True)
class BindableSceneCfg(NodeCfg):
    class_type = BindableSceneNode


class UnbindableSceneNode(IdempotentStatefulNode):
    requires_env = True

    def __init__(self, cfg, env):
        self.q = OutTensor()

    def setup_scene(self):
        pass

    def reset(self, env_ids=None):
        self.q = torch.zeros(2)


@dataclass(kw_only=True)
class UnbindableSceneCfg(NodeCfg):
    class_type = UnbindableSceneNode


class PlainNode(IdempotentStatefulNode):
    """Not a scene node: owns no sim handles, is never bound."""

    def __init__(self, cfg):
        self.v = OutTensor()

    def reset(self, env_ids=None):
        self.v = torch.ones(2)


@dataclass(kw_only=True)
class PlainCfg(NodeCfg):
    class_type = PlainNode


class HalfSceneNode(IdempotentStatefulNode):
    """bind_scene() without setup_scene(): outside the scene-node set, so
    the hook could never run — an authoring mistake, refused at
    registration."""

    def __init__(self, cfg):
        self.v = OutTensor()

    def bind_scene(self):
        pass

    def reset(self, env_ids=None):
        self.v = torch.ones(2)


@dataclass(kw_only=True)
class HalfSceneCfg(NodeCfg):
    class_type = HalfSceneNode


class RefreshingSceneNode(IdempotentStatefulNode):
    """A scene node downstream of another: its refresh() recomputes from
    the upstream, so a refresh left pending by the upstream's bind would
    overwrite its own bind seed on the next resolving read."""

    requires_env = True

    def __init__(self, cfg, env, *, upstream):
        self.stage = env
        self.upstream = upstream
        self.q = OutTensor()
        self.refreshes = 0

    def setup_scene(self):
        pass

    def bind_scene(self):
        self.q = self.stage.q.clone()  # the bind seed

    def refresh(self):
        self.refreshes += 1
        self.q = self.upstream * 100.0  # would clobber the seed

    def reset(self, env_ids=None):
        self.q = torch.zeros(2)


@dataclass(kw_only=True)
class RefreshingSceneCfg(NodeCfg):
    class_type = RefreshingSceneNode


class ReaderNode(Node):
    """Stateless memo over a seeded output: the resolving read that the
    stage branches' dirty propagation has to reach."""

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


def _build(stage, scene_cfg=BindableSceneCfg):
    with build("g") as g:
        scene = scene_cfg().make(stage, name="scene")
        plain = PlainCfg().make(name="plain")
    return g.program(), scene, plain


class TestBindScene:
    def test_binds_scene_nodes_only_and_never_authors(self):
        stage = Stage()
        prog, scene, plain = _build(stage)
        bound = prog.bind_scene()
        assert bound == [scene]
        assert scene.binds == 1
        assert stage.authored == 0

    def test_bind_seeds_owned_state_from_the_stage(self):
        stage = Stage(q=7.0)
        prog, _scene, _plain = _build(stage)
        prog.bind_scene()
        assert torch.all(prog.buffer("scene.q") == 7.0)

    def test_scene_node_without_bind_scene_rejected(self):
        with pytest.raises(GraphError, match="UnbindableSceneNode"):
            _build(Stage(), scene_cfg=UnbindableSceneCfg)[0].bind_scene()

    def test_non_scene_node_is_not_gated_by_adopt(self):
        # PlainNode has no setup_scene(): not a scene node by the one
        # definition, so seed="adopt" must not demand an adopt() from it.
        with build("g") as g:
            _plain = PlainCfg().make(name="plain")
        prog = g.program()
        prog.setup(seed="adopt")
        assert torch.all(prog.buffer("plain.v") == 1.0)

    def test_bind_scene_without_setup_scene_is_refused_at_registration(self):
        # The hook could never run (only setup_scene nodes are bound):
        # refused when the class is registered, not silently skipped.
        with pytest.raises(GraphError, match="HalfSceneNode.*bind_scene"):
            with build("g"):
                HalfSceneCfg().make(name="half")

    def test_setup_scene_and_bind_scene_walk_the_same_node_set(self):
        # one definition (_scene_states): the authoring path and the bind
        # path cannot disagree about which nodes are scene nodes.
        stage = Stage()
        with build("g") as g:
            a = BindableSceneCfg().make(stage, name="a")
            _plain = PlainCfg().make(name="plain")
            b = BindableSceneCfg().make(stage, name="b")
        prog = g.program()
        authored = prog.setup_scene(stage, clone=lambda pre: None)
        bound = prog.bind_scene()
        assert authored == bound == [a, b]
        assert [s.node for s in prog._scene_states()] == [a, b]

    def test_bind_seed_survives_a_refresh_left_pending_by_an_upstream_bind(self):
        stage = Stage(q=7.0)
        with build("g") as g:
            up = BindableSceneCfg().make(stage, name="up")
            down = RefreshingSceneCfg().make(stage, upstream=up.q, name="down")
        prog = g.program()
        prog.bind_scene()  # up binds first: marks down dirty
        # a RESOLVING read (handle access outside any stage) runs a pending
        # refresh first — the bind seed must win, as a reset seed would
        assert torch.all(down.q == 7.0)
        assert down.refreshes == 0

    def test_bind_propagates_into_a_stateless_reader(self):
        stage = Stage(q=7.0)
        with build("g") as g:
            scene = BindableSceneCfg().make(stage, name="scene")
            reader = ReaderCfg().make(x=scene.q, name="reader")
        prog = g.program()
        prog.bind_scene()
        assert torch.all(reader.out == 14.0)  # memo computed from the seed
        stage.q = torch.full((2,), 9.0)
        prog.bind_scene()  # re-seed from the stage
        assert torch.all(reader.out == 18.0)  # memo invalidated by the bind
        assert reader.computes == 2


class TestDetach:
    def test_nulls_slot_buffers_and_calls_detach_hooks(self):
        stage = Stage()
        prog, scene, _plain = _build(stage)
        prog.bind_scene()
        prog.detach()
        assert scene.detached == 1
        for state in prog._g._nodes:
            for slot in state.slots.values():
                assert slot.buffer is None

    def test_hooks_run_before_the_storage_release_in_registration_order(self):
        stage = Stage(q=7.0)
        order = []
        with build("g") as g:
            a = BindableSceneCfg().make(stage, name="a")
            b = BindableSceneCfg().make(stage, name="b")
        prog = g.program()
        prog.bind_scene()
        a.detach = lambda: order.append("a")
        b.detach = lambda: order.append(("b", float(b.q[0])))
        prog.detach()
        assert order == ["a", ("b", 7.0)]  # b read its own buffer alive

    def test_hook_reads_its_own_output_then_the_storage_is_gone(self):
        stage = Stage(q=7.0)
        prog, scene, _plain = _build(stage)
        prog.bind_scene()
        prog.detach()
        assert torch.all(scene.last_q == 7.0)  # read during the hook worked
        for state in prog._g._nodes:
            for slot in state.slots.values():
                assert slot.buffer is None
        with pytest.raises(GraphError, match="released"):
            _ = scene.q  # a read after detach raises

    def test_a_tensor_taken_before_detach_fails_on_its_next_read(self):
        stage = Stage(q=7.0)
        prog, _scene, _plain = _build(stage)
        prog.bind_scene()
        stale = prog.buffer("scene.q")
        assert torch.all(stale == 7.0)
        prog.detach()
        assert stale.untyped_storage().nbytes() == 0
        with pytest.raises(RuntimeError):
            _ = stale[0].item()

    def test_detach_latches_so_nothing_reallocates_the_freed_storage(self):
        # One teardown, one latch: a detached program is a released
        # program, so reset()/setup()/buffer() raise instead of growing
        # the storage back behind the dead tensors a caller still holds.
        stage = Stage(q=7.0)
        prog, _scene, _plain = _build(stage)
        prog.bind_scene()
        prog.detach()
        assert prog.released
        with pytest.raises(GraphError, match="released"):
            prog.reset()
        with pytest.raises(GraphError, match="released"):
            prog.graph.reset()
        with pytest.raises(GraphError, match="released"):
            prog.setup()
        with pytest.raises(GraphError, match="released"):
            prog.buffer("scene.q")
        for state in prog._g._nodes:
            for slot in state.slots.values():
                assert slot.buffer is None

    def test_second_detach_is_a_no_op_and_detach_after_release_raises(self):
        stage = Stage()
        prog, scene, _plain = _build(stage)
        prog.bind_scene()
        prog.detach()
        prog.detach()
        assert scene.detached == 1
        prog2, scene2, _plain2 = _build(Stage())
        prog2.bind_scene()
        prog2.release_buffers()
        with pytest.raises(GraphError, match=r"detach\(\) after release_buffers\(\)"):
            prog2.detach()  # the hooks could no longer read: loud, not a leak
        assert scene2.detached == 0

    def test_state_dict_clones_blobs_that_alias_external_buffers(self):
        """get_state() may hand back an input's tensor; an external input's buffer is destroyed by
        detach() like a slot buffer, so the snapshot clones it too."""
        from dex_tensors.engine import external

        class Keeper(IdempotentStatefulNode):
            def __init__(self, cfg, *, x):
                self.x = x
                self.q = OutTensor()

            def reset(self, env_ids=None):
                self.q = torch.zeros(2)

            def get_state(self):
                return {"last_u": self.x}

        @dataclass(kw_only=True)
        class KeeperCfg(NodeCfg):
            class_type = Keeper

        with build("g") as g:
            u = external("u", shape=(2,))
            KeeperCfg().make(x=u, name="keeper")
        prog = g.program(step=lambda: None)
        u.set(torch.tensor([1.0, 2.0]))
        blob = prog.state_dict()["keeper"]["last_u"]
        prog.detach()
        assert blob[0].item() == 1.0 and blob.untyped_storage().nbytes() > 0

    def test_detach_resizes_external_buffers_too(self):
        from dex_tensors.engine import external

        with build("g") as g:
            u = external("u", shape=(2,))
            ReaderCfg().make(x=u, name="reader")
        prog = g.program(step=lambda: None)
        u.set(torch.tensor([1.0, 2.0]))
        t = prog.buffer("u")
        assert t[0].item() == 1.0
        prog.detach()
        assert t.untyped_storage().nbytes() == 0
        with pytest.raises(RuntimeError):
            t[0].item()

    def test_detach_hook_runs_inside_a_stage(self):
        """A hook's own-output read is the raw buffer (no resolve): the hook runs as a stage."""
        seen = {}

        class ProbeSceneNode(BindableSceneNode):
            def detach(self):
                seen["state"] = self._dx.graph._current_state()
                super().detach()

        @dataclass(kw_only=True)
        class ProbeSceneCfg(NodeCfg):
            class_type = ProbeSceneNode

        prog, scene, _plain = _build(Stage(), scene_cfg=ProbeSceneCfg)
        prog.bind_scene()
        prog.detach()
        assert seen["state"] is not None and seen["state"].node is scene and scene.detached == 1
