"""Public API surface added for driver/deploy code:

- ``Program.graph`` — read-only access to the underlying graph;
- ``g.program(deployment=..., regions=...)`` — the deployment plan rides the
  Program as real attributes (default None; plain assignment still works);
- ``Graph.ref_key(ref)`` — canonical name-form key, the inverse of
  ``Graph.ref()``, unwrapping ``.wired`` wrapper ports;
- ``ExternalInput.write_(value)`` / ``read()`` — the captured-replay
  in-place write (no rebind, no dirty cascade) and the public value read.
"""

from dataclasses import dataclass

import pytest
import torch
from dex_tensors.engine import (
    GraphError,
    IdempotentStatefulNode,
    Node,
    NodeCfg,
    OutTensor,
    build,
    external,
)


class SourceNode(Node):
    def __init__(self, cfg):
        self.out = OutTensor(shape=(3,))

    def compute(self):
        self.out = torch.ones(3)


@dataclass(kw_only=True)
class SourceCfg(NodeCfg):
    class_type = SourceNode


class ScaleNode(Node):
    def __init__(self, cfg, *, x):
        self.x = x
        self.out = OutTensor()
        self.n_computes = 0

    def compute(self):
        self.n_computes += 1
        self.out = self.x * 2.0


@dataclass(kw_only=True)
class ScaleCfg(NodeCfg):
    class_type = ScaleNode


class WiredPort:
    """A Sourced-like plan port: exposes the in-graph ref as ``.wired``."""

    def __init__(self, wired):
        self.wired = wired


def _pipeline():
    with build("api") as g:
        u = external("u", shape=(3,))
        src = SourceCfg().make()
        scale = ScaleCfg().make(x=u)
        src_ref = src.out  # TensorRef: handle reads during capture
    return g, u, src, scale, src_ref


class TestProgramGraph:
    def test_graph_property_returns_underlying_graph(self):
        g, _u, _src, _scale, _ref = _pipeline()
        program = g.program(step=None)
        assert program.graph is g

    def test_graph_property_is_read_only(self):
        g, _u, _src, _scale, _ref = _pipeline()
        program = g.program(step=None)
        with pytest.raises(AttributeError):
            program.graph = None


class TestProgramDeploymentAttributes:
    def test_default_none(self):
        g, _u, _src, _scale, _ref = _pipeline()
        program = g.program(step=None)
        assert program.deployment_plan is None
        assert program.deployment_regions is None

    def test_kwargs_stored_as_attributes(self):
        g, _u, _src, _scale, _ref = _pipeline()
        plan, regions = [object()], {"proc": set()}
        program = g.program(step=None, deployment=plan, regions=regions)
        assert program.deployment_plan is plan
        assert program.deployment_regions is regions

    def test_plain_assignment_still_works(self):
        g, _u, _src, _scale, _ref = _pipeline()
        program = g.program(step=None)
        plan = [object()]
        program.deployment_plan = plan
        assert program.deployment_plan is plan


class TestRefKey:
    def test_tensor_ref_is_node_dot_attr(self):
        g, _u, _src, _scale, src_ref = _pipeline()
        assert g.ref_key(src_ref) == "src.out"

    def test_external_is_bare_name(self):
        g, u, _src, _scale, _ref = _pipeline()
        assert g.ref_key(u) == "u"

    def test_inverse_of_ref(self):
        g, u, _src, _scale, src_ref = _pipeline()
        for key in (g.ref_key(src_ref), g.ref_key(u)):
            assert g.ref_key(g.ref(key)) == key

    def test_unwraps_wired_wrapper(self):
        g, u, _src, _scale, src_ref = _pipeline()
        assert g.ref_key(WiredPort(src_ref)) == "src.out"
        assert g.ref_key(WiredPort(u)) == "u"

    def test_foreign_ref_raises(self):
        g, _u, _src, _scale, _ref = _pipeline()
        _g2, _u2, _src2, _scale2, ref2 = _pipeline()
        with pytest.raises(GraphError, match="not a node of this graph"):
            g.ref_key(ref2)

    def test_non_ref_raises(self):
        g, _u, _src, _scale, _ref = _pipeline()
        with pytest.raises(GraphError, match="expects a TensorRef"):
            g.ref_key(torch.zeros(3))


class TestExternalWriteRead:
    def test_write_copies_in_place_without_rebind(self):
        _g, u, _src, _scale, _ref = _pipeline()
        buf = u.read()
        u.write_(torch.full((3,), 5.0))
        assert u.read() is buf  # never rebinds
        assert torch.equal(buf, torch.full((3,), 5.0))

    def test_write_skips_dirty_cascade(self):
        g, u, _src, scale, _ref = _pipeline()
        # resolve once (memoize), then write_: the memo must stay valid
        _ = scale.out
        n = g.nodes["scale"].n_computes
        u.write_(torch.full((3,), 7.0))
        _ = scale.out
        assert g.nodes["scale"].n_computes == n  # no recompute
        # set() by contrast invalidates
        u.set(torch.full((3,), 8.0))
        _ = scale.out
        assert g.nodes["scale"].n_computes == n + 1

    def test_write_targets_pin_when_pinned(self):
        g, u, _src, _scale, _ref = _pipeline()
        pinned = torch.zeros(3)
        g.pin(u, pinned)
        u.write_(torch.full((3,), 3.0))
        assert torch.equal(pinned, torch.full((3,), 3.0))
        assert u.read() is pinned

    def test_write_strict_copy_mismatch_raises(self):
        _g, u, _src, _scale, _ref = _pipeline()
        with pytest.raises(GraphError, match="strict-copy"):
            u.write_(torch.zeros(4))

    def test_write_without_value_raises(self):
        with build("empty") as g:
            v = external("v")  # no shape, never set
            _scale = ScaleCfg().make(x=v)
        with pytest.raises(GraphError, match="before any value exists"):
            v.write_(torch.zeros(3))
        del g

    def test_read_matches_internal_read(self):
        _g, u, _src, _scale, _ref = _pipeline()
        u.set(torch.full((3,), 2.0))
        assert u.read() is u._read()


class ManyNode(IdempotentStatefulNode):
    """List wiring: out = sum(terms) (exercises binding flattening);
    idempotent with refresh() so refresh_on= is legal on it."""

    def __init__(self, cfg, *, terms):
        self.terms = terms
        self.out = OutTensor()

    def reset(self, env_ids=None):
        self.out = sum(self.terms)

    def refresh(self):
        self.out = sum(self.terms)


@dataclass(kw_only=True)
class ManyCfg(NodeCfg):
    class_type = ManyNode


class TestIntrospectionSurface:
    """reads / readers_of / owner_of / is_deploy_build — engine-side pins
    (dextrah's deploy-region derivation was previously their only test)."""

    def _named(self):
        from dex_tensors.engine import Feedback

        with build("intro") as g:
            u = external("u", shape=(3,))
            fb = Feedback(allow_stateless=True)
            src = SourceCfg().make(name="src")
            s1 = ScaleCfg().make(x=u, name="s1")
            s2 = ScaleCfg().make(x=src.out, name="s2")
            many = ManyCfg().make(terms=[s1.out, fb], name="many", refresh_on=s2.out)
            fb.connect(src.out)
            refs = {"src.out": src.out, "s1.out": s1.out, "u": u}
        del many
        return g, refs

    def test_reads_are_name_form_keys(self):
        g, _ = self._named()
        assert g.reads("s2") == {"src.out"}
        # externals come back as bare names — no dot is the discriminator
        assert g.reads("s1") == {"u"}
        assert g.reads("src") == set()

    def test_reads_flatten_lists_resolve_feedback_include_refresh(self):
        g, _ = self._named()
        # list binding flattened; the Feedback edge resolves to its
        # producing ref; the refresh_on= source is a read edge too
        assert g.reads("many") == {"s1.out", "s2.out", "src.out"}

    def test_readers_of(self):
        g, _ = self._named()
        assert g.readers_of("src") == {"s2", "many"}
        assert g.readers_of("s1") == {"many"}
        assert g.readers_of("many") == set()

    def test_owner_of_ref(self):
        g, refs = self._named()
        assert g.owner_of(refs["src.out"]) == "src"
        assert g.owner_of(WiredPort(refs["s1.out"])) == "s1"

    def test_owner_of_external_raises(self):
        g, refs = self._named()
        with pytest.raises(GraphError, match="external input"):
            g.owner_of(refs["u"])

    def test_is_deploy_build(self):
        from dex_tensors.engine import DeployBuild

        g, _ = self._named()
        assert g.is_deploy_build is False
        with build("intro_deploy", deploy=DeployBuild("p", {"src", "s2"})) as gd:
            src = SourceCfg().make(name="src")
            _s2 = ScaleCfg().make(x=src.out, name="s2")
        assert gd.is_deploy_build is True
