"""The stand-in scope (``engine.stand_in``).

The contract under test: training registers a scope's nodes unconstructed with their
wiring, and a read of the scope's substitute output resolves the served output, checked
once against the scope's per-env shape and dtype. ``Graph.reads`` keeps the wiring as
written, the deployment view. A deploy build constructs the scope's members as any build
does and checks the substitute against the same schema; the served node is never a member.
"""

from dataclasses import dataclass
from typing import Any

import pytest
import torch
from dex_tensors import engine
from dex_tensors.engine import (
    DeployBuild,
    GraphError,
    IdempotentStatefulNode,
    InertNode,
    InertValue,
    Node,
    NodeCfg,
    OutTensor,
    TensorRef,
    Tick,
    build,
    pin,
)

NUM_ENVS = 2
CONSTRUCTED: list[str] = []


def tensor(value: object) -> torch.Tensor:
    """A wired input, which the engine resolves to its tensor when a node reads it."""
    assert isinstance(value, torch.Tensor)
    return value


def clock(tick: Tick) -> TensorRef:
    """The clock's output as the ref a ``refresh_on=`` subscription takes during the build."""
    ref = tick.tick
    assert isinstance(ref, TensorRef)
    return ref


class EnvState:
    """An environment counter read by privileged nodes."""

    def __init__(self) -> None:
        self.counter = 0


class ServedNode(IdempotentStatefulNode):
    """The served output and an independent auxiliary output."""

    requires_env = True
    refresh_after_reset = True

    def __init__(self, cfg: NodeCfg, env: EnvState) -> None:
        CONSTRUCTED.append(type(self).__name__)
        self.env = env
        self.value = OutTensor()
        self.auxiliary = OutTensor()

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self.auxiliary = torch.ones(NUM_ENVS, 3)

    def refresh(self) -> None:
        self.value = torch.full((NUM_ENVS, 2, 2), float(self.env.counter))


@dataclass(kw_only=True)
class ServedCfg(NodeCfg):
    class_type = ServedNode


class SourceNode(IdempotentStatefulNode):
    """A source inside the scope, refreshed from the environment counter."""

    requires_env = True
    refresh_after_reset = True

    def __init__(self, cfg: NodeCfg, env: EnvState) -> None:
        CONSTRUCTED.append(type(self).__name__)
        self.env = env
        self.values = OutTensor()

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        pass

    def refresh(self) -> None:
        self.values = torch.full((NUM_ENVS, 4, 4), float(self.env.counter))


@dataclass(kw_only=True)
class SourceCfg(NodeCfg):
    class_type = SourceNode


class SubstituteNode(Node):
    """The substitute output, computed from two inputs."""

    def __init__(self, cfg: NodeCfg, *, values: engine.Ref, offset: engine.Ref) -> None:
        CONSTRUCTED.append(type(self).__name__)
        self.values = values
        self.offset = offset
        self.value = OutTensor()

    def compute(self) -> None:
        self.value = (
            tensor(self.values)[:, ::2, :: self.cfg.stride] + tensor(self.offset)[:, :1, None]
        )


@dataclass(kw_only=True)
class SubstituteCfg(NodeCfg):
    class_type = SubstituteNode
    stride: int = 2


class StatefulSubstituteNode(IdempotentStatefulNode):
    """A stateful chain end, which a stand-in refuses."""

    def __init__(self, cfg: NodeCfg, *, values: engine.Ref) -> None:
        self.values = values
        self.value = OutTensor()

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        pass


@dataclass(kw_only=True)
class StatefulSubstituteCfg(NodeCfg):
    class_type = StatefulSubstituteNode


class OffsetNode(Node):
    def __init__(self, cfg: NodeCfg, *, action: engine.Ref) -> None:
        self.action = action
        self.offset = OutTensor()

    def compute(self) -> None:
        self.offset = tensor(self.action) * 0.0


@dataclass(kw_only=True)
class OffsetCfg(NodeCfg):
    class_type = OffsetNode


class ReaderNode(Node):
    """A reader of the substitute output."""

    def __init__(self, cfg: NodeCfg, *, value: engine.Ref) -> None:
        CONSTRUCTED.append(type(self).__name__)
        self.value = value
        self.doubled = OutTensor()

    def compute(self) -> None:
        self.doubled = tensor(self.value) * 2.0


@dataclass(kw_only=True)
class ReaderCfg(NodeCfg):
    class_type = ReaderNode


class AuxReaderNode(Node):
    """A privileged reader of the served node's auxiliary output."""

    requires_env = True

    def __init__(self, cfg: NodeCfg, env: EnvState, *, auxiliary: engine.Ref) -> None:
        self.auxiliary = auxiliary
        self.total = OutTensor()

    def compute(self) -> None:
        self.total = tensor(self.auxiliary).sum(-1)


@dataclass(kw_only=True)
class AuxReaderCfg(NodeCfg):
    class_type = AuxReaderNode


def build_graph(
    env_state: EnvState | None,
    deploy: DeployBuild | None = None,
    *,
    shape: tuple[int, ...] = (2, 2),
    substitute_cfg: NodeCfg | None = None,
) -> tuple[engine.Graph, dict[str, Any]]:
    """Build a scope whose substitute and served outputs each have a reader."""
    with build("stand_in_graph", deploy=deploy) as g:
        sim_tick = Tick(name="sim_tick")
        action = engine.external("action", shape=(NUM_ENVS, 2))
        offset = OffsetCfg().make(action=action)
        served_node = ServedCfg().make(env_state, refresh_on=clock(sim_tick))
        with engine.stand_in(serves=served_node.value, shape=shape, dtype=torch.float32) as scope:
            source = SourceCfg().make(env_state, refresh_on=clock(sim_tick))
            substituted = (substitute_cfg or SubstituteCfg()).make(
                values=source.values, offset=offset.offset
            )
            scope.substitute(substituted.value)
        reader = ReaderCfg().make(value=substituted.value)
        aux_reader = AuxReaderCfg().make(env_state, auxiliary=served_node.auxiliary)
    handles = {
        "sim_tick": sim_tick,
        "action": action,
        "served_node": served_node,
        "source": source,
        "substituted": substituted,
        "reader": reader,
        "aux_reader": aux_reader,
    }
    return g, handles


@pytest.fixture(autouse=True)
def _clear_log() -> None:
    CONSTRUCTED.clear()


def _start(g: engine.Graph, handles: dict[str, Any]) -> None:
    handles["action"].set(torch.zeros(NUM_ENVS, 2))
    g.reset()
    handles["sim_tick"].step()


def test_training_reads_the_served_output_and_never_builds_the_chain() -> None:
    env_state = EnvState()
    g, h = build_graph(env_state)
    assert CONSTRUCTED == ["ServedNode", "ReaderNode"]
    assert isinstance(h["source"], InertNode) and isinstance(h["substituted"], InertNode)
    _start(g, h)
    env_state.counter = 3
    h["sim_tick"].step()
    assert torch.equal(h["reader"].doubled, torch.full((NUM_ENVS, 2, 2), 6.0))
    # the served producer's refresh reaches the substitute's readers
    env_state.counter = 5
    h["sim_tick"].step()
    assert torch.equal(h["reader"].doubled, torch.full((NUM_ENVS, 2, 2), 10.0))
    # an entry-level read of the substitute is the served output itself
    assert h["substituted"].value is h["served_node"].value


def test_a_raw_buffer_read_of_the_substitute_is_the_served_buffer_unresolved() -> None:
    env_state = EnvState()
    g, h = build_graph(env_state)
    _start(g, h)
    env_state.counter = 3
    h["sim_tick"].step()
    assert torch.equal(h["reader"].doubled, torch.full((NUM_ENVS, 2, 2), 6.0))
    env_state.counter = 5
    h["sim_tick"].step()  # leaves the served node to refresh at its next resolve
    raw = g.buffer("substituted.value")
    assert raw is g.buffer("served_node.value")
    assert torch.equal(raw, torch.full((NUM_ENVS, 2, 2), 3.0))


def test_a_pin_on_the_substitute_reaches_its_readers() -> None:
    env_state = EnvState()
    g, h = build_graph(env_state)
    _start(g, h)
    env_state.counter = 3
    h["sim_tick"].step()
    assert torch.equal(h["reader"].doubled, torch.full((NUM_ENVS, 2, 2), 6.0))
    ref = g.ref("substituted.value")
    replacement = torch.full((NUM_ENVS, 2, 2), 9.0)
    g.pin(ref, replacement)
    assert torch.equal(h["reader"].doubled, torch.full((NUM_ENVS, 2, 2), 18.0))
    replacement.fill_(11.0)
    g.touch(ref)
    assert torch.equal(h["reader"].doubled, torch.full((NUM_ENVS, 2, 2), 22.0))
    g.unpin(ref)
    assert torch.equal(h["reader"].doubled, torch.full((NUM_ENVS, 2, 2), 6.0))


@pytest.mark.parametrize(
    ("replacement", "refusal"),
    [
        (torch.zeros(NUM_ENVS, 2, 2, dtype=torch.int64), r"is \(2, 2, 2\)/torch.float32"),
        (torch.zeros(NUM_ENVS, 3, 2), r"is \(2, 2, 2\)/torch.float32"),
        (torch.zeros(NUM_ENVS + 1, 2, 2), r"is \(2, 2, 2\)/torch.float32"),
    ],
)
def test_a_pin_on_the_substitute_carries_the_served_outputs_shape_and_dtype(
    replacement: torch.Tensor, refusal: str
) -> None:
    g, h = build_graph(EnvState())
    _start(g, h)
    served = h["substituted"].value
    with pytest.raises(GraphError, match=refusal):
        g.pin(g.ref("substituted.value"), replacement)
    assert h["substituted"].value is served


@pytest.mark.parametrize(
    "replacement",
    [torch.zeros(NUM_ENVS, 2, 2, dtype=torch.int64), torch.zeros(NUM_ENVS, 3, 2)],
)
def test_a_pin_on_the_substitute_before_its_first_read_carries_the_scope_schema(
    replacement: torch.Tensor,
) -> None:
    g, _ = build_graph(EnvState())
    with pytest.raises(GraphError, match=r"the pin of substituted.value is per-env"):
        g.pin(g.ref("substituted.value"), replacement)


def test_the_deployment_view_is_the_wiring_as_written() -> None:
    g, _ = build_graph(EnvState())
    assert g.reads("reader") == {"substituted.value"}
    assert g.reads("substituted") == {"source.values", "offset.offset"}
    assert g.reads("source") == {"sim_tick.tick"}
    assert g.readers_of("served_node") == {"reader", "aux_reader"}  # execution
    assert g.readers_of("source") == set()
    (scope,) = g.stand_ins()
    assert scope.served == "served_node.value"
    assert scope.substitute_key == "substituted.value"
    assert scope.members == ("source", "substituted")
    assert (scope.shape, scope.dtype) == ((2, 2), torch.float32)


def test_a_shell_output_other_than_the_substitute_does_not_resolve() -> None:
    env_state = EnvState()
    g, h = build_graph(env_state)
    _start(g, h)
    assert isinstance(h["source"].values, InertValue)


def test_the_served_output_is_checked_against_the_scope() -> None:
    g, h = build_graph(EnvState(), shape=(3, 2))
    _start(g, h)
    with pytest.raises(
        GraphError, match=r"per-env \(2, 2\)/torch.float32; the scope declares \(3, 2\)"
    ):
        h["reader"].doubled


def test_a_policy_deploy_build_runs_the_chain_from_its_cut() -> None:
    members = {"offset", "substituted", "reader"}
    g, h = build_graph(None, DeployBuild("policy", members))
    assert sorted(CONSTRUCTED) == ["ReaderNode", "SubstituteNode"]
    assert isinstance(h["served_node"], InertNode) and isinstance(h["source"], InertNode)
    h["action"].set(torch.zeros(NUM_ENVS, 2))
    values = torch.arange(NUM_ENVS * 16, dtype=torch.float32).reshape(NUM_ENVS, 4, 4)
    pin(g.ref("source.values"), values)
    assert torch.equal(h["reader"].doubled, values[:, ::2, ::2] * 2.0)
    (scope,) = g.stand_ins()
    assert scope.members == ("source", "substituted")


def test_a_deploy_build_checks_the_substitute_against_the_scope() -> None:
    members = {"offset", "substituted", "reader"}
    g, h = build_graph(None, DeployBuild("policy", members), substitute_cfg=SubstituteCfg(stride=1))
    h["action"].set(torch.zeros(NUM_ENVS, 2))
    pin(g.ref("source.values"), torch.zeros(NUM_ENVS, 4, 4))
    with pytest.raises(GraphError, match=r"substituted.value is per-env \(2, 4\)"):
        h["reader"].doubled


def test_a_sim_deploy_build_refreshes_the_source_and_not_the_served_node() -> None:
    env_state = EnvState()
    g, h = build_graph(env_state, DeployBuild("sim", {"sim_tick", "source"}))
    assert CONSTRUCTED == ["SourceNode"]
    g.reset()
    env_state.counter = 2
    h["sim_tick"].step()
    assert torch.equal(h["source"].values, torch.full((NUM_ENVS, 4, 4), 2.0))


def test_a_served_node_is_never_a_deploy_member() -> None:
    with pytest.raises(GraphError, match="a served node runs only in training"):
        build_graph(EnvState(), DeployBuild("sim", {"sim_tick", "served_node", "source"}))


def test_the_substitute_is_stateless() -> None:
    with pytest.raises(GraphError, match="must be stateless"):
        with build("held"):
            served_node = ServedCfg().make(EnvState())
            with engine.stand_in(
                serves=served_node.value, shape=(2, 2), dtype=torch.float32
            ) as scope:
                held = StatefulSubstituteCfg().make(values=served_node.value)
                scope.substitute(held.value)


def test_a_scope_names_exactly_one_substitute() -> None:
    with pytest.raises(GraphError, match="closed without substitute"):
        with build("none"):
            served_node = ServedCfg().make(EnvState())
            with engine.stand_in(serves=served_node.value, shape=(2, 2), dtype=torch.float32):
                OffsetCfg().make(action=served_node.value)
    with pytest.raises(GraphError, match="a scope substitutes one output"):
        with build("two"):
            served_node = ServedCfg().make(EnvState())
            with engine.stand_in(
                serves=served_node.value, shape=(2, 2), dtype=torch.float32
            ) as scope:
                offset = OffsetCfg().make(action=served_node.value)
                scope.substitute(offset.offset)
                scope.substitute(offset.offset)


def test_the_substitute_is_made_in_the_scope() -> None:
    with pytest.raises(GraphError, match="not an output of a node made in the scope"):
        with build("outside"):
            served_node = ServedCfg().make(EnvState())
            offset = OffsetCfg().make(action=served_node.value)
            with engine.stand_in(
                serves=served_node.value, shape=(2, 2), dtype=torch.float32
            ) as scope:
                scope.substitute(offset.offset)


def test_scopes_do_not_nest() -> None:
    with pytest.raises(GraphError, match="scopes do not nest"):
        with build("nested"):
            served_node = ServedCfg().make(EnvState())
            with engine.stand_in(serves=served_node.value, shape=(2, 2), dtype=torch.float32):
                with engine.stand_in(serves=served_node.value, shape=(2, 2), dtype=torch.float32):
                    pass


@pytest.mark.parametrize("member", ["source.values", "substituted.value"])
@pytest.mark.parametrize(
    "deploy",
    [None, DeployBuild("empty", set()), DeployBuild("chain", {"source", "substituted"})],
)
def test_a_scope_cannot_be_served_by_an_earlier_scope_member(
    member: str, deploy: DeployBuild | None
) -> None:
    with build("chained_scopes", deploy=deploy) as g:
        action = engine.external("action", shape=(NUM_ENVS, 2))
        served_node = ServedCfg().make(EnvState())
        with engine.stand_in(
            serves=served_node.value, shape=(2, 2), dtype=torch.float32
        ) as first_scope:
            source = SourceCfg().make(EnvState())
            substituted = SubstituteCfg().make(values=source.values, offset=action)
            first_scope.substitute(substituted.value)
        served_ref = g.ref(member)
        assert isinstance(served_ref, TensorRef)
        with pytest.raises(GraphError, match=r"belongs to an earlier stand-in scope"):
            with engine.stand_in(
                serves=served_ref, shape=(2, 2), dtype=torch.float32
            ) as second_scope:
                second = ReaderCfg().make(value=served_node.value)
                second_scope.substitute(second.doubled)


def test_independent_scopes_keep_their_readers_current() -> None:
    first_state = EnvState()
    second_state = EnvState()
    with build("independent_scopes") as g:
        sim_tick = Tick(name="sim_tick")
        first_served = ServedCfg().make(first_state, refresh_on=clock(sim_tick))
        second_served = ServedCfg().make(second_state, refresh_on=clock(sim_tick))
        with engine.stand_in(
            serves=first_served.value, shape=(2, 2), dtype=torch.float32
        ) as first_scope:
            first = ReaderCfg().make(value=first_served.value)
            first_scope.substitute(first.doubled)
        with engine.stand_in(
            serves=second_served.value, shape=(2, 2), dtype=torch.float32
        ) as second_scope:
            second = ReaderCfg().make(value=second_served.value)
            second_scope.substitute(second.doubled)
        first_reader = ReaderCfg().make(value=first.doubled)
        second_reader = ReaderCfg().make(value=second.doubled)
    g.reset()
    for first_counter, second_counter in ((3, 7), (5, 7), (5, 11)):
        first_state.counter = first_counter
        second_state.counter = second_counter
        sim_tick.step()
        assert torch.equal(first_reader.doubled, torch.full((NUM_ENVS, 2, 2), first_counter * 2.0))
        assert torch.equal(
            second_reader.doubled, torch.full((NUM_ENVS, 2, 2), second_counter * 2.0)
        )


def test_a_directly_constructed_node_is_refused_in_a_training_scope() -> None:
    with pytest.raises(GraphError, match="constructed directly inside a stand-in scope"):
        with build("direct"):
            served_node = ServedCfg().make(EnvState())
            with engine.stand_in(serves=served_node.value, shape=(2, 2), dtype=torch.float32):
                Tick()


def test_a_shell_keeps_its_class_contract() -> None:
    with pytest.raises(GraphError, match="refresh_on= is only for an IdempotentStatefulNode"):
        with build("refresh"):
            sim_tick = Tick(name="sim_tick")
            served_node = ServedCfg().make(EnvState())
            with engine.stand_in(serves=served_node.value, shape=(2, 2), dtype=torch.float32):
                OffsetCfg().make(action=served_node.value, refresh_on=clock(sim_tick))
    with pytest.raises(GraphError, match="requires env"):
        with build("env"):
            served_node = ServedCfg().make(EnvState())
            with engine.stand_in(serves=served_node.value, shape=(2, 2), dtype=torch.float32):
                SourceCfg().make()


def test_an_inline_member_is_named_after_its_class_in_training_and_deployment() -> None:
    def inline(env_state: EnvState | None, deploy: DeployBuild | None) -> engine.Graph:
        with build("inline", deploy=deploy) as g:
            action = engine.external("action", shape=(NUM_ENVS, 2))
            offset = OffsetCfg().make(action=action)
            served_node = ServedCfg().make(env_state)
            with engine.stand_in(
                serves=served_node.value, shape=(2, 2), dtype=torch.float32
            ) as scope:
                source = SourceCfg().make(env_state)
                scope.substitute(
                    SubstituteCfg().make(values=source.values, offset=offset.offset).value
                )
        return g

    (scope,) = inline(EnvState(), None).stand_ins()
    assert scope.members == ("source", "SubstituteNode")
    CONSTRUCTED.clear()
    inline(None, DeployBuild("policy", {"offset", *scope.members[1:]}))
    assert CONSTRUCTED == ["SubstituteNode"]
    (held,) = inline(EnvState(), DeployBuild("sim", {"source"})).stand_ins()
    assert held.members == scope.members
    assert held.substitute_key == scope.substitute_key == "SubstituteNode.value"


@pytest.mark.parametrize("deploy", [None, DeployBuild("policy", {"offset", "SubstituteNode"})])
def test_an_unnamed_member_whose_class_name_is_taken_is_refused(deploy: DeployBuild | None) -> None:
    env_state = EnvState() if deploy is None else None
    with pytest.raises(GraphError, match=r"SubstituteNode in the stand-in scope.*already a node's"):
        with build("nested", deploy=deploy):
            action = engine.external("action", shape=(NUM_ENVS, 2))
            offset = OffsetCfg().make(action=action)
            served_node = ServedCfg().make(env_state)
            with engine.stand_in(
                serves=served_node.value, shape=(2, 2), dtype=torch.float32
            ) as scope:
                source = SourceCfg().make(env_state)
                scope.substitute(
                    SubstituteCfg()
                    .make(
                        values=SubstituteCfg()
                        .make(values=source.values, offset=offset.offset)
                        .value,
                        offset=offset.offset,
                    )
                    .value
                )


def test_a_shell_is_wired_as_its_constructor_takes() -> None:
    with pytest.raises(GraphError, match=r"SubstituteNode in the stand-in scope.*'offset'"):
        with build("missing"):
            served_node = ServedCfg().make(EnvState())
            with engine.stand_in(serves=served_node.value, shape=(2, 2), dtype=torch.float32):
                SubstituteCfg().make(values=served_node.value)
    with pytest.raises(GraphError, match=r"SubstituteNode in the stand-in scope.*'bogus'"):
        with build("unknown"):
            served_node = ServedCfg().make(EnvState())
            with engine.stand_in(serves=served_node.value, shape=(2, 2), dtype=torch.float32):
                SubstituteCfg().make(
                    values=served_node.value, offset=served_node.value, bogus=served_node.value
                )
