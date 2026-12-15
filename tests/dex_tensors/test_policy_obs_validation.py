"""Policy-obs deployability validation at ``g.program(deployment=...)``.

The contract under test: on a TRAINING build with a deployment plan
declared, the engine invokes ``get_observations`` once under scoped
build-mode reads (attribute reads return refs, nothing is attributed to
any entry) and asserts every 'policy'-role ref is produced inside a
robot-side (non-privileged) region OR is a declared input of one — a
privileged observation in the policy role would train a policy the robot
cannot feed, while a declared input is a boundary crossing by definition
(deploy supplies it as a stream or a pinned frozen constant). Deploy
builds and plan-less programs skip the check entirely.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from dex_tensors.engine import (
    DeployBuild,
    GraphError,
    IdempotentStatefulNode,
    Node,
    NodeCfg,
    OutTensor,
    build,
    external,
)


class SensorNode(IdempotentStatefulNode):
    """A sim-side source (privileged stand-in for the articulation)."""

    requires_env = True

    def __init__(self, cfg, env):
        self.env = env
        self.out = OutTensor()

    def reset(self, env_ids=None):
        self.out = torch.zeros(3)


@dataclass(kw_only=True)
class SensorCfg(NodeCfg):
    class_type = SensorNode


class ScaleNode(Node):
    def __init__(self, cfg, *, x):
        self.x = x
        self.out = OutTensor()

    def compute(self):
        self.out = self.x * self.cfg.gain


@dataclass(kw_only=True)
class ScaleCfg(NodeCfg):
    class_type = ScaleNode
    gain: float


class ConstNode(IdempotentStatefulNode):
    """A dependency-free constant source (the fixed goal)."""

    def __init__(self, cfg):
        self.value = OutTensor()

    def reset(self, env_ids=None):
        self.value = torch.full((3,), self.cfg.fill)


@dataclass(kw_only=True)
class ConstCfg(NodeCfg):
    class_type = ConstNode
    fill: float = 1.0


def _build(deploy=None):
    """Sensor -> {noisy (robot member), clean (sim-side)} + a constant."""
    with build("obs_val", deploy=deploy) as g:
        env = SimpleNamespace()
        u = external("u", shape=(3,))
        sensor = SensorCfg().make(env)
        noisy = ScaleCfg(gain=2.0).make(x=sensor.out)
        clean = ScaleCfg(gain=1.0).make(x=sensor.out)
        const = ConstCfg(fill=0.5).make()
        goal_ref = const.value  # build-mode read: a wiring ref
    return g, SimpleNamespace(
        u=u, sensor=sensor, noisy=noisy, clean=clean, const=const, goal_ref=goal_ref
    )


def _plan_and_regions(g, nodes, policy_inputs=None):
    """A robot process owning ``noisy`` and the privileged sim complement."""
    deployment = [
        SimpleNamespace(name="policy", privileged=False, inputs=dict(policy_inputs or {})),
        SimpleNamespace(name="sim", privileged=True, inputs={}),
    ]
    # NAME-keyed region sets — the public contract (names are the
    # export currency); the engine resolves names internally.
    regions = {"policy": {"noisy"}, "sim": {"sensor", "clean", "const"}}
    return deployment, regions


def test_pass_robot_side_and_declared_constant():
    g, nodes = _build()
    # the constant crosses the boundary as a DECLARED (frozen) input
    deployment, regions = _plan_and_regions(g, nodes, policy_inputs={"goal": nodes.goal_ref})

    def get_observations():
        return (
            {
                "policy": {"noisy": nodes.noisy.out, "goal": nodes.const.value},
                "critic": {"clean": nodes.clean.out},
            },
            {"debug": nodes.clean.out},
        )

    program = g.program(get_observations=get_observations, deployment=deployment, regions=regions)
    assert program.deployment_plan is deployment


def test_undeclared_constant_source_fails():
    g, nodes = _build()
    deployment, regions = _plan_and_regions(g, nodes)  # no inputs declared

    def get_observations():
        return {"policy": {"noisy": nodes.noisy.out, "goal": nodes.const.value}}

    with pytest.raises(GraphError, match=r"'goal'.*not a declared input"):
        g.program(get_observations=get_observations, deployment=deployment, regions=regions)


def test_bare_tensor_policy_payload_passes():
    g, nodes = _build()
    deployment, regions = _plan_and_regions(g, nodes)
    program = g.program(
        get_observations=lambda: {"policy": nodes.noisy.out}, deployment=deployment, regions=regions
    )
    assert program.deployment_regions is regions


def test_privileged_obs_in_policy_fails():
    g, nodes = _build()
    deployment, regions = _plan_and_regions(g, nodes)

    def get_observations():
        return {"policy": {"noisy": nodes.noisy.out, "clean": nodes.clean.out}}

    with pytest.raises(GraphError, match=r"'clean'.*produced by.*clean\.out"):
        g.program(get_observations=get_observations, deployment=deployment, regions=regions)


def test_no_deployment_is_a_noop():
    g, nodes = _build()
    calls = []

    def get_observations():
        calls.append(1)
        return {"policy": {"clean": nodes.clean.out}}  # would fail if run

    g.program(get_observations=get_observations)
    assert not calls


def test_deploy_build_is_a_noop():
    g, nodes = _build(deploy=DeployBuild("policy", ["noisy"]))
    deployment, _ = _plan_and_regions(g, nodes)
    calls = []

    def get_observations():
        calls.append(1)
        return {"policy": {"noisy": nodes.noisy.out}}

    g.program(get_observations=get_observations, deployment=deployment, regions=None)
    assert not calls


def test_missing_regions_fails():
    g, nodes = _build()
    deployment, _ = _plan_and_regions(g, nodes)
    with pytest.raises(GraphError, match="requires\n?.*regions="):
        g.program(
            get_observations=lambda: {"policy": nodes.noisy.out},
            deployment=deployment,
            regions=None,
        )


def test_tensor_math_in_hook_fails():
    g, nodes = _build()
    deployment, regions = _plan_and_regions(g, nodes)

    def get_observations():
        return {"policy": {"noisy": nodes.noisy.out * 2.0}}

    with pytest.raises(GraphError, match="pure attribute reads"):
        g.program(get_observations=get_observations, deployment=deployment, regions=regions)


def test_non_role_keyed_return_fails():
    g, nodes = _build()
    deployment, regions = _plan_and_regions(g, nodes)
    with pytest.raises(GraphError, match="role-keyed"):
        g.program(get_observations=lambda: nodes.noisy.out, deployment=deployment, regions=regions)


def test_validation_does_not_pollute_attribution():
    g, nodes = _build()
    deployment, regions = _plan_and_regions(g, nodes, policy_inputs={"goal": nodes.goal_ref})

    def get_observations():
        return {"policy": {"noisy": nodes.noisy.out, "goal": nodes.const.value}}

    assert g.entry_reads() == {} and g.entry_steps() == {}
    program = g.program(get_observations=get_observations, deployment=deployment, regions=regions)
    # the validation's build-mode call attributed nothing
    assert g.entry_reads() == {} and g.entry_steps() == {}
    # ...and the graph is back in live mode: the dry cycle attributes
    # get_observations' reads exactly as it would have without validation
    nodes.u.set(torch.zeros(3))
    program.setup()
    assert "noisy.out" in g.entry_reads()["get_observations"]


# ── Program.observation_refs(): the deploy side's obs-order source ──────


def test_observation_refs_role_keys_and_order():
    from dex_tensors.engine import TensorRef

    g, nodes = _build()

    def get_observations():
        return (
            {
                "policy": {"noisy": nodes.noisy.out, "goal": nodes.const.value},
                "critic": {"clean": nodes.clean.out},
            },
            {"debug": nodes.clean.out},
        )

    program = g.program(get_observations=get_observations)
    obs = program.observation_refs()
    assert list(obs) == ["policy", "critic"]
    assert list(obs["policy"]) == ["noisy", "goal"]  # insertion order
    assert all(isinstance(ref, TensorRef) for ref in obs["policy"].values())


def test_observation_refs_bare_tensor_payload():
    from dex_tensors.engine import TensorRef

    g, nodes = _build()
    program = g.program(get_observations=lambda: {"policy": nodes.noisy.out})
    assert isinstance(program.observation_refs()["policy"], TensorRef)


def test_observation_refs_no_attribution_pollution():
    g, nodes = _build()

    def get_observations():
        return {"policy": {"noisy": nodes.noisy.out}}

    program = g.program(get_observations=get_observations)
    program.observation_refs()
    assert g.entry_reads() == {} and g.entry_steps() == {}
    # ...and the graph is back in live mode: the dry cycle runs normally
    nodes.u.set(torch.zeros(3))
    program.setup()
    assert "noisy.out" in g.entry_reads()["get_observations"]


def test_observation_refs_on_deploy_build():
    from dex_tensors.engine import TensorRef

    g, nodes = _build(deploy=DeployBuild("policy", ["noisy"]))

    def get_observations():
        # 'clean' is a non-member here: its stand-in still yields a ref
        return {"policy": {"noisy": nodes.noisy.out}, "critic": {"clean": nodes.clean.out}}

    program = g.program(get_observations=get_observations)
    obs = program.observation_refs()
    assert list(obs["policy"]) == ["noisy"]
    assert isinstance(obs["critic"]["clean"], TensorRef)


def test_observation_refs_without_entry_fails():
    g, nodes = _build()
    program = g.program(pre_physics_step=lambda: None)
    with pytest.raises(GraphError, match="requires a get_observations"):
        program.observation_refs()


def test_auxiliary_refs_are_lazy_and_resolve_current_labels():
    from dex_tensors.engine import TensorRef

    graph, nodes = _build()
    program = graph.program(
        get_observations=lambda: ({"policy": nodes.noisy.out}, {"label": nodes.clean.out})
    )
    refs = program.auxiliary_refs()
    assert isinstance(refs["label"], TensorRef)
    assert refs["label"].node is nodes.clean
    assert graph.entry_reads() == {} and graph.entry_steps() == {}
    nodes.u.set(torch.zeros(3))
    program.setup()
    torch.testing.assert_close(getattr(refs["label"].node, refs["label"].attr), torch.zeros(3))


def test_auxiliary_refs_without_payload_are_empty():
    graph, nodes = _build()
    program = graph.program(get_observations=lambda: {"policy": nodes.noisy.out})
    assert program.auxiliary_refs() == {}


@pytest.mark.parametrize("payload", [None, [], {"label": 3}])
@pytest.mark.parametrize("accessor", ["observation_refs", "auxiliary_refs"])
def test_observation_readers_reject_malformed_auxiliary_payload(
    payload: dict[str, int] | list[int] | None,
    accessor: str,
) -> None:
    graph, nodes = _build()
    program = graph.program(get_observations=lambda: ({"policy": nodes.noisy.out}, payload))
    with pytest.raises(GraphError, match="auxiliary outputs"):
        getattr(program, accessor)()
