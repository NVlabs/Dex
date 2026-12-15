"""Name-form deployment artifact: export from the training build, rebuild
one process from it on the 'deploy box' (same builder code, deploy-mode
build), drive it from the recorded cut streams, and check bitwise parity.

The artifact is structure only (members / port->ref-name maps / entry
list); frozen checkpoint values stay in the metadata sidecar.
"""

from dataclasses import dataclass

import pytest
import torch
from dex_tensors.engine import (
    Feedback,
    GraphError,
    InertNode,
    Node,
    NodeCfg,
    OutTensor,
    ProgressiveStatefulNode,
    build,
    external,
    pin,
    touch,
)

from dextrah.deployment.checkpoint_metadata import plan_declaration_digest
from dextrah.program.deploy import (
    Frozen,
    Process,
    deploy_build_for,
    export_deployment_plan,
    validate_deployment,
)


class GainNode(Node):
    def __init__(self, cfg, *, x):
        self.x = x
        # declared: the plan records every port's buffer, and no training entry computes targets
        self.out = OutTensor(shape=(2,), dtype=torch.float32)

    def compute(self):
        self.out = self.x * self.cfg.gain


@dataclass(kw_only=True)
class GainCfg(NodeCfg):
    class_type = GainNode
    gain: float


class IntegratorNode(ProgressiveStatefulNode):
    def __init__(self, cfg, *, u):
        self.u = u
        self.q = OutTensor()

    def reset(self, env_ids=None):
        self.q = torch.zeros(2)

    def step(self):
        self.q = self.q + 0.1 * self.u


@dataclass(kw_only=True)
class IntegratorCfg(NodeCfg):
    class_type = IntegratorNode


class TwoProcTask:
    def __init__(self):
        self.action = external("action", shape=(2,))
        q_fb = Feedback()
        self.obs = GainCfg(gain=1.0).make(x=q_fb)
        self.action_map = GainCfg(gain=2.0).make(x=self.action)
        self.fabric = IntegratorCfg().make(u=self.action_map.out)
        q_fb.connect(self.fabric.q)
        self.targets = GainCfg(gain=3.0).make(x=self.fabric.q)

    def pre_physics_step(self, actions):
        self.action.set(actions)
        self.fabric.step()

    def get_observations(self):
        return self.obs.out

    def plan(self):
        return [
            Process(
                "policy",
                inputs={"action": self.action, "fabric_q": self.fabric.q},
                outputs={"target": self.action_map.out, "obs": self.obs.out},
            ),
            Process(
                "fabric",
                inputs={"target": self.action_map.out},
                outputs={"joint_target": self.targets.out, "fabric_q": self.fabric.q},
            ),
        ]


def _train_and_export():
    with build("two_proc") as g:
        task = TwoProcTask()
        processes = task.plan()
    regions = validate_deployment(g, processes)
    program = g.program(
        pre_physics_step=task.pre_physics_step, get_observations=task.get_observations
    )
    program.setup(warmup_args={"pre_physics_step": (torch.zeros(2),)})
    return g, task, program, export_deployment_plan(g, program, processes, regions)


class TestExport:
    def test_plan_shape(self):
        _, _, _, plan = _train_and_export()
        fab = plan["processes"]["fabric"]
        assert fab["members"] == ["fabric", "targets"]
        assert fab["inputs"] == {"target": "action_map.out"}
        assert fab["outputs"] == {"joint_target": "targets.out", "fabric_q": "fabric.q"}
        assert fab["entries"] == ["pre_physics_step"]
        pol = plan["processes"]["policy"]
        assert pol["members"] == ["action_map", "obs"]
        assert pol["inputs"] == {"action": "action", "fabric_q": "fabric.q"}
        assert pol["entries"] == []  # steps no member node
        assert plan["entry_order"] == ["pre_physics_step", "get_observations"]

    def test_export_requires_dry_cycle(self):
        with build("two_proc") as g:
            task = TwoProcTask()
            processes = task.plan()
        regions = validate_deployment(g, processes)
        program = g.program(
            pre_physics_step=task.pre_physics_step, get_observations=task.get_observations
        )
        with pytest.raises(RuntimeError, match="dry cycle"):
            export_deployment_plan(g, program, processes, regions)

    def test_artifact_is_plain_data(self):
        import pickle

        _, _, _, plan = _train_and_export()
        assert pickle.loads(pickle.dumps(plan)) == plan

    def test_input_shapes_recorded_for_cut_ports(self):
        # per-env (batch-stripped) shapes for every input port, externals
        # and Sourced ports included, so the deploy runtime + bridges size
        # and enforce the TRAINED stream contract (the real-robot
        # native-res-frames bug) and never guess an action or camera width.
        _, _, _, plan = _train_and_export()
        pol = plan["processes"]["policy"]
        assert pol["input_shapes"]["action"] == []  # ExternalInput
        assert pol["input_shapes"]["fabric_q"] == []  # (2,) minus batch
        assert plan["processes"]["fabric"]["input_shapes"] == {"target": []}


class ObservedTask:
    """The policy network reads the fabric readback as a channel, with no
    member node of the policy process reading it."""

    def __init__(self, *, policy_reads_fabric_q):
        self.policy_reads_fabric_q = policy_reads_fabric_q
        self.action = external("action", shape=(2,))
        self.action_map = GainCfg(gain=2.0).make(x=self.action)
        self.fabric = IntegratorCfg().make(u=self.action_map.out)

    def pre_physics_step(self, actions):
        self.action.set(actions)
        self.fabric.step()

    def get_observations(self):
        channels = {"target": self.action_map.out}
        if self.policy_reads_fabric_q:
            channels["fabric_q"] = self.fabric.q
        return {"policy": channels}

    def plan(self):
        return [
            Process(
                "policy",
                inputs={"action": self.action, "fabric_q": self.fabric.q},
                outputs={"target": self.action_map.out},
                observed=("fabric_q",),
            ),
            Process(
                "fabric",
                inputs={"target": self.action_map.out},
                outputs={"fabric_q": self.fabric.q},
            ),
        ]


class PackedObservedTask(ObservedTask):
    """The same plan under a packed 'policy' observation."""

    def __init__(self):
        super().__init__(policy_reads_fabric_q=True)

    def get_observations(self):
        return {"policy": self.fabric.q}


def _export_observed(task_cls, **task_kwargs):
    with build("observed") as g:
        task = task_cls(**task_kwargs)
        processes = task.plan()
    regions = validate_deployment(g, processes)
    program = g.program(
        pre_physics_step=task.pre_physics_step, get_observations=task.get_observations
    )
    program.setup(warmup_args={"pre_physics_step": (torch.zeros(2),)})
    return export_deployment_plan(g, program, processes, regions)


class TestObservedPorts:
    def test_tuple_frozen_declaration_is_refused(self):
        with build("frozen"):
            q = external("q", shape=(2,))
            with pytest.raises(TypeError, match="frozen"):
                Process("policy", inputs={"q": q}, outputs={}, frozen=("q",))

    def test_a_policy_channel_reads_the_observed_port(self):
        plan = _export_observed(ObservedTask, policy_reads_fabric_q=True)
        assert plan["processes"]["policy"]["inputs"]["fabric_q"] == "fabric.q"

    def test_an_observed_port_no_channel_reads_is_refused(self):
        with pytest.raises(RuntimeError, match="observed port 'fabric_q'.*no 'policy'"):
            _export_observed(ObservedTask, policy_reads_fabric_q=False)

    def test_a_packed_policy_observation_is_refused(self):
        with pytest.raises(RuntimeError, match=r"observed ports \['fabric_q'\].*packed ref"):
            _export_observed(PackedObservedTask)

    def test_an_observed_port_outside_the_inputs_is_refused(self):
        with build("observed"):
            q = external("q", shape=(2,))
            with pytest.raises(ValueError, match=r"observed ports not in inputs: \['fabric_q'\]"):
                Process("policy", inputs={"q": q}, outputs={}, observed=("fabric_q",))

    def test_a_frozen_port_is_refused_as_observed(self):
        with build("observed"):
            q = external("q", shape=(2,))
            with pytest.raises(
                ValueError, match=r"observed ports are streams, not frozen: \['q'\]"
            ):
                Process("policy", inputs={"q": Frozen(q)}, outputs={}, observed=("q",))


def _export_with_declaration():
    with build("two_proc") as g:
        task = TwoProcTask()
        processes = task.plan()
    regions = validate_deployment(g, processes)
    program = g.program(
        pre_physics_step=task.pre_physics_step, get_observations=task.get_observations
    )
    program.setup(warmup_args={"pre_physics_step": (torch.zeros(2),)})
    return g, processes, export_deployment_plan(g, program, processes, regions)


class TestSchema:
    def test_plan_stamps_declaration_digest_without_format_version(self):
        # the sidecar's integrity stamp, so a loader can refuse a plan
        # exported from another declaration than the code serving it
        g, processes, plan = _export_with_declaration()
        assert "schema_version" not in plan
        assert plan["plan_digest"] == plan_declaration_digest(g, processes)

    def test_every_port_recorded_with_shape_and_dtype(self):
        _, _, plan = _export_with_declaration()
        pol, fab = plan["processes"]["policy"], plan["processes"]["fabric"]
        assert pol["input_shapes"] == {"action": [], "fabric_q": []}
        assert pol["output_shapes"] == {"target": [], "obs": []}
        assert fab["output_shapes"] == {"joint_target": [], "fabric_q": []}
        for proc in (pol, fab):
            assert proc["input_dtypes"] == dict.fromkeys(proc["inputs"], "torch.float32")
            assert proc["output_dtypes"] == dict.fromkeys(proc["outputs"], "torch.float32")
            assert proc["unbatched_ports"] == []


class TestRoundTrip:
    def test_fabric_rebuild_parity(self):
        # training side: full build, drive, record the cut stream
        g_full, task_full, _, plan = _train_and_export()
        g_full.reset()
        rec = []
        for t in range(5):
            action = torch.tensor([1.0 + t, -0.5 * t])
            task_full.pre_physics_step(action)
            rec.append(
                {
                    "target": task_full.action_map.out.clone(),
                    "joint_target": task_full.targets.out.clone(),
                    "fabric_q": task_full.fabric.q.clone(),
                }
            )

        # deploy box: same builder, deploy-mode build from the artifact
        spec = deploy_build_for(plan, "fabric")
        with build("two_proc", deploy=spec) as g:
            task = TwoProcTask()
        assert isinstance(task.action_map, InertNode)
        ports = plan["processes"]["fabric"]
        cuts = {p: (g.ref(k), torch.zeros(2)) for p, k in ports["inputs"].items()}
        for ref, buf in cuts.values():
            pin(ref, buf)
        g.reset()
        for r in rec:
            ref, buf = cuts["target"]
            buf.copy_(r["target"])
            touch(ref)
            for entry in ports["entries"]:
                getattr(task, entry)(torch.zeros(2))
            assert torch.equal(task.targets.out, r["joint_target"])
            assert torch.equal(task.fabric.q, r["fabric_q"])

    def test_unpinned_cut_is_loud(self):
        *_, plan = _train_and_export()
        with build("two_proc", deploy=deploy_build_for(plan, "fabric")) as g:
            task = TwoProcTask()
        g.reset()
        with pytest.raises(GraphError, match="inert"):
            task.pre_physics_step(torch.zeros(2))
