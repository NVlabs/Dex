"""A sim complement's members may read a robot process's product only through a declared output
of that process: ``validate_deployment`` refuses the plan otherwise, at export, where it is still
fixable."""

import sys

import pytest
from dex_tensors.engine import Feedback, build, external

from dextrah.program.deploy import (
    ComplementProcess,
    Process,
    cut_reads,
    validate_deployment,
)

sys.path.insert(0, "tests")
from test_deploy_plan_export import GainCfg, IntegratorCfg  # noqa: E402


class ComplementTask:
    """Two robot processes plus a sim complement whose member (``readout``)
    reads the fabric's state."""

    def __init__(self, declare_fabric_q=True):
        self.action = external("action", shape=(2,))
        q_fb = Feedback()
        self.obs = GainCfg(gain=1.0).make(x=q_fb)
        self.action_map = GainCfg(gain=2.0).make(x=self.action)
        self.fabric = IntegratorCfg().make(u=self.action_map.out)
        q_fb.connect(self.fabric.q)
        self.targets = GainCfg(gain=3.0).make(x=self.fabric.q)
        self.readout = GainCfg(gain=5.0).make(x=self.fabric.q)
        fabric_out = {"joint_target": self.targets.out}
        if declare_fabric_q:
            fabric_out["fabric_q"] = self.fabric.q
        self.processes = [
            Process(
                "policy",
                inputs={"action": self.action, "fabric_q": self.fabric.q},
                outputs={"target": self.action_map.out, "obs": self.obs.out},
            ),
            Process("fabric", inputs={"target": self.action_map.out}, outputs=fabric_out),
            ComplementProcess("sim"),
        ]


def test_complement_cut_must_be_a_declared_output():
    with build("comp_ok") as g:
        task = ComplementTask(declare_fabric_q=True)
    regions = validate_deployment(g, task.processes)
    assert regions["sim"] == {"readout"}
    assert cut_reads(g, regions["sim"]) == {"fabric.q"}
    with build("comp_bad") as g:
        task = ComplementTask(declare_fabric_q=False)
    with pytest.raises(
        RuntimeError,
        match=r"\[sim\] members read 'fabric.q', produced by process 'fabric' but not declared",
    ):
        validate_deployment(g, task.processes)
