"""A tiny valid two-process program, shared by the dex_rl contract tests.

The shape of ``tests/test_deploy_plan_export.py``: an action external, a gain
node, an integrator the plan exposes, and a declared deployment plan.
"""

from dataclasses import dataclass

import torch
from dex_tensors.engine import (
    Feedback,
    Node,
    NodeCfg,
    OutTensor,
    ProgressiveStatefulNode,
    build,
    external,
)

from dextrah.program.deploy import Process, validate_deployment


class _GainNode(Node):
    def __init__(self, cfg, *, x):
        self.x = x
        self.out = OutTensor()

    def compute(self):
        self.out = self.x * self.cfg.gain


@dataclass(kw_only=True)
class _GainCfg(NodeCfg):
    class_type = _GainNode
    gain: float


class _IntegratorNode(ProgressiveStatefulNode):
    def __init__(self, cfg, *, u):
        self.u = u
        self.q = OutTensor()

    def reset(self, env_ids=None):
        self.q = torch.zeros(2)

    def step(self):
        self.q = self.q + 0.1 * self.u


@dataclass(kw_only=True)
class _IntegratorCfg(NodeCfg):
    class_type = _IntegratorNode


def mini_program(deployment_plan="declared"):
    """A tiny valid program; deployment_plan: 'declared' | NO_DEPLOY | None."""
    with build("dexrl_mini") as g:
        action = external("action", shape=(2,))
        q_fb = Feedback()
        action_map = _GainCfg(gain=2.0).make(x=action)
        fabric = _IntegratorCfg().make(u=action_map.out)
        q_fb.connect(fabric.q)
        targets = _GainCfg(gain=3.0).make(x=fabric.q)
        plan = [
            Process(
                "fabric",
                inputs={"target": action_map.out},
                outputs={"joint_target": targets.out, "fabric_q": fabric.q},
            ),
        ]

    def pre_physics_step(actions):
        action.set(actions)
        fabric.step()

    def get_observations():
        return {"policy": targets.out}

    declared = deployment_plan == "declared"
    program = g.program(
        pre_physics_step=pre_physics_step,
        get_observations=get_observations,
        deployment=plan if declared else deployment_plan,
        regions=validate_deployment(g, plan) if declared else None,
    )
    program.setup(warmup_args={"pre_physics_step": (torch.zeros(2),)})
    return program
