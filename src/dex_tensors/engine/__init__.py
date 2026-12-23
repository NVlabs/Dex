"""dex_tensors.engine — the env-program engine.

Public surface::

    from dex_tensors import engine
    from dex_tensors.engine import (Node, IdempotentStatefulNode,
                                    ProgressiveStatefulNode, Tick, OutTensor,
                                    Feedback, NodeCfg, build, external)

    with engine.build("reach", profile=profile) as g:
        actions = engine.external("policy_actions")
        sim_tick = Tick()
        ...nodes, wired by handle...
    program = g.program(pre_physics_step=..., apply_action=..., ...)
"""

from ._capture import CapturedTick, capture_tick
from ._core import (
    AuditError,
    CycleError,
    DeployBuild,
    ExternalInput,
    Feedback,
    GraphError,
    HasWired,
    InertValue,
    OutTensor,
    Ref,
    TensorRef,
)
from ._graph import Graph, StandIn, build, external, pin, stand_in, touch, unpin
from ._node import IdempotentStatefulNode, InertNode, Node, NodeCfg, ProgressiveStatefulNode, Tick
from ._program import Program

__all__ = [
    "AuditError",
    "CapturedTick",
    "CycleError",
    "DeployBuild",
    "ExternalInput",
    "Feedback",
    "HasWired",
    "Graph",
    "GraphError",
    "IdempotentStatefulNode",
    "InertNode",
    "InertValue",
    "Node",
    "NodeCfg",
    "OutTensor",
    "Program",
    "ProgressiveStatefulNode",
    "Ref",
    "StandIn",
    "TensorRef",
    "Tick",
    "build",
    "capture_tick",
    "external",
    "pin",
    "stand_in",
    "touch",
    "unpin",
]
