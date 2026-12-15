"""Deployment-boundary bases over the engine node kinds.

Two independent axes, same as always: the deployment boundary (does this run
on the robot?) and the engine kind (how does its state move?). The engine
encodes the boundary as ``requires_env`` — enforced both directions at
``make()`` — so these are thin, readable aliases:

    deployable (no env)         training-only (env required)
    ─────────────────────       ─────────────────────────────
    ComputeNode                 PrivilegedNode
    IdempotentComputeNode       IdempotentPrivilegedNode
    ProgressiveComputeNode      ProgressivePrivilegedNode

Scene nodes are privileged nodes that also define ``setup_scene()``
(``post_clone_setup`` picks the side of the clone) — discovered by
duck-typing in ``Program.setup_scene``, no extra base needed.
"""

from dex_tensors.engine import IdempotentStatefulNode, Node, ProgressiveStatefulNode


class ComputeNode(Node):
    """Stateless, deployable."""


class PrivilegedNode(Node):
    """Stateless, training-only (requires the Isaac Lab env)."""

    requires_env = True


class IdempotentComputeNode(IdempotentStatefulNode):
    """Idempotent stateful, deployable."""


class IdempotentPrivilegedNode(IdempotentStatefulNode):
    """Idempotent stateful, training-only."""

    requires_env = True


class ProgressiveComputeNode(ProgressiveStatefulNode):
    """Progressive stateful, deployable."""


class ProgressivePrivilegedNode(ProgressiveStatefulNode):
    """Progressive stateful, training-only."""

    requires_env = True


# Cold markers. Cold code never imports the hot ``task`` subtree, so it cannot test a node
# against a hot class; the hot class subclasses a marker instead, and a snapshot's reloaded
# class subclasses the same installed marker.


class CurriculumTrack:
    """Cold marker: a curriculum-track node, whose ``get_state`` / ``set_state``
    blob the env's ADR checkpoint hooks carry under its node name."""


class MonoImagePreproc:
    """Cold marker: the mono image preprocessing node (``cfg.flip``; ``policy_image(frame)``,
    its conversion of a raw frame, which the robot's camera preview calls)."""


class Info:
    """Build-time env facts every node constructor receives (via the graph
    context): batch size and torch device."""

    def __init__(self, num_envs: int, device: str) -> None:
        self.num_envs = num_envs
        self.device = device


def require_cfg(cfg, *fields):
    """Construction-time gate for a ``| None = None`` cfg field required under a condition.

    A required value fails at construction, naming the cfg class and field,
    never later in step()/first reset (review 65190426). A field every task
    must state has no default, so the dataclass ``__init__`` refuses its
    omission and the engine's type check an explicit ``None``. This gate
    covers a field required only under another field's value (``x_min``
    without ``table_half_extents``):
    call it in the cfg's ``__post_init__``, after ``super().__post_init__()``,
    under that condition. A field required unless an input is wired
    (``InSuccessRegionNodeCfg.goal_tolerance``) is checked at ``make()``,
    where the wiring is known, not here.
    """
    missing = [f for f in fields if getattr(cfg, f, None) is None]
    if missing:
        raise ValueError(
            f"{type(cfg).__name__}: required cfg field(s) not set: {', '.join(missing)}"
        )
