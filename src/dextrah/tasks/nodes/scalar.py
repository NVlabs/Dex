"""Boolean conjunction."""

from __future__ import annotations

from dataclasses import dataclass

from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.program.bases import ComputeNode


class BoolAndNode(ComputeNode):
    """Elementwise AND of two boolean signals (joint success from
    per-dimension predicates)."""

    def __init__(self, cfg: BoolAndNodeCfg, *, a: Ref, b: Ref) -> None:
        self.a = a
        self.b = b
        self.out = OutTensor()

    def compute(self) -> None:
        self.out = self.a & self.b


@dataclass(kw_only=True)
class BoolAndNodeCfg(NodeCfg):
    class_type = BoolAndNode
