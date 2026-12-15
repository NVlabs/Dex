"""Observation packing and concatenation.

``ObsPackerNode`` packs channels in kwarg order into a flat tensor;
lift roles instead expose Dict channels through versioned layouts.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.program.bases import ComputeNode
from dextrah.program.obs_layout import ObsSource

# ── observation packing ──────────────────────────────────────────────────────


class ObsPackerNode(ComputeNode, ObsSource):
    """THE obs packer — replaces PolicyObsNode and PrivilegedObsNode both.
    Variadic: kwarg order at the call site IS the concatenation layout
    (PEP 468), and the output is the flat per-group tensor the env returns.
    1-D inputs are treated as (N, 1) columns.

    With ``cfg.parts`` (a layout's ``ObsPart`` tuple, see ``obs_layout``)
    the pack is a CONTRACT: the kwarg names must be exactly the declared
    parts in the declared order (checked at build), and every column must
    have the declared width (checked once, on the first compute). Either
    mismatch fails loud with the offending parts named — a learner trained
    on several env types must never see two layouts under one name. A role
    emitting the pack is checked against its ``parts`` (``RoleObs.check``)."""

    def __init__(self, cfg: ObsPackerNodeCfg, **inputs: Ref) -> None:
        self._obs_names = list(inputs)  # PEP 468: declaration order = layout
        for name, ref in inputs.items():
            setattr(self, name, ref)  # each kwarg is a wired input
        self.out = OutTensor()
        parts = cfg.parts
        self.parts = tuple(parts) if parts else None
        self.obs_parts = {} if self.parts is None else {"out": self.parts}
        self._widths_checked = False
        if self.parts is not None:
            expected = [p.name for p in self.parts]
            if self._obs_names != expected:
                missing = [n for n in expected if n not in self._obs_names]
                extra = [n for n in self._obs_names if n not in expected]
                raise ValueError(
                    "ObsPackerNode: the pack does not match its declared "
                    f"parts — missing {missing}, extra {extra}; got order "
                    f"{self._obs_names}, declared {expected}"
                )

    def compute(self) -> None:
        columns = []
        for name in self._obs_names:
            value = getattr(self, name)
            if value.dim() == 1:
                value = value.unsqueeze(-1)
            columns.append(value.float().reshape(value.shape[0], -1))
        if self.parts is not None and not self._widths_checked:
            bad = [
                (p.name, int(c.shape[1]), p.width)
                for p, c in zip(self.parts, columns)
                if int(c.shape[1]) != p.width
            ]
            if bad:
                raise ValueError(
                    "ObsPackerNode: column widths do not match the declared "
                    "parts (name, got, declared): "
                    + ", ".join(f"{n} {g} != {w}" for n, g, w in bad)
                )
            self._widths_checked = True
        self.out = torch.cat(columns, dim=-1)


@dataclass(kw_only=True)
class ObsPackerNodeCfg(NodeCfg):
    class_type = ObsPackerNode
    # Optional declared layout (tuple[ObsPart, ...]); None = free-form pack.
    parts: tuple | None = None
