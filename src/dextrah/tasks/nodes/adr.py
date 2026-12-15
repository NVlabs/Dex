"""Adaptive domain randomization values.

- **ADR tensor naming**: ADR params are attributes ``<group>_<param>`` on
  the provider handle (``adr.fabric_params_damping_gain``) — flat param
  names alone collide (``observation_annealing.coefficient``). Static
  params keep their bare names (unique there).
- ``StaticParameterNode`` and ``ADRValueProviderNode`` are deployable:
  the dicts arrive via cfg instead of ``env.cfg`` reads. Their scalars
  live on ``info.device`` (0-d float32) and ADR interpolation runs on
  device — no host sync at reset.
- ``ADRStepperNode`` is NOT here — it mutates the sim/event manager and
  lives in the cold ``dextrah.nodes.scene.adr_stepper`` module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.adr.curriculum import DextrahCustomADR
from dextrah.program.bases import ComputeNode, IdempotentComputeNode


class ADRValueProviderNode(IdempotentComputeNode):
    """Held ADR scalars, interpolated from adr_level at reset via the
    curriculum tables. Attributes are ``<group>_<param>``
    (``adr.fabric_params_damping_gain``) plus ``adr_num_increments``.

    The interpolation is ``DextrahCustomADR``'s — ``lo + (hi - lo) / n ·
    level``, in log space for the log-linear paths — evaluated on
    ``info.device`` from the endpoints ``DextrahCustomADR`` yields at
    levels 0 and n, so the level never leaves the device."""

    def __init__(self, cfg: ADRValueProviderNodeCfg, *, adr_level: Ref) -> None:
        self.adr_level = adr_level
        n = cfg.num_adr_increments
        tables = DextrahCustomADR(cfg.adr_custom_cfg_dict, n)
        device = self.info.device
        self._num_increments = float(n)
        log_linear_paths = tuple(cfg.log_linear_paths)
        self._attrs = {}  # attr -> (lo, hi, log_linear); lo/hi 0-d on device
        for group, params in cfg.adr_custom_cfg_dict.items():
            for param in params:
                log_linear = _is_log_linear(log_linear_paths, group, param)
                tables.set_level(0.0)
                lo = tables.get_value(group, param, log_linear=log_linear)
                tables.set_level(self._num_increments)
                hi = tables.get_value(group, param, log_linear=log_linear)
                if log_linear:
                    lo, hi = math.log(lo), math.log(hi)
                attr = f"{group}_{param}"
                self._attrs[attr] = (
                    torch.tensor(lo, dtype=torch.float32, device=device),
                    torch.tensor(hi, dtype=torch.float32, device=device),
                    log_linear,
                )
                setattr(self, attr, OutTensor())
        self.adr_num_increments = OutTensor()

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self._interpolate()

    def _interpolate(self) -> None:
        level = self.adr_level.reshape(()).to(torch.float32)
        self.adr_num_increments = level.clone()
        for attr, (lo, hi, log_linear) in self._attrs.items():
            value = (hi - lo) / self._num_increments * level + lo
            if log_linear:
                value = torch.exp(value)
            setattr(self, attr, value)

    # ── swap-continuity carry ────────────────────────────────────────────
    # Purely DERIVED state: nothing of its own to carry, but the dry
    # cycle interpolated at the fresh stepper's level. The empty blob is a
    # marker asking load_state_dict for a post-carry recompute — applied
    # in graph node order, so the stepper's carried level is already
    # restored when this runs.

    def get_state(self) -> dict[str, Any]:
        return {}

    def set_state(self, blob: dict[str, Any]) -> None:
        self._interpolate()


def _is_log_linear(paths: tuple[str, ...], group: str, param: str) -> bool:
    """``paths`` names whole groups (``"fabric_params"``) or single params
    (``"fabric_params/damping_gain"``) interpolated in log space."""
    full_path = f"{group}/{param}"
    return any(path == group or path == full_path for path in paths)


@dataclass(kw_only=True)
class ADRValueProviderNodeCfg(NodeCfg):
    class_type = ADRValueProviderNode
    adr_custom_cfg_dict: dict[
        str, dict[str, tuple[float, float]]
    ]  # group/parameter endpoints over the ADR ramp
    num_adr_increments: int  # ADR level at which the endpoint interpolation is complete
    log_linear_paths: tuple[str, ...] = ()  # groups or group/param paths interpolated in log space

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.adr_custom_cfg_dict:
            raise ValueError("ADRValueProviderNode requires adr_custom_cfg_dict")


class ADRFractionNode(ComputeNode):
    """The curriculum fraction ``adr_level / num_adr_increments``: 1.0 at the end of the
    curriculum, unclamped past it. The insertion goal's ``adr_fraction``
    (``nodes.goal.InsertionGoalNode``) reads this fraction.

    Inputs:
        adr_level: 0-d or (1,) the stepper's level.

    Outputs:
        adr_fraction: 0-d.
    """

    def __init__(self, cfg: ADRFractionNodeCfg, *, adr_level: Ref) -> None:
        self.adr_level = adr_level
        self.adr_fraction = OutTensor()

    def compute(self) -> None:
        self.adr_fraction = self.adr_level.reshape(()) / self.cfg.num_adr_increments


@dataclass(kw_only=True)
class ADRFractionNodeCfg(NodeCfg):
    class_type = ADRFractionNode
    num_adr_increments: int  # the curriculum length the level spans

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.num_adr_increments <= 0:
            raise ValueError(
                f"{type(self).__name__}: num_adr_increments={self.num_adr_increments}; the "
                "curriculum length must be positive"
            )
