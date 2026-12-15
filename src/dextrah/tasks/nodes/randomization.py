"""Observation noise and per-environment random draws."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.geometry.transforms import so3_compose_xyzw
from dextrah.program.bases import ComputeNode, IdempotentComputeNode
from dextrah.program.contract import NOISE_MODES

# ── measurement noise ────────────────────────────────────────────────────────


def uniform_unit_axes(n: int, *, like: torch.Tensor) -> torch.Tensor:
    """``n`` unit axes uniform on the sphere, ``(n, 3)`` in ``like``'s dtype and
    device: ``z = 2u - 1`` and an azimuth ``2πu'`` (Archimedes), so no draw is
    degenerate."""
    u = torch.rand(n, 2, dtype=like.dtype, device=like.device)
    z = 2.0 * u[:, 0:1] - 1.0
    azimuth = (2.0 * math.pi) * u[:, 1:2]
    r = torch.sqrt(1.0 - z * z)
    return torch.cat((r * torch.cos(azimuth), r * torch.sin(azimuth), z), dim=-1)


class NoiseNode(ComputeNode):
    """Measurement noise in the mode ``cfg.mode`` names; each task states its noise model.

    ``additive``: ``out = signal + bias + width · U(-1, 1)`` per component
    (optionally ``· scale``). On a quaternion the components move
    independently; the output is not normalized.

    ``so3``: ``signal`` is an XYZW unit quaternion (the object's orientation in
    the env frame). ``bias`` and ``width`` ((N, 1)) are ``NoiseParameterNode``'s
    per-episode draws, read as angles in radians; ``bias_axis`` ((N, 3)) is the
    episode's unit axis (``RandomAxisNode``). Each compute draws an axis ``n``
    uniform on the sphere and ``θ = width · U(-1, 1)``, and
    ``out = exp(θ n) ⊗ exp(bias · bias_axis) ⊗ signal`` (``transforms.so3_compose_xyzw``):
    both rotations turn about axes fixed in the env frame, so the bias does not
    turn with the object. ``out`` lies within ``|bias| + |θ|`` rad of
    ``signal`` and keeps its norm (zero amplitude returns ``signal`` exactly).
    The angles are a definition, not a calibration of ``additive``'s
    per-component widths.
    """

    def __init__(
        self,
        cfg: NoiseNodeCfg,
        *,
        signal: Ref,
        bias: Ref,
        width: Ref,
        scale: Ref | None = None,
        bias_axis: Ref | None = None,
    ) -> None:
        if cfg.mode == "so3":
            if bias_axis is None:
                raise ValueError(
                    "NoiseNodeCfg.mode='so3' needs bias_axis, the episode's unit bias axis (RandomAxisNode)"
                )
            if scale is not None:
                raise ValueError(
                    "NoiseNodeCfg.mode='so3' takes no scale: a scaled quaternion is not a rotation"
                )
        elif bias_axis is not None:
            raise ValueError(
                "NoiseNodeCfg.mode='additive' takes no bias_axis: its bias is added per component"
            )
        self.signal = signal
        self.bias = bias
        self.width = width
        self.scale = scale
        self.bias_axis = bias_axis
        self.out = OutTensor()

    def compute(self) -> None:
        if self.cfg.mode == "so3":
            q = self.signal
            jitter_angle = self.width * 2.0 * (torch.rand_like(self.width) - 0.5)
            self.out = so3_compose_xyzw(
                q,
                self.bias_axis,
                self.bias.squeeze(-1),
                uniform_unit_axes(q.shape[0], like=q),
                jitter_angle.squeeze(-1),
            )
            return
        clean = self.signal
        noisy = clean + self.bias + self.width * 2.0 * (torch.rand_like(clean) - 0.5)
        if self.scale is not None:
            noisy = noisy * self.scale
        self.out = noisy


@dataclass(kw_only=True)
class NoiseNodeCfg(NodeCfg):
    class_type = NoiseNode
    mode: str  # one of NOISE_MODES

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.mode not in NOISE_MODES:
            raise ValueError(
                f"NoiseNodeCfg.mode={self.mode!r}: must be one of {', '.join(NOISE_MODES)}"
            )


class RandomAxisNode(IdempotentComputeNode):
    """A unit axis per env, uniform on the sphere (``uniform_unit_axes``),
    redrawn for the reset rows and held between resets: the ``so3`` noise
    mode's per-episode bias axis. Reads nothing at reset; never refreshed."""

    def __init__(self, cfg: RandomAxisNodeCfg) -> None:
        self.axis = OutTensor(shape=(self.info.num_envs, 3))

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.info.num_envs, device=self.info.device)
        self.axis[env_ids] = uniform_unit_axes(env_ids.shape[0], like=self.axis)


@dataclass(kw_only=True)
class RandomAxisNodeCfg(NodeCfg):
    class_type = RandomAxisNode
