"""Streaming evaluation videos of declared program observation channels."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Protocol

import numpy as np
import torch
from dex_rl.config import EvaluationObservationVideoConfig
from dex_tensors.engine import Program, TensorRef
from PIL import Image, ImageDraw

from dextrah.nodes.camera_rig import stream_frames
from dextrah.training.video.segment_recorder import SegmentVideoRecorder

if TYPE_CHECKING:
    from dextrah.envs.program_env_cfg import ProgramEnvCfg

# Policy channel name prefix of each modality evaluation.video.observations.modality_priority names.
MODALITY_PREFIXES = {"rgb": "img_", "depth": "depth_", "mask": "mask_", "albedo": "albedo_"}

# Panel layout in pixels: a label row above the camera images, one label row per reward
# component below them, then the reward traces with a margin above and below.
CAMERA_LABEL_PX = 24
REWARD_LABEL_PX = 12
TRACE_PX = 60
TRACE_MARGIN_PX = 2


class ObservationEnvironment(Protocol):
    """Public program and reward outputs consumed after an evaluation step."""

    program: Program
    cfg: ProgramEnvCfg
    num_envs: int
    step_dt: float
    extras: dict[str, torch.Tensor]


def image_rgb(value: torch.Tensor, name: str) -> np.ndarray:
    """Convert one CHW float policy image or HWC uint8 sensor image to RGB.

    Float RGB is in [0, 1]. Single-channel observations use a fixed [0, 1]
    grayscale range, avoiding per-frame contrast changes that hide value changes.
    """
    value = value.detach().cpu()
    if value.ndim == 2:
        value = value.unsqueeze(-1)
    elif value.ndim == 3 and value.dtype != torch.uint8:
        value = value.permute(1, 2, 0)
    if value.ndim != 3 or value.shape[-1] not in (1, 3, 4):
        raise ValueError(
            f"Observation video {name!r} needs HW, CHW float, or HWC uint8, got {tuple(value.shape)}"
        )
    if value.dtype == torch.uint8:
        rgb = value.numpy()
    elif value.is_floating_point() or value.dtype == torch.bool:
        if not torch.isfinite(value).all():
            raise ValueError(f"Observation video {name!r} contains non-finite values")
        rgb = (value.float().clamp(0, 1) * 255).round().to(torch.uint8).numpy()
    else:
        raise ValueError(f"Observation video {name!r} has unsupported dtype {value.dtype}")
    return np.repeat(rgb, 3, axis=-1) if rgb.shape[-1] == 1 else rgb[..., :3]


class ObservationVideoRecorder(SegmentVideoRecorder):
    """One multi-camera panel per selected environment, streamed without frame history.

    Reads only declared policy channels and auxiliary outputs. Ordinary recording
    reads cached buffers without evaluating nodes; render_every_step resolves only
    the selected image refs after dex-rl has requested camera refresh for the step.
    References and reward components are rediscovered at each segment so a program
    hot swap cannot pin obsolete nodes, and released when a segment ends. The first
    num_envs_to_record environments are selected stably.
    """

    def __init__(
        self,
        env: ObservationEnvironment,
        *,
        save_dir: str,
        num_timesteps_to_record: int,
        upload_to_wandb: bool,
        config: EvaluationObservationVideoConfig,
    ) -> None:
        super().__init__(
            env,
            save_dir=save_dir,
            num_timesteps_to_record=num_timesteps_to_record,
            upload_to_wandb=upload_to_wandb,
        )
        self.env = env
        self.config = config
        if config.num_envs_to_record > env.num_envs:
            raise ValueError(
                "evaluation.video.observations.num_envs_to_record="
                f"{config.num_envs_to_record} exceeds num_envs={env.num_envs}"
            )
        self.count = config.num_envs_to_record
        # Held only while a segment records; construction resolves them to fail before training.
        self.refs: dict[str, TensorRef] = {}
        self.depth_ranges: dict[str, float] = {}
        self.history: list[dict[str, list[float]]] = []
        self._resolve_images()
        self._check_reward_components()

    def _select_keys(self, available: dict[str, TensorRef]) -> list[str]:
        """The configured image keys, else the first modality with a declared channel."""
        if self.config.image_keys is not None:
            return self.config.image_keys
        unknown = set(self.config.modality_priority) - MODALITY_PREFIXES.keys()
        if unknown:
            raise ValueError(f"Observation video unsupported modality: {sorted(unknown)}")
        for modality in self.config.modality_priority:
            keys = [key for key in available if key.startswith(MODALITY_PREFIXES[modality])]
            if keys:
                return keys
        return []

    def _resolve_images(self) -> tuple[dict[str, TensorRef], dict[str, float]]:
        """Validate the selected image channels of the current program.

        Returns:
            The selected refs and each depth channel's display range in metres.
        """
        policy = self.env.program.observation_refs()["policy"]
        if not isinstance(policy, dict):
            raise ValueError(
                "Observation video requires named policy channels, but policy is packed; "
                "set evaluation.video.type=viewport"
            )
        auxiliary = self.env.program.auxiliary_refs()
        available = {**policy, **auxiliary}
        keys = self._select_keys(available)
        if not keys:
            raise ValueError(
                "Observation video found no declared image channels; "
                "set evaluation.video.type=viewport"
            )
        if len(set(keys)) != len(keys):
            raise ValueError("Observation video image_keys must be distinct")
        missing = set(keys) - available.keys()
        if missing:
            raise ValueError(f"Observation video has undeclared image_keys: {sorted(missing)}")
        graph = self.env.program.graph
        # Each camera's depth clip, validated by its camera source cfg, is its display range.
        frame_streams = {
            frame: stream
            for name, stream in self.env.cfg.cameras.items()
            for frame in stream_frames(name, stream)
        }
        depth_ranges = {}
        for key in keys:
            if key in policy and key in auxiliary:
                if graph.ref_key(policy[key]) != graph.ref_key(auxiliary[key]):
                    raise ValueError(f"Observation video has ambiguous policy/auxiliary key: {key}")
            if key.startswith(MODALITY_PREFIXES["depth"]):
                if key not in frame_streams:
                    raise ValueError(
                        f"Observation video {key!r} is not the depth output of any camera stream "
                        f"in cfg.cameras ({sorted(self.env.cfg.cameras)})"
                    )
                depth_ranges[key] = float(frame_streams[key].depth_clip_far)
        refs = {key: available[key] for key in keys}
        for key, ref in refs.items():
            tensor = graph.buffer(graph.ref_key(ref))
            if tensor.ndim < 3 or tensor.shape[0] != self.env.num_envs:
                raise ValueError(
                    f"Observation video {key!r} needs shape (num_envs={self.env.num_envs}, ...) "
                    f"with at least 3 dimensions, got {tuple(tensor.shape)}"
                )
            image_rgb(tensor[0], key)
        return refs, depth_ranges

    def _check_reward_components(self) -> None:
        """Refuse reward traces the task's ``get_rewards`` extras do not declare.

        The declaration is the extras dict the program's dry cycle returned, read from
        the current program so a hot swap is checked against its own rewards; captured
        values are read from the live ``env.extras``.
        """
        keys = self.config.reward_component_keys
        if not keys:
            return
        _, declared = self.env.program.warmup_returns["get_rewards"]
        for key in keys:
            if key not in declared:
                raise ValueError(
                    f"evaluation.video.observations.reward_component_keys: {key!r} is not a "
                    f"get_rewards extra of this task; declared: {sorted(declared)}"
                )
            value = declared[key]
            if not isinstance(value, torch.Tensor) or value.shape not in ((), (self.env.num_envs,)):
                raise ValueError(
                    f"evaluation.video.observations.reward_component_keys: {key!r} must be a "
                    "scalar or per-env tensor"
                )

    def _prepare_recording(self) -> dict[str, str]:
        self.refs, self.depth_ranges = self._resolve_images()
        self._check_reward_components()
        self.history = [{} for _ in range(self.count)]
        return {
            f"obs_env_{i}": os.path.join(self.latest_dir, f"obs_env_{i}.mp4")
            for i in range(self.count)
        }

    def _frames_for_step(self) -> dict[str, np.ndarray]:
        images = {}
        for key, ref in self.refs.items():
            tensor = (
                getattr(ref.node, ref.attr)
                if self.config.render_every_step
                else self.env.program.graph.buffer(self.env.program.graph.ref_key(ref))
            )
            images[key] = tensor[: self.count].detach().cpu()
            if key in self.depth_ranges:
                # Division must be out of place: on CPU, detach().cpu() still aliases policy data.
                images[key] = images[key] / self.depth_ranges[key]
        rewards = {}
        keys = self.config.reward_component_keys
        for key in keys if keys is not None else ():
            value = self.env.extras[key]
            if not torch.isfinite(value).all():
                raise ValueError(f"Reward video {key!r} contains non-finite values")
            rewards[key] = value.detach().cpu().expand(self.env.num_envs)[: self.count].tolist()
        panels = {}
        for i in range(self.count):
            for key, values in rewards.items():
                self.history[i].setdefault(key, []).append(values[i])
            panels[f"obs_env_{i}"] = self._panel(images, i)
        return panels

    def _panel(self, images: dict[str, torch.Tensor], index: int) -> np.ndarray:
        views = [(key, image_rgb(value[index], key)) for key, value in images.items()]
        width = max(320, sum(rgb.shape[1] for _, rgb in views))
        height = max(rgb.shape[0] for _, rgb in views) + CAMERA_LABEL_PX
        rewards = self.history[index]
        traces_top = height + REWARD_LABEL_PX * len(rewards)
        traces_bottom = traces_top + TRACE_MARGIN_PX + TRACE_PX
        total_height = traces_bottom + TRACE_MARGIN_PX if rewards else height
        # Pad only the canvas for yuv420p; never rescale calibrated camera panels.
        canvas = Image.new("RGB", (width + width % 2, total_height + total_height % 2))
        draw = ImageDraw.Draw(canvas)
        x = 0
        for key, rgb in views:
            label = key
            if key in self.depth_ranges:
                label = f"{key} [0, {self.depth_ranges[key]:g} m]"
            draw.text((x, 2), label, fill="white")
            canvas.paste(Image.fromarray(rgb), (x, CAMERA_LABEL_PX))
            x += rgb.shape[1]
        for j, (key, values) in enumerate(rewards.items()):
            color = ("white", "cyan", "yellow", "magenta")[j % 4]
            draw.text((2, height + j * REWARD_LABEL_PX), f"{key}: {values[-1]:.3g}", fill=color)
            low, high = min(values), max(values)
            span = max(high - low, 1e-6)
            points = [
                (
                    step * (width - 1) / max(len(values) - 1, 1),
                    traces_bottom - (value - low) / span * TRACE_PX,
                )
                for step, value in enumerate(values)
            ]
            if len(points) > 1:
                draw.line(points, fill=color)
        return np.asarray(canvas)

    def end_recording(self, *, wandb_step: int) -> dict[str, str]:
        """Commit videos and optionally upload under Video/obs_env_*."""
        return self._finish_recording(wandb_step=wandb_step)

    def _clear_recording(self) -> None:
        self.refs = {}
        self.depth_ranges = {}
        self.history = []
