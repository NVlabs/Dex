"""Evaluation-driven observation and viewport video recording for dex-rl."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from dex_rl.config import EvaluationVideoConfig
from dex_rl.utils.evaluation import EvaluationProgress, EvaluationResult

from dextrah.training.video.observation_recorder import ObservationVideoRecorder
from dextrah.training.video.recorder import check_mp4_frame_size
from dextrah.training.video.viewport_recorder import ViewportVideoRecorder

if TYPE_CHECKING:
    from dex_rl.config import EvaluationViewportVideoConfig, TrainingRunConfig


class EvaluationVideoObserver:
    """Record complete or timestep-limited scheduled evaluation segments."""

    def __init__(
        self,
        env,
        *,
        duration_steps: int,
        config: EvaluationVideoConfig,
    ) -> None:
        self.env = env.unwrapped if hasattr(env, "unwrapped") else env
        self.duration_steps = int(duration_steps)
        self.config = config
        if (
            config.num_timesteps_to_record > 0
            and config.num_timesteps_to_record > self.duration_steps
        ):
            raise ValueError(
                "evaluation.video.num_timesteps_to_record exceeds the evaluation "
                "segment: "
                f"{config.num_timesteps_to_record} > {self.duration_steps} timesteps"
            )
        if config.type == "observations" and config.observations.recorder_type is not None:
            raise ValueError(
                "evaluation.video.observations.recorder_type is unsupported; leave it unset"
            )
        self.recorder: ObservationVideoRecorder | ViewportVideoRecorder | None = None

    def start(self, run_dir: str) -> None:
        """Construct the configured recorder under the finalized run directory."""
        if self.recorder is not None:
            raise RuntimeError("Evaluation video observer already started.")
        if self.config.type == "observations":
            self.recorder = ObservationVideoRecorder(
                self.env,
                save_dir=os.path.join(run_dir, "videos", "observations"),
                num_timesteps_to_record=self.config.num_timesteps_to_record,
                upload_to_wandb=self.config.upload_to_wandb,
                config=self.config.observations,
            )
        elif self.config.type == "viewport":
            self.recorder = ViewportVideoRecorder(
                self.env,
                save_dir=os.path.join(run_dir, "videos", "viewport"),
                num_timesteps_to_record=self.config.num_timesteps_to_record,
                upload_to_wandb=self.config.upload_to_wandb,
            )
        else:
            raise ValueError(f"Unsupported evaluation video type {self.config.type!r}")

    def before_evaluation(self, *, training_epoch: int) -> None:
        """Begin capturing at the evaluation reset boundary."""
        del training_epoch
        self._require_recorder().begin_recording()

    def after_env_step(self, progress: EvaluationProgress) -> None:
        """Capture the completed eval step before its borrowed buffers are reused."""
        del progress
        self._require_recorder().capture_step()

    def after_evaluation(
        self,
        *,
        training_epoch: int,
        result: EvaluationResult,
    ) -> None:
        """Encode and upload the completed evaluation recording."""
        del result
        self._require_recorder().end_recording(wandb_step=training_epoch - 1)

    def close(self) -> None:
        """Discard a segment an interrupted evaluation left open, stopping its encoder."""
        if self.recorder is not None:
            self.recorder.abort_recording()

    def _require_recorder(self) -> ObservationVideoRecorder | ViewportVideoRecorder:
        if self.recorder is None:
            raise RuntimeError("Evaluation video observer used before start().")
        return self.recorder


def make_evaluation_video_observer(
    env,
    exp: TrainingRunConfig,
) -> EvaluationVideoObserver | None:
    """Build the configured Dextrah evaluation video observer."""
    evaluation = exp.evaluation
    if not evaluation.video.enabled:
        return None
    return EvaluationVideoObserver(
        env,
        duration_steps=exp.evaluation_schedule.duration_steps,
        config=evaluation.video,
    )


def apply_evaluation_viewport_config(
    env_cfg,
    config: EvaluationViewportVideoConfig,
    *,
    num_envs: int,
) -> None:
    """Apply declared evaluation viewport overrides before env construction."""
    if not hasattr(env_cfg, "viewer"):
        raise ValueError("Viewport evaluation recording requires env_cfg.viewer.")
    viewer = env_cfg.viewer
    for name in (
        "resolution",
        "origin_type",
        "env_index",
        "eye",
        "lookat",
    ):
        value = getattr(config, name)
        if value is not None:
            setattr(viewer, name, value)
    if config.resolution is None:
        source = "the env's viewer.resolution (evaluation.video.viewport.resolution is unset)"
    else:
        source = "evaluation.video.viewport.resolution"
    width, height = viewer.resolution
    check_mp4_frame_size(width, height, source=source)
    if viewer.origin_type not in ("world", "env"):
        raise ValueError(
            "Evaluation viewport recording supports viewer.origin_type "
            f"'world' or 'env', got {viewer.origin_type!r}."
        )
    if viewer.origin_type == "env" and not 0 <= viewer.env_index < num_envs:
        raise ValueError(
            "evaluation.video.viewport.env_index="
            f"{viewer.env_index} is outside num_envs={num_envs}."
        )
    from dextrah.training.video.viewport_recorder import configure_viewport_capture

    configure_viewport_capture(env_cfg)
