"""Shared evaluation segment lifecycle for observation and viewport videos."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Protocol

import numpy as np

from dextrah.training.video.recorder import (
    Mp4SegmentWriter,
    log_videos_to_wandb,
    resolve_video_fps,
)


class VideoEnvironment(Protocol):
    """Control clock used for evaluation videos."""

    step_dt: float


class SegmentVideoRecorder(ABC):
    """Stream bounded segments, cleaning up every encoder on capture or commit failure.

    Streams commit one by one: a failed commit raises after the earlier streams have
    replaced their latest videos, while the failed and later streams keep their previous ones.
    """

    def __init__(
        self,
        env: VideoEnvironment,
        *,
        save_dir: str,
        num_timesteps_to_record: int,
        upload_to_wandb: bool,
    ) -> None:
        if num_timesteps_to_record == 0 or num_timesteps_to_record < -1:
            raise ValueError(
                f"num_timesteps_to_record must be -1 or positive, got {num_timesteps_to_record}."
            )
        self.save_dir = save_dir
        self.latest_dir = os.path.join(save_dir, "latest")
        self.num_timesteps_to_record = num_timesteps_to_record
        self.upload_to_wandb = upload_to_wandb
        self.video_fps = resolve_video_fps(env, recorder_name=type(self).__name__)
        # Discover ffmpeg at recorder construction; disabled video never needs it.
        import imageio_ffmpeg

        self.ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        os.makedirs(self.latest_dir, exist_ok=True)
        self._segments: dict[str, Mp4SegmentWriter] = {}
        self._frames = 0

    def begin_recording(self) -> None:
        """Prepare the capture sources and open a new set of segment writers."""
        if self._segments:
            raise RuntimeError("A recording segment is already active.")
        try:
            files = self._prepare_recording()
            self._frames = 0
            for name, path in files.items():
                self._segments[name] = Mp4SegmentWriter(
                    path, fps=self.video_fps, ffmpeg_exe=self.ffmpeg_exe
                )
        except BaseException:
            self.abort_recording()
            raise

    def capture_step(self) -> None:
        """Write one frame per stream until the configured step limit is reached."""
        self._require_segment()
        if self.num_timesteps_to_record > 0 and self._frames >= self.num_timesteps_to_record:
            return
        try:
            frames = self._frames_for_step()
            for name, segment in self._segments.items():
                segment.write(frames[name])
            self._frames += 1
        except BaseException:
            self.abort_recording()
            raise

    def _finish_recording(self, *, wandb_step: int) -> dict[str, str]:
        """Commit all videos, release segment state, and optionally upload them."""
        self._require_segment()
        files = {name: segment.video_path for name, segment in self._segments.items()}
        try:
            for segment in self._segments.values():
                segment.commit()
        except BaseException:
            self.abort_recording()
            raise
        self._segments.clear()
        self._clear_recording()
        if self.upload_to_wandb:
            log_videos_to_wandb(files, step=wandb_step, recorder_name=type(self).__name__)
        return files

    def abort_recording(self) -> None:
        """Discard unfinished encodes and release content-specific segment state.

        Every encoder is stopped even when one fails to clean up with an ``OSError`` (killing
        ffmpeg or removing its partial file); any other error is a defect and propagates at once.
        Called from a failed capture or commit, a cleanup failure is raised in place of the
        original error, which stays attached as its ``__context__``.

        Raises:
            ExceptionGroup: One ``OSError`` per encoder whose cleanup failed.
        """
        segments = list(self._segments.values())
        self._segments.clear()
        self._clear_recording()
        failures = []
        for segment in segments:
            try:
                segment.abort()
            except OSError as error:
                failures.append(error)
        if failures:
            raise ExceptionGroup("Video encoder cleanup failed", failures)

    def _require_segment(self) -> None:
        if not self._segments:
            raise RuntimeError("No recording segment is active.")

    @abstractmethod
    def _prepare_recording(self) -> dict[str, str]:
        """Prepare live capture sources and return video labels mapped to paths."""

    @abstractmethod
    def _frames_for_step(self) -> dict[str, np.ndarray]:
        """Return this step's frames keyed by video label."""

    def _clear_recording(self) -> None:
        """Release any content-specific state retained across frames."""
