"""The streaming H.264 MP4 encoder, frame-rate and wandb upload helpers of the video recorders."""

from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass
from numbers import Real
from typing import IO

import numpy as np

try:
    import wandb

    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False


def check_mp4_frame_size(width: int, height: int, *, source: str) -> None:
    """Refuse a frame size the H.264 yuv420p encoder cannot take, naming where it came from."""
    # yuv420p, the chroma layout browsers decode, subsamples by two in each axis.
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise ValueError(
            f"H.264 yuv420p needs positive, even frame dimensions; {source} is {width}x{height}."
        )


@dataclass
class _Encode:
    """The ffmpeg process of an open segment and the frame size it was started with."""

    process: subprocess.Popen[bytes]
    stdin: IO[bytes]
    stderr: IO[bytes]
    frame_shape: tuple[int, ...]


class Mp4SegmentWriter:
    """Stream RGB frames into one H.264 MP4 through a single ffmpeg process.

    Frames go to ``<video_path>.partial`` while the segment is open; ``commit`` replaces
    ``video_path`` only after ffmpeg finishes cleanly, so a failed or aborted segment leaves
    no partial file and keeps the previous video. There is no fallback encoder: an ffmpeg
    failure raises after cleanup. A writer holds one segment: after ``commit`` or ``abort``
    it refuses further frames.
    """

    def __init__(self, video_path: str, *, fps: float, ffmpeg_exe: str) -> None:
        self.video_path = video_path
        self.partial_path = f"{video_path}.partial"
        self.fps = fps
        self.ffmpeg_exe = ffmpeg_exe
        # None before the first frame and after the segment ends.
        self._encode: _Encode | None = None
        self._frame_count = 0
        self._closed = False

    @property
    def frame_count(self) -> int:
        """Number of frames written to the open segment."""
        return self._frame_count

    def write(self, rgb: np.ndarray) -> None:
        """Append one ``(H, W, 3)`` uint8 RGB frame; the first frame fixes the size."""
        self._require_open()
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError(
                f"MP4 frames must be HWC uint8 RGB, got shape={rgb.shape}, dtype={rgb.dtype}."
            )
        encode = self._encode
        if encode is None:
            encode = self._encode = self._start(rgb.shape)
        elif rgb.shape != encode.frame_shape:
            raise ValueError(
                f"MP4 frame shape changed within a segment: {encode.frame_shape} -> {rgb.shape}."
            )
        try:
            encode.stdin.write(np.ascontiguousarray(rgb).tobytes())
        except BrokenPipeError as exc:
            self._closed = True
            raise RuntimeError(f"ffmpeg exited while encoding:\n{self._finish(encode)}") from exc
        self._frame_count += 1

    def commit(self) -> None:
        """Finish the encode and move it to ``video_path``; on failure, clean up and raise."""
        self._require_open()
        self._closed = True
        encode = self._encode
        if encode is None:
            raise RuntimeError(f"No frames were written to {self.video_path}.")
        try:
            encode.stdin.close()
        except BrokenPipeError:
            pass  # ffmpeg already exited; its exit status below reports why.
        if encode.process.wait() != 0:
            details = self._finish(encode)
            raise RuntimeError(f"ffmpeg failed to encode {self.video_path}:\n{details}")
        encode.stderr.close()
        self._encode = None
        try:
            os.replace(self.partial_path, self.video_path)
        except OSError:
            os.remove(self.partial_path)
            raise

    def abort(self) -> None:
        """Stop ffmpeg and remove the partial file; safe to call more than once."""
        self._closed = True
        if self._encode is not None:
            self._finish(self._encode)
        if os.path.exists(self.partial_path):
            os.remove(self.partial_path)

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError(
                f"The segment for {self.video_path} is already committed or aborted."
            )

    def _start(self, shape: tuple[int, ...]) -> _Encode:
        height, width = shape[:2]
        check_mp4_frame_size(width, height, source="the first frame")
        command = [
            self.ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-nostats",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(self.fps),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            "-f",
            "mp4",
            self.partial_path,
        ]
        # stderr goes to a file: an undrained pipe would block ffmpeg on a long segment.
        stderr = tempfile.TemporaryFile()
        try:
            process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr
            )
        except BaseException:
            stderr.close()
            raise
        assert process.stdin is not None  # stdin=PIPE always opens it.
        return _Encode(process, process.stdin, stderr, tuple(shape))

    def _finish(self, encode: _Encode) -> str:
        """End the open segment: clear ``_encode``, stop ffmpeg, remove the partial file.

        Returns:
            ffmpeg's stderr.
        """
        self._encode = None
        if encode.process.poll() is None:
            encode.process.kill()
        encode.process.wait()
        if not encode.stdin.closed:
            try:
                encode.stdin.close()
            except BrokenPipeError:
                pass  # The killed ffmpeg cannot take the buffered tail; it is discarded.
        encode.stderr.seek(0)
        details = encode.stderr.read().decode(errors="replace")
        encode.stderr.close()
        if os.path.exists(self.partial_path):
            os.remove(self.partial_path)
        return details


def resolve_video_fps(env, *, recorder_name: str) -> float:
    """Return the cadence at which viewport frames arrive."""
    step_dt = env.step_dt
    if isinstance(step_dt, bool) or not isinstance(step_dt, Real):
        raise TypeError(
            f"{recorder_name} requires env.step_dt to be a real number, got {step_dt!r}."
        )
    step_dt = float(step_dt)
    if not np.isfinite(step_dt) or step_dt <= 0.0:
        raise ValueError(
            f"{recorder_name} requires env.step_dt to be finite and positive, got {step_dt!r}."
        )
    return 1.0 / step_dt


def log_videos_to_wandb(
    video_files: dict[str, str],
    *,
    step: int,
    recorder_name: str,
) -> None:
    """Upload labeled videos under the shared ``Video/`` W&B namespace."""
    if not _WANDB_AVAILABLE or wandb.run is None:
        return
    try:
        wandb.log(
            {
                f"Video/{label}": wandb.Video(path, format="mp4")
                for label, path in video_files.items()
            },
            step=step,
        )
        print(f"[{recorder_name}] wandb logged {sorted(video_files)} (step={step})")
    except Exception as exc:
        print(f"[{recorder_name}] wandb log failed: {exc}")
