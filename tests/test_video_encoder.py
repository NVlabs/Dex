"""The segment encoder's file, process and decoded-video contracts."""

import ast
import os
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path
from subprocess import Popen
from typing import IO

import imageio_ffmpeg
import numpy as np
import pytest
from numpy.typing import NDArray

from dextrah.training.video.recorder import Mp4SegmentWriter


@pytest.fixture
def ffmpeg() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


@pytest.fixture
def frame() -> NDArray[np.uint8]:
    rgb = np.empty((32, 48, 3), dtype=np.uint8)
    rgb[...] = (220, 40, 10)
    return rgb


@pytest.fixture
def children(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[Popen[bytes]]]:
    """Observe real children through the process API, without reading writer internals."""
    started: list[Popen[bytes]] = []
    spawn = subprocess.Popen

    def record(command: list[str], *, stdin: int, stdout: int, stderr: IO[bytes]) -> Popen[bytes]:
        process = spawn(command, stdin=stdin, stdout=stdout, stderr=stderr)
        started.append(process)
        return process

    monkeypatch.setattr(subprocess, "Popen", record)
    yield started
    for process in started:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=10)


def assert_reaped(children: list[Popen[bytes]]) -> None:
    assert len(children) == 1
    # poll()/wait() here would hide a missing wait in the production cleanup.
    with pytest.raises(ChildProcessError):
        os.waitpid(children[0].pid, os.WNOHANG)


def test_commit_publishes_browser_video_with_rgb_order_and_exact_frames(
    tmp_path: Path, ffmpeg: str, frame: NDArray[np.uint8]
) -> None:
    path = tmp_path / "latest.mp4"
    previous = b"previous completed video"
    path.write_bytes(previous)
    writer = Mp4SegmentWriter(str(path), fps=12.5, ffmpeg_exe=ffmpeg)
    try:
        for index in range(5):
            # A strided RGB view exercises the same layout as an RGBA slice.
            rgba = np.zeros((32, 48, 4), dtype=np.uint8)
            rgba[..., :3] = frame
            writer.write(rgba[..., :3])
            assert writer.frame_count == index + 1
            assert path.read_bytes() == previous
        writer.commit()
        assert not Path(f"{path}.partial").exists()
        encoded = path.read_bytes()
        assert encoded != previous
        assert encoded.index(b"moov") < encoded.index(b"mdat")
        decoded = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-i",
                str(path),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ],
            capture_output=True,
            check=True,
            timeout=20,
        )
        description = decoded.stderr.decode()
        assert re.search(r"Video: h264.*yuv420p.*48x32.*12\.50 fps", description), description
        pixels = np.frombuffer(decoded.stdout, dtype=np.uint8).reshape(5, 32, 48, 3)
        np.testing.assert_allclose(pixels.mean(axis=(0, 1, 2)), [220, 40, 10], atol=5)
    finally:
        writer.abort()


@pytest.mark.parametrize("finish", ["commit", "abort"])
def test_terminal_writer_refuses_reuse_and_reaps_child(
    tmp_path: Path,
    ffmpeg: str,
    frame: NDArray[np.uint8],
    children: list[Popen[bytes]],
    finish: str,
) -> None:
    path = tmp_path / "latest.mp4"
    path.write_bytes(b"previous")
    writer = Mp4SegmentWriter(str(path), fps=30.0, ffmpeg_exe=ffmpeg)
    try:
        writer.write(frame)
        if finish == "commit":
            writer.commit()
        else:
            writer.abort()
            assert path.read_bytes() == b"previous"
        assert_reaped(children)
        saved = path.read_bytes()
        writer.abort()
        writer.abort()
        with pytest.raises(RuntimeError, match="committed or aborted"):
            writer.write(frame)
        with pytest.raises(RuntimeError, match="committed or aborted"):
            writer.commit()
        assert path.read_bytes() == saved
        assert not Path(f"{path}.partial").exists()
    finally:
        writer.abort()


def test_zero_frames_preserves_previous_and_allows_a_new_writer(
    tmp_path: Path, ffmpeg: str, frame: NDArray[np.uint8]
) -> None:
    path = tmp_path / "latest.mp4"
    path.write_bytes(b"previous")
    writer = Mp4SegmentWriter(str(path), fps=30.0, ffmpeg_exe=ffmpeg)
    with pytest.raises(RuntimeError, match="No frames"):
        writer.commit()
    writer.abort()
    assert path.read_bytes() == b"previous"
    assert not Path(f"{path}.partial").exists()
    replacement = Mp4SegmentWriter(str(path), fps=30.0, ffmpeg_exe=ffmpeg)
    try:
        replacement.write(frame)
        replacement.commit()
        assert path.read_bytes() != b"previous"
    finally:
        replacement.abort()


def test_encoder_failure_reports_stderr_preserves_previous_and_reaps(
    tmp_path: Path,
    ffmpeg: str,
    frame: NDArray[np.uint8],
    children: list[Popen[bytes]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "latest.mp4"
    path.write_bytes(b"previous")
    spawn = subprocess.Popen

    def unavailable_codec(
        command: list[str], *, stdin: int, stdout: int, stderr: IO[bytes]
    ) -> Popen[bytes]:
        command = command.copy()
        command[command.index("libx264")] = "no_such_encoder_for_test"
        return spawn(command, stdin=stdin, stdout=stdout, stderr=stderr)

    monkeypatch.setattr(subprocess, "Popen", unavailable_codec)
    writer = Mp4SegmentWriter(str(path), fps=30.0, ffmpeg_exe=ffmpeg)
    try:
        with pytest.raises(RuntimeError, match="no_such_encoder_for_test"):
            writer.write(frame)
            writer.commit()
        assert_reaped(children)
        assert path.read_bytes() == b"previous"
        assert not Path(f"{path}.partial").exists()
    finally:
        writer.abort()


def test_failed_replace_removes_partial_after_reaping(
    tmp_path: Path,
    ffmpeg: str,
    frame: NDArray[np.uint8],
    children: list[Popen[bytes]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "latest.mp4"
    path.write_bytes(b"previous")

    def refuse(source: str, destination: str) -> None:
        assert Path(source).stat().st_size > 0
        raise PermissionError("replace refused")

    monkeypatch.setattr(os, "replace", refuse)
    writer = Mp4SegmentWriter(str(path), fps=30.0, ffmpeg_exe=ffmpeg)
    try:
        writer.write(frame)
        with pytest.raises(PermissionError, match="replace refused"):
            writer.commit()
        assert_reaped(children)
        assert path.read_bytes() == b"previous"
        assert not Path(f"{path}.partial").exists()
    finally:
        writer.abort()


@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((3, 8, 3), "uint8"),
        ((4, 7, 3), "uint8"),
        ((4, 8), "uint8"),
        ((4, 8, 4), "uint8"),
        ((4, 8, 3), "float32"),
    ],
)
def test_invalid_frame_is_refused_before_starting_encoder(
    tmp_path: Path,
    ffmpeg: str,
    children: list[Popen[bytes]],
    shape: tuple[int, ...],
    dtype: str,
) -> None:
    writer = Mp4SegmentWriter(str(tmp_path / "video.mp4"), fps=30.0, ffmpeg_exe=ffmpeg)
    try:
        with pytest.raises(ValueError):
            writer.write(np.zeros(shape, dtype=dtype))
        assert children == []
    finally:
        writer.abort()


def test_changed_shape_can_be_aborted_without_losing_previous(
    tmp_path: Path,
    ffmpeg: str,
    frame: NDArray[np.uint8],
    children: list[Popen[bytes]],
) -> None:
    path = tmp_path / "latest.mp4"
    path.write_bytes(b"previous")
    writer = Mp4SegmentWriter(str(path), fps=30.0, ffmpeg_exe=ffmpeg)
    try:
        writer.write(frame)
        with pytest.raises(ValueError, match="shape changed"):
            writer.write(np.zeros((16, 24, 3), dtype=np.uint8))
    finally:
        writer.abort()
    assert_reaped(children)
    assert path.read_bytes() == b"previous"
    assert not Path(f"{path}.partial").exists()


def test_video_package_has_one_encoder_path() -> None:
    root = Path(__file__).resolve().parents[1] / "src/dextrah/training/video"
    encoders = []
    for path in root.glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = ast.unparse(node.func).rsplit(".", 1)[-1]
                assert name not in {"VideoWriter", "VideoWriter_fourcc", "write_frames"}, path
                if name == "Popen":
                    encoders.append(path.name)
    assert encoders == ["recorder.py"]
