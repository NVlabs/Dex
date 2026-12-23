"""Dome-light HDR textures resampled to a smaller width, kept in a local cache.

A dome light holds its own copy of its texture on the GPU, so the texture's pixel count is
what a dome light per env costs in memory. The pinned textures are never edited and no
resampled copy is published: each machine derives its own once, from the pinned bytes.
OpenCV reads and writes the EXRs; Isaac Sim installs it.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np


def _read(source: Path) -> np.ndarray:
    """The EXR's pixels as stored: float32, blue first, shape (rows, columns, 3 or 4).

    Raises:
        ValueError: ``source`` is unreadable.
    """
    # OpenCV's EXR codec is off unless this is set before its first EXR read or write.
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    import cv2

    pixels = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
    if pixels is None:
        raise ValueError(f"Cannot read the dome light texture {source}")
    return pixels


def read_dome_light_texture(texture_exr: str) -> np.ndarray:
    """The texture's linear RGB radiance, shape (rows, columns, 3).

    Raises:
        ValueError: ``texture_exr`` is unreadable.
    """
    return np.ascontiguousarray(_read(Path(texture_exr))[..., 2::-1])


def _resample(source: Path, width_px: int, target: Path) -> None:
    """Write ``source`` averaged down to ``width_px`` wide, its aspect kept, at ``target``.

    The average is over each target pixel's area of linear radiance, so the light the
    texture emits is unchanged; channels and float32 range are kept.

    Raises:
        ValueError: ``source`` is unreadable, or no wider than ``width_px``.
        OSError: ``target`` could not be written.
    """
    import cv2

    pixels = _read(source)
    height, width = pixels.shape[:2]
    if width_px >= width:
        raise ValueError(
            f"The dome light texture {source} is {width} px wide; a width of {width_px} px "
            "would not shrink it."
        )
    size = (width_px, round(height * width_px / width))
    if not cv2.imwrite(str(target), cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)):
        raise OSError(f"Cannot write the resampled dome light texture {target}")


def cached_dome_light_texture(source_exr: str, width_px: int) -> str:
    """The path of ``source_exr`` resampled to ``width_px`` wide, prepared once per machine
    and content, safely across local ranks.

    Raises:
        ValueError: ``source_exr`` is unreadable, or no wider than ``width_px``.
    """
    source = Path(source_exr)
    # The resampling code is part of the key: a change to it derives anew.
    key = [hashlib.sha256(path.read_bytes()).hexdigest() for path in (Path(__file__), source)]
    digest = hashlib.sha256(json.dumps([*key, width_px]).encode()).hexdigest()
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    root = root / "dextrah/dome_light_textures"
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{source.stem}-{digest}.exr"
    with (root / f"{target.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.is_file():
            with tempfile.TemporaryDirectory(prefix="resample-", dir=root) as temporary:
                # Write beside the cache; promote only the complete file.
                resampled = Path(temporary) / target.name
                _resample(source, width_px, resampled)
                resampled.rename(target)
    return str(target)
