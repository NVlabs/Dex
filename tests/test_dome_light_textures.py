"""A dome-light texture is resampled once per machine, into its cache, from the pinned bytes.

CPU: small synthetic EXRs stand in for the pinned HDRs.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from dextrah.assets import dome_light_textures
from dextrah.assets.dome_light_textures import cached_dome_light_texture, read_dome_light_texture

HEIGHT, WIDTH = 4, 8


def write_exr(path: Path, pixels: np.ndarray) -> None:
    """``pixels`` (H, W, C) float32 as an EXR at ``path``."""
    # OpenCV's EXR codec is off unless this is set before its first EXR read or write.
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    import cv2

    assert cv2.imwrite(str(path), pixels)


def read_exr(path: Path) -> np.ndarray:
    """The EXR at ``path`` as (H, W, C) float32."""
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    import cv2

    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED)


def hdr_pixels(channels: int, scale: float = 1.0) -> np.ndarray:
    """(HEIGHT, WIDTH, channels) float32 radiance, every value distinct, the brightest past
    what a half float holds (65504)."""
    count = HEIGHT * WIDTH * channels
    return (np.arange(count, dtype=np.float32) * scale * 1e5 / count).reshape(
        HEIGHT, WIDTH, channels
    )


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The cache's directory of dome-light textures, under a cache root of the test's own."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return tmp_path / "cache" / "dextrah" / "dome_light_textures"


def _source(tmp_path: Path, name: str, pixels: np.ndarray) -> str:
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    write_exr(path, pixels)
    return str(path)


@pytest.mark.parametrize("channels", [3, 4])
def test_a_texture_is_averaged_down_to_the_width(
    cache: Path, tmp_path: Path, channels: int
) -> None:
    pixels = hdr_pixels(channels)
    source = _source(tmp_path, "sky.exr", pixels)

    resampled = Path(cached_dome_light_texture(source, WIDTH // 2))

    assert resampled.parent == cache
    assert resampled.suffix == ".exr"
    # Each pixel is the mean of the 2 x 2 source pixels it covers: aspect, channels and
    # range kept, so the texture emits the light it did.
    blocks = pixels.reshape(HEIGHT // 2, 2, WIDTH // 2, 2, channels).mean(axis=(1, 3))
    assert blocks.max() > 65504.0
    np.testing.assert_allclose(read_exr(resampled), blocks, rtol=1e-6)
    # The pinned texture is untouched.
    np.testing.assert_array_equal(read_exr(Path(source)), pixels)


def test_a_texture_is_derived_once(
    cache: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _source(tmp_path, "sky.exr", hdr_pixels(3))
    first = cached_dome_light_texture(source, 4)

    def refuse(*args: object) -> None:
        raise AssertionError("a cached texture was derived again")

    monkeypatch.setattr(dome_light_textures, "_resample", refuse)
    assert cached_dome_light_texture(source, 4) == first
    # Nothing but the texture and its lock stays in the cache.
    assert sorted(path.name for path in cache.iterdir()) == [
        Path(first).name,
        Path(first).name + ".lock",
    ]


def test_the_cache_is_keyed_by_content_and_width(cache: Path, tmp_path: Path) -> None:
    source = _source(tmp_path, "sky.exr", hdr_pixels(3))
    same_bytes = _source(tmp_path, "copy/sky.exr", hdr_pixels(3))
    other_bytes = _source(tmp_path, "other/sky.exr", hdr_pixels(3, scale=0.5))

    at_4 = cached_dome_light_texture(source, 4)

    assert cached_dome_light_texture(same_bytes, 4) == at_4
    assert cached_dome_light_texture(other_bytes, 4) != at_4
    at_2 = cached_dome_light_texture(source, 2)
    assert at_2 != at_4
    assert read_exr(Path(at_2)).shape == (1, 2, 3)
    assert read_exr(Path(at_4)).shape == (2, 4, 3)


@pytest.mark.parametrize("width_px", [WIDTH, 2 * WIDTH])
def test_a_width_that_would_not_shrink_the_texture_is_refused(
    cache: Path, tmp_path: Path, width_px: int
) -> None:
    source = _source(tmp_path, "sky.exr", hdr_pixels(3))

    with pytest.raises(ValueError, match=f"is {WIDTH} px wide; a width of {width_px} px"):
        cached_dome_light_texture(source, width_px)
    assert [path.name for path in cache.iterdir() if not path.name.endswith(".lock")] == []


@pytest.mark.parametrize("channels", [3, 4])
def test_a_texture_reads_as_linear_rgb(tmp_path: Path, channels: int) -> None:
    pixels = hdr_pixels(channels)
    source = _source(tmp_path, "sky.exr", pixels)

    radiance = read_dome_light_texture(source)

    # OpenCV stores blue first, and an alpha last: red comes first and the alpha is dropped,
    # the range kept.
    np.testing.assert_array_equal(radiance, pixels[..., [2, 1, 0]])
    assert radiance.max() > 65504.0


def test_an_unreadable_texture_is_refused(cache: Path, tmp_path: Path) -> None:
    source = tmp_path / "sky.exr"
    source.write_bytes(b"not an EXR")

    with pytest.raises(ValueError, match="Cannot read the dome light texture .*sky.exr"):
        cached_dome_light_texture(str(source), 4)
    assert [path.name for path in cache.iterdir() if not path.name.endswith(".lock")] == []
