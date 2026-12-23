"""Exercise both camera SHM ends against the real driver's independent ABI."""

import ctypes
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest

from dextrah.deployment.sim_shm import (
    CameraShmClient,
    SimCameraSharedMemory,
    camera_region_frame_hw,
)


# Transcribed from robot-control d8bdd486 camera_shared_memory.hpp. Native
# alignment includes the padding before the uint64 seqlock, like the C++ ABI.
class CameraIntrinsics(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_int32),
        ("height", ctypes.c_int32),
        ("fx", ctypes.c_float),
        ("fy", ctypes.c_float),
        ("ppx", ctypes.c_float),
        ("ppy", ctypes.c_float),
        ("distortion_model", ctypes.c_int32),
        ("coeffs", ctypes.c_float * 5),
    ]


class CameraHeader(ctypes.Structure):
    _fields_ = [
        ("camera_name", ctypes.c_char * 64),
        ("serial_number", ctypes.c_char * 32),
        ("color_enabled", ctypes.c_int32),
        ("depth_enabled", ctypes.c_int32),
        ("align_depth", ctypes.c_int32),
        ("color_width", ctypes.c_int32),
        ("color_height", ctypes.c_int32),
        ("color_fps", ctypes.c_int32),
        ("depth_width", ctypes.c_int32),
        ("depth_height", ctypes.c_int32),
        ("depth_fps", ctypes.c_int32),
        ("color_intrinsics", CameraIntrinsics),
        ("depth_intrinsics", CameraIntrinsics),
        ("depth_scale", ctypes.c_float),
        ("depth_to_color_rotation", ctypes.c_float * 9),
        ("depth_to_color_translation", ctypes.c_float * 3),
        ("seq", ctypes.c_uint64),
        ("frame_timestamp_ns", ctypes.c_uint64),
        ("frame_number", ctypes.c_uint64),
        ("color_data_offset", ctypes.c_uint64),
        ("color_data_size", ctypes.c_uint64),
        ("depth_data_offset", ctypes.c_uint64),
        ("depth_data_size", ctypes.c_uint64),
    ]


@pytest.fixture
def region_path() -> Iterator[Path]:
    path = Path(f"/dev/shm/shm_test_camera_{uuid4().hex}")
    yield path
    path.unlink(missing_ok=True)


def region_name(path: Path) -> str:
    return path.name.removeprefix("shm_")


@pytest.fixture
def header() -> CameraHeader:
    return CameraHeader(
        camera_name=b"driver_camera",
        serial_number=b"independent_fixture",
        color_enabled=1,
        color_width=4,
        color_height=2,
        color_fps=30,
        color_data_offset=ctypes.sizeof(CameraHeader),
        color_data_size=24,
    )


@pytest.fixture
def pixels() -> np.ndarray:
    return np.arange(24, dtype=np.uint8).reshape(2, 4, 3)


def publish(path: Path, header: CameraHeader, pixels: np.ndarray) -> None:
    """Publish through the independent structure with C++ uint64 wrap semantics."""
    header.seq += 1
    path.write_bytes(bytes(header) + pixels.tobytes())
    header.frame_number += 1
    header.frame_timestamp_ns += 1_000_000
    header.seq += 1
    with path.open("r+b") as stream:
        stream.write(bytes(header))


def test_reads_driver_layout_and_reuses_owned_buffer(
    region_path: Path, header: CameraHeader, pixels: np.ndarray
) -> None:
    publish(region_path, header, pixels)
    assert camera_region_frame_hw(region_name(region_path)) == (2, 4)
    with closing(CameraShmClient(region_name(region_path), 2, 4)) as client:
        sample = client.read()
        assert sample is not None
        number, stamp_ns, frame = sample
        assert (number, stamp_ns) == (1, 1_000_000)
        assert frame.dtype == np.uint8
        np.testing.assert_array_equal(frame, pixels)
        # A changed payload without a new number must not copy into the buffer.
        with region_path.open("r+b") as stream:
            stream.seek(ctypes.sizeof(CameraHeader))
            stream.write((pixels + 50).tobytes())
        assert client.read() is None
        np.testing.assert_array_equal(frame, pixels)
        publish(region_path, header, pixels + 100)
        sample = client.read()
        assert sample is not None
        assert sample[:2] == (2, 2_000_000)
        assert sample[2] is frame
        np.testing.assert_array_equal(frame, pixels + 100)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("color_enabled", 0, "color_enabled is 0, expected 1"),
        ("color_enabled", 2, "color_enabled is 2, expected 1"),
        ("color_height", 3, "color frame is 3x4"),
        ("color_width", 5, "color frame is 2x5"),
        ("color_data_offset", 344, "color_data_offset is 344, expected 336"),
        ("color_data_size", 23, "color_data_size is 23, expected 24"),
    ],
)
def test_header_mismatch_names_region_and_field(
    region_path: Path,
    header: CameraHeader,
    pixels: np.ndarray,
    field: str,
    value: int,
    message: str,
) -> None:
    setattr(header, field, value)
    publish(region_path, header, pixels)
    with pytest.raises(ValueError, match=message) as error:
        CameraShmClient(region_name(region_path), 2, 4)
    assert str(region_path) in str(error.value)


@pytest.mark.parametrize("size", [0, 335])
def test_short_region(region_path: Path, size: int) -> None:
    region_path.write_bytes(bytes(size))
    with pytest.raises(ValueError, match="shorter than.*336"):
        CameraShmClient(region_name(region_path), 2, 4)


def test_unpublished_header(region_path: Path) -> None:
    region_path.write_bytes(bytes(CameraHeader()))
    with pytest.raises(ValueError, match="unpublished") as error:
        CameraShmClient(region_name(region_path), 2, 4)
    assert str(region_path) in str(error.value)


def test_color_block_past_region(
    region_path: Path, header: CameraHeader, pixels: np.ndarray
) -> None:
    region_path.write_bytes(bytes(header) + pixels.tobytes()[:-1])
    with pytest.raises(ValueError, match="color block ends at byte 360.*359-byte"):
        CameraShmClient(region_name(region_path), 2, 4)


@pytest.mark.parametrize(("height", "width"), [(0, 4), (2, 0), (-2, -4)])
def test_nonpositive_dimensions_fail_by_name(
    region_path: Path, header: CameraHeader, height: int, width: int
) -> None:
    header.color_height = height
    header.color_width = width
    header.color_data_size = height * width * 3
    region_path.write_bytes(bytes(header) + bytes(header.color_data_size))
    with pytest.raises(ValueError, match="positive") as error:
        with closing(CameraShmClient(region_name(region_path), height, width)):
            pass
    assert str(region_path) in str(error.value)


def test_missing_region(region_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        CameraShmClient(region_name(region_path), 2, 4)


@pytest.mark.parametrize(("number", "seq"), [(0, 0), (1, 1)])
def test_unpublished_frame_or_busy_writer_returns_none(
    region_path: Path, header: CameraHeader, pixels: np.ndarray, number: int, seq: int
) -> None:
    header.frame_number = number
    header.seq = seq
    region_path.write_bytes(bytes(header) + pixels.tobytes())
    with closing(CameraShmClient(region_name(region_path), 2, 4)) as client:
        assert client.read() is None


def test_reader_refuses_live_resolution_change(
    region_path: Path, header: CameraHeader, pixels: np.ndarray
) -> None:
    publish(region_path, header, pixels)
    with closing(CameraShmClient(region_name(region_path), 2, 4)) as client:
        assert client.read() is not None
        header.color_width = 2
        header.color_height = 1
        header.color_data_size = 6
        publish(region_path, header, pixels[:1, :2])
        with pytest.raises(ValueError, match="changed from 4x2 to 2x1"):
            client.read()


def test_reader_accepts_wrapped_sequence_and_frame_number(
    region_path: Path, header: CameraHeader, pixels: np.ndarray
) -> None:
    header.seq = (1 << 64) - 4
    header.frame_number = (1 << 64) - 2
    publish(region_path, header, pixels)
    with closing(CameraShmClient(region_name(region_path), 2, 4)) as client:
        sample = client.read()
        assert sample is not None and sample[0] == (1 << 64) - 1
        publish(region_path, header, pixels + 1)
        assert header.seq == 0 and header.frame_number == 0
        sample = client.read()
        assert sample is not None and sample[:2] == (0, 2_000_000)
        np.testing.assert_array_equal(sample[2], pixels + 1)


def test_changed_sequence_during_copy_never_returns_mixed_frame(
    region_path: Path,
    header: CameraHeader,
    pixels: np.ndarray,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    publish(region_path, header, pixels)
    copyto = np.copyto

    def copy_then_publish(dst: np.ndarray, src: np.ndarray) -> None:
        copyto(dst, src)
        # Force a new generation between the copy and the closing seq read.
        publish(region_path, header, pixels + 1)

    with closing(CameraShmClient(region_name(region_path), 2, 4)) as client:
        with monkeypatch.context() as patch:
            patch.setattr(np, "copyto", copy_then_publish)
            assert client.read() is None
        sample = client.read()
        assert sample is not None
        assert sample[:2] == (header.frame_number, header.frame_timestamp_ns)
        np.testing.assert_array_equal(sample[2], pixels + 1)


@pytest.mark.parametrize("wrap_sequence", [False, True])
def test_sim_writer_matches_driver_structure(
    region_path: Path, pixels: np.ndarray, wrap_sequence: bool
) -> None:
    with closing(SimCameraSharedMemory(region_name(region_path), 4, 2)) as writer:
        header = CameraHeader.from_buffer_copy(region_path.read_bytes())
        assert header.camera_name.decode() == region_name(region_path)
        assert (header.color_enabled, header.color_height, header.color_width) == (1, 2, 4)
        assert header.color_data_offset == ctypes.sizeof(CameraHeader)
        assert header.color_data_size == pixels.nbytes
        if wrap_sequence:
            header.seq = (1 << 64) - 2
            with region_path.open("r+b") as stream:
                stream.write(bytes(header))
        with closing(CameraShmClient(writer.name, 2, 4)) as client:
            writer.write_color_frame(pixels, 123_456_789)
            raw = region_path.read_bytes()
            header = CameraHeader.from_buffer_copy(raw)
            assert header.seq == (0 if wrap_sequence else 2)
            assert (header.frame_number, header.frame_timestamp_ns) == (1, 123_456_789)
            assert raw[header.color_data_offset :] == pixels.tobytes()
            sample = client.read()
            assert sample is not None and sample[:2] == (1, 123_456_789)
            np.testing.assert_array_equal(sample[2], pixels)
