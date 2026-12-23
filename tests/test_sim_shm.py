"""Unit tests for SimRobotSharedMemory and SimCameraSharedMemory.

Verifies:
- SHM file creation and cleanup
- Binary layout matches robot-control's structs
- Read/write of all field types
- Sequence counter / seqlock behavior
"""

import ctypes
import mmap
import os
import platform
import struct
import unittest
from typing import cast
from unittest.mock import patch

import numpy as np


def _unique_shm_name():
    """Generate a unique SHM name for test isolation."""
    import random

    return f"test_sim_shm_{os.getpid()}_{random.randint(0, 99999)}"


class TestSimRobotSharedMemory(unittest.TestCase):
    """Test SimRobotSharedMemory standalone."""

    def _make_shm(self, name=None, nj=7, robot_type=5, **kwargs):
        from dextrah.deployment.sim_shm import SimRobotSharedMemory

        name = name or _unique_shm_name()
        shm = SimRobotSharedMemory(name, num_joints=nj, robot_type=robot_type, **kwargs)
        self.addCleanup(shm.close)
        return shm

    def test_creates_shm_file(self):
        """SHM file is created at /dev/shm/shm_{name}."""
        name = _unique_shm_name()
        self._make_shm(name=name)
        self.assertTrue(os.path.exists(f"/dev/shm/shm_{name}"))

    def test_cleanup_unlinks_file(self):
        """close() removes the SHM file."""
        name = _unique_shm_name()
        from dextrah.deployment.sim_shm import SimRobotSharedMemory

        shm = SimRobotSharedMemory(name, num_joints=7, robot_type=5)
        self.assertTrue(os.path.exists(f"/dev/shm/shm_{name}"))
        shm.close()
        self.assertFalse(os.path.exists(f"/dev/shm/shm_{name}"))

    def test_shm_file_size(self):
        """SHM file has the expected size."""
        from dextrah.deployment.sim_shm import _SHM_SIZE

        name = _unique_shm_name()
        self._make_shm(name=name)
        size = os.path.getsize(f"/dev/shm/shm_{name}")
        self.assertEqual(size, _SHM_SIZE)

    def test_header_fields(self):
        """num_joints and robot_type are readable from raw buffer."""
        from dextrah.deployment.sim_shm import (
            _NUM_JOINTS_OFF,
            _ROBOT_NAME_OFF,
            _ROBOT_TYPE_OFF,
        )

        name = _unique_shm_name()
        self._make_shm(name=name, nj=23, robot_type=5)

        # Read header directly from file to verify layout
        with open(f"/dev/shm/shm_{name}", "rb") as f:
            data = f.read()

        nj = struct.unpack_from("<i", data, _NUM_JOINTS_OFF)[0]
        rtype = struct.unpack_from("<i", data, _ROBOT_TYPE_OFF)[0]
        rname = data[_ROBOT_NAME_OFF : _ROBOT_NAME_OFF + 64].split(b"\x00", 1)[0].decode()

        self.assertEqual(nj, 23)
        self.assertEqual(rtype, 5)
        self.assertEqual(rname, name)

    def test_client_serves_the_header(self):
        """ShmClient reads the header's joint count and robot type for the bridges' units check."""
        from dextrah.deployment.sim_shm import ShmClient

        name = _unique_shm_name()
        self._make_shm(name=name, nj=8, robot_type=10)
        client = ShmClient(name, 8)
        self.addCleanup(client.close)
        self.assertEqual((client.num_joints, client.robot_type), (8, 10))

    def test_robot_types_name_indexed_robots(self):
        """Every RobotType row keys a robot of the robots index, by its profile name."""
        from dextrah.deployment.sim_shm import _ROBOT_TYPE_BY_PROFILE
        from dextrah.robots import ROBOT_CELLS

        self.assertLessEqual(set(_ROBOT_TYPE_BY_PROFILE), set(ROBOT_CELLS))

    def test_robot_type_follows_the_profile(self):
        """The header names the robot, so it comes from the profile.

        Both sim call sites used to hardcode ROBOT_KUKA_ALLEGRO, which told
        anything attaching to a Rizon region it was reading a Kuka.
        """
        from dextrah.deployment.sim_shm import _ROBOT_TYPE_OFF, robot_type_for_profile

        self.assertEqual(robot_type_for_profile("kuka_allegro"), 5)  # ROBOT_KUKA_ALLEGRO
        self.assertEqual(robot_type_for_profile("rizon4s_sharpa"), 6)  # ROBOT_FLEXIV_SHARPA

        # An unmapped robot must not inherit some other robot's identity.
        with self.assertRaisesRegex(ValueError, "no RobotType mapping"):
            robot_type_for_profile("unknown_robot")

        name = _unique_shm_name()
        self._make_shm(name=name, nj=29, robot_type=robot_type_for_profile("rizon4s_sharpa"))
        with open(f"/dev/shm/shm_{name}", "rb") as f:
            data = f.read()
        self.assertEqual(struct.unpack_from("<i", data, _ROBOT_TYPE_OFF)[0], 6)

    def test_droid_fr3_robot_type(self):
        """The Droid's region says it is the Franka with the Robotiq gripper."""
        from dextrah.deployment.sim_shm import robot_type_for_profile

        self.assertEqual(robot_type_for_profile("droid_fr3"), 10)  # ROBOT_FRANKA_ROBOTIQ

    def test_write_read_feedback(self):
        """Write encoder feedback, read back from buffer."""
        shm = self._make_shm(nj=3)
        pos = np.array([1.0, 2.0, 3.0])
        vel = np.array([0.1, 0.2, 0.3])
        shm.write_feedback(pos, vel)

        # Read back from raw offsets
        from dextrah.deployment.sim_shm import _POS_OFF, _VEL_OFF

        pos_read = np.ndarray(3, dtype=np.float64, buffer=shm._buf, offset=_POS_OFF)
        vel_read = np.ndarray(3, dtype=np.float64, buffer=shm._buf, offset=_VEL_OFF)
        np.testing.assert_array_equal(pos_read, pos)
        np.testing.assert_array_equal(vel_read, vel)

    def test_episodic_publish_writes_the_admittance_views(self):
        """write_all_episodic lands admittance pos/vel at their own layout offsets, apart from the
        encoders, so a swapped or shifted view fails."""
        shm = self._make_shm(nj=3, episodic=True)
        pos = np.array([1.0, 2.0, 3.0])
        vel = np.array([0.1, 0.2, 0.3])
        adm_pos = np.array([0.5, 1.5, 2.5])
        adm_vel = np.array([0.01, 0.02, 0.03])
        shm.write_all_episodic(
            pos, vel, adm_pos, adm_vel, reset_seq=0, done_mask=0, reset_wall_ns=0
        )

        from dextrah.deployment.sim_shm import (
            _ADMITTANCE_POS_OFF,
            _ADMITTANCE_VEL_OFF,
            _POS_OFF,
            _VEL_OFF,
        )

        for offset, expected in (
            (_POS_OFF, pos),
            (_VEL_OFF, vel),
            (_ADMITTANCE_POS_OFF, adm_pos),
            (_ADMITTANCE_VEL_OFF, adm_vel),
        ):
            read = np.ndarray(3, dtype=np.float64, buffer=shm._buf, offset=offset)
            np.testing.assert_array_equal(read, expected)

    def test_cpp_seq_bump(self):
        """bump_cpp_seq increments the counter."""
        shm = self._make_shm(nj=3)
        self.assertEqual(shm.cpp_seq, 0)
        shm.bump_cpp_seq()
        self.assertEqual(shm.cpp_seq, 1)
        shm.bump_cpp_seq()
        self.assertEqual(shm.cpp_seq, 2)

    def test_py_seq_counter(self):
        """py_seq starts at 0 and is readable."""
        shm = self._make_shm(nj=3)
        self.assertEqual(shm.py_seq, 0)

    def test_joint_names(self):
        """Joint names written at creation are readable."""
        names = ["joint_a", "joint_b", "joint_c"]
        shm = self._make_shm(nj=3, joint_names=names)

        from dextrah.deployment.sim_shm import _JOINT_NAMES_OFF, MAX_NAME_LEN

        for i, expected_name in enumerate(names):
            off = _JOINT_NAMES_OFF + i * MAX_NAME_LEN
            raw = shm._buf[off : off + MAX_NAME_LEN]
            name = raw.split(b"\x00", 1)[0].decode()
            self.assertEqual(name, expected_name)

    def test_num_joints_property(self):
        shm = self._make_shm(nj=23)
        self.assertEqual(shm.num_joints, 23)


class TestSimCameraSharedMemory(unittest.TestCase):
    """Test SimCameraSharedMemory standalone."""

    def _make_cam(self, name=None, w=160, h=120, **kwargs):
        from dextrah.deployment.sim_shm import SimCameraSharedMemory

        name = name or _unique_shm_name()
        cam = SimCameraSharedMemory(name, color_width=w, color_height=h, **kwargs)
        self.addCleanup(cam.close)
        return cam

    def test_creates_shm_file(self):
        """SHM file is created at /dev/shm/shm_{name}."""
        name = _unique_shm_name()
        self._make_cam(name=name)
        self.assertTrue(os.path.exists(f"/dev/shm/shm_{name}"))

    def test_cleanup_unlinks_file(self):
        """close() removes the SHM file."""
        from dextrah.deployment.sim_shm import SimCameraSharedMemory

        name = _unique_shm_name()
        cam = SimCameraSharedMemory(name, color_width=4, color_height=3)
        self.assertTrue(os.path.exists(f"/dev/shm/shm_{name}"))
        cam.close()
        self.assertFalse(os.path.exists(f"/dev/shm/shm_{name}"))

    def test_shm_file_size(self):
        """SHM file has expected size: header + color_data."""
        from dextrah.deployment.sim_shm import _CAM_HEADER_SIZE

        name = _unique_shm_name()
        w, h = 8, 6
        self._make_cam(name=name, w=w, h=h)
        expected = _CAM_HEADER_SIZE + w * h * 3  # RGB8
        self.assertEqual(os.path.getsize(f"/dev/shm/shm_{name}"), expected)

    def test_header_names_the_frame_size(self):
        from dextrah.deployment.sim_shm import camera_region_frame_hw

        name = _unique_shm_name()
        self._make_cam(name=name, w=8, h=6)
        self.assertEqual(camera_region_frame_hw(name), (6, 8))

    def test_frame_size_read_refuses_a_short_region(self):
        from dextrah.deployment.sim_shm import camera_region_frame_hw

        name = _unique_shm_name()
        with open(f"/dev/shm/shm_{name}", "wb") as region:
            region.write(bytes(100))
        self.addCleanup(os.unlink, f"/dev/shm/shm_{name}")
        with self.assertRaisesRegex(ValueError, "shorter than the 336-byte"):
            camera_region_frame_hw(name)

    def test_client_returns_each_frame_once(self):
        from dextrah.deployment.sim_shm import CameraShmClient

        name = _unique_shm_name()
        cam = self._make_cam(name=name, w=4, h=3)
        client = CameraShmClient(name, 3, 4)
        self.addCleanup(client.close)
        self.assertIsNone(client.read())
        cam.write_color_frame(np.full((3, 4, 3), 7, np.uint8), 100)
        number, stamp, frame = client.read()
        self.assertEqual((number, stamp, int(frame[0, 0, 0])), (1, 100, 7))
        self.assertIsNone(client.read())
        cam.write_color_frame(np.full((3, 4, 3), 9, np.uint8), 200)
        number, stamp, frame = client.read()
        self.assertEqual((number, stamp, int(frame[0, 0, 0])), (2, 200, 9))

    def test_shm_file_size_with_depth(self):
        """SHM file includes depth data when enabled."""
        from dextrah.deployment.sim_shm import _CAM_HEADER_SIZE

        name = _unique_shm_name()
        w, h = 8, 6
        self._make_cam(
            name=name,
            w=w,
            h=h,
            depth_enabled=True,
            depth_width=w,
            depth_height=h,
        )
        expected = _CAM_HEADER_SIZE + w * h * 3 + w * h * 2
        self.assertEqual(os.path.getsize(f"/dev/shm/shm_{name}"), expected)

    def test_header_fields(self):
        """Header fields are readable from raw buffer."""
        from dextrah.deployment.sim_shm import (
            _CAM_CAMERA_NAME_OFF,
            _CAM_COLOR_ENABLED_OFF,
            _CAM_COLOR_HEIGHT_OFF,
            _CAM_COLOR_WIDTH_OFF,
        )

        name = _unique_shm_name()
        self._make_cam(name=name, w=160, h=120)

        with open(f"/dev/shm/shm_{name}", "rb") as f:
            data = f.read()

        cam_name = data[_CAM_CAMERA_NAME_OFF : _CAM_CAMERA_NAME_OFF + 64]
        cam_name = cam_name.split(b"\x00", 1)[0].decode()
        self.assertEqual(cam_name, name)

        color_enabled = struct.unpack_from("<i", data, _CAM_COLOR_ENABLED_OFF)[0]
        self.assertEqual(color_enabled, 1)

        cw = struct.unpack_from("<i", data, _CAM_COLOR_WIDTH_OFF)[0]
        ch = struct.unpack_from("<i", data, _CAM_COLOR_HEIGHT_OFF)[0]
        self.assertEqual(cw, 160)
        self.assertEqual(ch, 120)

    def test_write_frames_and_seqlock(self):
        """write_frames writes data and advances seqlock correctly."""
        from dextrah.deployment.sim_shm import (
            _CAM_FRAME_NUMBER_OFF,
            _CAM_SEQ_OFF,
        )

        w, h = 4, 3
        cam = self._make_cam(w=w, h=h)

        # Before any writes, seq=0, frame_number=0
        seq = struct.unpack_from("<Q", cam._buf, _CAM_SEQ_OFF)[0]
        self.assertEqual(seq, 0)

        # Write a frame
        frame = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
        cam.write_frames(frame)

        # After write: seq=2 (even, safe to read), frame_number=1
        seq = struct.unpack_from("<Q", cam._buf, _CAM_SEQ_OFF)[0]
        self.assertEqual(seq, 2)
        fn = struct.unpack_from("<Q", cam._buf, _CAM_FRAME_NUMBER_OFF)[0]
        self.assertEqual(fn, 1)

        # Write again: seq=4, frame_number=2
        cam.write_frames(frame)
        seq = struct.unpack_from("<Q", cam._buf, _CAM_SEQ_OFF)[0]
        self.assertEqual(seq, 4)
        self.assertEqual(cam.frame_count, 2)

    def test_write_read_color_roundtrip(self):
        """Written color data is readable from raw buffer."""
        w, h = 4, 3
        cam = self._make_cam(w=w, h=h)

        frame = np.arange(h * w * 3, dtype=np.uint8).reshape(h, w, 3)
        cam.write_frames(frame)

        # Read back raw bytes
        off = cam._color_data_off
        raw = bytes(cam._buf[off : off + cam._color_data_size])
        readback = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
        np.testing.assert_array_equal(readback, frame)

    def test_stamped_color_frame_keeps_the_cycle_stamp(self) -> None:
        from dextrah.deployment.sim_shm import _CAM_SEQ_OFF, _CAM_TIMESTAMP_OFF

        cameras = [self._make_cam(w=4, h=3), self._make_cam(w=4, h=3)]
        frame = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
        with patch(
            "dextrah.deployment.sim_shm.time.clock_gettime_ns",
            side_effect=AssertionError("clock read"),
        ):
            for camera in cameras:
                camera.write_color_frame(frame, 123456789)
        for camera in cameras:
            with open(f"/dev/shm/shm_{camera.name}", "rb") as source:
                payload = source.read()
            self.assertEqual(struct.unpack_from("<Q", payload, _CAM_TIMESTAMP_OFF)[0], 123456789)
            self.assertEqual(struct.unpack_from("<Q", payload, _CAM_SEQ_OFF)[0], 2)
            self.assertEqual(camera.frame_count, 1)

    def test_unstamped_writer_reads_clock_after_pixel_conversion(self) -> None:
        events = []

        class CopyProbe:
            def __array__(
                self, dtype: np.dtype | None = None, copy: bool | None = None
            ) -> np.ndarray:
                events.append("copy")
                return np.zeros((3, 4, 3), dtype=np.uint8)

        def clock(clock_id: int) -> int:
            events.append("clock")
            return 123456789

        camera = self._make_cam(w=4, h=3)
        with patch("dextrah.deployment.sim_shm.time.clock_gettime_ns", side_effect=clock):
            camera.write_frames(CopyProbe())
        self.assertEqual(events, ["copy", "clock"])
        self.assertEqual(camera.frame_count, 1)

    def test_wrong_frame_size_raises(self):
        """write_frames raises on wrong frame dimensions."""
        cam = self._make_cam(w=4, h=3)
        wrong_frame = np.zeros((10, 10, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            cam.write_frames(wrong_frame)

    def test_write_color_tensor(self):
        """write_color_tensor accepts BHWC uint8 tensors (raw camera format)."""
        import torch

        w, h = 4, 3
        cam = self._make_cam(w=w, h=h)

        # (1, H, W, 3) uint8 — same layout as CameraNode's raw output and
        # the C++ Realsense ZMQ wire format.
        t = torch.randint(0, 256, (1, h, w, 3), dtype=torch.uint8)
        cam.write_color_tensor(t)

        off = cam._color_data_off
        raw = bytes(cam._buf[off : off + cam._color_data_size])
        readback = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
        np.testing.assert_array_equal(readback, t[0].numpy())


class TestStreamSharedMemory(unittest.TestCase):
    """A stream region: one array with its stamp, one writer, attached by the other side."""

    def _pair(self, shape=(1, 2), dtype=np.float32):
        from dextrah.deployment.sim_shm import StreamSharedMemory

        name = _unique_shm_name()
        owner = StreamSharedMemory(name, shape, np.dtype(dtype), create=True)
        self.addCleanup(owner.close)
        other = StreamSharedMemory(name, shape, np.dtype(dtype), create=False)
        self.addCleanup(other.close)
        return owner, other

    def test_reads_nothing_before_the_first_write(self):
        owner, other = self._pair()
        self.assertIsNone(owner.read())
        self.assertIsNone(other.read())

    def test_either_side_reads_the_newest_write_with_its_stamp_and_count(self):
        owner, other = self._pair(shape=(1,), dtype=np.int64)
        owner.write(np.array([5], dtype=np.int64), 111)
        owner.write(np.array([9], dtype=np.int64), 222)
        number, stamp_ns, value = other.read()
        self.assertEqual((number, stamp_ns), (2, 222))
        np.testing.assert_array_equal(value, [9])
        self.assertEqual(value.dtype, np.int64)

        # the attaching side writes too: the robot's command beside its joint targets
        other.write(np.array([4], dtype=np.int64), 333)
        number, stamp_ns, value = owner.read()
        self.assertEqual((number, stamp_ns, value.tolist()), (3, 333, [4]))

    def test_a_read_value_is_a_copy(self):
        owner, other = self._pair()
        owner.write(np.array([[1.0, 2.0]], dtype=np.float32), 1)
        _, _, value = other.read()
        owner.write(np.array([[3.0, 4.0]], dtype=np.float32), 2)
        np.testing.assert_array_equal(value, [[1.0, 2.0]])

    def test_write_refuses_another_shape_or_dtype(self):
        owner, _ = self._pair()
        for value in (np.zeros((2,), np.float32), np.zeros((1, 2), np.float64)):
            with self.assertRaisesRegex(ValueError, "holds a float32 value of shape"):
                owner.write(value, 1)

    def test_attach_refuses_a_region_of_another_size(self):
        from dextrah.deployment.sim_shm import StreamSharedMemory

        owner, _ = self._pair()
        with self.assertRaisesRegex(ValueError, "bytes"):
            StreamSharedMemory(owner.name, (1, 3), np.dtype(np.float32), create=False)

    def test_attach_refuses_a_missing_region(self):
        from dextrah.deployment.sim_shm import StreamSharedMemory

        with self.assertRaises(FileNotFoundError):
            StreamSharedMemory(_unique_shm_name(), (1,), np.dtype(np.int64), create=False)

    def test_only_the_creating_side_unlinks(self):
        from dextrah.deployment.sim_shm import StreamSharedMemory

        name = _unique_shm_name()
        owner = StreamSharedMemory(name, (1,), np.dtype(np.int64), create=True)
        other = StreamSharedMemory(name, (1,), np.dtype(np.int64), create=False)
        other.close()
        self.assertTrue(os.path.exists(f"/dev/shm/shm_{name}"))
        owner.close()
        self.assertFalse(os.path.exists(f"/dev/shm/shm_{name}"))

    def test_read_refuses_a_writer_stopped_inside_a_write(self):
        from dextrah.deployment import sim_shm

        owner, other = self._pair()
        struct.pack_into("<Q", owner._buf, 0, 1)  # an odd seq: a write in progress
        with patch.object(sim_shm, "_CAM_READ_RETRY_BUDGET_S", 0.01):
            with self.assertRaisesRegex(RuntimeError, "held the seqlock"):
                other.read()


class TestShmClientReadState(unittest.TestCase):
    """read_state: encoder state + write sequence in ONE locked read.

    Unlike read_encoder_state (seq sampled after the mutex is released),
    the returned seq must label exactly the state that was read.
    """

    def setUp(self):
        from dextrah.deployment.sim_shm import ShmClient, SimRobotSharedMemory

        self._name = _unique_shm_name()
        self._shm = SimRobotSharedMemory(self._name, 7, robot_type=5)
        self._client = ShmClient(self._name, 7)

    def tearDown(self):
        self._client.close()
        self._shm.close()

    def test_state_and_seq_from_one_locked_read(self):
        pos = np.linspace(0.0, 2.2, 7)
        vel = np.linspace(-1.0, 1.0, 7)
        self._shm.write_feedback(pos, vel)
        self._shm.bump_cpp_seq()

        q, qd, seq = self._client.read_state()

        np.testing.assert_allclose(q, pos)
        np.testing.assert_allclose(qd, vel)
        self.assertEqual(seq, 1)

    def test_seq_tracks_writes_and_new_data_flag(self):
        pos = np.zeros(7)
        self._shm.write_feedback(pos, pos)
        self._shm.bump_cpp_seq()
        _, _, seq1 = self._client.read_state()
        self.assertFalse(self._client.has_new_data())

        self._shm.write_feedback(pos, pos)
        self._shm.bump_cpp_seq()
        self.assertTrue(self._client.has_new_data())
        _, _, seq2 = self._client.read_state()

        self.assertEqual(seq2, seq1 + 1)
        self.assertFalse(self._client.has_new_data())

    def test_header_names_the_joint_count(self):
        from dextrah.deployment.sim_shm import robot_region_num_joints

        self.assertEqual(robot_region_num_joints(self._name), 7)

    def test_header_read_refuses_a_region_of_no_known_size(self):
        from dextrah.deployment.sim_shm import robot_region_num_joints

        name = _unique_shm_name()
        path = f"/dev/shm/shm_{name}"
        with open(path, "wb") as f:
            f.write(bytes(10))
        self.addCleanup(os.unlink, path)
        with self.assertRaisesRegex(ValueError, f"{path} is 10 bytes, which matches NONE"):
            robot_region_num_joints(name)


class TestEpisodicBlock(unittest.TestCase):
    """Sim-only appended block: reset event + command provenance.

    The block sits past the frozen C++ layout; the C++ driver maps only the
    base size and never sees it. A client on a base-size region must refuse
    episodic reads rather than serve zeros.
    """

    def setUp(self):
        from dextrah.deployment.sim_shm import ShmClient, SimRobotSharedMemory

        self._name = _unique_shm_name()
        self._shm = SimRobotSharedMemory(self._name, 7, robot_type=5, episodic=True)
        self._client = ShmClient(self._name, 7)

    def tearDown(self):
        self._client.close()
        self._shm.close()

    def test_reset_event_rides_the_atomic_publish(self):
        pos = np.linspace(0.0, 1.0, 7)
        vel = np.zeros(7)
        self._shm.write_all_episodic(
            pos, vel, pos, vel, reset_seq=3, done_mask=1, reset_wall_ns=123456789
        )

        q, qd, seq, reset_seq, done_mask, wall_ns = self._client.read_state_episodic()

        np.testing.assert_allclose(q, pos)
        self.assertEqual(seq, 1)
        self.assertEqual(reset_seq, 3)
        self.assertEqual(done_mask, 1)
        self.assertEqual(wall_ns, 123456789)

    def test_batched_feedback_counts_physical_steps(self) -> None:
        total = 0
        for steps in (2, 4, 8):
            self._shm.write_all_episodic(
                np.zeros(7),
                np.zeros(7),
                np.zeros(7),
                np.zeros(7),
                reset_seq=0,
                done_mask=0,
                reset_wall_ns=0,
                physics_steps=steps,
            )
            total += steps
            self.assertEqual(self._client.read_state_episodic()[2], total)
        for invalid in (0, -1, True, 1.5):
            with self.assertRaisesRegex(ValueError, "physics_steps"):
                self._shm.write_all_episodic(
                    np.zeros(7),
                    np.zeros(7),
                    np.zeros(7),
                    np.zeros(7),
                    reset_seq=0,
                    done_mask=0,
                    reset_wall_ns=0,
                    physics_steps=cast(int, invalid),
                )

    def test_cmd_reset_seq_provenance_roundtrip(self):
        self._client.write_cmd_position(np.zeros(7), np.zeros(7), cmd_reset_seq=5)
        self.assertEqual(self._shm.read_cmd_reset_seq(), 5)

    def test_cmd_read_seq_and_reset_provenance_share_the_command_write(self):
        from dextrah.deployment import sim_shm

        pos, vel = np.arange(7, dtype=np.float64), np.full(7, 0.5)
        unlocked = []
        unlock = sim_shm._mutex_unlock

        def observe_unlock(mutex):
            unlocked.append(
                (
                    self._shm.read_cmd_reset_seq(),
                    self._shm.read_cmd_read_seq(),
                    self._shm.read_py_cmd_seq(),
                )
            )
            unlock(mutex)

        with patch.object(sim_shm, "_mutex_lock", wraps=sim_shm._mutex_lock) as lock:
            with patch.object(sim_shm, "_mutex_unlock", side_effect=observe_unlock):
                self._client.write_cmd_position(pos, vel, cmd_reset_seq=5, cmd_read_seq=42)
        self.assertEqual(lock.call_count, 1)
        self.assertEqual(unlocked, [(5, 42, 1)])
        actual_pos, actual_vel, has_vel = self._shm.read_cmd_position()
        np.testing.assert_array_equal(actual_pos, pos)
        np.testing.assert_array_equal(actual_vel, vel)
        self.assertTrue(has_vel)
        self.assertEqual(self._shm.read_cmd_read_seq(), 42)

        # The optional echo can also be written without reset provenance.
        self._client.write_cmd_position(pos, cmd_read_seq=0)
        self.assertEqual(self._shm.read_cmd_read_seq(), 0)
        self.assertEqual(self._shm.read_cmd_reset_seq(), 5)

    def test_episodic_region_size_includes_the_read_sequence(self):
        from dextrah.deployment import sim_shm

        size = os.path.getsize(f"/dev/shm/shm_{self._name}")
        self.assertEqual(size, sim_shm._SHM_SIZE + 40)
        self.assertEqual(sim_shm._ACCEPTED_LAYOUTS[size], "episodic")
        self.assertEqual(sim_shm._CMD_READ_SEQ_OFF, sim_shm._SHM_SIZE + 32)

    def test_base_region_refuses_read_sequence_by_name(self):
        from dextrah.deployment.sim_shm import ShmClient, SimRobotSharedMemory

        name = _unique_shm_name()
        base = SimRobotSharedMemory(name, 7, robot_type=5)
        client = ShmClient(name, 7)
        try:
            with self.assertRaisesRegex(RuntimeError, "cmd_read_seq.*no episodic block"):
                client.write_cmd_position(np.zeros(7), cmd_read_seq=1)
            self.assertEqual(base.read_py_cmd_seq(), 0)
            with self.assertRaisesRegex(RuntimeError, "read_cmd_read_seq.*no episodic block"):
                base.read_cmd_read_seq()
        finally:
            client.close()
            base.close()

    def test_base_region_refuses_episodic_reads(self):
        from dextrah.deployment.sim_shm import ShmClient, SimRobotSharedMemory

        name = _unique_shm_name()
        base = SimRobotSharedMemory(name, 7, robot_type=5)
        client = ShmClient(name, 7)
        try:
            with self.assertRaisesRegex(RuntimeError, "episodic"):
                client.read_state_episodic()
            with self.assertRaisesRegex(RuntimeError, "episodic"):
                client.write_cmd_position(np.zeros(7), np.zeros(7), cmd_reset_seq=1)
        finally:
            client.close()
            base.close()


class TestAbiGuards(unittest.TestCase):
    """A region in another robot-control layout must fail LOUD, never read
    garbage: a region whose size matches none of the MAX_JOINTS layouts
    refuses to attach (a '>=' size sniff would take the 64-joint layout's
    Sharpa composite for an 80-joint region and read garbage silently)."""

    def test_layout_closed_form_matches_offset_chain(self):
        from dextrah.deployment import sim_shm

        self.assertEqual(
            sim_shm._layout_sizes(sim_shm.MAX_JOINTS),
            (sim_shm._SHM_SIZE, sim_shm._SHM_SIZE_EPISODIC, sim_shm._SHM_SIZE_SHARPA),
        )

    def test_foreign_abi_region_refuses_to_attach(self):
        from dextrah.deployment.sim_shm import ShmClient, _layout_sizes

        name = _unique_shm_name()
        path = f"/dev/shm/shm_{name}"
        # a plain region in the older 64-joint layout
        foreign = 64
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o666)
        try:
            os.ftruncate(fd, _layout_sizes(foreign)[0])
            os.close(fd)
            with self.assertRaisesRegex(ValueError, "another robot-control layout") as ctx:
                ShmClient(name, 7)
            self.assertIn("sharpa", str(ctx.exception))
            self.assertIn(f"episodic={_layout_sizes(foreign)[1]}", str(ctx.exception))
            self.assertIn(f"sharpa={_layout_sizes(foreign)[2]}", str(ctx.exception))
            self.assertIn(f"delete {path} and restart the sim worker", str(ctx.exception))
        finally:
            os.unlink(path)

    def test_foreign_abi_composite_refuses_to_attach(self):
        from dextrah.deployment.sim_shm import ShmClient, _layout_sizes

        name = _unique_shm_name()
        path = f"/dev/shm/shm_{name}"
        # a Sharpa composite region in the older 64-joint layout
        foreign = 64
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o666)
        try:
            os.ftruncate(fd, _layout_sizes(foreign)[2])
            os.close(fd)
            with self.assertRaisesRegex(ValueError, "another robot-control layout"):
                ShmClient(name, 7)
        finally:
            os.unlink(path)

    def test_sharpa_composite_region_attaches_and_maps_base_only(self):
        from dextrah.deployment.sim_shm import (
            _MUTEX_OFF,
            _NUM_JOINTS_OFF,
            _SHM_SIZE,
            _SHM_SIZE_SHARPA,
            ShmClient,
            _init_process_shared_mutex,
        )

        name = _unique_shm_name()
        path = f"/dev/shm/shm_{name}"
        # RobotSharedMemory + TactileSharedMemory, as flexiv_sharpa creates
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o666)
        os.ftruncate(fd, _SHM_SIZE_SHARPA)
        buf = mmap.mmap(fd, _SHM_SIZE_SHARPA, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        os.close(fd)
        try:
            buf[:] = b"\x00" * _SHM_SIZE_SHARPA
            _init_process_shared_mutex(buf, _MUTEX_OFF)
            struct.pack_into("<i", buf, _NUM_JOINTS_OFF, 7)
            client = ShmClient(name, 7)
            try:
                self.assertFalse(client._has_episodic_block)
                self.assertEqual(len(client._buf), _SHM_SIZE)
                q, qd, seq = client.read_state()
                np.testing.assert_array_equal(q, np.zeros(7))
                np.testing.assert_array_equal(qd, np.zeros(7))
                self.assertEqual(seq, 0)
                with self.assertRaisesRegex(RuntimeError, "episodic"):
                    client.read_state_episodic()
            finally:
                client.close()
        finally:
            buf.close()
            os.unlink(path)


# sizeof(pthread_mutex_t) in glibc, per machine: the transcription's own table,
# independent of sim_shm's.
_DRIVER_MUTEX_SIZE = {"x86_64": 40, "aarch64": 48}


def _robot_shared_memory(mutex_size: int) -> type[ctypes.Structure]:
    """robot-control's RobotSharedMemory, transcribed from shared_memory.hpp
    (MAX_JOINTS = 80, MAX_NAME_LEN = 32) around a ``mutex_size``-byte
    pthread_mutex_t. Native alignment places each field where the C++ compiler
    does, independently of sim_shm's offset arithmetic."""

    class RobotSharedMemory(ctypes.Structure):
        _fields_ = [
            ("shm_mutex", ctypes.c_ubyte * mutex_size),
            ("num_joints", ctypes.c_int32),
            ("robot_type", ctypes.c_int32),
            ("robot_name", ctypes.c_char * 64),
            ("cpp_seq", ctypes.c_uint64),
            ("py_seq", ctypes.c_uint64),
            ("cpp_write_time_ns", ctypes.c_uint64),
            ("py_write_time_ns", ctypes.c_uint64),
            ("cpp_read_py_time_ns", ctypes.c_uint64),
            ("joint_names", (ctypes.c_char * 32) * 80),
            ("position", ctypes.c_double * 80),
            ("velocity", ctypes.c_double * 80),
            ("torque", ctypes.c_double * 80),
            ("input_tau", ctypes.c_double * 80),
            ("mass_matrix", ctypes.c_double * (80 * 80)),
            ("force_vector", ctypes.c_double * 80),
            ("admittance_scaling", ctypes.c_double),
            ("nominal_rate", ctypes.c_double),
            ("desired_rate", ctypes.c_double),
            ("admittance_pos", ctypes.c_double * 80),
            ("admittance_vel", ctypes.c_double * 80),
            ("py_cmd_position", ctypes.c_double * 80),
            ("py_cmd_velocity", ctypes.c_double * 80),
            ("py_cmd_has_velocity", ctypes.c_int32),
            ("_py_cmd_pad", ctypes.c_int32),
            ("py_cmd_seq", ctypes.c_uint64),
            ("py_cmd_time_ns", ctypes.c_uint64),
            ("py_cmd_rate_hz", ctypes.c_double),
        ]

    return RobotSharedMemory


@unittest.skipUnless(
    platform.machine() in _DRIVER_MUTEX_SIZE, "no transcribed pthread_mutex_t size for this machine"
)
class TestRobotRegionTranscription(unittest.TestCase):
    """The sim region and ShmClient against the driver's RobotSharedMemory, written and
    read through the transcription above rather than sim_shm's offsets."""

    def setUp(self):
        from dextrah.deployment.sim_shm import ShmClient, SimRobotSharedMemory

        layout = _robot_shared_memory(_DRIVER_MUTEX_SIZE[platform.machine()])
        self._name = _unique_shm_name()
        # Cleanups run last in, first out, and each runs even when an earlier
        # one raises (a failing test's traceback can keep views of the map
        # alive), so the writer always unlinks the region last.
        self._shm = SimRobotSharedMemory(self._name, 7, robot_type=5)
        self.addCleanup(self._shm.close)
        self._client = ShmClient(self._name, 7)
        self.addCleanup(self._client.close)
        fd = os.open(f"/dev/shm/shm_{self._name}", os.O_RDWR)
        self._map = mmap.mmap(fd, ctypes.sizeof(layout))
        os.close(fd)
        self.addCleanup(self._map.close)
        self._driver = layout.from_buffer(self._map)
        self.addCleanup(delattr, self, "_driver")

    def test_sim_region_is_the_driver_struct(self):
        path = f"/dev/shm/shm_{self._name}"
        self.assertEqual(os.path.getsize(path), ctypes.sizeof(self._driver))
        self.assertEqual((self._driver.num_joints, self._driver.robot_type), (7, 5))

    def test_client_reads_what_the_driver_writes(self):
        pos, vel = np.linspace(0.0, 1.2, 7), np.linspace(-0.3, 0.3, 7)
        np.ctypeslib.as_array(self._driver.position)[:7] = pos
        np.ctypeslib.as_array(self._driver.velocity)[:7] = vel
        np.ctypeslib.as_array(self._driver.admittance_pos)[:7] = pos + 1.0
        np.ctypeslib.as_array(self._driver.admittance_vel)[:7] = vel + 1.0
        self._driver.cpp_seq = 3

        q, qd, seq = self._client.read_state()
        adm_pos, adm_vel = self._client.read_admittance_state()

        np.testing.assert_array_equal(q, pos)
        np.testing.assert_array_equal(qd, vel)
        self.assertEqual(seq, 3)
        np.testing.assert_array_equal(adm_pos, pos + 1.0)
        np.testing.assert_array_equal(adm_vel, vel + 1.0)

    def test_driver_reads_what_the_client_writes(self):
        pos, vel = np.linspace(0.0, 1.2, 7), np.linspace(-0.3, 0.3, 7)
        mass = np.arange(49.0).reshape(7, 7)
        force, tau = np.linspace(1.0, 2.0, 7), np.linspace(-2.0, -1.0, 7)

        self._client.write_cmd_position(pos, vel, rate_hz=60.0)
        self._client.write_joint_targets(pos + 1.0, vel + 1.0)
        self._client.write_system(mass, force, tau)

        np.testing.assert_array_equal(np.ctypeslib.as_array(self._driver.py_cmd_position)[:7], pos)
        np.testing.assert_array_equal(np.ctypeslib.as_array(self._driver.py_cmd_velocity)[:7], vel)
        self.assertEqual(self._driver.py_cmd_has_velocity, 1)
        self.assertEqual(self._driver.py_cmd_seq, 1)
        self.assertEqual(self._driver.py_cmd_rate_hz, 60.0)
        adm_pos = np.ctypeslib.as_array(self._driver.admittance_pos)[:7]
        np.testing.assert_array_equal(adm_pos, pos + 1.0)
        adm_vel = np.ctypeslib.as_array(self._driver.admittance_vel)[:7]
        np.testing.assert_array_equal(adm_vel, vel + 1.0)
        driver_mass = np.ctypeslib.as_array(self._driver.mass_matrix).reshape(80, 80)
        np.testing.assert_array_equal(driver_mass[:7, :7], mass)
        np.testing.assert_array_equal(np.ctypeslib.as_array(self._driver.force_vector)[:7], force)
        np.testing.assert_array_equal(np.ctypeslib.as_array(self._driver.input_tau)[:7], tau)
        self.assertEqual(self._driver.py_seq, 2)

    def test_joint_count_outside_max_joints_is_refused_by_name(self):
        """A reader that takes the count from the header (the ROS2 state bridge) still
        refuses an unpublished or corrupt one."""
        from dextrah.deployment.sim_shm import ShmClient, robot_region_num_joints

        for count in (0, -1, 81):
            with self.subTest(count=count):
                self._driver.num_joints = count
                with self.assertRaisesRegex(
                    ValueError, rf"reports {count} joints, outside 1\.\.80"
                ):
                    ShmClient(self._name, robot_region_num_joints(self._name))


class TestTactileLayout(unittest.TestCase):
    """The TactileSharedMemory mirror must match the compiled C++ struct
    (shared_memory.hpp) byte for byte: the feeder reads the driver's block
    through these offsets."""

    @unittest.skipUnless(
        platform.machine() == "x86_64", "reference offsets were compiled on x86_64"
    )
    def test_tactile_struct_matches_compiled_cpp_layout(self):
        from dextrah.deployment import sim_shm

        self.assertEqual(sim_shm._TACTILE_SIZE, 288_216)
        self.assertEqual(sim_shm._TACTILE_FINGER_NAMES_OFF, 40)
        self.assertEqual(sim_shm._TACTILE_DEFORM_OFF, 200)
        self.assertEqual(sim_shm._TACTILE_SEQ_OFF, 288_200)
        self.assertEqual(sim_shm._TACTILE_WRITE_TIME_OFF, 288_208)
        self.assertEqual(sim_shm._layout_sizes(80), (59_728, 59_768, 347_944))
        # absolute offsets in a MAX_JOINTS=80 composite region
        base = 59_728
        self.assertEqual(base + sim_shm._TACTILE_FINGER_NAMES_OFF, 59_768)
        self.assertEqual(base + sim_shm._TACTILE_DEFORM_OFF, 59_928)
        self.assertEqual(base + sim_shm._TACTILE_SEQ_OFF, 347_928)
        self.assertEqual(base + sim_shm._TACTILE_WRITE_TIME_OFF, 347_936)

    def test_tactile_struct_arithmetic_is_arch_independent(self):
        from dextrah.deployment import sim_shm

        self.assertEqual(sim_shm.TACTILE_MAP_DIM, 240)
        self.assertEqual(sim_shm.NUM_FINGERS, 5)
        self.assertEqual(
            sim_shm._TACTILE_SIZE,
            sim_shm._PTHREAD_MUTEX_SIZE
            + sim_shm.NUM_FINGERS * sim_shm.MAX_NAME_LEN
            + sim_shm.NUM_FINGERS * sim_shm.TACTILE_MAP_SIZE
            + 16,
        )
        self.assertEqual(sim_shm._TACTILE_SEQ_OFF % 8, 0)
        self.assertEqual(sim_shm._TACTILE_OFF, sim_shm._SHM_SIZE)
        self.assertEqual(sim_shm._TACTILE_OFF % 8, 0)


if __name__ == "__main__":
    unittest.main()
