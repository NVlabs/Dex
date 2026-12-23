"""POSIX shared memory in robot-control's binary layouts, written and read here.

On the real robot, robot-control's C++ drivers create the SHM regions
(include/robot_control/shared_memory.hpp, camera_shared_memory.hpp). The
sim plant creates the same regions from Python, so the deployment host
attaches to either through the clients below and needs no robot-control
code: swapping the sim plant for the real robot is a configuration choice
(the real-robot plant is not part of this release: ``deployment/launch.py``
``KNOWN_PLANTS``).
The offsets below are dextrah's one statement of those layouts.

Classes:
    SimRobotSharedMemory  — matches shared_memory.hpp (joint state)
    SimCameraSharedMemory — matches camera_shared_memory.hpp (one camera per region)
    ShmClient             — attaches to an existing robot region: plain,
                            sim-episodic, or the Sharpa composite (base +
                            TactileSharedMemory); maps only the base block
    CameraShmClient       — attaches to an existing camera region and reads
                            its RGB8 frames

Layout constants:
    _*_OFF, _SHM_SIZE          — RobotSharedMemory (shared_memory.hpp)
    _TACTILE_*_OFF, _TACTILE_SIZE — TactileSharedMemory, the Sharpa driver's
                                  appended block (sized so ShmClient accepts the composite)

Usage:
    # Robot SHM (sim or the C++ driver creates, ShmClient reads):
    shm = SimRobotSharedMemory("ka_sim", num_joints=23, robot_type=5)

    # Camera SHM (sim or a camera driver creates, CameraShmClient reads):
    cam = SimCameraSharedMemory("cam_left", color_width=160, color_height=120)
    cam.write_frames(rgb_np)  # (H, W, 3) uint8
"""

import ctypes
import ctypes.util
import mmap
import os
import platform
import struct
import time

import numpy as np

# robot-control's shared_memory.hpp MAX_JOINTS, the one robot layout dextrah
# implements. Every offset below derives from it; ShmClient refuses a region
# of any other size.
MAX_JOINTS = 80
MAX_NAME_LEN = 32

# sizeof(pthread_mutex_t): x86_64 = 40, aarch64 = 48
_PTHREAD_MUTEX_SIZE = 48 if platform.machine() in ("aarch64", "arm64") else 40

# Linux pthread constants
_PTHREAD_PROCESS_SHARED = 1
_PTHREAD_PRIO_INHERIT = 1
_PTHREAD_MUTEX_ROBUST = 1
_EOWNERDEAD = 130

# Load libpthread
_libpthread = ctypes.CDLL(ctypes.util.find_library("pthread") or "libpthread.so.0", use_errno=True)

# Struct offsets (computed from C++ struct layout, x86_64)
_MUTEX_OFF = 0
_HEADER_OFF = _PTHREAD_MUTEX_SIZE
_NUM_JOINTS_OFF = _HEADER_OFF
_ROBOT_TYPE_OFF = _HEADER_OFF + 4
_ROBOT_NAME_OFF = _HEADER_OFF + 8

_SYNC_OFF = _HEADER_OFF + 72  # 4 + 4 + 64 = 72

# RobotType values from robot-control's include/robot_control/shared_memory.hpp.
# The header field identifies which robot the region describes, so it has to
# follow the profile rather than the process that happens to write it.
_ROBOT_TYPE_BY_PROFILE = {
    "droid_fr3": 10,  # ROBOT_FRANKA_ROBOTIQ
    "kuka_allegro": 5,  # ROBOT_KUKA_ALLEGRO
    "rizon4s_sharpa": 6,  # ROBOT_FLEXIV_SHARPA
}


def robot_type_for_profile(profile_name: str) -> int:
    """Return robot-control's RobotType value for a robot profile.

    Args:
        profile_name: RobotProfileCfg.name, e.g. "kuka_allegro".

    Returns:
        The RobotType enum value to advertise in the SHM header.

    Raises:
        ValueError: If the profile has no mapping. Guessing here would label
            the region as some other robot, which is what anything attaching
            to it reads to decide how to interpret the joints.
    """
    if profile_name not in _ROBOT_TYPE_BY_PROFILE:
        raise ValueError(
            f"no RobotType mapping for robot profile {profile_name!r}; add one "
            f"from robot-control's shared_memory.hpp enum. Known: "
            f"{sorted(_ROBOT_TYPE_BY_PROFILE)}"
        )
    return _ROBOT_TYPE_BY_PROFILE[profile_name]


_CPP_SEQ_OFF = _SYNC_OFF
_PY_SEQ_OFF = _SYNC_OFF + 8
_CPP_WRITE_TIME_OFF = _SYNC_OFF + 16
_PY_WRITE_TIME_OFF = _SYNC_OFF + 24
_CPP_READ_PY_TIME_OFF = _SYNC_OFF + 32

_JOINT_NAMES_OFF = _SYNC_OFF + 40  # 5 * 8 = 40
_FEEDBACK_OFF = _JOINT_NAMES_OFF + MAX_JOINTS * MAX_NAME_LEN

# From FEEDBACK_OFF, sequential:
_POS_OFF = _FEEDBACK_OFF
_VEL_OFF = _POS_OFF + MAX_JOINTS * 8
_TORQUE_OFF = _VEL_OFF + MAX_JOINTS * 8
_INPUT_TAU_OFF = _TORQUE_OFF + MAX_JOINTS * 8
_MASS_MATRIX_OFF = _INPUT_TAU_OFF + MAX_JOINTS * 8
_FORCE_VECTOR_OFF = _MASS_MATRIX_OFF + MAX_JOINTS * MAX_JOINTS * 8
_ADMITTANCE_SCALING_OFF = _FORCE_VECTOR_OFF + MAX_JOINTS * 8
_NOMINAL_RATE_OFF = _ADMITTANCE_SCALING_OFF + 8
_DESIRED_RATE_OFF = _NOMINAL_RATE_OFF + 8
_ADMITTANCE_POS_OFF = _DESIRED_RATE_OFF + 8
_ADMITTANCE_VEL_OFF = _ADMITTANCE_POS_OFF + MAX_JOINTS * 8

# Direct position command (Python → C++), matches shared_memory.hpp
_PY_CMD_POSITION_OFF = _ADMITTANCE_VEL_OFF + MAX_JOINTS * 8
_PY_CMD_VELOCITY_OFF = _PY_CMD_POSITION_OFF + MAX_JOINTS * 8
_PY_CMD_HAS_VELOCITY_OFF = _PY_CMD_VELOCITY_OFF + MAX_JOINTS * 8
# 4 bytes int32 + 4 bytes padding for alignment
_PY_CMD_SEQ_OFF = _PY_CMD_HAS_VELOCITY_OFF + 4 + 4
_PY_CMD_TIME_NS_OFF = _PY_CMD_SEQ_OFF + 8
_PY_CMD_RATE_HZ_OFF = _PY_CMD_TIME_NS_OFF + 8
_SHM_SIZE = _PY_CMD_RATE_HZ_OFF + 8

# ── Sim-only episodic block, appended past the frozen C++ layout ──
# The C++ driver maps exactly _SHM_SIZE and never sees these fields; sim
# regions created with episodic=True carry them, detected by region size.
_RESET_SEQ_OFF = _SHM_SIZE
_DONE_MASK_OFF = _RESET_SEQ_OFF + 8
_RESET_WALL_NS_OFF = _DONE_MASK_OFF + 8
_CMD_RESET_SEQ_OFF = _RESET_WALL_NS_OFF + 8
_CMD_READ_SEQ_OFF = _CMD_RESET_SEQ_OFF + 8
_SHM_SIZE_EPISODIC = _CMD_READ_SEQ_OFF + 8

# ── Sharpa tactile extension: TactileSharedMemory (shared_memory.hpp) ──
# SharpaDriver::getSharedMemorySize() = sizeof(RobotSharedMemory) + sizeof(this);
# the composite driver places it at sizeof(RobotSharedMemory) = _SHM_SIZE.
# Offsets below are relative to the extension start.
TACTILE_MAP_DIM = 240
TACTILE_MAP_SIZE = TACTILE_MAP_DIM * TACTILE_MAP_DIM
NUM_FINGERS = 5
_TACTILE_MUTEX_OFF = 0
_TACTILE_FINGER_NAMES_OFF = _TACTILE_MUTEX_OFF + _PTHREAD_MUTEX_SIZE
_TACTILE_DEFORM_OFF = _TACTILE_FINGER_NAMES_OFF + NUM_FINGERS * MAX_NAME_LEN
_TACTILE_SEQ_OFF = _TACTILE_DEFORM_OFF + NUM_FINGERS * TACTILE_MAP_SIZE
_TACTILE_WRITE_TIME_OFF = _TACTILE_SEQ_OFF + 8
_TACTILE_SIZE = _TACTILE_WRITE_TIME_OFF + 8
_TACTILE_OFF = _SHM_SIZE
_SHM_SIZE_SHARPA = _SHM_SIZE + _TACTILE_SIZE


def _layout_sizes(mj):
    """(plain, episodic, sharpa) region byte sizes for a MAX_JOINTS=mj layout
    — the offset chain above in closed form, used to validate an attached
    region's size against the ABI this process computed its offsets for
    (and to name the layout an unexpected region DOES match)."""
    plain = _PTHREAD_MUTEX_SIZE + 168 + mj * 104 + mj * mj * 8
    return plain, plain + 40, plain + _TACTILE_SIZE


# The closed form and the offset chain must never drift apart.
assert _layout_sizes(MAX_JOINTS) == (_SHM_SIZE, _SHM_SIZE_EPISODIC, _SHM_SIZE_SHARPA)

# MAX_JOINTS of the robot-control layouts the size-mismatch diagnostic names:
# 80 is MAX_JOINTS, the layout implemented here; 64 is an older robot-control
# lineage's layout, kept only so the diagnostic can name a region it wrote.
_KNOWN_ABI_MAX_JOINTS = (64, 80)

# Region sizes ShmClient attaches to and the layout each size proves. The base
# RobotSharedMemory block is at offset 0 in all of them; the client maps only
# that block plus the sim episodic block (the one extension it reads).
_ACCEPTED_LAYOUTS = {
    _SHM_SIZE: "plain",
    _SHM_SIZE_EPISODIC: "episodic",
    _SHM_SIZE_SHARPA: "sharpa",
}


def _region_size_error(region_size, path):
    known = "; ".join(
        f"MAX_JOINTS={mj}: plain={_layout_sizes(mj)[0]}, "
        f"episodic={_layout_sizes(mj)[1]}, sharpa={_layout_sizes(mj)[2]}"
        for mj in sorted({*_KNOWN_ABI_MAX_JOINTS, MAX_JOINTS})
    )
    return ValueError(
        f"SHM region {path} is {region_size} bytes, which matches NONE of "
        f"the layouts for MAX_JOINTS={MAX_JOINTS}: plain={_SHM_SIZE}, "
        f"episodic={_SHM_SIZE_EPISODIC}, sharpa (base + TactileSharedMemory)"
        f"={_SHM_SIZE_SHARPA}. "
        f"Its writer uses another robot-control layout — attaching anyway "
        f"would read misaligned garbage silently. "
        f"Known layouts: {known}. A region left by an older dextrah sim "
        f"worker: delete {path} and restart the sim worker. A region a "
        f"robot-control driver writes: run a robot-control build whose "
        f"shared_memory.hpp has MAX_JOINTS={MAX_JOINTS}."
    )


def _mutex_ptr_from_buf(buf, offset):
    """Get a ctypes pointer to a pthread_mutex_t in a mmap buffer."""
    addr = ctypes.addressof(ctypes.c_char.from_buffer(buf, offset))
    return ctypes.c_void_p(addr)


def _init_process_shared_mutex(buf, offset):
    """Initialize a process-shared robust mutex at the given offset in buf.

    Matches shared_memory.hpp initProcessSharedMutex():
        PTHREAD_PROCESS_SHARED — usable across processes
        PTHREAD_PRIO_INHERIT — prevents priority inversion
        PTHREAD_MUTEX_ROBUST — recoverable if holder dies
    """
    # pthread_mutexattr_t is 4 bytes on x86_64 Linux, 8 on aarch64.
    # Allocate 64 bytes to be safe across platforms.
    attr_buf = (ctypes.c_char * 64)()
    attr_ptr = ctypes.cast(ctypes.pointer(attr_buf), ctypes.c_void_p)

    _libpthread.pthread_mutexattr_init(attr_ptr)
    _libpthread.pthread_mutexattr_setpshared(attr_ptr, _PTHREAD_PROCESS_SHARED)
    _libpthread.pthread_mutexattr_setprotocol(attr_ptr, _PTHREAD_PRIO_INHERIT)
    _libpthread.pthread_mutexattr_setrobust(attr_ptr, _PTHREAD_MUTEX_ROBUST)

    mutex_ptr = _mutex_ptr_from_buf(buf, offset)
    _libpthread.pthread_mutex_init(mutex_ptr, attr_ptr)
    _libpthread.pthread_mutexattr_destroy(attr_ptr)

    return mutex_ptr


def _mutex_lock(ptr):
    """Lock a process-shared pthread_mutex_t. Handles EOWNERDEAD recovery."""
    ret = _libpthread.pthread_mutex_lock(ptr)
    if ret == _EOWNERDEAD:
        _libpthread.pthread_mutex_consistent(ptr)


def _mutex_unlock(ptr):
    """Unlock a process-shared pthread_mutex_t."""
    _libpthread.pthread_mutex_unlock(ptr)


class SimRobotSharedMemory:
    """Creates and manages POSIX SHM matching robot-control's binary layout.

    This is the "C++ side" of the SHM protocol. It:
    - Creates the SHM file and initializes the mutex
    - Writes encoder feedback (position, velocity, torque)
    - Writes admittance output (admittance_pos, admittance_vel)
    - Bumps cpp_seq after writing
    - Reads system matrices (M, f, tau) written by the Python fabric process
    - Reads py_seq to detect new fabric updates
    """

    def __init__(self, name, num_joints, robot_type, joint_names=None, episodic=False):
        """Create POSIX SHM and initialize the mutex.

        Args:
            name: SHM name (creates /dev/shm/shm_{name}).
            num_joints: Number of joints.
            robot_type: RobotType enum value, from robot_type_for_profile().
            joint_names: Optional list of joint name strings.
            episodic: Append the sim-only reset block (reset_seq, done mask,
                reset wall clock, command provenance). Never used for real
                robot regions — the C++ layout stays frozen.
        """
        self._name = name
        self._num_joints = num_joints
        self._shm_path = f"/dev/shm/shm_{name}"
        self._episodic = episodic
        size = _SHM_SIZE_EPISODIC if episodic else _SHM_SIZE

        # Create the SHM file
        fd = os.open(self._shm_path, os.O_CREAT | os.O_RDWR, 0o666)
        os.ftruncate(fd, size)
        self._buf = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        os.close(fd)

        # Zero the entire region
        self._buf[:] = b"\x00" * size

        # Initialize the cross-process mutex
        self._mutex_ptr = _init_process_shared_mutex(self._buf, _MUTEX_OFF)

        # Write header
        struct.pack_into("<i", self._buf, _NUM_JOINTS_OFF, num_joints)
        struct.pack_into("<i", self._buf, _ROBOT_TYPE_OFF, robot_type)

        # Write robot name
        name_bytes = name.encode("utf-8")[:63]
        self._buf[_ROBOT_NAME_OFF : _ROBOT_NAME_OFF + len(name_bytes)] = name_bytes

        # Write joint names if provided
        if joint_names is not None:
            for i, jname in enumerate(joint_names[:num_joints]):
                off = _JOINT_NAMES_OFF + i * MAX_NAME_LEN
                jname_bytes = jname.encode("utf-8")[: MAX_NAME_LEN - 1]
                self._buf[off : off + len(jname_bytes)] = jname_bytes

        # Create numpy views for fast read/write of double arrays
        self._pos_view = np.ndarray(MAX_JOINTS, dtype=np.float64, buffer=self._buf, offset=_POS_OFF)
        self._vel_view = np.ndarray(MAX_JOINTS, dtype=np.float64, buffer=self._buf, offset=_VEL_OFF)
        self._torque_view = np.ndarray(
            MAX_JOINTS, dtype=np.float64, buffer=self._buf, offset=_TORQUE_OFF
        )
        self._admittance_pos_view = np.ndarray(
            MAX_JOINTS, dtype=np.float64, buffer=self._buf, offset=_ADMITTANCE_POS_OFF
        )
        self._admittance_vel_view = np.ndarray(
            MAX_JOINTS, dtype=np.float64, buffer=self._buf, offset=_ADMITTANCE_VEL_OFF
        )
        self._input_tau_view = np.ndarray(
            MAX_JOINTS, dtype=np.float64, buffer=self._buf, offset=_INPUT_TAU_OFF
        )
        self._force_vector_view = np.ndarray(
            MAX_JOINTS, dtype=np.float64, buffer=self._buf, offset=_FORCE_VECTOR_OFF
        )
        self._mass_matrix_view = np.ndarray(
            (MAX_JOINTS, MAX_JOINTS),
            dtype=np.float64,
            buffer=self._buf,
            offset=_MASS_MATRIX_OFF,
        )
        self._py_cmd_pos_view = np.ndarray(
            MAX_JOINTS, dtype=np.float64, buffer=self._buf, offset=_PY_CMD_POSITION_OFF
        )
        self._py_cmd_vel_view = np.ndarray(
            MAX_JOINTS, dtype=np.float64, buffer=self._buf, offset=_PY_CMD_VELOCITY_OFF
        )

    # ── Write methods (sim writes — "C++ side") ────────────────────────────

    def write_feedback(self, position, velocity, torque=None):
        """Write encoder feedback (position, velocity, optionally torque).

        Args:
            position: Joint positions (num_joints,), float64.
            velocity: Joint velocities (num_joints,), float64.
            torque: Joint torques (num_joints,), float64. Optional.
        """
        nj = self._num_joints
        _mutex_lock(self._mutex_ptr)
        try:
            self._pos_view[:nj] = np.asarray(position, dtype=np.float64).ravel()[:nj]
            self._vel_view[:nj] = np.asarray(velocity, dtype=np.float64).ravel()[:nj]
            if torque is not None:
                self._torque_view[:nj] = np.asarray(torque, dtype=np.float64).ravel()[:nj]
        finally:
            _mutex_unlock(self._mutex_ptr)

    def write_all_episodic(
        self,
        position,
        velocity,
        adm_pos,
        adm_vel,
        reset_seq,
        done_mask,
        reset_wall_ns,
        torque=None,
        *,
        physics_steps: int = 1,
    ):
        """Encoder feedback, admittance state and the episodic reset fields, one locked write.

        Any reader that observes the new cpp_seq observes the same tick's
        encoders AND reset event — the reset can never be seen before the
        post-reset state (or vice versa).
        """
        if self._buf is None:
            raise RuntimeError("Cannot publish to a closed simulator SHM region")
        if type(physics_steps) is not int or physics_steps < 1:
            raise ValueError("physics_steps must be a positive integer")
        if not self._episodic:
            raise RuntimeError(
                "write_all_episodic: this region was created without the "
                "episodic block; create it with episodic=True."
            )
        nj = self._num_joints
        _mutex_lock(self._mutex_ptr)
        try:
            self._pos_view[:nj] = np.asarray(position, dtype=np.float64).ravel()[:nj]
            self._vel_view[:nj] = np.asarray(velocity, dtype=np.float64).ravel()[:nj]
            if torque is not None:
                self._torque_view[:nj] = np.asarray(torque, dtype=np.float64).ravel()[:nj]
            self._admittance_pos_view[:nj] = np.asarray(adm_pos, dtype=np.float64).ravel()[:nj]
            self._admittance_vel_view[:nj] = np.asarray(adm_vel, dtype=np.float64).ravel()[:nj]
            struct.pack_into("<Q", self._buf, _RESET_SEQ_OFF, reset_seq)
            struct.pack_into("<Q", self._buf, _DONE_MASK_OFF, done_mask)
            struct.pack_into("<q", self._buf, _RESET_WALL_NS_OFF, reset_wall_ns)
            cpp_seq = struct.unpack_from("<Q", self._buf, _CPP_SEQ_OFF)[0]
            struct.pack_into("<Q", self._buf, _CPP_SEQ_OFF, cpp_seq + physics_steps)
            struct.pack_into(
                "<Q",
                self._buf,
                _CPP_WRITE_TIME_OFF,
                time.clock_gettime_ns(time.CLOCK_MONOTONIC),
            )
        finally:
            _mutex_unlock(self._mutex_ptr)

    def read_cmd_reset_seq(self):
        """Command provenance written by the robot side (episodic only)."""
        if not self._episodic:
            raise RuntimeError("read_cmd_reset_seq: this region has no episodic block.")
        return struct.unpack_from("<Q", self._buf, _CMD_RESET_SEQ_OFF)[0]

    def read_cmd_read_seq(self) -> int:
        """Plant publish sequence the robot read for this command (episodic only)."""
        if not self._episodic:
            raise RuntimeError("read_cmd_read_seq: this region has no episodic block.")
        return struct.unpack_from("<Q", self._buf, _CMD_READ_SEQ_OFF)[0]

    def read_reset_seq(self):
        """Current reset sequence (episodic only)."""
        if not self._episodic:
            raise RuntimeError("read_reset_seq: this region has no episodic block.")
        return struct.unpack_from("<Q", self._buf, _RESET_SEQ_OFF)[0]

    @property
    def episodic(self):
        """Whether this region carries the sim-only reset block."""
        return self._episodic

    def bump_cpp_seq(self):
        """Increment cpp_seq + write timestamp (under lock)."""
        _mutex_lock(self._mutex_ptr)
        try:
            cpp_seq = struct.unpack_from("<Q", self._buf, _CPP_SEQ_OFF)[0]
            struct.pack_into("<Q", self._buf, _CPP_SEQ_OFF, cpp_seq + 1)
            struct.pack_into(
                "<Q",
                self._buf,
                _CPP_WRITE_TIME_OFF,
                time.clock_gettime_ns(time.CLOCK_MONOTONIC),
            )
        finally:
            _mutex_unlock(self._mutex_ptr)

    # ── Read methods (sim reads — "Python side" writes these) ──────────────

    def read_mass_matrix(self):
        """Read mass matrix from SHM (num_joints × num_joints).

        Returns:
            M as (num_joints, num_joints) float64 numpy array.
        """
        nj = self._num_joints
        _mutex_lock(self._mutex_ptr)
        try:
            # Mass matrix stored as MAX_JOINTS × MAX_JOINTS row-major.
            # Extract the nj × nj submatrix.
            return self._mass_matrix_view[:nj, :nj].copy()
        finally:
            _mutex_unlock(self._mutex_ptr)

    def read_force_vector(self):
        """Read force vector from SHM (num_joints,).

        Returns:
            f as (num_joints,) float64 numpy array.
        """
        nj = self._num_joints
        _mutex_lock(self._mutex_ptr)
        try:
            return self._force_vector_view[:nj].copy()
        finally:
            _mutex_unlock(self._mutex_ptr)

    def read_input_tau(self):
        """Read input torque from SHM (num_joints,).

        Returns:
            tau as (num_joints,) float64 numpy array.
        """
        nj = self._num_joints
        _mutex_lock(self._mutex_ptr)
        try:
            return self._input_tau_view[:nj].copy()
        finally:
            _mutex_unlock(self._mutex_ptr)

    def read_py_cmd_seq(self):
        """Read py_cmd_seq counter (no lock — atomic read)."""
        return struct.unpack_from("<Q", self._buf, _PY_CMD_SEQ_OFF)[0]

    def read_cmd_position(self):
        """Read direct command position and velocity from SHM.

        Returns:
            (position, velocity, has_velocity) — numpy arrays + bool.
        """
        nj = self._num_joints
        _mutex_lock(self._mutex_ptr)
        try:
            pos = self._py_cmd_pos_view[:nj].copy()
            vel = self._py_cmd_vel_view[:nj].copy()
            has_vel = struct.unpack_from("<i", self._buf, _PY_CMD_HAS_VELOCITY_OFF)[0]
            return pos, vel, bool(has_vel)
        finally:
            _mutex_unlock(self._mutex_ptr)

    def read_admittance_scaling(self):
        """Read admittance scaling factor."""
        _mutex_lock(self._mutex_ptr)
        try:
            return struct.unpack_from("<d", self._buf, _ADMITTANCE_SCALING_OFF)[0]
        finally:
            _mutex_unlock(self._mutex_ptr)

    # ── Properties ─────────────────────────────────────────────────────────

    @property
    def name(self):
        return self._name

    @property
    def num_joints(self):
        return self._num_joints

    @property
    def cpp_seq(self):
        """Current cpp_seq counter."""
        return struct.unpack_from("<Q", self._buf, _CPP_SEQ_OFF)[0]

    @property
    def py_seq(self):
        """Current py_seq counter."""
        return struct.unpack_from("<Q", self._buf, _PY_SEQ_OFF)[0]

    # ── Lifecycle ──────────────────────────────────────────────────────────

    def close(self):
        """Unmap the buffer and unlink the SHM file."""
        if self._buf is not None:
            self._buf.close()
            self._buf = None
        try:
            os.unlink(self._shm_path)
        except FileNotFoundError:
            pass

    def __del__(self):
        self.close()


def robot_region_num_joints(name: str) -> int:
    """The joint count a robot region's header declares.

    For a reader that serves whichever robot its driver runs; ``ShmClient``
    still validates the count against ``MAX_JOINTS``.

    Raises:
        ValueError: The region's size matches none of the accepted layouts.
    """
    path = f"/dev/shm/shm_{name}"
    fd = os.open(path, os.O_RDONLY)
    try:
        region_size = os.fstat(fd).st_size
        if region_size not in _ACCEPTED_LAYOUTS:
            raise _region_size_error(region_size, path)
        return struct.unpack("<i", os.pread(fd, 4, _NUM_JOINTS_OFF))[0]
    finally:
        os.close(fd)


class ShmClient:
    """Pure-Python client for the robot shared memory protocol.

    Connects to an existing SHM region (created by SimRobotSharedMemory
    in sim, or by the C++ robot driver on the real robot). Uses the
    shared_memory.hpp layout stated above, so no robot-control dependency.
    A Sharpa driver's region also carries a TactileSharedMemory block past
    the base layout; the client maps only the base block.

    Works identically for sim and real robot deployment — the SHM binary
    layout is the same regardless of who created it.

    Reads encoder state (position, velocity) written by the robot/sim.
    Writes joint targets to admittance fields (for monolithic fabric) or
    system matrices M, f (for split fabric).
    """

    def __init__(self, name, num_joints):
        """Connect to existing POSIX SHM.

        Args:
            name: SHM name (opens /dev/shm/shm_{name}).
            num_joints: Expected number of joints.
        """
        self._name = name
        self._num_joints = num_joints
        self._shm_path = f"/dev/shm/shm_{name}"

        fd = os.open(self._shm_path, os.O_RDWR)
        region_size = os.fstat(fd).st_size
        # EXACT size match required: '>=' sniffing misclassifies a foreign
        # ABI (an 80-joint plain C++ region is larger than our 64-joint
        # episodic layout) and then every view below reads garbage silently.
        if region_size not in _ACCEPTED_LAYOUTS:
            os.close(fd)
            raise _region_size_error(region_size, self._shm_path)
        self._has_episodic_block = _ACCEPTED_LAYOUTS[region_size] == "episodic"
        map_size = _SHM_SIZE_EPISODIC if self._has_episodic_block else _SHM_SIZE
        self._buf = mmap.mmap(fd, map_size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        os.close(fd)

        # Verify joint count: every view below is MAX_JOINTS wide, so a count
        # outside it would slice them short or empty without an error.
        stored_nj = struct.unpack_from("<i", self._buf, _NUM_JOINTS_OFF)[0]
        if not 0 < stored_nj <= MAX_JOINTS:
            raise ValueError(
                f"SHM {self._shm_path} reports {stored_nj} joints, outside "
                f"1..{MAX_JOINTS}: its header is unpublished or corrupt."
            )
        if stored_nj != num_joints:
            raise ValueError(f"SHM reports {stored_nj} joints, expected {num_joints}.")

        # Mutex pointer (already initialized by SimRobotSharedMemory)
        self._mutex_ptr = _mutex_ptr_from_buf(self._buf, _MUTEX_OFF)

        # Numpy views for fast access
        self._pos_view = np.ndarray(MAX_JOINTS, dtype=np.float64, buffer=self._buf, offset=_POS_OFF)
        self._vel_view = np.ndarray(MAX_JOINTS, dtype=np.float64, buffer=self._buf, offset=_VEL_OFF)
        self._admittance_pos_view = np.ndarray(
            MAX_JOINTS, dtype=np.float64, buffer=self._buf, offset=_ADMITTANCE_POS_OFF
        )
        self._admittance_vel_view = np.ndarray(
            MAX_JOINTS, dtype=np.float64, buffer=self._buf, offset=_ADMITTANCE_VEL_OFF
        )
        self._mass_matrix_view = np.ndarray(
            (MAX_JOINTS, MAX_JOINTS), dtype=np.float64, buffer=self._buf, offset=_MASS_MATRIX_OFF
        )
        self._force_vector_view = np.ndarray(
            MAX_JOINTS, dtype=np.float64, buffer=self._buf, offset=_FORCE_VECTOR_OFF
        )
        self._input_tau_view = np.ndarray(
            MAX_JOINTS, dtype=np.float64, buffer=self._buf, offset=_INPUT_TAU_OFF
        )
        self._py_cmd_pos_view = np.ndarray(
            MAX_JOINTS, dtype=np.float64, buffer=self._buf, offset=_PY_CMD_POSITION_OFF
        )
        self._py_cmd_vel_view = np.ndarray(
            MAX_JOINTS, dtype=np.float64, buffer=self._buf, offset=_PY_CMD_VELOCITY_OFF
        )

        self._last_cpp_seq = 0

    # ── Read (sim → fabric) ──

    @property
    def cpp_seq(self):
        return struct.unpack_from("<Q", self._buf, _CPP_SEQ_OFF)[0]

    @property
    def num_joints(self):
        """The region's joint count, checked against its header at attach."""
        return self._num_joints

    @property
    def robot_type(self):
        """The RobotType value in the region's header, which names the robot it describes."""
        return struct.unpack_from("<i", self._buf, _ROBOT_TYPE_OFF)[0]

    def has_new_data(self):
        """Check if sim has written new state since last read."""
        return self.cpp_seq != self._last_cpp_seq

    def read_encoder_state(self):
        """Read encoder position and velocity.

        Returns:
            (position, velocity) as float64 numpy arrays of shape (num_joints,).
        """
        nj = self._num_joints
        _mutex_lock(self._mutex_ptr)
        try:
            pos = self._pos_view[:nj].copy()
            vel = self._vel_view[:nj].copy()
        finally:
            _mutex_unlock(self._mutex_ptr)
        self._last_cpp_seq = self.cpp_seq
        return pos, vel

    def read_state(self):
        """Read encoder state and the write sequence in one locked read.

        Unlike ``read_encoder_state``, ``cpp_seq`` is sampled INSIDE the
        mutex, so the returned sequence labels exactly the state that was
        read — a writer bumping between an unlocked seq read and the
        encoder copy cannot mislabel which tick the state belongs to.

        Returns:
            (position, velocity, cpp_seq) — float64 arrays of shape
            (num_joints,) and the int write sequence.
        """
        nj = self._num_joints
        _mutex_lock(self._mutex_ptr)
        try:
            pos = self._pos_view[:nj].copy()
            vel = self._vel_view[:nj].copy()
            seq = struct.unpack_from("<Q", self._buf, _CPP_SEQ_OFF)[0]
        finally:
            _mutex_unlock(self._mutex_ptr)
        self._last_cpp_seq = seq
        return pos, vel, seq

    def read_state_episodic(self):
        """read_state plus the reset event, all from one locked read.

        Requires the episodic block — a real C++ region does not have it,
        and serving zeros there would silently disable episode handling.

        Returns:
            (position, velocity, cpp_seq, reset_seq, done_mask,
            reset_wall_ns).
        """
        if self._buf is None:
            raise RuntimeError("Cannot read a closed simulator SHM region")
        if not self._has_episodic_block:
            raise RuntimeError(
                f"read_state_episodic: SHM region '{self._name}' has no "
                f"episodic block — was the plant created with "
                f"episodic=True?"
            )
        nj = self._num_joints
        _mutex_lock(self._mutex_ptr)
        try:
            pos = self._pos_view[:nj].copy()
            vel = self._vel_view[:nj].copy()
            seq = struct.unpack_from("<Q", self._buf, _CPP_SEQ_OFF)[0]
            reset_seq = struct.unpack_from("<Q", self._buf, _RESET_SEQ_OFF)[0]
            done_mask = struct.unpack_from("<Q", self._buf, _DONE_MASK_OFF)[0]
            wall_ns = struct.unpack_from("<q", self._buf, _RESET_WALL_NS_OFF)[0]
        finally:
            _mutex_unlock(self._mutex_ptr)
        self._last_cpp_seq = seq
        return pos, vel, seq, reset_seq, done_mask, wall_ns

    def read_admittance_state(self):
        """Read admittance position and velocity.

        Returns:
            (adm_pos, adm_vel) as float64 numpy arrays of shape (num_joints,).
        """
        nj = self._num_joints
        _mutex_lock(self._mutex_ptr)
        try:
            pos = self._admittance_pos_view[:nj].copy()
            vel = self._admittance_vel_view[:nj].copy()
        finally:
            _mutex_unlock(self._mutex_ptr)
        self._last_cpp_seq = self.cpp_seq
        return pos, vel

    # ── Write (fabric → sim) ──

    def write_joint_targets(self, q_target, qd_target):
        """Write joint targets to admittance fields + bump py_seq.

        For monolithic fabric: the sim reads adm_pos/adm_vel as PD targets.
        """
        nj = self._num_joints
        _mutex_lock(self._mutex_ptr)
        try:
            self._admittance_pos_view[:nj] = np.asarray(q_target, dtype=np.float64).ravel()[:nj]
            self._admittance_vel_view[:nj] = np.asarray(qd_target, dtype=np.float64).ravel()[:nj]
            # Bump py_seq
            py_seq = struct.unpack_from("<Q", self._buf, _PY_SEQ_OFF)[0]
            struct.pack_into("<Q", self._buf, _PY_SEQ_OFF, py_seq + 1)
            struct.pack_into("<d", self._buf, _PY_WRITE_TIME_OFF, time.time())
        finally:
            _mutex_unlock(self._mutex_ptr)

    def write_cmd_position(
        self, pos, vel=None, rate_hz=None, cmd_reset_seq=None, cmd_read_seq=None
    ):
        """Write direct position command to SHM + bump py_cmd_seq.

        Writes shared_memory.hpp's direct command fields, which the C++
        direct command controller reads.

        Args:
            pos: Joint positions (num_joints,), float64.
            vel: Joint velocities (num_joints,), float64. None for position-only.
            rate_hz: Command rate in Hz (written once, informational).
            cmd_reset_seq: Episodic command provenance — the reset_seq this
                command was computed AFTER. The plant drops commands whose
                provenance predates its current reset. Requires the episodic
                block.
            cmd_read_seq: Plant publish sequence from the locked state read
                used to compute this command. Requires the episodic block.
        """
        if cmd_reset_seq is not None and not self._has_episodic_block:
            raise RuntimeError(
                f"write_cmd_position: cmd_reset_seq given but SHM region "
                f"'{self._name}' has no episodic block."
            )
        if cmd_read_seq is not None and not self._has_episodic_block:
            raise RuntimeError(
                f"write_cmd_position: cmd_read_seq given but SHM region "
                f"'{self._name}' has no episodic block."
            )
        nj = self._num_joints
        has_vel = vel is not None
        _mutex_lock(self._mutex_ptr)
        try:
            self._py_cmd_pos_view[:nj] = np.asarray(pos, dtype=np.float64).ravel()[:nj]
            if has_vel:
                self._py_cmd_vel_view[:nj] = np.asarray(vel, dtype=np.float64).ravel()[:nj]
            struct.pack_into("<i", self._buf, _PY_CMD_HAS_VELOCITY_OFF, 1 if has_vel else 0)
            if rate_hz is not None:
                struct.pack_into("<d", self._buf, _PY_CMD_RATE_HZ_OFF, rate_hz)
            if cmd_reset_seq is not None:
                struct.pack_into("<Q", self._buf, _CMD_RESET_SEQ_OFF, cmd_reset_seq)
            if cmd_read_seq is not None:
                struct.pack_into("<Q", self._buf, _CMD_READ_SEQ_OFF, cmd_read_seq)
            # Bump py_cmd_seq + timestamp
            seq = struct.unpack_from("<Q", self._buf, _PY_CMD_SEQ_OFF)[0]
            struct.pack_into("<Q", self._buf, _PY_CMD_SEQ_OFF, seq + 1)
            struct.pack_into(
                "<Q",
                self._buf,
                _PY_CMD_TIME_NS_OFF,
                time.clock_gettime_ns(time.CLOCK_MONOTONIC),
            )
        finally:
            _mutex_unlock(self._mutex_ptr)

    def write_system(self, M, f, tau=None):
        """Write system matrices (M, f) + bump py_seq.

        For split fabric (fabric system matrices → admittance controller).
        """
        nj = self._num_joints
        _mutex_lock(self._mutex_ptr)
        try:
            self._mass_matrix_view[:nj, :nj] = np.asarray(M, dtype=np.float64).reshape(nj, nj)
            self._force_vector_view[:nj] = np.asarray(f, dtype=np.float64).ravel()[:nj]
            if tau is not None:
                self._input_tau_view[:nj] = np.asarray(tau, dtype=np.float64).ravel()[:nj]
            else:
                self._input_tau_view[:nj] = 0.0
            # Bump py_seq
            py_seq = struct.unpack_from("<Q", self._buf, _PY_SEQ_OFF)[0]
            struct.pack_into("<Q", self._buf, _PY_SEQ_OFF, py_seq + 1)
            struct.pack_into("<d", self._buf, _PY_WRITE_TIME_OFF, time.time())
        finally:
            _mutex_unlock(self._mutex_ptr)

    def close(self):
        """Unmap buffer (does NOT unlink — sim owns the file)."""
        if self._buf is not None:
            self._buf.close()
            self._buf = None


# ══════════════════════════════════════════════════════════════════════════════
# SimCameraSharedMemory — matches camera_shared_memory.hpp
# ══════════════════════════════════════════════════════════════════════════════

# Struct offsets of robot-control's camera_shared_memory.hpp, which its Basler
# and RealSense drivers write and its camera_shm.py reads; the writer below and
# CameraShmClient share them.
#
# CameraIntrinsics: 48 bytes
#   int32 width(0) + height(4) + float fx(8) + fy(12) + ppx(16) + ppy(20)
#   + int32 distortion_model(24) + float coeffs[5](28) = 48
#
# CameraSharedMemory:
#   char camera_name[64]:         0
#   char serial_number[32]:       64
#   int32 color_enabled:          96
#   int32 depth_enabled:          100
#   int32 align_depth:            104
#   int32 color_width:            108
#   int32 color_height:           112
#   int32 color_fps:              116
#   int32 depth_width:            120
#   int32 depth_height:           124
#   int32 depth_fps:              128
#   CameraIntrinsics color:       132  (48 bytes)
#   CameraIntrinsics depth:       180  (48 bytes)
#   float depth_scale:            228
#   float rotation[9]:            232  (36 bytes)
#   float translation[3]:         268  (12 bytes)
#   atomic<uint64> seq:           280
#   uint64 frame_timestamp_ns:    288
#   uint64 frame_number:          296
#   uint64 color_data_offset:     304
#   uint64 color_data_size:       312
#   uint64 depth_data_offset:     320
#   uint64 depth_data_size:       328
#   Total header: 336 bytes
_CAM_HEADER_SIZE = 336

_CAM_CAMERA_NAME_OFF = 0
_CAM_SERIAL_OFF = 64
_CAM_COLOR_ENABLED_OFF = 96
_CAM_DEPTH_ENABLED_OFF = 100
_CAM_ALIGN_DEPTH_OFF = 104
_CAM_COLOR_WIDTH_OFF = 108
_CAM_COLOR_HEIGHT_OFF = 112
_CAM_COLOR_FPS_OFF = 116
_CAM_DEPTH_WIDTH_OFF = 120
_CAM_DEPTH_HEIGHT_OFF = 124
_CAM_DEPTH_FPS_OFF = 128
_CAM_DEPTH_SCALE_OFF = 228
_CAM_SEQ_OFF = 280
_CAM_TIMESTAMP_OFF = 288
_CAM_FRAME_NUMBER_OFF = 296
_CAM_COLOR_DATA_OFFSET_OFF = 304
_CAM_COLOR_DATA_SIZE_OFF = 312
_CAM_DEPTH_DATA_OFFSET_OFF = 320
_CAM_DEPTH_DATA_SIZE_OFF = 328


class SimCameraSharedMemory:
    """Creates and manages POSIX SHM matching camera_shared_memory.hpp.

    This is the "C++ side" of the camera SHM protocol. It:
    - Creates the SHM file with the correct header layout
    - Writes RGB and depth frames under a seqlock
    - Bumps frame_number and frame_timestamp_ns

    CameraShmClient reads it exactly as it reads a robot-control camera
    driver's region.

    Usage:
        cam = SimCameraSharedMemory("cam_left", 160, 120)
        cam.write_frames(rgb_np)  # (120, 160, 3) uint8
        cam.close()
    """

    def __init__(
        self,
        camera_name: str,
        color_width: int,
        color_height: int,
        color_fps: int = 30,
        depth_enabled: bool = False,
        depth_width: int = 0,
        depth_height: int = 0,
        depth_fps: int = 30,
    ):
        """Create camera SHM.

        Args:
            camera_name: SHM name (creates /dev/shm/shm_{camera_name}).
            color_width: Color frame width in pixels.
            color_height: Color frame height in pixels.
            color_fps: Color frame rate (written to header, informational).
            depth_enabled: Whether to include depth channel.
            depth_width: Depth frame width (required if depth_enabled).
            depth_height: Depth frame height (required if depth_enabled).
            depth_fps: Depth frame rate.
        """
        self._name = camera_name
        self._shm_path = f"/dev/shm/shm_{camera_name}"
        self._color_w = color_width
        self._color_h = color_height
        self._depth_enabled = depth_enabled

        color_bytes = color_width * color_height * 3  # RGB8
        depth_bytes = (depth_width * depth_height * 2) if depth_enabled else 0  # Z16
        total_size = _CAM_HEADER_SIZE + color_bytes + depth_bytes

        # Create the SHM file
        fd = os.open(self._shm_path, os.O_CREAT | os.O_RDWR, 0o666)
        os.ftruncate(fd, total_size)
        self._buf = mmap.mmap(fd, total_size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        os.close(fd)

        # Zero the entire region
        self._buf[:] = b"\x00" * total_size

        # Write header — identity
        name_bytes = camera_name.encode("utf-8")[:63]
        self._buf[_CAM_CAMERA_NAME_OFF : _CAM_CAMERA_NAME_OFF + len(name_bytes)] = name_bytes

        # Write header — stream config
        struct.pack_into("<i", self._buf, _CAM_COLOR_ENABLED_OFF, 1)
        struct.pack_into("<i", self._buf, _CAM_DEPTH_ENABLED_OFF, 1 if depth_enabled else 0)
        struct.pack_into("<i", self._buf, _CAM_ALIGN_DEPTH_OFF, 0)
        struct.pack_into("<i", self._buf, _CAM_COLOR_WIDTH_OFF, color_width)
        struct.pack_into("<i", self._buf, _CAM_COLOR_HEIGHT_OFF, color_height)
        struct.pack_into("<i", self._buf, _CAM_COLOR_FPS_OFF, color_fps)
        struct.pack_into("<i", self._buf, _CAM_DEPTH_WIDTH_OFF, depth_width)
        struct.pack_into("<i", self._buf, _CAM_DEPTH_HEIGHT_OFF, depth_height)
        struct.pack_into("<i", self._buf, _CAM_DEPTH_FPS_OFF, depth_fps)

        # Write header — frame data layout
        color_data_offset = _CAM_HEADER_SIZE
        depth_data_offset = color_data_offset + color_bytes
        struct.pack_into("<Q", self._buf, _CAM_COLOR_DATA_OFFSET_OFF, color_data_offset)
        struct.pack_into("<Q", self._buf, _CAM_COLOR_DATA_SIZE_OFF, color_bytes)
        struct.pack_into("<Q", self._buf, _CAM_DEPTH_DATA_OFFSET_OFF, depth_data_offset)
        struct.pack_into("<Q", self._buf, _CAM_DEPTH_DATA_SIZE_OFF, depth_bytes)

        # Cache offsets for fast writes
        self._color_data_off = color_data_offset
        self._color_data_size = color_bytes
        self._depth_data_off = depth_data_offset
        self._depth_data_size = depth_bytes
        self._frame_count = 0

    def write_frames(self, color, depth=None):
        """Write color (and optionally depth) frame under seqlock.

        Args:
            color: RGB frame as (H, W, 3) uint8 numpy array.
            depth: Depth frame as (H, W) uint16 numpy array (optional).
        """
        old_seq = self._copy_frames(color, depth)
        self._stamp_and_close(old_seq, time.clock_gettime_ns(time.CLOCK_MONOTONIC))

    def write_color_frame(self, frame: np.ndarray, stamp_ns: int) -> None:
        """Publish a host RGB frame with the render cycle's CLOCK_MONOTONIC stamp.

        The worker transfers every camera to host before taking this shared stamp.
        Other callers keep write_frames' end-of-copy timestamp.
        """
        if type(stamp_ns) is not int or not 0 <= stamp_ns < 1 << 64:
            raise ValueError("camera stamp_ns must be uint64 CLOCK_MONOTONIC nanoseconds")
        old_seq = self._copy_frames(frame, None)
        self._stamp_and_close(old_seq, stamp_ns)

    def _copy_frames(self, color: np.ndarray, depth: np.ndarray | None) -> int:
        """Open the seqlock and copy pixels; leave metadata and closing to the caller."""
        color_bytes = np.asarray(color, dtype=np.uint8).tobytes()
        if len(color_bytes) != self._color_data_size:
            raise ValueError(
                f"Color frame size mismatch: got {len(color_bytes)}, "
                f"expected {self._color_data_size} "
                f"({self._color_w}x{self._color_h}x3)."
            )

        # Begin seqlock write (increment to odd); seq wraps as the C++ uint64 does
        old_seq = struct.unpack_from("<Q", self._buf, _CAM_SEQ_OFF)[0]
        struct.pack_into("<Q", self._buf, _CAM_SEQ_OFF, (old_seq + 1) % (1 << 64))

        # Write color data
        self._buf[self._color_data_off : self._color_data_off + self._color_data_size] = color_bytes

        # Write depth data (if provided and enabled)
        if depth is not None and self._depth_enabled:
            depth_bytes = np.asarray(depth, dtype=np.uint16).tobytes()
            if len(depth_bytes) != self._depth_data_size:
                raise ValueError(
                    f"Depth frame size mismatch: got {len(depth_bytes)}, "
                    f"expected {self._depth_data_size}."
                )
            self._buf[self._depth_data_off : self._depth_data_off + self._depth_data_size] = (
                depth_bytes
            )

        return old_seq

    def _stamp_and_close(self, old_seq: int, stamp_ns: int) -> None:
        """Publish metadata after the pixel copy and then close the seqlock."""
        self._frame_count += 1
        struct.pack_into(
            "<Q",
            self._buf,
            _CAM_TIMESTAMP_OFF,
            stamp_ns,
        )
        struct.pack_into("<Q", self._buf, _CAM_FRAME_NUMBER_OFF, self._frame_count)

        # End seqlock write (increment to even)
        struct.pack_into("<Q", self._buf, _CAM_SEQ_OFF, (old_seq + 2) % (1 << 64))

    def write_color_tensor(self, tensor):
        """Write a GPU image tensor as a color frame.

        Accepts a rendered RGB frame: (1, H, W, 3) uint8 (or (H, W, 3)).
        The SHM payload is uint8 BHWC, identical to what the C++ Realsense
        driver writes.

        Args:
            tensor: (1, H, W, 3) or (H, W, 3) uint8 tensor (GPU or CPU).
        """
        if tensor.dim() == 4:
            tensor = tensor[0]
        rgb_np = tensor.cpu().numpy()
        self.write_frames(rgb_np)

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def name(self):
        return self._name

    @property
    def frame_count(self):
        return self._frame_count

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def close(self):
        """Unmap the buffer and unlink the SHM file."""
        if self._buf is not None:
            self._buf.close()
            self._buf = None
        try:
            os.unlink(self._shm_path)
        except FileNotFoundError:
            pass

    def __del__(self):
        self.close()


# ══════════════════════════════════════════════════════════════════════════════
# CameraShmClient — reads a camera_shared_memory.hpp region
# ══════════════════════════════════════════════════════════════════════════════

# A contended read retries for up to this long, yielding between attempts: a
# full-resolution publisher keeps seq odd for a multi-MB copy, so tight retries
# can all land inside it (robot-control camera_shm.py's budget).
_CAM_READ_RETRY_BUDGET_S = 0.002
_CAM_READ_RETRY_PAUSE_S = 0.0001


def camera_region_frame_hw(name: str) -> tuple[int, int]:
    """The color frame size a camera region's header declares, as ``(height, width)``.

    For a reader that adapts to its publisher's stream size; ``CameraShmClient`` still
    validates the rest of the header against it.
    """
    path = f"/dev/shm/shm_{name}"
    fd = os.open(path, os.O_RDONLY)
    try:
        header = os.pread(fd, _CAM_HEADER_SIZE, 0)
    finally:
        os.close(fd)
    if len(header) < _CAM_HEADER_SIZE:
        raise ValueError(
            f"camera region {path} is {len(header)} bytes, shorter than the "
            f"{_CAM_HEADER_SIZE}-byte CameraSharedMemory header"
        )
    return (
        struct.unpack_from("<i", header, _CAM_COLOR_HEIGHT_OFF)[0],
        struct.unpack_from("<i", header, _CAM_COLOR_WIDTH_OFF)[0],
    )


class CameraShmClient:
    """Reads RGB8 frames from a camera region with the layout above.

    The sim worker's ``SimCameraSharedMemory`` and robot-control's camera
    drivers (``basler_driver.cpp``, ``realsense_driver.cpp``) publish this
    layout; the client attaches to either and reads only the color block.

    Attach validates the header against the frame size the caller expects and
    raises on any mismatch, since a misread offset or size would hand the
    policy shifted pixels. A read copies one seqlock generation into a buffer
    allocated at attach, and only when the frame number has moved since the
    last frame it returned, so polling faster than the camera copies each
    frame once. The mapping keeps the region's attach-time size: a publisher
    never shrinks a region a reader holds, since a read past its new end
    faults the reader (SIGBUS).
    """

    def __init__(self, name: str, height: int, width: int) -> None:
        """Attach to ``/dev/shm/shm_{name}`` and validate its header.

        Args:
            name: Region name.
            height: Expected color frame height in pixels.
            width: Expected color frame width in pixels.

        Raises:
            FileNotFoundError: No region of that name exists.
            ValueError: The header is unpublished or disagrees with the layout
                or the expected frame size; every disagreement is named.
        """
        path = f"/dev/shm/shm_{name}"
        fd = os.open(path, os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            if size < _CAM_HEADER_SIZE:
                raise ValueError(
                    f"camera region {path} is {size} bytes, shorter than the "
                    f"{_CAM_HEADER_SIZE}-byte CameraSharedMemory header"
                )
            buf = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ)
        finally:
            os.close(fd)
        color_enabled = struct.unpack_from("<i", buf, _CAM_COLOR_ENABLED_OFF)[0]
        color_hw = (
            struct.unpack_from("<i", buf, _CAM_COLOR_HEIGHT_OFF)[0],
            struct.unpack_from("<i", buf, _CAM_COLOR_WIDTH_OFF)[0],
        )
        color_off = struct.unpack_from("<Q", buf, _CAM_COLOR_DATA_OFFSET_OFF)[0]
        color_size = struct.unpack_from("<Q", buf, _CAM_COLOR_DATA_SIZE_OFF)[0]
        if color_enabled == 0 and color_hw == (0, 0) and color_size == 0:
            buf.close()
            raise ValueError(
                f"camera region {path}: the header is unpublished (color stream "
                "fields all zero); attach after its publisher has written it"
            )
        problems = []
        if color_enabled != 1:
            problems.append(f"color_enabled is {color_enabled}, expected 1")
        if min(color_hw) <= 0:
            problems.append(
                f"color frame is {color_hw[0]}x{color_hw[1]} (HxW), expected positive dimensions"
            )
        if color_hw != (height, width):
            problems.append(
                f"color frame is {color_hw[0]}x{color_hw[1]} (HxW), expected {height}x{width}"
            )
        if color_off != _CAM_HEADER_SIZE:
            problems.append(
                f"color_data_offset is {color_off}, expected {_CAM_HEADER_SIZE} "
                "(the frame follows the header)"
            )
        if color_size != height * width * 3:
            problems.append(
                f"color_data_size is {color_size}, expected {height * width * 3} "
                f"(packed RGB8, {width * 3}-byte rows)"
            )
        if color_off + color_size > size:
            problems.append(
                f"the color block ends at byte {color_off + color_size}, past the "
                f"{size}-byte region"
            )
        if problems:
            buf.close()
            raise ValueError(
                f"camera region {path} does not match the CameraSharedMemory layout: "
                + "; ".join(problems)
            )
        self.name = name
        self._buf = buf
        self._pixels = np.ndarray((height, width, 3), np.uint8, buffer=buf, offset=color_off)
        self._frame = np.empty((height, width, 3), np.uint8)
        self._last_number = 0

    def read(self) -> tuple[int, int, np.ndarray] | None:
        """The newest published frame, read from one seqlock generation.

        Returns:
            ``(frame_number, frame_timestamp_ns, frame)``: the publisher's
            frame counter, its CLOCK_MONOTONIC stamp in ns and the ``(H, W, 3)``
            uint8 pixels. ``frame`` is the client's buffer, overwritten by the
            next read; a caller that keeps it copies it. None before the first
            frame (number 0), while the frame number equals the last one
            returned, or when the writer holds the seqlock past the retry budget.
            A read that meets the writer mid-copy waits for it, up to that
            2 ms budget, rather than return None to a poll that may land
            mid-copy again on every tick.

        Raises:
            ValueError: the camera changed resolution after this reader was opened.
        """
        deadline = time.monotonic() + _CAM_READ_RETRY_BUDGET_S
        while True:
            seq = struct.unpack_from("<Q", self._buf, _CAM_SEQ_OFF)[0]
            if not seq & 1:
                number = struct.unpack_from("<Q", self._buf, _CAM_FRAME_NUMBER_OFF)[0]
                if number == self._last_number:
                    return None
                stamp_ns = struct.unpack_from("<Q", self._buf, _CAM_TIMESTAMP_OFF)[0]
                width, height = struct.unpack_from("<ii", self._buf, _CAM_COLOR_WIDTH_OFF)
                if (height, width) != self._pixels.shape[:2]:
                    if struct.unpack_from("<Q", self._buf, _CAM_SEQ_OFF)[0] == seq:
                        expected_h, expected_w = self._pixels.shape[:2]
                        raise ValueError(
                            f"camera region {self.name!r} changed from {expected_w}x{expected_h} "
                            f"to {width}x{height}; set the camera output size before restarting "
                            "deployment"
                        )
                else:
                    np.copyto(self._frame, self._pixels)
                    if struct.unpack_from("<Q", self._buf, _CAM_SEQ_OFF)[0] == seq:
                        self._last_number = number
                        return number, stamp_ns, self._frame
            if time.monotonic() >= deadline:
                return None
            time.sleep(_CAM_READ_RETRY_PAUSE_S)

    def close(self) -> None:
        """Unmap the region (the publisher owns and unlinks it); a closed client is not read."""
        if self._buf is not None:
            # mmap.close raises BufferError while an array still exports the mapping
            self._pixels = None
            self._buf.close()
            self._buf = None


# ══════════════════════════════════════════════════════════════════════════════
# StreamSharedMemory — the sim plant's streams outside robot-control's layouts
# ══════════════════════════════════════════════════════════════════════════════

# StreamSharedMemory, little-endian:
#   uint64 seq:       0   (seqlock: odd while a write is in progress)
#   uint64 stamp_ns:  8   (the writer's CLOCK_MONOTONIC stamp)
#   uint64 number:    16  (writes so far; 0 before the first)
#   payload:          24  (the value's bytes, C order)
_STREAM_HEADER_SIZE = 24
_STREAM_SEQ_OFF = 0
_STREAM_STAMP_OFF = 8


class StreamSharedMemory:
    """One small array the sim plant and the robot process share, under a seqlock.

    It carries what the two exchange beside robot-control's layouts (the joints' region and
    the camera regions): a device stream that is no camera frame, which the plant writes and
    the robot reads, and a command beside the joint targets, which the robot writes and the
    plant reads. Each region has one writer. The plant creates and unlinks every region; the
    robot process attaches.
    """

    def __init__(self, name: str, shape: tuple[int, ...], dtype: np.dtype, *, create: bool) -> None:
        """Create ``/dev/shm/shm_{name}`` zeroed, or attach to it.

        Args:
            name: Region name.
            shape: The value's shape.
            dtype: The value's dtype.
            create: Create and own the region (unlinked by ``close``), or attach to one.

        Raises:
            FileNotFoundError: Attaching, and no region of that name exists.
            ValueError: Attaching, and the region is not the size of such a value.
        """
        self.name = name
        self._path = f"/dev/shm/shm_{name}"
        self._created = create
        size = _STREAM_HEADER_SIZE + int(np.prod(shape)) * np.dtype(dtype).itemsize
        flags = os.O_CREAT | os.O_RDWR if create else os.O_RDWR
        fd = os.open(self._path, flags, 0o666)
        try:
            if create:
                os.ftruncate(fd, size)
            elif os.fstat(fd).st_size != size:
                raise ValueError(
                    f"stream region {self._path} is {os.fstat(fd).st_size} bytes; a "
                    f"{np.dtype(dtype)} value of shape {shape} takes {size}"
                )
            self._buf = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        finally:
            os.close(fd)
        if create:
            self._buf[:] = b"\x00" * size
        self._payload = np.ndarray(shape, dtype, buffer=self._buf, offset=_STREAM_HEADER_SIZE)

    def write(self, value: np.ndarray, stamp_ns: int) -> None:
        """Publish ``value`` with its CLOCK_MONOTONIC stamp in ns, as one seqlock generation.

        Raises:
            ValueError: ``value`` is not the region's shape and dtype.
        """
        if value.shape != self._payload.shape or value.dtype != self._payload.dtype:
            raise ValueError(
                f"stream region {self.name!r} holds a {self._payload.dtype} value of shape "
                f"{self._payload.shape}; got {value.dtype} of shape {value.shape}"
            )
        seq = struct.unpack_from("<Q", self._buf, _STREAM_SEQ_OFF)[0]
        struct.pack_into("<Q", self._buf, _STREAM_SEQ_OFF, (seq + 1) % (1 << 64))
        np.copyto(self._payload, value)
        number = struct.unpack_from("<QQ", self._buf, _STREAM_STAMP_OFF)[1]
        struct.pack_into("<QQ", self._buf, _STREAM_STAMP_OFF, stamp_ns, number + 1)
        struct.pack_into("<Q", self._buf, _STREAM_SEQ_OFF, (seq + 2) % (1 << 64))

    def read(self) -> tuple[int, int, np.ndarray] | None:
        """The newest write, read from one seqlock generation.

        Returns:
            ``(number, stamp_ns, value)``: the count of writes so far, the writer's stamp
            and a copy of the value; None before the first write.

        Raises:
            RuntimeError: The writer held the seqlock past the retry budget: a write is a
                few bytes, so the writer stopped inside one.
        """
        deadline = time.monotonic() + _CAM_READ_RETRY_BUDGET_S
        while True:
            seq = struct.unpack_from("<Q", self._buf, _STREAM_SEQ_OFF)[0]
            if not seq & 1:
                stamp_ns, number = struct.unpack_from("<QQ", self._buf, _STREAM_STAMP_OFF)
                value = self._payload.copy()
                if struct.unpack_from("<Q", self._buf, _STREAM_SEQ_OFF)[0] == seq:
                    return None if number == 0 else (number, stamp_ns, value)
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"stream region {self.name!r}: its writer held the seqlock for "
                    f"{_CAM_READ_RETRY_BUDGET_S:g}s"
                )
            time.sleep(_CAM_READ_RETRY_PAUSE_S)

    def close(self) -> None:
        """Unmap the region, and unlink it if this side created it."""
        if self._buf is not None:
            # mmap.close raises BufferError while an array still exports the mapping
            self._payload = None
            self._buf.close()
            self._buf = None
        if self._created:
            try:
                os.unlink(self._path)
            except FileNotFoundError:
                pass
