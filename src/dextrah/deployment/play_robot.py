"""The robot process's sensor deadlines and SHM attach, imported by the program host.

``dextrah.deployment.program.launch`` runs the robot process; these are its plant
handshake (``_open_shm``, ``_wait_first_state``) and its sensor freshness budgets.
"""

from __future__ import annotations

import time

import numpy as np

from dextrah.deployment.sim_shm import ShmClient

# Bound on elapsed time running on held stereo or tactile input, measured
# in plant time (sequence deltas, dropped ticks included) on both plants,
# so slow or lockstep rendering does not dilate it and it does not depend
# on policy frequency or received-frame count.
# Startup and post-reset sensor waits have separate bounded deadlines;
# normal control must not inherit those longer readiness allowances.
STALE_SENSOR_TIMEOUT_S = 0.2

# Reset-time visual randomization and the forced stereo re-render can make the
# first post-reset sensor publish substantially slower than a normal frame.
# This must not exceed the sim worker's lockstep timeout.
POST_RESET_SENSOR_TIMEOUT_S = 5.0


def _open_shm(shm_name: str, num_joints: int, timeout_s: float = 240.0) -> ShmClient:
    """Open the plant's SHM region, waiting for it to appear.

    The region's existence is the plant-readiness handshake: the sim worker
    creates it late in its Isaac boot (~2 min), the C++ driver at service
    start. Absent after the timeout, the plant isn't coming up — raise.
    """
    deadline = time.monotonic() + timeout_s
    announced = False
    while True:
        try:
            return ShmClient(shm_name, num_joints)
        except FileNotFoundError:
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"[robot] SHM region '{shm_name}' did not appear within "
                    f"{timeout_s:.0f}s — is the plant (sim worker / C++ "
                    f"driver) running?"
                )
            if not announced:
                print(f"[robot] waiting for SHM region '{shm_name}' (plant booting)...", flush=True)
                announced = True
            time.sleep(1.0)


def _wait_first_state(shm: ShmClient) -> tuple[np.ndarray, np.ndarray, int]:
    """Block until the plant has written at least one encoder state."""
    print("[robot] waiting for first SHM state...", flush=True)
    while True:
        q, qd, seq = shm.read_state()
        if seq > 0:
            return q, qd, seq
        time.sleep(0.005)
