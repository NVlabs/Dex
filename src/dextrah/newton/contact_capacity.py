"""Fail when Newton's mesh narrow phase drops contacts from capacity exhaustion."""

from __future__ import annotations

import logging

import warp as wp
from newton import CollisionPipeline, State

logger = logging.getLogger(__name__)


@wp.kernel
def _record_peaks(
    triangle_pairs: wp.array(dtype=wp.int32),
    reducer_contacts: wp.array(dtype=wp.int32),
    hashtable_inserts: wp.array(dtype=wp.int32),
    peaks: wp.array(dtype=wp.int32),
) -> None:
    wp.atomic_max(peaks, 0, triangle_pairs[0])
    # A null array (no global reducer) is falsy in a Warp kernel.
    if reducer_contacts:
        wp.atomic_max(peaks, 1, reducer_contacts[0])
        wp.atomic_max(peaks, 2, hashtable_inserts[0])


class NarrowPhaseCapacityGuard:
    """Latch every collide's peak counts, then check at the host step boundary.

    ``record`` is captured with physics and uses preallocated device buffers. ``check``
    copies three integers to preallocated host memory and synchronizes the active stream:
    an unsynchronized host mirror could miss overflow on the last step of a run.
    """

    def __init__(self, pipeline: CollisionPipeline) -> None:
        self.pipeline = pipeline
        narrow = pipeline.narrow_phase
        self._triangle_pairs = narrow.triangle_pairs_count
        self._triangle_capacity = narrow.triangle_pairs.shape[0]
        reducer = narrow.global_contact_reducer
        if reducer is None:
            self._reducer_contacts = None
            self._hashtable_inserts = None
            self._reducer_capacity = 0
        else:
            self._reducer_contacts = reducer.contact_count
            self._hashtable_inserts = reducer.ht_insert_failures
            self._reducer_capacity = reducer.capacity
        self.peaks = wp.zeros(3, dtype=wp.int32, device=self._triangle_pairs.device)
        self._host_peaks = wp.zeros(
            3, dtype=wp.int32, device="cpu", pinned=self.peaks.device.is_cuda
        )
        self._host_values = self._host_peaks.numpy()

    @classmethod
    def arm(cls, pipeline: CollisionPipeline) -> NarrowPhaseCapacityGuard | None:
        """Allocate before capture, or return None when no mesh/heightfield buffer exists."""
        if pipeline.narrow_phase.triangle_pairs_count is None:
            logger.info("Newton mesh capacity guard: no mesh/heightfield triangle buffer")
            return None
        guard = cls(pipeline)
        logger.info(
            "Newton mesh capacity guard armed: triangle_pairs=%d, reducer_contacts=%d",
            guard._triangle_capacity,
            guard._reducer_capacity,
        )
        return guard

    def record(self, state: State) -> None:
        """Record counts after collision, before the next substep can reset them."""
        wp.launch(
            _record_peaks,
            dim=1,
            inputs=[self._triangle_pairs, self._reducer_contacts, self._hashtable_inserts],
            outputs=[self.peaks],
            device=self.peaks.device,
        )

    def check(self) -> None:
        """Raise on any overflow since arming, after completing this step's device work."""
        wp.copy(self._host_peaks, self.peaks)
        if self.peaks.device.is_cuda:
            wp.synchronize_stream(wp.get_stream(self.peaks.device))
        if self._host_values[0] > self._triangle_capacity:
            detail = (
                f"triangle_pairs peak {self._host_values[0]} > capacity {self._triangle_capacity}; "
                "mesh contacts were dropped."
            )
        elif self._reducer_contacts is not None and self._host_values[1] >= self._reducer_capacity:
            # Failed reducer reservations decrement the counter again. Saturation is
            # indistinguishable from overflow, so accepting it could hide lost contacts.
            detail = (
                f"reducer_contacts peak {self._host_values[1]} >= capacity {self._reducer_capacity}; "
                "the counter is clamped, so mesh contacts were dropped or the buffer is full."
            )
        elif self._host_values[2] > 0:
            detail = (
                f"hashtable_inserts peak {self._host_values[2]} failed inserts, expected 0; "
                "mesh contacts were dropped."
            )
        else:
            return
        raise RuntimeError(
            f"Newton narrow phase exhausted its declared capacity: {detail} "
            "Raise env.sim.physics.collision_cfg.max_triangle_pairs in the recipe "
            f"(currently {self._triangle_capacity})."
        )
