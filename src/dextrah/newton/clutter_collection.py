"""The clutter's rigid object collection under Newton."""

from __future__ import annotations

from isaaclab_newton.assets import RigidObjectCollection


class NewtonClutterCollection(RigidObjectCollection):
    """Newton's collection, initialized without notifying a solver that does not exist yet.

    Isaac Lab 3.1's collection reads its velocities through the backend's ``forward()``
    while it initializes, and ``forward()`` notifies the solver of the queued model changes.
    The robot's articulation, initialized before the collection, queues its joint
    properties, and Newton builds the solver after every asset. Newton drops the changes
    queued before the solver when it builds it (``NewtonBackend.init_solver``), so they
    are set aside while the collection initializes and put back after.

    Without this, 3.1 raises ``AttributeError: 'NoneType' object has no attribute
    'ignored_model_changes'`` while the collection initializes. The class goes once an Isaac
    Lab release initializes a ``RigidObjectCollection`` after an articulation: delete it,
    build ``RigidObjectCollection`` in ``NewtonClutterCollectionSim`` and run the clutter
    family's Newton smoke.
    """

    def _initialize_impl(self) -> None:
        backend = self._backend_manager.backend
        queued = backend.model_changes
        backend.model_changes = set()
        try:
            super()._initialize_impl()
        finally:
            backend.model_changes |= queued
