"""The deployment plan's tactile record (``camera.CameraRecord``'s sibling): what the trained TacMap stream's maps are, so the robot side serves the same ones."""

from __future__ import annotations

from typing import TypedDict

# Version 2: the TacMap port carries the unblurred subsampled maps and the policy's preprocessing
# blurs them; a version-1 plan's port carried the sensor's blurred maps.
TACTILE_RECORD_VERSION = 2


class TactileRecord(TypedDict):
    """The trained TacMap stream's sensor facts, beside the plan's camera records.

    ``port`` is the policy process's raw byte-map input. Its recorded input shape and dtype stay
    the port's own (``input_shapes`` / ``input_dtypes``): ``(F, H, W)`` uint8, and the plan
    schema holds them against this record: ``F`` maps in ``finger_order``, map ``f`` anchored by
    ``anchor_link_names[f]``, sampled on the ``resolution_step`` stride of the sensor's square
    taxel grid, unblurred; the policy's preprocessing applies the sensor's Gaussian iff ``blur``.
    The robot's TacMap stream carries the same maps in ``driver_finger_order`` (the cell's
    ``TactileRigCfg.driver_finger_order``), which the deploy boundary matches to ``finger_order``
    by name.
    ``version`` is ``TACTILE_RECORD_VERSION``; the plan schema refuses any other.

    Stamp: a deployed map set carries the oldest SDK capture time of its fingers, published by
    robot-control's Sharpa driver (on the sim plant, the sim worker's publish time).
    """

    version: int
    port: str
    finger_order: list[str]
    driver_finger_order: list[str]
    anchor_link_names: list[str]
    blur: bool
    resolution_step: int
