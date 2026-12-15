"""The TacMap renderer lays the fingers out as labeled panels and checks its inputs."""

import numpy as np
import pytest

from dextrah.deployment.tactile_image import tactile_maps_to_rgb


def test_tactile_maps_to_rgb_lays_out_finger_panels() -> None:
    maps = np.zeros((5, 2, 3), dtype=np.uint8)
    maps[1] = 255

    frame = tactile_maps_to_rgb(
        maps,
        finger_names=("thumb", "index", "middle", "ring", "pinky"),
        contact_force_magnitudes=(0.0, 1.0, 2.0, 3.0, 4.0),
        scale=2,
    )

    assert frame.shape == (58, 5 * 6 + 4 * 8, 3)
    assert frame.dtype == np.uint8
    assert np.all(frame[42:46, 14:20, 0] == 255)
    assert np.all(frame[54:58, 14:20] == 255)


def test_tactile_maps_to_rgb_rejects_mismatched_force_count() -> None:
    with pytest.raises(ValueError, match="contact-force magnitudes"):
        tactile_maps_to_rgb(
            np.zeros((2, 2, 2), dtype=np.uint8),
            finger_names=("thumb", "index"),
            contact_force_magnitudes=(0.0,),
        )


def test_tactile_maps_to_rgb_renders_without_contact_forces() -> None:
    maps = np.zeros((2, 2, 3), dtype=np.uint8)
    maps[1] = 255

    frame = tactile_maps_to_rgb(
        maps,
        finger_names=("thumb", "index"),
        contact_force_magnitudes=None,
        scale=2,
    )

    assert frame.shape == (58, 2 * 6 + 8, 3)
    assert frame.dtype == np.uint8
