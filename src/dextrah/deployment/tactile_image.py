"""Render a hand's TacMap deformation maps as one labeled RGB image."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def tactile_maps_to_rgb(
    tactile_maps: np.ndarray,
    *,
    finger_names: Sequence[str],
    contact_force_magnitudes: Sequence[float] | None,
    scale: int = 3,
) -> np.ndarray:
    """Render labeled TacMap deformation, contact masks, and optional forces."""
    maps = np.asarray(tactile_maps)
    if maps.ndim != 3:
        raise ValueError(f"expected tactile maps with shape FxHxW, got {maps.shape}")
    if maps.shape[0] == 0:
        raise ValueError("tactile maps must contain at least one finger")
    if not np.issubdtype(maps.dtype, np.integer):
        raise TypeError(f"tactile maps must use an integer dtype, got {maps.dtype}")
    if maps.min() < 0 or maps.max() > 255:
        raise ValueError("tactile map values must be in [0, 255]")
    if scale <= 0:
        raise ValueError("tactile heatmap scale must be positive")
    if len(finger_names) != maps.shape[0]:
        raise ValueError(f"expected {maps.shape[0]} finger names, got {len(finger_names)}")
    if contact_force_magnitudes is not None and len(contact_force_magnitudes) != maps.shape[0]:
        raise ValueError(
            f"expected {maps.shape[0]} contact-force magnitudes, "
            f"got {len(contact_force_magnitudes)}"
        )

    normalized = maps.astype(np.float32) / 255.0
    stops = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
    colors = np.array(
        [
            [8, 12, 18],
            [24, 80, 220],
            [0, 210, 255],
            [255, 220, 0],
            [255, 30, 30],
        ],
        dtype=np.float32,
    )
    indices = np.searchsorted(stops, normalized, side="right") - 1
    indices = np.clip(indices, 0, len(stops) - 2)
    low = stops[indices]
    high = stops[indices + 1]
    alpha = ((normalized - low) / (high - low))[..., None]
    rgb = colors[indices] * (1.0 - alpha) + colors[indices + 1] * alpha
    heatmaps = np.repeat(np.repeat(rgb.astype(np.uint8), scale, axis=1), scale, axis=2)
    contact_masks = np.repeat(
        np.repeat((maps > 0).astype(np.uint8)[..., None] * 255, scale, axis=1),
        scale,
        axis=2,
    )
    contact_masks = np.repeat(contact_masks, 3, axis=3)

    label_height = 42
    panel_gap = 8
    row_gap = 8
    panel_height, panel_width = heatmaps.shape[1:3]
    frame_height = label_height + 2 * panel_height + row_gap
    frame_width = maps.shape[0] * panel_width + (maps.shape[0] - 1) * panel_gap
    frame = np.full((frame_height, frame_width, 3), 14, dtype=np.uint8)
    contact_y = label_height + panel_height + row_gap
    for finger_index in range(maps.shape[0]):
        x = finger_index * (panel_width + panel_gap)
        frame[label_height : label_height + panel_height, x : x + panel_width] = heatmaps[
            finger_index
        ]
        frame[contact_y : contact_y + panel_height, x : x + panel_width] = contact_masks[
            finger_index
        ]

    from PIL import Image, ImageDraw

    pil_image = Image.fromarray(frame)
    draw = ImageDraw.Draw(pil_image)
    for finger_index, finger_name in enumerate(finger_names):
        x = finger_index * (panel_width + panel_gap) + 5
        deformation_percent = float(maps[finger_index].max()) / 255.0 * 100.0
        draw.text((x, 3), finger_name, fill=(235, 238, 245))
        measurement_label = f"{deformation_percent:4.1f}%"
        if contact_force_magnitudes is not None:
            force_magnitude = float(contact_force_magnitudes[finger_index])
            measurement_label += f"  {force_magnitude:4.1f}N"
        draw.text(
            (x, 21),
            measurement_label,
            fill=(235, 238, 245),
        )
    frame = np.asarray(pil_image)

    pad_height = frame.shape[0] % 2
    pad_width = frame.shape[1] % 2
    if pad_height or pad_width:
        frame = np.pad(
            frame,
            ((0, pad_height), (0, pad_width), (0, 0)),
            mode="constant",
            constant_values=14,
        )
    return np.ascontiguousarray(frame)
