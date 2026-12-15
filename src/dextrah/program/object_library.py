"""Pure rest-pose spawn height calculation."""

from __future__ import annotations

import torch


def rest_spawn_height(
    table_root_z: torch.Tensor,
    table_half_z: float,
    height_unit: torch.Tensor,
    scale: torch.Tensor,
    gap: float,
) -> torch.Tensor:
    """Object origin height for a bank rest pose: the table TOP (root + half
    slab thickness, the slab does not scale) + the unit-scale support height
    scaled by the env's object scale + a small gap for the solver."""
    if gap < 0.0:
        raise ValueError("rest_spawn_height: gap must be >= 0")
    return table_root_z + float(table_half_z) + height_unit * scale + float(gap)
