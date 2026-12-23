"""The geometry of feeling several objects with one TacMap sensor, free of the simulator."""

from __future__ import annotations

import numpy as np
import torch


def rigid_local_vertices(
    points: np.ndarray, source_world: np.ndarray, target_world: np.ndarray
) -> np.ndarray:
    """Vertices in a rigid body's frame, with the scale authored on the body kept.

    The simulator reports a body's pose without its scale, so the mesh posed by that pose has
    to carry the scale itself.

    Args:
        points: Vertices in the source prim's frame, shape (V, 3).
        source_world: The source prim's local-to-world matrix, shape (4, 4), column vectors.
        target_world: The rigid body's local-to-world matrix, shape (4, 4), column vectors.

    Returns:
        The vertices in the body's unscaled frame, float32, shape (V, 3).

    Raises:
        ValueError: The body's transform has a nonpositive scale or a shear.
    """
    scale = np.linalg.norm(target_world[:3, :3], axis=0)
    if np.any(scale <= 0):
        raise ValueError("A tactile target's rigid body must have a positive scale.")
    rotation = target_world[:3, :3] / scale
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5):
        raise ValueError("A tactile target's rigid body cannot have a sheared transform.")
    world = points @ source_world[:3, :3].T + source_world[:3, 3]
    return ((world - target_world[:3, 3]) @ rotation).astype(np.float32)


def nearest_valid_depth(depth: torch.Tensor, reverse_depth: torch.Tensor) -> torch.Tensor:
    """Each ray's depth into the nearest object it presses into, zero where it presses into
    none.

    A ray presses into an object when it hits the object and a ray cast back from the hit
    finds the same object's surface: the test ``SharpaTacmap`` makes for its one object, made
    here per object so that one object cannot vouch for a hit on another.

    Args:
        depth: Each ray's hit distance on each object, inf for a miss, shape (N, K, R).
        reverse_depth: The reverse ray's hit distance on the same object, shape (N, K, R).

    Returns:
        Shape (N, R).
    """
    pressed = torch.isfinite(depth) & torch.isfinite(reverse_depth)
    nearest = torch.where(pressed, depth, torch.full_like(depth, torch.inf)).amin(dim=1)
    return torch.where(torch.isfinite(nearest), nearest, torch.zeros_like(nearest))
