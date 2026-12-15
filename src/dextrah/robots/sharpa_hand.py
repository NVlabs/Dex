"""Sharpa Wave grasp synergy of the Rizon-Sharpa hand."""

from collections.abc import Sequence

NUM_JOINTS = 22
RESIDUAL_LIMIT = 0.26  # rad (~15 degrees) of correction on every joint

# Curl the thumb IP into opposition along with the four fingers. Abduction
# joints and the pinky CMC stay at zero in this power grasp.
CLOSED_POSITION = (
    1.57,
    -0.3489,
    0.785,
    0.0,
    0.785,
    0.785,
    0.0,
    0.785,
    0.785,
    0.785,
    0.0,
    0.785,
    0.785,
    0.785,
    0.0,
    0.785,
    0.785,
    0.0,
    0.785,
    0.0,
    0.785,
    0.785,
)


def synergy_eigenvectors(open_position: Sequence[float]) -> list[list[float]]:
    """Build 22 joint residual rows followed by one open-to-close grasp row.

    The open pose is supplied by the robot (Rizon-Sharpa: ``SHARPA_OPEN`` in
    its constants).
    """
    if len(open_position) != NUM_JOINTS:
        raise ValueError(f"Expected {NUM_JOINTS} Sharpa joints, got {len(open_position)}")
    rows = [[1.0 if col == row else 0.0 for col in range(NUM_JOINTS)] for row in range(NUM_JOINTS)]
    rows.append([closed - opened for opened, closed in zip(open_position, CLOSED_POSITION)])
    return rows
