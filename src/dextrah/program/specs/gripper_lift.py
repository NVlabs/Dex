"""A gripper lift's grasp spec: the grasp reward knobs its env cfg states.

Data only. No robot package, torch or Isaac Lab is imported. The field names are
`GraspRewardNodeCfg`'s (`dextrah.nodes.gripper`). The node's other fields are
not task knobs. The gripper's closed joint value and the two finger points are robot facts the
program reads from the profile and the cell. The goal and lift gate sharpnesses are task facts the
registered cfg module states and hands to the part through `program_inputs()`.

The spec validates itself when built: a non-finite value, a negative weight, a non-positive
sharpness or force reference, or a fraction outside its range raises naming the field.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class GraspSpec:
    """The grasp reward's task knobs: its two term weights, its engagement gate and its caps."""

    # The proximity term's weight, paid for closing at the object.
    near_weight: float
    # The contact term's weight, paid once the fingers load the object.
    contact_weight: float
    # The engagement gate is exp(-gate_sharpness * d_hand).
    gate_sharpness: float
    # The per-finger squeeze force that saturates the contact term, N.
    contact_force_ref: float
    # The closure fraction past which neither term pays.
    closure_cap: float
    # The contact term's fraction while the object rests on the table.
    lifted_gate_floor: float

    def __post_init__(self) -> None:
        for name in (
            "near_weight",
            "contact_weight",
            "gate_sharpness",
            "contact_force_ref",
            "closure_cap",
            "lifted_gate_floor",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"GraspSpec.{name} must be a number; got {value!r}")
            if not math.isfinite(value):
                raise ValueError(f"GraspSpec.{name} must be finite; got {value!r}")
        for name in ("near_weight", "contact_weight"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"GraspSpec.{name} must be >= 0; got {getattr(self, name)!r}")
        # Both divide or scale an exponent the node expects to decay.
        for name in ("gate_sharpness", "contact_force_ref"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"GraspSpec.{name} must be > 0; got {getattr(self, name)!r}")
        if not 0.0 < self.closure_cap <= 1.0:
            raise ValueError(f"GraspSpec.closure_cap must be in (0, 1]; got {self.closure_cap!r}")
        if not 0.0 <= self.lifted_gate_floor <= 1.0:
            raise ValueError(
                f"GraspSpec.lifted_gate_floor must be in [0, 1]; got {self.lifted_gate_floor!r}"
            )
