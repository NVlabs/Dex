"""Robot profiles, action layout and the robots index.

``ROBOT_CELLS`` is the one list of robots: each profile name (``RobotProfileCfg.name``, the
fabrics-sim robot yaml) maps to the module and constant of its cell
(``dextrah.robots.cell.RobotCellCfg``). Cells import asset cfgs and rig nodes, so the index
imports a cell on first use.
"""

import importlib
from typing import TYPE_CHECKING

from dextrah.robots.base import (
    ActionLayout,
    ArmActionLayout,
    ArmConfig,
    RobotProfile,
    RobotProfileCfg,
    create_action_layout,
)

if TYPE_CHECKING:
    from dextrah.robots.cell import RobotCellCfg

ROBOT_CELLS = {
    "droid_fr3": ("dextrah.robots.droid.cell", "DROID_FR3_CELL"),
    "kuka_allegro": ("dextrah.robots.kuka_allegro.cell", "KUKA_ALLEGRO_CELL"),
    "rizon4s_sharpa": ("dextrah.robots.rizon_sharpa.cell", "RIZON_SHARPA_CELL"),
}


def robot_cell(profile_name: str) -> "RobotCellCfg":
    """The cell of the robot whose profile is named ``profile_name``.

    Raises:
        ValueError: no indexed robot has that profile name.
    """
    if profile_name not in ROBOT_CELLS:
        raise ValueError(
            f"robot {profile_name!r} has no cell; the robots index (dextrah.robots.ROBOT_CELLS) "
            f"names {sorted(ROBOT_CELLS)}"
        )
    module, constant = ROBOT_CELLS[profile_name]
    return getattr(importlib.import_module(module), constant)


__all__ = [
    "ArmConfig",
    "RobotProfile",
    "RobotProfileCfg",
    "ActionLayout",
    "ArmActionLayout",
    "create_action_layout",
    "ROBOT_CELLS",
    "robot_cell",
]
