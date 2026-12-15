"""Rizon-Sharpa motor rotor program task and state-distillation cfgs.

The insertion base owns simulation and the shared curriculum. This task selects
its table, scene-spawn curriculum and spec; the spec factory resolves mounted
USDs at task construction. Observation roles use the family FMB tables.
"""

from __future__ import annotations

from typing import Any

from dextrah.compat.isaaclab_cfg import configclass
from dextrah.envs.program_env_cfg import GoalPathCfg, TableCfg
from dextrah.envs.rizon_sharpa.insertion.insertion_base import (
    RS_POSTTRAIN_BC_GOAL_PATH,
    RizonSharpaInsertionProgramEnvCfg,
    rs_insertion_adr_cfg,
)
from dextrah.envs.rizon_sharpa.insertion.motor_rotor.spec import (
    MOTOR_ROTOR_SPAWN,
    rizon_sharpa_motor_rotor_insertion,
)
from dextrah.envs.rizon_sharpa.insertion.obs_layouts import RS_FMB_BC, RS_FMB_TEACHER
from dextrah.envs.rizon_sharpa.insertion.spec import POSTTRAIN_GOAL
from dextrah.program.obs_layout import RoleObs


@configclass
class DextrahRizonSharpaMotorRotorInsertionProgramEnvCfg(RizonSharpaInsertionProgramEnvCfg):
    """Insert the micro-motor rotor into its matching stator, on the program path."""

    # ── Table: fixed, the rotor and the stator on its nominal pose ──
    table = TableCfg(max_trans=0.0, max_z_rotation=0.0)

    # End the episode after a stable insertion; launch overrides may change this.
    truncate_episodes_on_success: bool = POSTTRAIN_GOAL.truncate_on_success

    # Scene-spawn offsets follow the spec; orientation noise starts at its full range.
    adr_custom_cfg_dict = rs_insertion_adr_cfg(MOTOR_ROTOR_SPAWN, object_to_goal_sharpness=15.0)

    def obs_layouts(self) -> RoleObs:
        return RS_FMB_TEACHER

    def program_inputs(self) -> dict[str, Any]:
        return {
            "spec": rizon_sharpa_motor_rotor_insertion(),
            "obs": self.obs_layouts(),
        }


@configclass
class DextrahRizonSharpaMotorRotorInsertionBCProgramEnvCfg(
    DextrahRizonSharpaMotorRotorInsertionProgramEnvCfg
):
    """State BC with the reposing teacher's observation channels."""

    # Insertion goal-path curriculum and optional held increment.
    goal_path: GoalPathCfg = RS_POSTTRAIN_BC_GOAL_PATH
    # Hold the configured curriculum level throughout distillation.
    enable_adr_advancement = False

    PROGRAM: str = "insertion_distill"

    def obs_layouts(self) -> RoleObs:
        return RS_FMB_BC
