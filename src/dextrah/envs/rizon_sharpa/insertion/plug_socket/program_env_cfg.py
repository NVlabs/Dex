"""Rizon-Sharpa power plug program task and state-distillation cfgs.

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
from dextrah.envs.rizon_sharpa.insertion.obs_layouts import RS_FMB_BC, RS_FMB_TEACHER
from dextrah.envs.rizon_sharpa.insertion.plug_socket.spec import (
    POWER_PLUG_SOCKET_SPAWN,
    rizon_sharpa_plug_socket_insertion,
)
from dextrah.envs.rizon_sharpa.insertion.spec import POSTTRAIN_GOAL
from dextrah.program.obs_layout import RoleObs


@configclass
class DextrahRizonSharpaPlugSocketProgramEnvCfg(RizonSharpaInsertionProgramEnvCfg):
    """Insert the power plug into its socket, with a fixed table."""

    # The plug and socket share the fixed table pose;
    table = TableCfg(max_trans=0.0, max_z_rotation=0.0)

    # End the episode after a stable insertion; launch overrides may change this.
    truncate_episodes_on_success: bool = POSTTRAIN_GOAL.truncate_on_success

    # Scene-spawn curriculum and object-to-goal reward sharpness.
    adr_custom_cfg_dict = rs_insertion_adr_cfg(
        POWER_PLUG_SOCKET_SPAWN, object_to_goal_sharpness=30.0
    )

    def obs_layouts(self) -> RoleObs:
        return RS_FMB_TEACHER

    def program_inputs(self) -> dict[str, Any]:
        return {
            "spec": rizon_sharpa_plug_socket_insertion(),
            "obs": self.obs_layouts(),
        }


@configclass
class DextrahRizonSharpaPlugSocketBCProgramEnvCfg(DextrahRizonSharpaPlugSocketProgramEnvCfg):
    """State BC with the reposing teacher's observation channels."""

    # Insertion goal-path curriculum and optional held increment.
    goal_path: GoalPathCfg = RS_POSTTRAIN_BC_GOAL_PATH
    # Hold the configured curriculum level throughout distillation.
    enable_adr_advancement = False

    PROGRAM: str = "insertion_distill"

    def obs_layouts(self) -> RoleObs:
        return RS_FMB_BC
