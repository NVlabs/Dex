"""Rizon-Sharpa peg-in-board teacher, vision and visuotactile students.

The FMB spec owns peg, board, seat, spawn, goal and reward facts. The insertion
base owns shared simulation and curriculum settings; these cfgs select table
jitter, cameras and tactile observations.
"""

from __future__ import annotations

from typing import Any

from dextrah.compat.isaaclab_cfg import configclass
from dextrah.envs.program_env_cfg import (
    GoalPathCfg,
    SphereLightVisualDRCfg,
    TableCfg,
    TactileCfg,
)
from dextrah.envs.rizon_sharpa.common import RS_STEREO_320X240_CAMERAS
from dextrah.envs.rizon_sharpa.insertion.fmb.obs_layouts import (
    RS_FMB_VISION_STUDENT,
    RS_FMB_VISUOTACTILE_STUDENT,
)
from dextrah.envs.rizon_sharpa.insertion.fmb.spec import (
    RIZON_SHARPA_FMB_INSERTION,
    RIZON_SHARPA_FMB_INSERTION_CONTACT_PENALTIES,
    RIZON_SHARPA_FMB_INSERTION_STUDENT,
)
from dextrah.envs.rizon_sharpa.insertion.insertion_base import (
    RizonSharpaInsertionProgramEnvCfg,
    rs_insertion_adr_cfg,
)
from dextrah.envs.rizon_sharpa.insertion.obs_layouts import RS_FMB_BC, RS_FMB_TEACHER
from dextrah.program.obs_layout import RoleObs


@configclass
class DextrahRizonSharpaCspaceFMBProgramEnvCfg(RizonSharpaInsertionProgramEnvCfg):
    """Peg insertion with 29-dimensional relative joint actions.

    The board and the peg follow a jittered table, the peg spawns free at the spec's
    offsets (their full range from level 0), the goal sits at the seat (the BC bases anneal it
    along the lift-to-insert path), keypoint success
    at the spec's annealed tolerance truncates the episode, contact sensing on the five
    fingertips and the palm, and the plain PPO teacher's channels.
    """

    # ── Table: the board and the peg follow its jitter ──
    table: TableCfg = TableCfg(max_trans=0.02, max_z_rotation=0.034906585)

    # The spec's: a stable insertion ends the episode. A launch knob.
    truncate_episodes_on_success: bool = RIZON_SHARPA_FMB_INSERTION.goal.truncate_on_success

    # The family curriculum at the peg's object-to-goal sharpness and its scene spawn.
    adr_custom_cfg_dict = rs_insertion_adr_cfg(
        RIZON_SHARPA_FMB_INSERTION.spawn, object_to_goal_sharpness=15.0
    )

    def obs_layouts(self) -> RoleObs:
        return RS_FMB_TEACHER

    def program_inputs(self) -> dict[str, Any]:
        return {
            "spec": RIZON_SHARPA_FMB_INSERTION,
            "obs": self.obs_layouts(),
        }


@configclass
class DextrahRizonSharpaCspaceFMBContactPenaltiesProgramEnvCfg(
    DextrahRizonSharpaCspaceFMBProgramEnvCfg
):
    """The plain teacher with shaped fixture contact and fingertip force penalties."""

    def program_inputs(self) -> dict[str, Any]:
        return {
            "spec": RIZON_SHARPA_FMB_INSERTION_CONTACT_PENALTIES,
            "obs": self.obs_layouts(),
        }


@configclass
class DextrahRizonSharpaCspaceFMBDistillVisionProgramEnvCfg(
    DextrahRizonSharpaCspaceFMBProgramEnvCfg
):
    """Stereo vision student with state-teacher observations and depth-based masks.

    The pair renders at 60 Hz; auxiliary channels supply contact supervision and
    background-augmentation masks."""

    # The fixed pair; it also feeds the fabric's camera collision boxes, and
    # cameras run the fabric's raw eager substep loop, as on the lift student.
    cameras = RS_STEREO_320X240_CAMERAS
    # Start with the full texture pool and sphere-light/material randomization.
    # Newton uses its supported subset of those effects.
    visual_dr: SphereLightVisualDRCfg = SphereLightVisualDRCfg(
        allow_partial_newton=True,
        randomize_sphere_light=True,
        randomize_board_materials=True,
        texture_curriculum_full_from_start=True,
    )
    # Hold the configured curriculum level throughout distillation.
    enable_adr_advancement = False

    def __post_init__(self) -> None:
        super().__post_init__()
        # Render at the 60 Hz control cadence and real-camera frame rate.
        self.sim.render_interval = 2

    PROGRAM: str = "insertion_vision_distill"

    def obs_layouts(self) -> RoleObs:
        return RS_FMB_VISION_STUDENT

    def program_inputs(self) -> dict[str, Any]:
        return {
            "spec": RIZON_SHARPA_FMB_INSERTION_STUDENT,
            "obs": self.obs_layouts(),
        }


@configclass
class DextrahRizonSharpaCspaceFMBDistillVisuotactileProgramEnvCfg(
    DextrahRizonSharpaCspaceFMBDistillVisionProgramEnvCfg
):
    """Vision student with the Sharpa TacMap sensing and observation chain."""

    # The TacMap map stride: 60x60 maps from the sensor's 240; read at the sensing
    # step (no observation delay).
    tactile: TactileCfg = TactileCfg(
        resolution_step=4,
        delay_steps=(0, 0),
        delay_fraction=(0.0, 0.0),
        finger_delay_fraction=(0.0, 0.0),
    )

    PROGRAM: str = "insertion_visuotactile_distill"

    def obs_layouts(self) -> RoleObs:
        return RS_FMB_VISUOTACTILE_STUDENT


RS_FMB_BC_GOAL_PATH = GoalPathCfg(
    anneal=RIZON_SHARPA_FMB_INSERTION.goal.anneal_goal_path, step_override=None
)
"""The BC goal path anneals without a held increment. BC cfgs keep ADR at the
configured starting level for the duration of distillation."""


@configclass
class DextrahRizonSharpaCspaceFMBBCProgramEnvCfg(DextrahRizonSharpaCspaceFMBProgramEnvCfg):
    """State BC with the reposing teacher's observation channels."""

    # Insertion goal-path curriculum and optional held increment.
    goal_path: GoalPathCfg = RS_FMB_BC_GOAL_PATH
    # Hold the configured curriculum level throughout distillation.
    enable_adr_advancement = False

    PROGRAM: str = "insertion_distill"

    def obs_layouts(self) -> RoleObs:
        return RS_FMB_BC


@configclass
class DextrahRizonSharpaCspaceFMBContactPenaltiesBCProgramEnvCfg(
    DextrahRizonSharpaCspaceFMBBCProgramEnvCfg
):
    """State BC with the same penalty terms as the PPO stage."""

    def program_inputs(self) -> dict[str, Any]:
        return {
            "spec": RIZON_SHARPA_FMB_INSERTION_CONTACT_PENALTIES,
            "obs": self.obs_layouts(),
        }
