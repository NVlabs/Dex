"""The Rizon-Sharpa foveated clutter lift with touch
(``Dextrah-RizonSharpa-TactileFoveatedClutterLift-Program``): the foveated task whose policy
also feels the objects through the hand's TacMap maps. ``tactile_cut_values`` is the touch
tasks' TacMap stand-in builder — each calls it on its own registered cfg."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import gymnasium as gym
import torch

import dextrah.envs.rizon_sharpa.clutter_lift.gym_setup  # noqa: F401  (gym registration)
from dextrah.envs.rizon_sharpa.clutter_lift.obs_layouts import rs_tactile_foveated_clutter_student
from dextrah.robots.cell import active_hand
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from tests.program.cases import rizon_sharpa_foveated_clutter_lift as camera_case
from tests.program.cases.rizon_sharpa_clutter_lift import seeded
from tests.program.conftest import TaskCase
from tests.program.fakes import TACMAP_SIDE

if TYPE_CHECKING:
    from dextrah.envs.program_env_cfg import ProgramEnvCfg

ID = "Dextrah-RizonSharpa-TactileFoveatedClutterLift-Program"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]


def tactile_cut_values(cfg: ProgramEnvCfg, num_envs: int) -> dict[str, torch.Tensor]:
    """Contact-free TacMap maps of ``cfg``'s hand at its stride: the one sensor output a
    touch task reads."""
    fingers = len(active_hand(cfg.profile_cfg).tactile.finger_order)
    side = math.ceil(TACMAP_SIDE / cfg.tactile.resolution_step)
    return {
        "sharpa_tactile.sharpa_tactile_deform_raw": torch.zeros(
            num_envs, fingers, side, side, dtype=torch.uint8
        )
    }


def cfg_factory() -> ProgramEnvCfg:
    cfg = seeded(CFG())
    # The CPU suite's encoder is a stand-in (``foveated_encoder_checkpoint``), run as it is.
    cfg.frozen_vision_encoder.compile = False
    return cfg


def cut_values(num_envs: int) -> dict[str, torch.Tensor]:
    return {**camera_case.cut_values(num_envs), **tactile_cut_values(CFG(), num_envs)}


CASE = TaskCase(
    id=ID,
    cfg_factory=cfg_factory,
    cell=RIZON_SHARPA_CELL,
    layouts=rs_tactile_foveated_clutter_student(CFG().clutter.num_objects),
    deploy_ids=("policy", "fabric"),
    cut_values=cut_values,
)
