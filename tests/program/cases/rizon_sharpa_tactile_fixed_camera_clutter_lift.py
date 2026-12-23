"""The Rizon-Sharpa fixed-camera clutter lift with touch
(``Dextrah-RizonSharpa-TactileFixedCameraClutterLift-Program``): the fixed-camera task whose
policy also feels the objects through the hand's TacMap maps."""

from __future__ import annotations

from typing import TYPE_CHECKING

import gymnasium as gym
import torch

import dextrah.envs.rizon_sharpa.clutter_lift.gym_setup  # noqa: F401  (gym registration)
from dextrah.envs.rizon_sharpa.clutter_lift.obs_layouts import (
    rs_tactile_fixed_camera_clutter_student,
)
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from tests.program.cases import rizon_sharpa_fixed_camera_clutter_lift as camera_case
from tests.program.cases.rizon_sharpa_clutter_lift import seeded
from tests.program.cases.rizon_sharpa_tactile_foveated_clutter_lift import tactile_cut_values
from tests.program.conftest import TaskCase

if TYPE_CHECKING:
    from dextrah.envs.program_env_cfg import ProgramEnvCfg

ID = "Dextrah-RizonSharpa-TactileFixedCameraClutterLift-Program"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]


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
    layouts=rs_tactile_fixed_camera_clutter_student(CFG().clutter.num_objects),
    deploy_ids=("policy", "fabric"),
    cut_values=cut_values,
)
