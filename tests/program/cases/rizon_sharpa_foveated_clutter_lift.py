"""The Rizon-Sharpa foveated clutter lift (``Dextrah-RizonSharpa-FoveatedClutterLift-Program``):
the clutter lift seen through one gazed retina and named by an instruction, with its own
policy process beside the standard robot's fabric process."""

from __future__ import annotations

from typing import TYPE_CHECKING

import gymnasium as gym
import torch

import dextrah.envs.rizon_sharpa.clutter_lift.gym_setup  # noqa: F401  (gym registration)
from dextrah.envs.rizon_sharpa.clutter_lift.obs_layouts import rs_foveated_clutter_student
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from tests.program.cases.rizon_sharpa_clutter_lift import clutter_cut_values, seeded
from tests.program.conftest import TaskCase

if TYPE_CHECKING:
    from dextrah.envs.program_env_cfg import ProgramEnvCfg

ID = "Dextrah-RizonSharpa-FoveatedClutterLift-Program"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]


def cfg_factory() -> ProgramEnvCfg:
    cfg = seeded(CFG())
    # The CPU suite's encoder is a stand-in (``foveated_encoder_checkpoint``), run as it is.
    cfg.frozen_vision_encoder.compile = False
    return cfg


def cut_values(num_envs: int) -> dict[str, torch.Tensor]:
    cfg = CFG()
    res = cfg.foveated_camera.foveated_res
    camera_transform = torch.zeros(num_envs, 7)
    camera_transform[:, 6] = 1.0
    return {
        **clutter_cut_values(cfg, num_envs),
        "foveated_camera.img_foveated_raw": torch.zeros(num_envs, res, res, 3, dtype=torch.uint8),
        "foveated_camera.camera_transform": camera_transform,
    }


CASE = TaskCase(
    id=ID,
    cfg_factory=cfg_factory,
    cell=RIZON_SHARPA_CELL,
    layouts=rs_foveated_clutter_student(CFG().clutter.num_objects),
    deploy_ids=("policy", "fabric"),
    cut_values=cut_values,
)
