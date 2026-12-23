"""The Rizon-Sharpa fixed-camera clutter lift
(``Dextrah-RizonSharpa-FixedCameraClutterLift-Program``): the clutter lift seen whole through
one fixed camera and named by an instruction, with its own policy process beside the standard
robot's fabric process."""

from __future__ import annotations

from typing import TYPE_CHECKING

import gymnasium as gym
import torch

import dextrah.envs.rizon_sharpa.clutter_lift.gym_setup  # noqa: F401  (gym registration)
from dextrah.envs.rizon_sharpa.clutter_lift.obs_layouts import rs_fixed_camera_clutter_student
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from tests.program.cases.rizon_sharpa_clutter_lift import clutter_cut_values, seeded
from tests.program.conftest import TaskCase

if TYPE_CHECKING:
    from dextrah.envs.program_env_cfg import ProgramEnvCfg

ID = "Dextrah-RizonSharpa-FixedCameraClutterLift-Program"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]


def cfg_factory() -> ProgramEnvCfg:
    cfg = seeded(CFG())
    # The CPU suite's encoder is a stand-in (``foveated_encoder_checkpoint``), run as it is.
    cfg.frozen_vision_encoder.compile = False
    return cfg


def cut_values(num_envs: int) -> dict[str, torch.Tensor]:
    """The clutter stand-ins and a black RGB frame at the camera's declared size."""
    cfg = CFG()
    values = clutter_cut_values(cfg, num_envs)
    for name, stream in cfg.cameras.items():
        values[f"{name}_camera.img_{name}_raw"] = torch.zeros(
            num_envs, stream.img_height, stream.img_width, 3, dtype=torch.uint8
        )
    return values


CASE = TaskCase(
    id=ID,
    cfg_factory=cfg_factory,
    cell=RIZON_SHARPA_CELL,
    layouts=rs_fixed_camera_clutter_student(CFG().clutter.num_objects),
    deploy_ids=("policy", "fabric"),
    cut_values=cut_values,
)
