"""Basler fisheye + wrist student, native RGB inputs without depth masks."""

import gymnasium as gym
import torch

import dextrah.envs.rizon_sharpa.lift.gym_setup  # noqa: F401  (gym registration)
from dextrah.envs.rizon_sharpa.lift.obs_layouts import rs_lift_student
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from tests.program.cases.rizon_sharpa_lift import lift_cut_values
from tests.program.conftest import TaskCase

ID = "Dextrah-RizonSharpa-Lift-Distill-FisheyeWrist-Program"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]


def cut_values(num_envs: int) -> dict[str, torch.Tensor]:
    """The lift stand-ins and black RGB frames at each camera's declared size."""
    cfg = CFG()
    values = lift_cut_values(cfg, num_envs)
    for name, stream in cfg.cameras.items():
        values[f"{name}_camera.img_{name}_raw"] = torch.zeros(
            num_envs, stream.img_height, stream.img_width, 3, dtype=torch.uint8
        )
    return values


CASE = TaskCase(
    id=ID,
    cfg_factory=CFG,
    cell=RIZON_SHARPA_CELL,
    layouts=rs_lift_student(("left", "wrist")),
    deploy_ids=("policy", "fabric"),
    cut_values=cut_values,
)
