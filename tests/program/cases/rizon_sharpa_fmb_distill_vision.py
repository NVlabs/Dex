"""The Rizon-Sharpa FMB vision student (``Dextrah-RizonSharpa-Cspace-FMB-Distill-Vision-Program``):
the reduced-observation FMB teacher's task with the fixed left + center eyes, imitating that
teacher (``RS_FMB_VISION_STUDENT``), and the robot's ``policy`` / ``fabric`` / ``sim``
deployment plan."""

import gymnasium as gym
import torch

import dextrah.envs.rizon_sharpa.insertion.fmb.gym_setup  # noqa: F401  (gym registration)
from dextrah.envs.rizon_sharpa.insertion.fmb.obs_layouts import RS_FMB_VISION_STUDENT
from dextrah.envs.rizon_sharpa.insertion.fmb.spec import RIZON_SHARPA_FMB_INSERTION
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from tests.program.cases.rizon_sharpa_insertion import WORLD_YAML_NAME
from tests.program.conftest import TaskCase
from tests.program.fakes import insertion_student_cut_values

ID = "Dextrah-RizonSharpa-Cspace-FMB-Distill-Vision-Program"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]


def cut_values(num_envs: int) -> dict[str, torch.Tensor]:
    return insertion_student_cut_values(
        CFG(),
        RIZON_SHARPA_FMB_INSERTION,
        RS_FMB_VISION_STUDENT,
        WORLD_YAML_NAME,
        num_envs,
        tactile=False,
    )


CASE = TaskCase(
    id=ID,
    cfg_factory=CFG,
    cell=RIZON_SHARPA_CELL,
    layouts=RS_FMB_VISION_STUDENT,
    deploy_ids=("policy", "fabric"),
    cut_values=cut_values,
)
