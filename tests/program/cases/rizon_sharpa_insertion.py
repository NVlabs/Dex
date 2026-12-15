"""The Rizon-Sharpa FMB insertion teacher (``Dextrah-RizonSharpa-Cspace-FMB-Program``): the KA
task's mirror — one peg into one board, both following the jittered table — on the insertion
family with 29-D joint-space actions and the plain PPO teacher's channels
(``RS_FMB_TEACHER``); it renders nothing and declares no deployment plan (``NO_DEPLOY``)."""

import gymnasium as gym
import torch

import dextrah.envs.rizon_sharpa.insertion.fmb.gym_setup  # noqa: F401  (gym registration)
from dextrah.envs.rizon_sharpa.insertion.fmb.spec import RIZON_SHARPA_FMB_INSERTION
from dextrah.envs.rizon_sharpa.insertion.obs_layouts import RS_FMB_TEACHER
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from tests.program.conftest import TaskCase
from tests.program.fakes import insertion_cut_values

ID = "Dextrah-RizonSharpa-Cspace-FMB-Program"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]
WORLD_YAML_NAME = "rizon4s_sharpa_boxes"  # the RS rig's fabric world


def cut_values(num_envs: int) -> dict[str, torch.Tensor]:
    return insertion_cut_values(
        CFG(),
        RIZON_SHARPA_FMB_INSERTION,
        RS_FMB_TEACHER,
        WORLD_YAML_NAME,
        num_envs,
    )


CASE = TaskCase(
    id=ID,
    cfg_factory=CFG,
    cell=RIZON_SHARPA_CELL,
    layouts=RS_FMB_TEACHER,
    deploy_ids=(),
    cut_values=cut_values,
)
