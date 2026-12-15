"""The Rizon-Sharpa FMB insertion teacher under the contact-penalty post-training recipe
(``Dextrah-RizonSharpa-Cspace-FMB-Contact-Penalties-Program``): the plain teacher's task and
channels with the shaped fixture contact penalty and the fingertip force penalty on
(``RIZON_SHARPA_FMB_INSERTION_CONTACT_PENALTIES``); no deployment plan."""

import gymnasium as gym
import torch

import dextrah.envs.rizon_sharpa.insertion.fmb.gym_setup  # noqa: F401  (gym registration)
from dextrah.envs.rizon_sharpa.insertion.fmb.spec import (
    RIZON_SHARPA_FMB_INSERTION_CONTACT_PENALTIES,
)
from dextrah.envs.rizon_sharpa.insertion.obs_layouts import RS_FMB_TEACHER
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from tests.program.cases.rizon_sharpa_insertion import WORLD_YAML_NAME
from tests.program.conftest import TaskCase
from tests.program.fakes import insertion_cut_values

ID = "Dextrah-RizonSharpa-Cspace-FMB-Contact-Penalties-Program"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]


def cut_values(num_envs: int) -> dict[str, torch.Tensor]:
    return insertion_cut_values(
        CFG(),
        RIZON_SHARPA_FMB_INSERTION_CONTACT_PENALTIES,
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
