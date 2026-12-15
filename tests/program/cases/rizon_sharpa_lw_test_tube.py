"""The Rizon-Sharpa LW test-tube post-training teacher
(``Dextrah-RizonSharpa-Cspace-LWTestTube-Program``): a flat-cap centrifuge tube inserted into the
rack's middle well on the insertion family, on the family's FMB tables
(``RS_FMB_TEACHER``); it renders nothing and declares no deployment plan
(``NO_DEPLOY``). Its spec carries portable asset-tree references."""

import gymnasium as gym
import torch

import dextrah.envs.rizon_sharpa.insertion.lw_test_tube.gym_setup  # noqa: F401  (gym registration)
from dextrah.envs.rizon_sharpa.insertion.lw_test_tube.spec import (
    rizon_sharpa_lw_test_tube_insertion,
)
from dextrah.envs.rizon_sharpa.insertion.obs_layouts import RS_FMB_TEACHER
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from tests.program.cases.rizon_sharpa_insertion import WORLD_YAML_NAME
from tests.program.conftest import TaskCase
from tests.program.fakes import insertion_cut_values

ID = "Dextrah-RizonSharpa-Cspace-LWTestTube-Program"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]


def cut_values(num_envs: int) -> dict[str, torch.Tensor]:
    return insertion_cut_values(
        CFG(),
        rizon_sharpa_lw_test_tube_insertion(),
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
