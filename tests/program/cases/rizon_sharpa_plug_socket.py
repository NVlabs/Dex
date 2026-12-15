"""power plug/socket insertion with the family's FMB teacher layout and no deployment plan.

The spec resolves its bound USD at build time; CPU tests supply the empty file
through its declared asset tree, leaving both sub-prim paths on the source cfgs.
"""

import gymnasium as gym
import torch

import dextrah.envs.rizon_sharpa.insertion.plug_socket.gym_setup  # noqa: F401 (gym registration)
from dextrah.envs.rizon_sharpa.insertion.obs_layouts import RS_FMB_TEACHER
from dextrah.envs.rizon_sharpa.insertion.plug_socket.spec import (
    rizon_sharpa_plug_socket_insertion,
)
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from tests.program.cases.rizon_sharpa_insertion import WORLD_YAML_NAME
from tests.program.conftest import TaskCase
from tests.program.fakes import insertion_cut_values

ID = "Dextrah-RizonSharpa-Cspace-PlugSocket-Program"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]


def cut_values(num_envs: int) -> dict[str, torch.Tensor]:
    return insertion_cut_values(
        CFG(),
        rizon_sharpa_plug_socket_insertion(),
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
