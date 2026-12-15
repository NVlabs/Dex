"""The Rizon-Sharpa force-penalty reposing teacher
(``Dextrah-RizonSharpa-Cspace-Reposing-Force-Penalty-Program``): the RS reposing task with the
fingertip force penalty ramped in over ADR levels 20 → 50 on the gravity anneal; the same
channels, no deployment plan."""

import gymnasium as gym
import torch

from dextrah.envs.rizon_sharpa.cspace_reposing.obs_layouts import RS_REPOSING_TEACHER
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from tests.program.cases.rizon_sharpa_reposing import rs_reposing_cut_values
from tests.program.conftest import TaskCase

ID = "Dextrah-RizonSharpa-Cspace-Reposing-Force-Penalty-Program"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]


def cut_values(num_envs: int) -> dict[str, torch.Tensor]:
    return rs_reposing_cut_values(CFG(), num_envs)


CASE = TaskCase(
    id=ID,
    cfg_factory=CFG,
    cell=RIZON_SHARPA_CELL,
    layouts=RS_REPOSING_TEACHER,
    deploy_ids=(),
    cut_values=cut_values,
)
