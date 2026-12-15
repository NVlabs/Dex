"""The Kuka-Allegro gravity-anneal reposing teacher
(``Dextrah-KukaAllegro-Cspace-Reposing-Gravity-Anneal-Program``): the KA reposing task with
gravity annealed 0 → −9.81 over the ADR range; the same channels, no deployment plan."""

import gymnasium as gym
import torch

from dextrah.envs.kuka_allegro.cspace_reposing.obs_layouts import KA_REPOSING_TEACHER
from dextrah.robots.kuka_allegro.cell import KUKA_ALLEGRO_CELL
from tests.program.cases.kuka_allegro_reposing import ka_reposing_cut_values
from tests.program.conftest import TaskCase

ID = "Dextrah-KukaAllegro-Cspace-Reposing-Gravity-Anneal-Program"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]


def cut_values(num_envs: int) -> dict[str, torch.Tensor]:
    return ka_reposing_cut_values(CFG(), num_envs)


CASE = TaskCase(
    id=ID,
    cfg_factory=CFG,
    cell=KUKA_ALLEGRO_CELL,
    layouts=KA_REPOSING_TEACHER,
    deploy_ids=(),
    cut_values=cut_values,
)
