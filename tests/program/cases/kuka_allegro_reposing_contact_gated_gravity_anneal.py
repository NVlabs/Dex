"""The Kuka-Allegro contact-gated gravity-anneal reposing teacher
(``Dextrah-KukaAllegro-Cspace-Reposing-Contact-Gated-Gravity-Anneal-Program``): the KA
reposing task with both the contact gate and the gravity anneal; the same channels, no
deployment plan."""

import gymnasium as gym
import torch

from dextrah.envs.kuka_allegro.cspace_reposing.obs_layouts import KA_REPOSING_TEACHER
from dextrah.robots.kuka_allegro.cell import KUKA_ALLEGRO_CELL
from tests.program.cases.kuka_allegro_reposing import ka_reposing_cut_values
from tests.program.conftest import TaskCase

ID = "Dextrah-KukaAllegro-Cspace-Reposing-Contact-Gated-Gravity-Anneal-Program"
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
