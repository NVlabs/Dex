"""The Kuka-Allegro FMB insertion teacher (``Dextrah-KukaAllegro-Cspace-FMB-Program``): one peg
into one fixed board on the insertion family with 23-D joint-space actions and the plain PPO
teacher's channels (``KA_FMB_TEACHER``); it renders nothing and declares no deployment plan
(``NO_DEPLOY``: its policy reads the simulator's contact forces, board pose and point cloud)."""

import gymnasium as gym
import torch

import dextrah.envs.kuka_allegro.insertion.fmb.gym_setup  # noqa: F401  (gym registration)
from dextrah.envs.kuka_allegro.insertion.fmb.obs_layouts import KA_FMB_TEACHER
from dextrah.envs.kuka_allegro.insertion.fmb.spec import KUKA_ALLEGRO_FMB_INSERTION
from dextrah.robots.kuka_allegro.cell import KUKA_ALLEGRO_CELL
from tests.program.conftest import TaskCase
from tests.program.fakes import insertion_cut_values

ID = "Dextrah-KukaAllegro-Cspace-FMB-Program"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]
WORLD_YAML_NAME = "kuka_allegro_boxes"  # the KA rig's fabric world


def cut_values(num_envs: int) -> dict[str, torch.Tensor]:
    return insertion_cut_values(
        CFG(),
        KUKA_ALLEGRO_FMB_INSERTION,
        KA_FMB_TEACHER,
        WORLD_YAML_NAME,
        num_envs,
    )


CASE = TaskCase(
    id=ID,
    cfg_factory=CFG,
    cell=KUKA_ALLEGRO_CELL,
    layouts=KA_FMB_TEACHER,
    deploy_ids=(),
    cut_values=cut_values,
)
