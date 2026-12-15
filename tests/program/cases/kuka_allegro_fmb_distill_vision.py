"""The Kuka-Allegro FMB stereo student (``Dextrah-KukaAllegro-Cspace-FMB-Distill-Vision-Program``):
the FMB teacher's task with the cell's stereo pair, imitating that teacher
(``KA_FMB_VISION_STUDENT``), and the robot's ``policy`` / ``fabric`` deployment plan."""

import gymnasium as gym
import torch

import dextrah.envs.kuka_allegro.insertion.fmb.gym_setup  # noqa: F401  (gym registration)
from dextrah.envs.kuka_allegro.insertion.fmb.obs_layouts import KA_FMB_VISION_STUDENT
from dextrah.envs.kuka_allegro.insertion.fmb.spec import KUKA_ALLEGRO_FMB_INSERTION
from dextrah.robots.kuka_allegro.cell import KUKA_ALLEGRO_CELL
from tests.program.cases.kuka_allegro_insertion import WORLD_YAML_NAME
from tests.program.conftest import TaskCase
from tests.program.fakes import insertion_student_cut_values

ID = "Dextrah-KukaAllegro-Cspace-FMB-Distill-Vision-Program"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]


def cut_values(num_envs: int) -> dict[str, torch.Tensor]:
    return insertion_student_cut_values(
        CFG(),
        KUKA_ALLEGRO_FMB_INSERTION,
        KA_FMB_VISION_STUDENT,
        WORLD_YAML_NAME,
        num_envs,
        tactile=False,
    )


CASE = TaskCase(
    id=ID,
    cfg_factory=CFG,
    cell=KUKA_ALLEGRO_CELL,
    layouts=KA_FMB_VISION_STUDENT,
    deploy_ids=("policy", "fabric"),
    cut_values=cut_values,
)
