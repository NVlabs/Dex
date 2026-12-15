"""The Kuka-Allegro pose lift teacher (``Dextrah-KukaAllegro-Pose-Lift-Program``): the cspace
teacher's task with the profile's default pose_pca actions (11-D palm pose + PCA) and the
visdex mesh library; state-only, no deployment plan
(``NO_DEPLOY``). Its simulator stand-ins are the KA lift family's, read off its own cfg."""

import gymnasium as gym
import torch

import dextrah.envs.kuka_allegro.lift.gym_setup  # noqa: F401  (gym registration)
from dextrah.envs.kuka_allegro.lift.obs_layouts import KA_LIFT_TEACHER
from dextrah.robots.kuka_allegro.cell import KUKA_ALLEGRO_CELL
from tests.program.cases.kuka_allegro_cspace_lift import lift_cut_values
from tests.program.conftest import TaskCase

ID = "Dextrah-KukaAllegro-Pose-Lift-Program"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]


def cut_values(num_envs: int) -> dict[str, torch.Tensor]:
    return lift_cut_values(CFG(), num_envs)


CASE = TaskCase(
    id=ID,
    cfg_factory=CFG,
    cell=KUKA_ALLEGRO_CELL,
    layouts=KA_LIFT_TEACHER,
    deploy_ids=(),
    cut_values=cut_values,
)
