"""KA state lift student: privileged object observations, explicitly NO_DEPLOY."""

import gymnasium as gym
import torch

import dextrah.envs.kuka_allegro.lift.gym_setup  # noqa: F401 (gym registration)
from dextrah.envs.kuka_allegro.lift.obs_layouts import KA_LIFT_STATE_STUDENT
from dextrah.robots.kuka_allegro.cell import KUKA_ALLEGRO_CELL
from tests.program.cases.kuka_allegro_cspace_lift import lift_cut_values
from tests.program.conftest import TaskCase

ID = "Dextrah-KukaAllegro-Pose-Lift-Distill-State-Program"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]


def cut_values(num_envs: int) -> dict[str, torch.Tensor]:
    return lift_cut_values(CFG(), num_envs)


CASE = TaskCase(
    id=ID,
    cfg_factory=CFG,
    cell=KUKA_ALLEGRO_CELL,
    layouts=KA_LIFT_STATE_STUDENT,
    deploy_ids=(),
    cut_values=cut_values,
)
