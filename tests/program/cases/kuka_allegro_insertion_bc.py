"""Dextrah-KukaAllegro-Cspace-FMB BC stage with the reposing teacher's channels."""

import gymnasium as gym
import torch

import dextrah.envs.kuka_allegro.insertion.fmb.gym_setup  # noqa: F401 (gym registration)
from dextrah.envs.kuka_allegro.insertion.fmb.obs_layouts import KA_FMB_BC
from dextrah.envs.kuka_allegro.insertion.fmb.spec import KUKA_ALLEGRO_FMB_INSERTION
from dextrah.robots.kuka_allegro.cell import KUKA_ALLEGRO_CELL
from tests.program.cases.kuka_allegro_insertion import WORLD_YAML_NAME
from tests.program.conftest import TaskCase
from tests.program.fakes import insertion_cut_values

ID = "Dextrah-KukaAllegro-Cspace-FMB-BC-Program"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]


def cut_values(num_envs: int) -> dict[str, torch.Tensor]:
    values = insertion_cut_values(
        CFG(),
        KUKA_ALLEGRO_FMB_INSERTION,
        KA_FMB_BC,
        WORLD_YAML_NAME,
        num_envs,
    )
    # No critic role: the BC policy and teacher observe no measured joint torque.
    del values["articulation.measured_joint_torque"]
    return values


CASE = TaskCase(
    id=ID,
    cfg_factory=CFG,
    cell=KUKA_ALLEGRO_CELL,
    layouts=KA_FMB_BC,
    deploy_ids=(),
    cut_values=cut_values,
)
