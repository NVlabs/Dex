"""Dextrah-RizonSharpa-Cspace-FMB BC stage under the contact-penalty spec: the plain BC stage's
channels with the fixture-contact and fingertip force penalties built."""

import gymnasium as gym
import torch

import dextrah.envs.rizon_sharpa.insertion.fmb.gym_setup  # noqa: F401 (gym registration)
from dextrah.envs.rizon_sharpa.insertion.fmb.spec import (
    RIZON_SHARPA_FMB_INSERTION_CONTACT_PENALTIES,
)
from dextrah.envs.rizon_sharpa.insertion.obs_layouts import RS_FMB_BC
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from tests.program.cases.rizon_sharpa_insertion import WORLD_YAML_NAME
from tests.program.conftest import TaskCase
from tests.program.fakes import insertion_cut_values

ID = "Dextrah-RizonSharpa-Cspace-FMB-Contact-Penalties-BC-Program"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]


def cut_values(num_envs: int) -> dict[str, torch.Tensor]:
    values = insertion_cut_values(
        CFG(),
        RIZON_SHARPA_FMB_INSERTION_CONTACT_PENALTIES,
        RS_FMB_BC,
        WORLD_YAML_NAME,
        num_envs,
    )
    # No critic role: the BC policy and teacher observe no measured joint torque.
    del values["articulation.measured_joint_torque"]
    return values


CASE = TaskCase(
    id=ID,
    cfg_factory=CFG,
    cell=RIZON_SHARPA_CELL,
    layouts=RS_FMB_BC,
    deploy_ids=(),
    cut_values=cut_values,
)
