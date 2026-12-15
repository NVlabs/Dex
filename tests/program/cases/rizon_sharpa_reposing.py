"""Rizon-Sharpa cspace reposing teacher case.

A primitive object moves to a sampled goal pose using relative joint actions
and RS_REPOSING_TEACHER observations. The camera-less teacher is privileged: its
policy reads simulator contact forces, point cloud and object pose.
"""

import gymnasium as gym
import torch

import dextrah.envs.rizon_sharpa.cspace_reposing.gym_setup  # noqa: F401  (gym registration)
from dextrah.envs.program_env_cfg import ProgramEnvCfg
from dextrah.envs.rizon_sharpa.cspace_reposing.obs_layouts import RS_REPOSING_TEACHER
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from tests.program.conftest import TaskCase
from tests.program.fakes import reposing_cut_values

ID = "Dextrah-RizonSharpa-Cspace-Reposing-Program"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]
WORLD_YAML_NAME = "rizon4s_sharpa_boxes"  # the RS rig's fabric world


def rs_reposing_cut_values(cfg: ProgramEnvCfg, num_envs: int) -> dict[str, torch.Tensor]:
    """The RS reposing stand-ins read off the registered ``cfg`` and the spec it hands the
    family, so each RS reposing case pins its own task's values."""
    return reposing_cut_values(
        cfg,
        cfg.reposing_spec(),
        RS_REPOSING_TEACHER,
        WORLD_YAML_NAME,
        num_envs,
    )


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
