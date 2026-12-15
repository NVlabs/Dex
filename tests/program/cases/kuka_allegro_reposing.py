"""Kuka-Allegro cspace reposing teacher case.

A primitive object moves to a sampled goal pose using relative joint actions
and KA_REPOSING_TEACHER observations. The camera-less teacher is privileged: its
policy reads simulator contact forces, point cloud and object pose.
"""

import gymnasium as gym
import torch

import dextrah.envs.kuka_allegro.cspace_reposing.gym_setup  # noqa: F401  (gym registration)
from dextrah.envs.kuka_allegro.cspace_reposing.obs_layouts import KA_REPOSING_TEACHER
from dextrah.envs.program_env_cfg import ProgramEnvCfg
from dextrah.robots.kuka_allegro.cell import KUKA_ALLEGRO_CELL
from tests.program.conftest import TaskCase
from tests.program.fakes import reposing_cut_values

ID = "Dextrah-KukaAllegro-Cspace-Reposing-Program"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]
WORLD_YAML_NAME = "kuka_allegro_boxes"  # the KA rig's fabric world


def ka_reposing_cut_values(cfg: ProgramEnvCfg, num_envs: int) -> dict[str, torch.Tensor]:
    """The KA reposing stand-ins read off the registered ``cfg`` and the spec it hands the
    family, so each KA reposing case pins its own task's values."""
    return reposing_cut_values(
        cfg,
        cfg.reposing_spec(),
        KA_REPOSING_TEACHER,
        WORLD_YAML_NAME,
        num_envs,
    )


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
