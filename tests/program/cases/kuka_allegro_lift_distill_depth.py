"""KA mono-depth lift student: one processed depth image, explicitly NO_DEPLOY."""

import gymnasium as gym
import torch

import dextrah.envs.kuka_allegro.lift.gym_setup  # noqa: F401 (gym registration)
from dextrah.envs.kuka_allegro.lift.obs_layouts import KA_LIFT_DEPTH_STUDENT
from dextrah.robots.kuka_allegro.cell import KUKA_ALLEGRO_CELL
from tests.program.cases.kuka_allegro_cspace_lift import lift_cut_values
from tests.program.conftest import TaskCase

ID = "Dextrah-KukaAllegro-Pose-Lift-Distill-Depth-Program"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]


def cut_values(num_envs: int) -> dict[str, torch.Tensor]:
    cfg = CFG()
    camera = cfg.cameras["left"]
    return {
        **lift_cut_values(cfg, num_envs),
        "left_camera.depth_left": torch.zeros(num_envs, 1, camera.img_height, camera.img_width),
    }


CASE = TaskCase(
    id=ID,
    cfg_factory=CFG,
    cell=KUKA_ALLEGRO_CELL,
    layouts=KA_LIFT_DEPTH_STUDENT,
    deploy_ids=(),
    cut_values=cut_values,
)
