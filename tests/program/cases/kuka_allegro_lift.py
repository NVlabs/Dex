"""The Kuka-Allegro stereo lift student (``Dextrah-KukaAllegro-Pose-Lift-Distill-Program``):
the pose teacher's task with the fixed stereo pair (``DistillLiftTask`` on
``KA_LIFT_STUDENT``) and the standard robot's ``policy`` / ``fabric`` / ``sim`` deployment
plan."""

import gymnasium as gym
import torch

import dextrah.envs.kuka_allegro.lift.gym_setup  # noqa: F401  (gym registration)
from dextrah.envs.kuka_allegro.lift.obs_layouts import KA_LIFT_STUDENT
from dextrah.robots.kuka_allegro.cell import KUKA_ALLEGRO_CELL
from tests.program.cases.kuka_allegro_cspace_lift import lift_cut_values
from tests.program.conftest import TaskCase

ID = "Dextrah-KukaAllegro-Pose-Lift-Distill-Program"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]


def cut_values(num_envs: int) -> dict[str, torch.Tensor]:
    """The KA lift family's stand-ins read off this task's own cfg, plus black frames and
    empty masks from both eyes at the registered resolution."""
    cfg = CFG()
    camera = cfg.cameras["left"]
    image = torch.zeros(num_envs, camera.img_height, camera.img_width, 3, dtype=torch.uint8)
    mask = torch.zeros(num_envs, 1, camera.img_height, camera.img_width)
    return {
        **lift_cut_values(cfg, num_envs),
        "left_camera.img_left_raw": image,
        "right_camera.img_right_raw": image.clone(),
        "left_camera.mask_left": mask,
        "right_camera.mask_right": mask.clone(),
    }


CASE = TaskCase(
    id=ID,
    cfg_factory=CFG,
    cell=KUKA_ALLEGRO_CELL,
    layouts=KA_LIFT_STUDENT,
    deploy_ids=("policy", "fabric"),
    cut_values=cut_values,
)
