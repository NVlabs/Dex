"""The Rizon-Sharpa left + wrist lift student: the stereo student with the center eye replaced
by the hand-mounted wrist camera (``DistillLiftTask`` on the left + wrist rig's
``rs_lift_student`` table); the wrist frame renders at its own 16:10 size and reaches the
policy at that size."""

import gymnasium as gym
import torch

import dextrah.envs.rizon_sharpa.lift.gym_setup  # noqa: F401  (gym registration)
from dextrah.envs.rizon_sharpa.lift.obs_layouts import rs_lift_student
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from tests.program.cases.rizon_sharpa_lift import lift_cut_values
from tests.program.conftest import TaskCase

ID = "Dextrah-RizonSharpa-Lift-Distill-LeftWrist-Program"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]


def _black(num_envs: int, height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A black raw frame, (N, H, W, 3) uint8, and its empty mask, (N, 1, H, W)."""
    image = torch.zeros(num_envs, height, width, 3, dtype=torch.uint8)
    return image, torch.zeros(num_envs, 1, height, width)


def cut_values(num_envs: int) -> dict[str, torch.Tensor]:
    """The RS lift family's stand-ins read off this task's own cfg, plus a black frame and an
    empty mask from the left eye and from the wrist camera, each at its own render size."""
    cfg = CFG()
    left, left_mask = _black(
        num_envs, cfg.cameras["left"].img_height, cfg.cameras["left"].img_width
    )
    wrist, wrist_mask = _black(
        num_envs, cfg.cameras["wrist"].img_height, cfg.cameras["wrist"].img_width
    )
    return {
        **lift_cut_values(cfg, num_envs),
        "left_camera.img_left_raw": left,
        "left_camera.mask_left": left_mask,
        "wrist_camera.img_wrist_raw": wrist,
        "wrist_camera.mask_wrist": wrist_mask,
    }


CASE = TaskCase(
    id=ID,
    cfg_factory=CFG,
    cell=RIZON_SHARPA_CELL,
    layouts=rs_lift_student(("left", "wrist")),
    deploy_ids=("policy", "fabric"),
    cut_values=cut_values,
)
