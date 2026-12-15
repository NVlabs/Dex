"""The Droid FR3 stereo lift student (``Dextrah-Droid-Lift-Distill``): the teacher's task
with the cell's left and right RealSenses (``DroidLiftDistillTask`` on ``DROID_LIFT_STUDENT``)
and the standard robot's ``policy`` / ``fabric`` / ``sim`` deployment plan. Its camera rig sits
on the Droid's raised base, the one camera cell whose base is off the env origin."""

import gymnasium as gym
import torch

import dextrah.envs.droid.lift.gym_setup  # noqa: F401  (gym registration)
from dextrah.envs.droid.lift.obs_layouts import DROID_LIFT_STUDENT
from dextrah.nodes.camera_rig import DepthCameraMaskCfg
from dextrah.robots.droid.cell import DROID_FR3_CELL
from tests.program.cases.droid_lift import lift_cut_values
from tests.program.conftest import TaskCase

ID = "Dextrah-Droid-Lift-Distill"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]


def cut_values(num_envs: int) -> dict[str, torch.Tensor]:
    """The Droid lift's stand-ins read off this task's own cfg, plus a black frame from each
    declared eye at its registered resolution and an empty mask from each eye that renders one."""
    cfg = CFG()
    values = lift_cut_values(cfg, num_envs)
    for name, stream in cfg.cameras.items():
        height, width = stream.img_height, stream.img_width
        values[f"{name}_camera.img_{name}_raw"] = torch.zeros(
            num_envs, height, width, 3, dtype=torch.uint8
        )
        if isinstance(stream.mask, DepthCameraMaskCfg):
            values[f"{name}_camera.mask_{name}"] = torch.zeros(num_envs, 1, height, width)
    return values


CASE = TaskCase(
    id=ID,
    cfg_factory=CFG,
    cell=DROID_FR3_CELL,
    layouts=DROID_LIFT_STUDENT,
    deploy_ids=("policy", "fabric"),
    cut_values=cut_values,
)
