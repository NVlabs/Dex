"""The Rizon-Sharpa lift teacher (``Dextrah-RizonSharpa-Lift-Program``): the state-only program
task built from the RS cell on the shared lift family; it renders nothing and declares no
deployment plan (``NO_DEPLOY``). ``lift_cut_values`` is the RS lift family's simulator stand-in
builder — every RS lift case calls it on its own registered cfg."""

from __future__ import annotations

from typing import TYPE_CHECKING

import gymnasium as gym
import torch

import dextrah.envs.rizon_sharpa.lift.gym_setup  # noqa: F401  (gym registration)
from dextrah.envs.rizon_sharpa.lift.obs_layouts import RS_LIFT_TEACHER
from dextrah.nodes.scene.table import nominal_table_transform
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from tests.program.conftest import TaskCase

if TYPE_CHECKING:
    from dextrah.envs.program_env_cfg import ProgramEnvCfg

ID = "Dextrah-RizonSharpa-Lift-Program"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]
WORLD_YAML_NAME = "rizon4s_sharpa_boxes"  # the RS rig's fabric world


def lift_cut_values(cfg: ProgramEnvCfg, num_envs: int) -> dict[str, torch.Tensor]:
    """Stand-ins for the simulator's outputs of the RS lift task ``cfg`` registers, read off
    that cfg alone — its profile's home pose and base height, its object goal — so a case pins
    its own task's values and never another case's: the robot at rest in its home pose, the
    object at the goal, the table at its nominal pose."""
    robot = cfg.profile_cfg
    q = torch.tensor(robot.home_position).repeat(num_envs, 1)
    table = torch.tensor(nominal_table_transform(WORLD_YAML_NAME, float(robot.robot_base_pos[2])))
    return {
        "articulation.joint_pos": q,
        "articulation.joint_vel": torch.zeros_like(q),
        "articulation.measured_joint_torque": torch.zeros_like(q),
        "articulation.env_origins": torch.zeros(num_envs, 3),
        "obj.object_root_pos": torch.tensor(cfg.goal.position).repeat(num_envs, 1),
        "obj.object_root_quat": torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(num_envs, 1),
        "obj.object_root_vel": torch.zeros(num_envs, 6),
        "obj.object_mass": torch.ones(num_envs, 1),
        "adr_stepper.adr_level": torch.tensor(0.0),
        "table.table_transforms": table.repeat(num_envs, 1),
    }


def camera_cut_values(cfg: ProgramEnvCfg, num_envs: int) -> dict[str, torch.Tensor]:
    """Stand-ins for the cameras ``cfg`` declares, each at its own render size: a black raw
    frame, (N, H, W, 3) uint8, and an empty mask, (N, 1, H, W)."""
    values = {}
    for name, stream in cfg.cameras.items():
        size = (stream.img_height, stream.img_width)
        values[f"{name}_camera.img_{name}_raw"] = torch.zeros(num_envs, *size, 3, dtype=torch.uint8)
        values[f"{name}_camera.mask_{name}"] = torch.zeros(num_envs, 1, *size)
    return values


def cut_values(num_envs: int) -> dict[str, torch.Tensor]:
    return lift_cut_values(CFG(), num_envs)


CASE = TaskCase(
    id=ID,
    cfg_factory=CFG,
    cell=RIZON_SHARPA_CELL,
    layouts=RS_LIFT_TEACHER,
    deploy_ids=(),
    cut_values=cut_values,
)
