"""The Rizon-Sharpa clutter lift teacher (``Dextrah-RizonSharpa-ClutterLift-Program``): the
state-only task on the clutter's object collection; it renders nothing and declares no
deployment plan (``NO_DEPLOY``). ``clutter_cut_values`` is the clutter lifts' simulator
stand-in builder — each clutter case calls it on its own registered cfg."""

from __future__ import annotations

from typing import TYPE_CHECKING

import gymnasium as gym
import torch

import dextrah.envs.rizon_sharpa.clutter_lift.gym_setup  # noqa: F401  (gym registration)
from dextrah.envs.rizon_sharpa.clutter_lift.obs_layouts import rs_clutter_teacher
from dextrah.nodes.scene.table import nominal_table_half_extents, nominal_table_transform
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from tests.program.cases.rizon_sharpa_lift import WORLD_YAML_NAME
from tests.program.conftest import TaskCase

if TYPE_CHECKING:
    from dextrah.envs.program_env_cfg import ProgramEnvCfg

ID = "Dextrah-RizonSharpa-ClutterLift-Program"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]
# The seed a host states at launch: the clutter assigns each env's objects from it.
SEED = 0
# Where the stand-in objects rest: a row along y on the table, metres in the env frame.
OBJECT_ROW_X = 0.5
OBJECT_ROW_SPACING = 0.25
OBJECT_Z = 0.3


def seeded(cfg: ProgramEnvCfg) -> ProgramEnvCfg:
    """``cfg`` with the seed the env stack assigns at launch."""
    cfg.seed = SEED
    return cfg


def clutter_cut_values(cfg: ProgramEnvCfg, num_envs: int) -> dict[str, torch.Tensor]:
    """Stand-ins for the simulator's outputs of the clutter lift ``cfg`` registers: the robot
    at rest in its home pose, the table at its nominal pose and the objects at rest in a row
    on it, the first of them the target."""
    robot = cfg.profile_cfg
    num_objects = cfg.clutter.num_objects
    q = torch.tensor(robot.home_position).repeat(num_envs, 1)
    table = torch.tensor(nominal_table_transform(WORLD_YAML_NAME, float(robot.robot_base_pos[2])))
    half_extents = torch.tensor(nominal_table_half_extents(WORLD_YAML_NAME))
    positions = torch.zeros(num_envs, num_objects, 3)
    positions[..., 0] = OBJECT_ROW_X
    positions[..., 1] = OBJECT_ROW_SPACING * (torch.arange(num_objects) - (num_objects - 1) / 2)
    positions[..., 2] = OBJECT_Z
    quats = torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(num_envs, num_objects, 1)
    return {
        "articulation.joint_pos": q,
        "articulation.joint_vel": torch.zeros_like(q),
        "articulation.measured_joint_torque": torch.zeros_like(q),
        "articulation.env_origins": torch.zeros(num_envs, 3),
        "obj.object_root_pos": positions[:, 0].clone(),
        "obj.object_root_quat": quats[:, 0].clone(),
        "obj.object_root_vel": torch.zeros(num_envs, 6),
        "obj.object_mass": torch.ones(num_envs, 1),
        "obj.all_object_root_pos": positions,
        "obj.all_object_root_quat": quats,
        "obj.all_object_root_vel": torch.zeros(num_envs, num_objects, 6),
        "obj.target_object_index": torch.zeros(num_envs, dtype=torch.long),
        "adr_stepper.adr_level": torch.tensor(0.0),
        "table.table_transforms": table.repeat(num_envs, 1),
        "table.table_half_extents": half_extents.repeat(num_envs, 1),
    }


def cfg_factory() -> ProgramEnvCfg:
    return seeded(CFG())


def cut_values(num_envs: int) -> dict[str, torch.Tensor]:
    return clutter_cut_values(CFG(), num_envs)


CASE = TaskCase(
    id=ID,
    cfg_factory=cfg_factory,
    cell=RIZON_SHARPA_CELL,
    layouts=rs_clutter_teacher(CFG().clutter.num_objects),
    deploy_ids=(),
    cut_values=cut_values,
)
