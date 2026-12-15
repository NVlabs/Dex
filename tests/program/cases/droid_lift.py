"""The Droid FR3 lift teacher (``Dextrah-Droid-Lift``): the parallel-gripper lift on the
Droid cell (``DroidLiftTask`` on ``DROID_LIFT_TEACHER``, 7-D pose actions). It is state-only and
declares no deployment plan (``NO_DEPLOY``). ``lift_cut_values`` is the Droid lift's simulator
stand-in builder. Both Droid lift cases call it on their own registered cfg."""

from __future__ import annotations

from typing import TYPE_CHECKING

import gymnasium as gym
import torch

import dextrah.envs.droid.lift.gym_setup  # noqa: F401  (gym registration)
from dextrah.envs.droid.lift.obs_layouts import DROID_LIFT_TEACHER
from dextrah.nodes.scene.table import nominal_table_transform
from dextrah.robots.cell import table_world
from dextrah.robots.droid.cell import DROID_FR3_CELL
from tests.program.conftest import TaskCase

if TYPE_CHECKING:
    from dextrah.envs.program_env_cfg import ProgramEnvCfg

ID = "Dextrah-Droid-Lift"
CFG = gym.spec(ID).kwargs["env_cfg_entry_point"]


def lift_cut_values(cfg: ProgramEnvCfg, num_envs: int) -> dict[str, torch.Tensor]:
    """Stand-ins for the simulator's outputs of the Droid lift task ``cfg`` registers, read off
    that cfg and the Droid cell alone: the robot at rest in its home pose, the object at the
    goal, the table at its nominal pose over the raised base, and both contact fingers
    touching nothing (a (N, 3) net force per finger, the (N, 6) pair the critic reads)."""
    robot = cfg.profile_cfg
    q = torch.tensor(robot.home_position).repeat(num_envs, 1)
    world = table_world(DROID_FR3_CELL).world_yaml_name
    table = torch.tensor(nominal_table_transform(world, float(robot.robot_base_pos[2])))
    fingers = DROID_FR3_CELL.hands["primary"].contacts.order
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
        **{f"contacts.contact_force_{finger}": torch.zeros(num_envs, 3) for finger in fingers},
        "contacts.hand_forces": torch.zeros(num_envs, 3 * len(fingers)),
    }


def cut_values(num_envs: int) -> dict[str, torch.Tensor]:
    return lift_cut_values(CFG(), num_envs)


CASE = TaskCase(
    id=ID,
    cfg_factory=CFG,
    cell=DROID_FR3_CELL,
    layouts=DROID_LIFT_TEACHER,
    deploy_ids=(),
    cut_values=cut_values,
)
