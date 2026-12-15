"""Robot rig: ground, lighting and the articulation.

Registers (in order): ``ground``, ``lighting``, ``articulation``. Every program scene (lift,
cspace reposing and insertion) registers this rig as its
first scene sources, so it is built once here; each caller then wires its own table, fixtures
and objects in its own order (lift and cspace reposing register the object before the table,
insertion the table first).

``SceneSources`` is what the shared parts (``RobotSensing``, ``ActionFabric``) read off a
program's own scene.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from dextrah.nodes.scene.articulation import ArticulationSourceNodeCfg
from dextrah.nodes.scene.world import GroundPlaneNodeCfg, LightingNodeCfg

if TYPE_CHECKING:
    from dex_tensors.engine import Tick
    from isaaclab.assets import ArticulationCfg

    from dextrah.envs.dex_program_env import DexProgramEnv
    from dextrah.nodes.scene.articulation import ArticulationSim, ArticulationSourceNode
    from dextrah.nodes.scene.mesh_object import MeshObjectSourceNode
    from dextrah.nodes.scene.primitive_object import PrimitiveObjectSourceNode
    from dextrah.nodes.scene.table import TableSourceNode

    from .nodes.adr import ADRValueProviderNode


class SceneSources(Protocol):
    """A program's scene as the shared parts read it: the rig's articulation, the program's
    object source and its table."""

    articulation: ArticulationSourceNode
    obj: MeshObjectSourceNode | PrimitiveObjectSourceNode
    table: TableSourceNode


class RobotRig:
    """The robot's scene sources, all privileged (they own Isaac Lab scene objects).

    Args:
        env: the Isaac Lab env.
        tick: the sim tick the articulation refreshes on.
        adr: the curriculum's value provider (the robot's spawn-noise ranges).
        reset_robots_on_first_only: the env cfg's flag — True spawns the robot on the
            first reset only (the deploy sim's ``--hold-arm``).
        robot_cfg: the env cfg's robot asset (``robot_cfg``).
        renderer_type: the env's renderer (``scene_renderer_type``), None = headless.
        joint_rand_lower / joint_rand_upper: per-joint reset bounds, or None.
        sim_io: the articulation's ``sim_io``; None = the real sim.
    """

    def __init__(
        self,
        env: DexProgramEnv,
        *,
        tick: Tick,
        adr: ADRValueProviderNode,
        reset_robots_on_first_only: bool,
        robot_cfg: ArticulationCfg,
        renderer_type: str | None,
        joint_rand_lower: list[float] | None,
        joint_rand_upper: list[float] | None,
        sim_io: ArticulationSim | None = None,
    ) -> None:
        self.ground = GroundPlaneNodeCfg().make(env)
        self.lighting = LightingNodeCfg().make(env)
        self.articulation = ArticulationSourceNodeCfg(
            reset_robots_on_first_only=reset_robots_on_first_only,
            robot_cfg=robot_cfg,
            renderer_type=renderer_type,
            joint_rand_lower=joint_rand_lower,
            joint_rand_upper=joint_rand_upper,
        ).make(
            env,
            refresh_on=tick.tick,
            spawn_pos_noise=adr.robot_spawn_joint_pos_noise,
            spawn_vel_noise=adr.robot_spawn_joint_vel_noise,
            sim_io=sim_io,
        )
