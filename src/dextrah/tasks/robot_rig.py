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
        dome_light_per_env: the env cfg's choice of one dome light per env over the one every
            env shares. Needs OVRTX or Newton's Warp renderer.
        ground_visible: False authors the rig's gray ground as a collider that draws nothing,
            for a task whose cameras render RGB (``camera_rig.renders_rgb``): they see the dome
            light where the ground would be. Authored so, since Newton's renderer fixes the
            shapes it draws when its model is built.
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
        ground_visible: bool,
        sim_io: ArticulationSim | None = None,
        dome_light_per_env: bool = False,
    ) -> None:
        if dome_light_per_env and renderer_type not in ("ovrtx", "newton_warp"):
            raise ValueError(
                "dome_light_per_env needs renderer=ovrtx, which keeps a dome light to its "
                "env, or renderer=newton_renderer, which shows each env's own behind its "
                f"scene; the renderer is {renderer_type!r}."
            )
        self.ground = GroundPlaneNodeCfg(visible=ground_visible).make(env)
        # Newton's renderer reads no USD light: its dome light per env is the visual
        # randomization's draw alone, and the rig authors the one shared light.
        self.lighting = LightingNodeCfg(
            dome_per_env=dome_light_per_env and renderer_type == "ovrtx"
        ).make(env)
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
