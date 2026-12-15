"""The ground plane and lighting nodes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from dex_tensors.engine import NodeCfg

from dextrah.program.bases import IdempotentPrivilegedNode

if TYPE_CHECKING:
    from dextrah.envs.dex_program_env import DexProgramEnv


class GroundPlaneNode(IdempotentPrivilegedNode):
    """A physics ground plane, for graphs without an ArticulationSource
    (which authors one alongside the robot). Pure USD authoring — no
    tensors, nothing to reset."""

    refresh = None
    post_clone_setup = False
    global_prim_paths = ("/World/ground",)

    def __init__(self, cfg: GroundPlaneNodeCfg, env: DexProgramEnv) -> None:
        pass

    def setup_scene(self) -> None:
        from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane

        spawn_ground_plane(
            prim_path=self.global_prim_paths[0],
            cfg=GroundPlaneCfg(color=(0.5, 0.5, 0.5), size=(100.0, 100.0)),
        )

    def bind_scene(self) -> None:
        """Swap path: the authored ground plane persists with the stage;
        nothing to bind."""

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        pass

    def adopt(self) -> None:
        pass  # no tensors, no sim writes: nothing to seed either way


@dataclass(kw_only=True)
class GroundPlaneNodeCfg(NodeCfg):
    class_type = GroundPlaneNode


class LightingNode(IdempotentPrivilegedNode):
    """Dome + sphere lights.
    Pure USD authoring — no tensors, nothing to reset. Pre-clone: the dome
    light is global (outside the env hierarchy), the sphere light is a
    template at env_0 replicated via clone_groups()."""

    refresh = None
    post_clone_setup = False

    # IsaacLab 3.0 ClonePlan: the combined plan overrides the default
    # env-root plan, so the env_0 sphere light is NOT auto-replicated — it
    # must be declared as a clone group.
    _SPHERE_LIGHT_SPAWN_PATH = "/World/envs/env_0/sphere_light"
    _SPHERE_LIGHT_DESTINATION_TEMPLATE = "/World/envs/env_{}/sphere_light"

    def __init__(self, cfg: LightingNodeCfg, env: DexProgramEnv) -> None:
        pass

    def setup_scene(self) -> None:
        import isaaclab.sim as sim_utils

        cfg = self.cfg
        dome_cfg = sim_utils.DomeLightCfg(intensity=cfg.dome_intensity, color=cfg.dome_color)
        dome_cfg.func("/World/Light", dome_cfg)
        sphere_cfg = sim_utils.SphereLightCfg(
            radius=cfg.sphere_radius, intensity=cfg.sphere_intensity, color=cfg.sphere_color
        )
        sphere_cfg.func(self._SPHERE_LIGHT_SPAWN_PATH, sphere_cfg)

    def bind_scene(self) -> None:
        """Swap path: authored lights persist with the stage; nothing to
        bind."""

    def clone_groups(self) -> list[tuple[list[str], str]]:
        # The dome light is global and intentionally excluded (no group).
        return [([self._SPHERE_LIGHT_SPAWN_PATH], self._SPHERE_LIGHT_DESTINATION_TEMPLATE)]

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        pass

    def adopt(self) -> None:
        pass  # no tensors, no sim writes: nothing to seed either way


@dataclass(kw_only=True)
class LightingNodeCfg(NodeCfg):
    class_type = LightingNode
    # Initial USD dome-light intensity before visual randomization.
    dome_intensity: float = 1000.0
    # Linear RGB multiplier for the initial dome light.
    dome_color: tuple[float, float, float] = (0.75, 0.75, 0.75)
    # Radius in metres of the initial sphere light.
    sphere_radius: float = 0.4
    # Initial USD sphere-light intensity before visual randomization.
    sphere_intensity: float = 1000.0
    # Linear RGB multiplier for the initial sphere light.
    sphere_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
