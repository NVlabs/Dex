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
            cfg=GroundPlaneCfg(
                color=(0.5, 0.5, 0.5), size=(100.0, 100.0), visible=self.cfg.visible
            ),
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
    # False keeps the collider and draws nothing, for cameras that see the dome light there.
    visible: bool


SHARED_DOME_LIGHT_PATH = "/World/Light"
# A scene partition is a token on a light and a primvar on geometry; an env's cameras
# render the prims of their own partition and the prims of none.
PARTITION_ATTRIBUTE = "omni:scenePartition"
# RTX renders fewer lights than this across every scene partition.
RTX_LIGHT_LIMIT = 1 << 14
ENV_DOME_LIGHT_TEMPLATE = "/World/DomeLights/env_{}"


def dome_light_paths(per_env: bool, num_envs: int) -> tuple[str, ...]:
    """The rig's dome lights: each env's own, by env, or the one every env shares.

    Args:
        per_env: Whether each env has its own dome light (``LightingNodeCfg.dome_per_env``).
        num_envs: How many envs.
    """
    if per_env:
        return tuple(ENV_DOME_LIGHT_TEMPLATE.format(env_id) for env_id in range(num_envs))
    return (SHARED_DOME_LIGHT_PATH,)


class LightingNode(IdempotentPrivilegedNode):
    """Dome + sphere lights.
    Pure USD authoring — no tensors, nothing to reset. Pre-clone: the dome
    lights are outside the env hierarchy (``dome_light_paths``), the sphere
    light is a template at env_0 replicated via clone_groups()."""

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
        dome_paths = dome_light_paths(cfg.dome_per_env, self.info.num_envs)
        if cfg.dome_per_env:
            from pxr import Sdf

            # Each env's dome and sphere light. A dome light's scene partition keeps it to
            # its env under OVRTX; Isaac RTX shows every env every dome light.
            lights = 2 * len(dome_paths)
            if lights >= RTX_LIGHT_LIMIT:
                raise ValueError(
                    f"The rig would author {lights} lights for {len(dome_paths)} envs; RTX "
                    f"renders fewer than {RTX_LIGHT_LIMIT}. Reduce the env count."
                )
            for env_id, path in enumerate(dome_paths):
                dome = dome_cfg.func(path, dome_cfg)
                dome.CreateAttribute(PARTITION_ATTRIBUTE, Sdf.ValueTypeNames.Token).Set(
                    f"env_{env_id}"
                )
        else:
            dome_cfg.func(dome_paths[0], dome_cfg)
        sphere_cfg = sim_utils.SphereLightCfg(
            radius=cfg.sphere_radius, intensity=cfg.sphere_intensity, color=cfg.sphere_color
        )
        sphere_cfg.func(self._SPHERE_LIGHT_SPAWN_PATH, sphere_cfg)

    def bind_scene(self) -> None:
        """Swap path: authored lights persist with the stage; nothing to
        bind."""

    def clone_groups(self) -> list[tuple[list[str], str]]:
        # The dome lights are outside the env hierarchy and intentionally excluded (no group).
        return [([self._SPHERE_LIGHT_SPAWN_PATH], self._SPHERE_LIGHT_DESTINATION_TEMPLATE)]

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        pass

    def adopt(self) -> None:
        pass  # no tensors, no sim writes: nothing to seed either way


@dataclass(kw_only=True)
class LightingNodeCfg(NodeCfg):
    class_type = LightingNode
    # True authors one dome light per env, each in its env's scene partition, which only
    # OVRTX keeps to that env; False authors the one every env shares.
    dome_per_env: bool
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
