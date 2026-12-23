"""The Sharpa TacMap source over a clutter: the fingers feel every object of their env."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from dextrah.nodes.scene.clutter_objects import slot_prim_path
from dextrah.nodes.tactile import SharpaTactileSourceNode, SharpaTactileSourceNodeCfg

if TYPE_CHECKING:
    import torch
    from dex_tensors.engine import Ref

    from dextrah.envs.dex_program_env import DexProgramEnv
    from dextrah.nodes.scene.clutter_objects import ClutterObjectSourceNode
    from dextrah.nodes.tactile import TactileSim
    from dextrah.sensors.clutter_tacmap import ClutterTacmap, ClutterTacmapCfg


class _WiredBodyPoses:
    """What a clutter TacMap sensor reads as its objects' poses: the node's wired poses,
    resolved inside the node's stage."""

    def __init__(self, node: ClutterTactileSourceNode) -> None:
        self._node = node

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._node.object_root_pos

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._node.object_root_quat


class ClutterTactileSourceNode(SharpaTactileSourceNode):
    """Per-finger TacMap deformation maps against every object of the env's clutter.

    ``SharpaTactileSourceNode`` with another target: each finger's sensor casts against the
    mesh of each of its env's objects at that object's pose, and a taxel reads the nearest
    object it presses into. The outputs, the reset, the read and the map files are the base
    node's.

    Inputs: ``object_root_pos`` (N, K, 3) and ``object_root_quat`` (N, K, 4) xyzw, the world
    poses of the clutter's K objects per env, in the clutter's slot order. ``object_source``
    is the clutter source, which knows the objects each env holds: a host that builds the
    program without a scene holds no such node, so its names are read at ``setup_scene``.
    """

    def __init__(
        self,
        cfg: ClutterTactileSourceNodeCfg,
        env: DexProgramEnv,
        *,
        object_root_pos: Ref,
        object_root_quat: Ref,
        object_source: ClutterObjectSourceNode,
        sim_io: TactileSim | None = None,
    ) -> None:
        super().__init__(
            cfg,
            env,
            object_root_pos=object_root_pos,
            object_root_quat=object_root_quat,
            sim_io=sim_io,
        )
        self.object_source = object_source

    def _sensor_cfg_type(self) -> type[ClutterTacmapCfg]:
        from dextrah.sensors.clutter_tacmap import ClutterTacmapCfg

        return ClutterTacmapCfg

    def setup_scene(self) -> None:
        super().setup_scene()
        # A sensor loads its objects' meshes when the simulation starts, before the first
        # reset, so it is told which they are here.
        poses = _WiredBodyPoses(self)
        object_names = self.object_source.object_names
        # One authored prim per assigned object: its first env and slot's.
        object_prim_paths: dict[str, str] = {}
        for env_id, row in enumerate(object_names):
            for object_id, name in enumerate(row):
                object_prim_paths.setdefault(name, slot_prim_path(env_id, object_id))
        for sensor in self._sensors:
            sensor.bind_clutter(
                poses, object_names=object_names, object_prim_paths=object_prim_paths
            )

    def _bind_target(self, sensor: ClutterTacmap) -> None:
        """The sensors are bound in ``setup_scene``: the first reset has nothing to add."""


@dataclass(kw_only=True)
class ClutterTactileSourceNodeCfg(SharpaTactileSourceNodeCfg):
    """``target_mesh_prim_expr`` names the prim the clutter's objects live under."""

    class_type = ClutterTactileSourceNode
