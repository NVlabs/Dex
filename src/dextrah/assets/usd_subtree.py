"""Spawn one prim subtree directly from a USD file."""

import os
import tempfile
from contextlib import nullcontext
from dataclasses import MISSING
from typing import TYPE_CHECKING

from filelock import FileLock
from isaaclab.sim.spawners.spawner_cfg import RigidObjectSpawnerCfg
from isaaclab.sim.utils import clone
from isaaclab.utils.assets import check_file_path, retrieve_file_path
from isaaclab.utils.configclass import configclass

if TYPE_CHECKING:
    from pxr import Usd


@clone
def spawn_from_usd_subtree(
    prim_path: str,
    cfg: "UsdSubtreeFileCfg",
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs: bool,
) -> "Usd.Prim":
    """Reference ``cfg.source_prim_path`` at ``prim_path`` and apply rigid properties."""
    del kwargs

    import isaaclab.sim as sim_utils
    from isaaclab.sim import schemas
    from isaaclab.sim.utils.stage import get_current_stage
    from pxr import Usd, UsdPhysics

    stage = get_current_stage()
    world_size = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    lock = (
        FileLock(os.path.join(tempfile.gettempdir(), "isaaclab_usd_spawn.lock"))
        if world_size > 1
        else nullcontext()
    )
    with lock:
        file_status = check_file_path(cfg.usd_path)
        if file_status == 0:
            raise FileNotFoundError(f"USD file not found at path: {cfg.usd_path!r}")
        if file_status == 2:
            usd_path = retrieve_file_path(cfg.usd_path, force_download=False)
        else:
            usd_path = cfg.usd_path

        source_stage = Usd.Stage.Open(usd_path)
        if source_stage is None:
            raise RuntimeError(f"Failed to open USD file: {usd_path!r}")
        source_prim = source_stage.GetPrimAtPath(cfg.source_prim_path)
        if not source_prim.IsValid():
            raise ValueError(
                f"USD source prim {cfg.source_prim_path!r} does not exist in {usd_path!r}"
            )

        prim = sim_utils.create_prim(
            prim_path,
            prim_type="Xform",
            translation=translation,
            orientation=orientation,
            scale=cfg.scale,
            stage=stage,
        )
        if not prim.GetReferences().AddReference(usd_path, cfg.source_prim_path):
            raise RuntimeError(
                f"Failed to reference {cfg.source_prim_path!r} from {usd_path!r} at {prim_path!r}"
            )

    if cfg.rigid_props is not None:
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            schemas.modify_rigid_body_properties(prim_path, cfg.rigid_props, stage)
        else:
            schemas.define_rigid_body_properties(prim_path, cfg.rigid_props, stage)
    if cfg.collision_props is not None:
        schemas.modify_collision_properties(prim_path, cfg.collision_props, stage)
    if cfg.mass_props is not None:
        if prim.HasAPI(UsdPhysics.MassAPI):
            schemas.modify_mass_properties(prim_path, cfg.mass_props, stage)
        else:
            schemas.define_mass_properties(prim_path, cfg.mass_props, stage)

    return prim


@configclass
class UsdSubtreeFileCfg(RigidObjectSpawnerCfg):
    """Spawner config for referencing one prim from a larger USD stage."""

    func = spawn_from_usd_subtree
    usd_path: str = MISSING
    source_prim_path: str = MISSING
    scale: tuple[float, float, float] | None = None
