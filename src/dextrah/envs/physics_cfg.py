"""Physics presets shared by graph and program environments."""

from dextrah.compat.isaaclab_cfg import PhysxCfg, PresetCfg, configclass
from dextrah.newton.physics_cfg import DextrahMJWarpCfg


@configclass
class DextrahPhysicsCfg(PresetCfg):
    """Physics selection independent of the task and camera renderer."""

    # PhysX contact capacities and bounce threshold used by program scenes.
    physx: PhysxCfg = PhysxCfg(
        bounce_threshold_velocity=0.2,
        gpu_max_rigid_patch_count=16 * 5 * 2**15,
        gpu_max_rigid_contact_count=4 * 2**23,
    )
    # Default physics selection shares the PhysX leaf.
    default: PhysxCfg = physx
    # Newton MuJoCo-Warp physics leaf selected through the backend preset.
    newton_mjwarp: DextrahMJWarpCfg = DextrahMJWarpCfg()
