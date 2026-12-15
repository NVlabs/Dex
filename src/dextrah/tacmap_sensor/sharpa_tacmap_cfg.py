# Copyright 2025 Sharpa Group
# Modified by NVIDIA CORPORATION & AFFILIATES for the local TacMap adapter.
# Upstream portions: Apache-2.0; see LICENSE and NOTICE.

"""Configuration for the Sharpa TacMap tactile ray-cast sensor."""

from dataclasses import MISSING

from isaaclab.sensors.ray_caster.ray_caster_cfg import RayCasterCfg
from isaaclab.utils.configclass import configclass

from dextrah.tacmap_sensor.sharpa_tacmap import SharpaTacmap


@configclass
class SharpaTacmapCfg(RayCasterCfg):
    """Sharpa TacMap tactile sensor config.

    The sensor mounts on one elastomer rigid body and casts TacMap surface
    rays against the manipulated object's mesh. The output image is the
    TacMap ``distance_along_normal`` uint8 deformation map.
    """

    class_type: type = SharpaTacmap

    points_npy: str = MISSING
    normals_npy: str = MISSING
    resolution_step: int = 1

    data_types: list[str] = ["distance_along_normal"]
    mesh_prim_paths: list[str] = MISSING

    correction_scale: float = 1e-3
    pts_offsets: float = 0.0
    max_distance: float = 0.015
    cpd_max_dist: float = 0.5
    blur: bool = True
