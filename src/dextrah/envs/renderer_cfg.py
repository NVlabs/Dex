"""Renderer presets of the program environments."""

from dextrah.compat.isaaclab_cfg import (
    IsaacRtxRendererCfg,
    IsaacRtxRendererGlobalSettingsCfg,
    MultiBackendRendererCfg,
    OVRTXRendererCfg,
    configclass,
)
from dextrah.newton.renderer_cfg import DextrahNewtonWarpRendererCfg

_DEXTRAH_ISAAC_RTX_RENDERER_CFG = IsaacRtxRendererCfg(
    global_settings=IsaacRtxRendererGlobalSettingsCfg(
        antialiasing_mode="DLAA",
    )
)


@configclass
class DextrahRendererCfg(MultiBackendRendererCfg):
    """Renderer presets with Dextrah's Isaac RTX defaults on the RTX leaves."""

    # All RTX spellings share DLAA so a preset alias cannot change training images.
    default: IsaacRtxRendererCfg = _DEXTRAH_ISAAC_RTX_RENDERER_CFG
    isaacsim_rtx: IsaacRtxRendererCfg = _DEXTRAH_ISAAC_RTX_RENDERER_CFG
    rtx: IsaacRtxRendererCfg = _DEXTRAH_ISAAC_RTX_RENDERER_CFG
    newton_renderer: DextrahNewtonWarpRendererCfg = DextrahNewtonWarpRendererCfg()
    # Dextrah supplies the scene-to-OVRTX adapter behind the shared renderer interface.
    ovrtx: OVRTXRendererCfg = OVRTXRendererCfg(
        class_type="dextrah.ovrtx.renderer:DextrahOVRTXRenderer"
    )
