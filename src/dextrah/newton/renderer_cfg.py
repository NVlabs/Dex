"""Newton camera capture controls, safe to load on robot deployment hosts."""

from dextrah.compat.isaaclab_cfg import NewtonWarpRendererCfg, configclass


@configclass
class DextrahNewtonWarpRendererCfg(NewtonWarpRendererCfg):
    """Control camera capture independently of the Newton physics profile."""

    class_type: str = "dextrah.newton.renderer:DextrahNewtonWarpRenderer"
    use_cuda_graph: bool = False
    """Capture camera rendering when physics capture is also enabled.

    Eager cameras support stock Newton texture-array replacement during ADR.
    Captured cameras require graph-safe texture updates or fixed textures.
    This does not change physics or fabric-controller capture.
    """
