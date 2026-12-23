"""Pinned IsaacLab OVRTX renderer owning the visual-update adapter's lifetime."""

from typing import TYPE_CHECKING

from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer
from isaaclab_ov.renderers.ovrtx_renderer_cfg import OVRTXRendererCfg

from dextrah.ovrtx.scene_updates import OVRTXSceneUpdates

if TYPE_CHECKING:
    from isaaclab.sim import SimulationContext


class DextrahOVRTXRenderer(OVRTXRenderer):
    """Own the sampler adapter alongside this renderer's scene bindings."""

    def __init__(self, cfg: OVRTXRendererCfg, *, sim: "SimulationContext") -> None:
        super().__init__(cfg, sim=sim)
        self._scene_updates: OVRTXSceneUpdates | None = None

    @property
    def scene_updates(self) -> OVRTXSceneUpdates:
        """Get the sampler adapter after IsaacLab has initialized the scene."""
        if self._scene_updates is None:
            self._scene_updates = OVRTXSceneUpdates(self)
        return self._scene_updates

    def close(self) -> None:
        super().close()
        if self._scene_updates is not None:
            self._scene_updates.close()
            self._scene_updates = None
