"""Validate Newton camera capture and expose its policy to texture randomization.

Rendering, query capture, output conversion, PPISP, and cleanup are upstream-owned.
"""

import logging

from isaaclab.physics import PhysicsManager
from isaaclab.sim import SimulationContext
from isaaclab_newton.physics import NewtonCfg
from isaaclab_newton.renderers.newton_warp_renderer import NewtonWarpRenderer

logger = logging.getLogger(__name__)


class DextrahNewtonWarpRenderer(NewtonWarpRenderer):
    """Keep camera tasks eager unless camera capture is explicitly requested."""

    @property
    def camera_graph_capturable(self) -> bool:
        """Whether camera tasks may capture their current render buffers."""
        return self.cfg.use_cuda_graph and self.backend.model.tri_count == 0

    def initialize(self) -> None:
        physics_cfg = SimulationContext.instance().cfg.physics
        physics_capture = isinstance(physics_cfg, NewtonCfg) and physics_cfg.use_cuda_graph
        if self.cfg.use_cuda_graph:
            if not physics_capture:
                raise ValueError(
                    "Newton camera CUDA capture requires Newton physics CUDA capture in the qualified configuration. "
                    "Set env.renderer_cfg.use_cuda_graph=False for eager cameras."
                )
            if "cuda" not in PhysicsManager.get_device():
                raise ValueError("Newton camera CUDA capture requires a CUDA device.")
        super().initialize()
        if self.cfg.use_cuda_graph and not self.camera_graph_capturable:
            raise ValueError(
                "Newton camera CUDA capture does not support deformable triangle refits."
            )
        logger.info(
            "Newton CUDA capture requested: physics=%s, cameras=%s (fabric is configured separately)",
            physics_capture,
            self.cfg.use_cuda_graph,
        )
