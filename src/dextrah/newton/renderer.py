"""Validate Newton camera capture and expose its policy to texture randomization.

Rendering, query capture, output conversion, PPISP, and cleanup are upstream-owned.
"""

import logging

from isaaclab.sim import SimulationContext
from isaaclab_newton.physics import NewtonCfg
from isaaclab_newton.renderers.newton_warp_renderer import NewtonWarpRenderer, RenderData

from dextrah.newton.environment_maps import OPAQUE, EnvironmentMaps

logger = logging.getLogger(__name__)


class DextrahNewtonWarpRenderer(NewtonWarpRenderer):
    """Keep camera tasks eager unless camera capture is explicitly requested, and show the
    environment maps a scene node hands over (``show_environment_maps``)."""

    # The maps a scene node handed over, and that node's name; None shows the clear color.
    _environment_maps: EnvironmentMaps | None = None
    _maps_shown_for: str | None = None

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
            if "cuda" not in SimulationContext.instance().device:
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

    def show_environment_maps(self, maps: EnvironmentMaps, *, shown_for: str) -> None:
        """Show each world's environment map where its camera's ray misses the scene, in the
        camera's own render task, from the next render on.

        Args:
            maps: The maps and the one each world shows; whoever holds them re-assigns them.
            shown_for: The scene node the maps are shown for. Its maps replace its earlier
                ones, as when a swapped-in program builds the node anew.

        Raises:
            RuntimeError: Another node's maps are shown: a renderer shows one background.
        """
        if self._environment_maps is not None and self._maps_shown_for != shown_for:
            raise RuntimeError(
                f"The Newton renderer shows the environment maps of {self._maps_shown_for!r}; "
                f"{shown_for!r} cannot show its own behind the same scene."
            )
        if maps is not self._environment_maps:
            # A captured camera task holds the arrays of the maps its fill was recorded with,
            # or no fill at all: every camera records its render anew.
            for render_data in self._render_datas:
                render_data.graph = None
        self._environment_maps = maps
        self._maps_shown_for = shown_for

    def render(self, render_data: RenderData) -> None:
        if self._environment_maps is not None and render_data.clear_color & OPAQUE:
            # Transparent where a ray misses, which is how the fill tells a miss from a hit.
            # This is the camera's first render under the maps, before its task is captured:
            # showing them dropped every task captured with the opaque clear color, whose
            # fill would never run.
            render_data.clear_color &= ~OPAQUE
        super().render(render_data)

    def _launch_render(self, render_data: RenderData) -> None:
        super()._launch_render(render_data)
        if self._environment_maps is None:
            return
        color = render_data.outputs.color_image
        if color is not None:
            self._environment_maps.fill(
                color, render_data.camera_transforms, render_data.camera_rays
            )
