"""Explicit-segment recorder for an Isaac Lab simulator viewport."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Protocol

import numpy as np
import torch

from dextrah.training.video.segment_recorder import SegmentVideoRecorder

if TYPE_CHECKING:
    from isaaclab.envs import DirectRLEnvCfg

# Isaac Lab's RTX renderer sets this process-wide switch when a headless run spawns a camera
# without an RGB data type (isaaclab_isaacsim IsaacRtxRenderer.create_render_data). It skips the
# color pass of every render product, the viewport included.
DISABLE_COLOR_RENDER_SETTING = "/rtx/sdg/force/disableColorRender"


def configure_viewport_capture(env_cfg: DirectRLEnvCfg) -> None:
    """Configure the Kit visualizer used for on-demand RGB capture."""
    viewer = env_cfg.viewer
    width, height = viewer.resolution
    from isaaclab.visualizers import VisualizerCfg
    from isaaclab_visualizers.kit import KitBackendCfg

    origin_type = viewer.origin_type
    origin_track_path = None
    if origin_type in ("asset_root", "asset_body"):
        if not viewer.asset_name:
            raise ValueError(f"viewer.origin_type={origin_type!r} requires viewer.asset_name.")
        origin_track_path = viewer.asset_name
        if origin_type == "asset_body":
            if not viewer.body_name:
                raise ValueError(f"viewer.origin_type={origin_type!r} requires viewer.body_name.")
            origin_track_path = f"{viewer.asset_name}/{viewer.body_name}"
        origin_type = "asset"

    configs = env_cfg.sim.visualizer_cfgs
    if configs is None:
        configs = []
    elif not isinstance(configs, list):
        configs = [configs]
    kit_configs = [cfg for cfg in configs if isinstance(cfg.backend, KitBackendCfg)]
    if len(kit_configs) > 1:
        raise ValueError("Viewport evaluation requires exactly one Kit visualizer.")
    if kit_configs:
        visualizer = kit_configs[0]
    else:
        from isaaclab.app.settings_manager import get_settings_manager

        # Preserve the launched window/livestream instead of disabling its update pump.
        visualizer = VisualizerCfg(
            backend=KitBackendCfg(), headless=not get_settings_manager().get("/isaaclab/has_gui")
        )
        configs = [*configs, visualizer]
    visualizer.window.size = (width, height)
    visualizer.eye = viewer.eye
    visualizer.lookat = viewer.lookat
    visualizer.backend.origin_type = origin_type
    visualizer.backend.origin_track_path = origin_track_path
    visualizer.backend.origin_env_index = viewer.env_index
    env_cfg.sim.visualizer_cfgs = configs


class ViewportViewerConfig(Protocol):
    """Viewer settings needed to restore the selected camera pose."""

    origin_type: str
    env_index: int
    eye: tuple[float, float, float]
    lookat: tuple[float, float, float]


class ViewportEnvironmentConfig(Protocol):
    """Environment config surface used by the recorder."""

    viewer: ViewportViewerConfig


class ViewportScene(Protocol):
    """Scene data needed to resolve environment-relative camera poses."""

    env_origins: torch.Tensor


class ViewportVisualizerBackendConfig(Protocol):
    """Visualizer identity used to select the evaluation capture source."""

    visualizer_type: str


class ViewportVisualizerConfig(Protocol):
    """Visualizer backend used to select the evaluation capture source."""

    backend: ViewportVisualizerBackendConfig


class ViewportVisualizer(Protocol):
    """Public visualizer capture surface used by the evaluation recorder."""

    cfg: ViewportVisualizerConfig

    def render_rgb_array(self) -> np.ndarray: ...

    def set_camera_view(
        self, eye: tuple[float, float, float], target: tuple[float, float, float]
    ) -> None: ...


class ViewportSimulationContext(Protocol):
    """Public simulation operation used to update active visualizers."""

    visualizers: list[ViewportVisualizer]

    def render(self) -> None: ...


def capture_viewport_frame(
    sim: ViewportSimulationContext, visualizer: ViewportVisualizer
) -> np.ndarray:
    """Synchronize physics poses before an on-demand viewport capture."""
    # A capture may fall between render intervals or after an end-of-step reset.
    # Kit's RGB reader alone does not run the physics backend's pre-render hooks.
    sim.render()
    return visualizer.render_rgb_array()


class ViewportRenderable(Protocol):
    """Environment surface required by :class:`ViewportVideoRecorder`."""

    step_dt: float
    cfg: ViewportEnvironmentConfig
    scene: ViewportScene
    sim: ViewportSimulationContext


class ViewportVideoRecorder(SegmentVideoRecorder):
    """Record one reward-free viewport stream during an evaluation segment."""

    def __init__(
        self,
        env: ViewportRenderable,
        *,
        save_dir: str,
        num_timesteps_to_record: int,
        upload_to_wandb: bool,
    ) -> None:
        visualizers = [v for v in env.sim.visualizers if v.cfg.backend.visualizer_type == "kit"]
        if len(visualizers) != 1:
            raise ValueError("ViewportVideoRecorder requires exactly one Kit visualizer.")
        self.visualizer = visualizers[0]
        super().__init__(
            env,
            save_dir=save_dir,
            num_timesteps_to_record=num_timesteps_to_record,
            upload_to_wandb=upload_to_wandb,
        )
        self.env = env
        self.video_path = os.path.join(self.latest_dir, "viewport_latest.mp4")
        # Whether the active segment switched RTX color rendering back on (_prepare_recording).
        self._color_render_was_disabled = False

    def _prepare_recording(self) -> dict[str, str]:
        """Aim the viewport, switch RTX color rendering back on and warm up the capture.

        A headless scene with any camera that renders no RGB has RTX color rendering switched
        off for the whole process, which blacks out the viewport too. The segment switches it back
        on, and _clear_recording restores the switch when the segment ends or is aborted.
        """
        # Isaac Lab is imported at the call, as the module's other Kit imports are.
        from isaaclab.app.settings_manager import get_settings_manager

        eye, target = self._resolve_camera_view()
        self.visualizer.set_camera_view(eye=eye, target=target)
        settings = get_settings_manager()
        self._color_render_was_disabled = bool(settings.get(DISABLE_COLOR_RENDER_SETTING))
        if self._color_render_was_disabled:
            settings.set(DISABLE_COLOR_RENDER_SETTING, False)
        # Initialize the lazy capture product before collecting the first frame.
        capture_viewport_frame(self.env.sim, self.visualizer)
        return {"viewport": self.video_path}

    def _frames_for_step(self) -> dict[str, np.ndarray]:
        rgb = capture_viewport_frame(self.env.sim, self.visualizer)
        if not isinstance(rgb, np.ndarray):
            raise TypeError(
                "visualizer.render_rgb_array() must return a numpy array for viewport "
                f"recording, got {type(rgb).__name__}."
            )
        if rgb.ndim != 3 or rgb.shape[2] not in (3, 4) or rgb.dtype != np.uint8:
            raise ValueError(
                "visualizer.render_rgb_array() must return an HWC uint8 RGB or RGBA array, "
                f"got shape={rgb.shape}, dtype={rgb.dtype}."
            )
        return {"viewport": rgb[..., :3]}

    def end_recording(self, *, wandb_step: int) -> str:
        """Commit the viewport MP4 and optionally upload it."""
        files = self._finish_recording(wandb_step=wandb_step)
        print(f"[ViewportVideoRecorder] saved {self.video_path}")
        return files["viewport"]

    def _clear_recording(self) -> None:
        """Put the RTX color switch back the way _prepare_recording found it."""
        if self._color_render_was_disabled:
            from isaaclab.app.settings_manager import get_settings_manager

            get_settings_manager().set(DISABLE_COLOR_RENDER_SETTING, True)
        self._color_render_was_disabled = False

    def _resolve_camera_view(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Resolve the configured viewer pose into world coordinates."""
        viewer = self.env.cfg.viewer
        if viewer.origin_type == "world":
            origin = np.zeros(3, dtype=np.float64)
        elif viewer.origin_type == "env":
            env_origins = self.env.scene.env_origins
            if env_origins.ndim != 2 or env_origins.shape[1] != 3:
                raise ValueError(
                    "env.scene.env_origins must have shape (num_envs, 3), "
                    f"got {tuple(env_origins.shape)}."
                )
            if not 0 <= viewer.env_index < env_origins.shape[0]:
                raise ValueError(
                    f"viewer.env_index={viewer.env_index} is outside "
                    f"num_envs={env_origins.shape[0]}."
                )
            origin = env_origins[viewer.env_index].detach().cpu().numpy()
        else:
            raise ValueError(
                "Evaluation viewport recording supports viewer origin_type "
                f"'env' or 'world', got {viewer.origin_type!r}."
            )

        relative_eye = np.asarray(viewer.eye, dtype=np.float64)
        relative_target = np.asarray(viewer.lookat, dtype=np.float64)
        if relative_eye.shape != (3,) or relative_target.shape != (3,):
            raise ValueError(
                "viewer.eye and viewer.lookat must each contain three coordinates, "
                f"got {relative_eye.shape} and {relative_target.shape}."
            )
        eye = tuple(float(value) for value in origin + relative_eye)
        target = tuple(float(value) for value in origin + relative_target)
        return eye, target
