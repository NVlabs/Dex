"""Isaac Lab camera sensor that can be re-posed in its parent link's frame.

Isaac Lab's ``Camera`` only writes world-space poses. A camera riding a robot
link is authored as a child prim of that link, so its randomization is a
local-frame write: the parent link moves with physics and the offset must stay
put. This subclass adds that write through the sensor's own frame view, on
whichever physics backend is active. Training-only (imports Isaac Lab at module
level); the program camera source imports it lazily.

Isaac Lab floor: the frame view's ``xform_local_space_writer`` arrived in Isaac
Lab develop at ``69888c34`` (2026-07-07). The Isaac Lab revision ``deps.toml``
pins includes it; an older checkout fails loud on the first pose write instead
of at Kit launch.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch
import warp as wp
from isaaclab.sensors import Camera, CameraCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import convert_camera_frame_orientation_convention

# Isaac Lab develop commit that introduced FrameView.xform_local_space_writer.
LOCAL_POSE_WRITER_ISAACLAB_COMMIT = "69888c34 (2026-07-07)"


class MountedCamera(Camera):
    """Camera with a local-frame pose setter for link-mounted use."""

    def set_local_poses(
        self,
        translations: torch.Tensor,
        orientations: torch.Tensor,
        env_ids: Sequence[int] | torch.Tensor | None = None,
        convention: Literal["opengl", "ros", "world"] = "ros",
    ) -> None:
        """Set the camera pose relative to its parent prim.

        Mirrors :meth:`Camera.set_world_poses`: the orientation arrives in the
        given camera convention and is converted to the OpenGL frame the USD
        camera prim is authored in.

        Args:
            translations: Local translations, shape (N, 3).
            orientations: Local XYZW quaternions in ``convention``, shape (N, 4).
            env_ids: Camera indices to update; None updates all.
            convention: Convention ``orientations`` are expressed in.
        """
        # Compatibility boundary with the installed Isaac Lab, see the module docstring.
        if not hasattr(self._view, "xform_local_space_writer"):
            raise RuntimeError(
                "MountedCamera.set_local_poses needs FrameView.xform_local_space_writer, "
                f"added to Isaac Lab develop in {LOCAL_POSE_WRITER_ISAACLAB_COMMIT}; the "
                "installed Isaac Lab predates it. Install the Isaac Lab revision deps.toml "
                "pins (README.md, Installation)."
            )
        translations = translations.to(device=self._device, dtype=torch.float32).reshape(-1, 3)
        orientations = orientations.to(device=self._device, dtype=torch.float32).reshape(-1, 4)
        orientations = convert_camera_frame_orientation_convention(
            orientations, origin=convention, target="opengl"
        )
        with self._view.xform_local_space_writer() as writer:
            writer.set_poses(
                wp.from_torch(translations.contiguous(), dtype=wp.vec3f),
                wp.from_torch(orientations.contiguous(), dtype=wp.vec4f),
                self._resolve_env_ids_wp(env_ids),
            )


@configclass
class MountedCameraCfg(CameraCfg):
    """CameraCfg whose sensor is a :class:`MountedCamera`."""

    class_type: type = MountedCamera
