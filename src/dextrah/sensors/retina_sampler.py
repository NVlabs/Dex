"""The foveated image sampled out of a lens's whole image, as the foveated camera renders it.

The sim's foveated camera traces one ray per retinal sample. A camera that delivers the lens's
whole image (a robot's, or the sim plant's when it stands in for one) is sampled instead: each
sample's direction is turned by the gaze and projected through the lens's calibration onto a
pixel of that image. The directions, the gaze's rotation and the zeros for samples the lens
cannot see are ``isaaclab_fovi``'s, so a policy reads the same foveated image either way.

``fovi`` comes with Isaac Lab's ``fovi`` extra and is imported where a sampler is built, so
this module loads without it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from dextrah.sensors.foveated import (
    RETINA_FIELD_GEOMETRY,
    RETINA_FOV_TYPE,
    RETINA_RADIUS_NORM,
    RETINA_STYLE,
    RETINAL_WINDOW_SIDE,
    FisheyeCalibration,
)

if TYPE_CHECKING:
    from fovi.sensing.coords import SamplingCoords

# Pan, then tilt: the order ``isaaclab_fovi``'s camera turns its retina in.
GAZE_CONVENTION = "pan_tilt"


def gaze_rotations(gaze_angles_deg: torch.Tensor) -> torch.Tensor:
    """The rotations that carry retinal directions into the camera's optical frame.

    Args:
        gaze_angles_deg: (tilt, pan) [deg] from the optical axis, up and left positive,
            shape (B, 2).

    Returns:
        Rotations in the optical frame (x right, y down, z forward), shape (B, 3, 3).
    """
    from fovi.sensing.projection import gaze_rotation

    tilt, pan = torch.deg2rad(gaze_angles_deg).unbind(dim=-1)
    looks_along = torch.stack(
        (-torch.cos(tilt) * torch.sin(pan), -torch.sin(tilt), torch.cos(tilt) * torch.cos(pan)),
        dim=-1,
    )
    return gaze_rotation(looks_along, GAZE_CONVENTION)


def require_pool_res_mult(pool_res_mult: int, *, pool_enabled: bool) -> None:
    """Refuse a pooled retina that is not a whole multiple of the foveated image's side.

    Raises:
        ValueError: ``pool_res_mult`` is not an int of at least 1, or is 1 with pooling on.
    """
    if type(pool_res_mult) is not int or pool_res_mult < 1:
        raise ValueError(f"pool_res_mult must be an int of at least 1, got {pool_res_mult!r}.")
    if pool_enabled and pool_res_mult == 1:
        raise ValueError("pool_res_mult must be greater than 1 when pooling is enabled.")


class RetinaSampler:
    """Samples a calibrated lens's image through the foveated retina at a gaze: one pixel per
    sample, as the sim traces one ray. With its pooling on it reads a retina ``pool_res_mult``
    times as dense per side and averages each block of that many samples a side onto one of
    the foveated image's, which smooths what one pixel per sample aliases. The two keys are the
    foveated camera's own (``isaaclab_fovi``'s ``FoveatedCameraCfg``)."""

    def __init__(
        self,
        *,
        camera_model: FisheyeCalibration,
        cmf_a_deg: float,
        foveated_res: int,
        pool_enabled: bool,
        pool_res_mult: int,
        device: str,
    ) -> None:
        """Build the retina over images of the lens's calibrated size.

        Args:
            camera_model: The lens's calibration.
            cmf_a_deg: The cortical magnification constant [deg].
            foveated_res: The foveated image's side [samples].
            pool_enabled: Whether a denser retina is read and pooled; off reads one pixel
                per sample.
            pool_res_mult: How many times denser per side the pooled retina is.
            device: Where the images and the foveated image live.

        Raises:
            ValueError: ``pool_res_mult`` is not an int of at least 1, or is 1 with pooling on.
        """
        from fovi.sensing.projection import CameraModel
        from fovi.sensing.retina import RetinalTransform

        require_pool_res_mult(pool_res_mult, pool_enabled=pool_enabled)
        camera = CameraModel.from_config(camera_model)
        self.image_size: tuple[int, int] = tuple(camera.image_size)  # (height, width) [px]
        if pool_enabled:
            # The denser retina keeps the magnification, so each block of it covers one
            # sample's patch of the field; k=None pools exactly that block.
            sampling: dict[str, str | float | None] = {
                "sampler": "pooling",
                "res_mult": pool_res_mult,
                "cmf_a_mult": 1.0,
                "k": None,
            }
        else:
            sampling = {"sampler": "grid_nn"}
        transform = RetinalTransform(
            foveated_res,
            start_res=min(self.image_size),
            fov=camera.field_of_view(RETINAL_WINDOW_SIDE, 1.0),
            cmf_a=cmf_a_deg,
            style=RETINA_STYLE,
            fov_type=RETINA_FOV_TYPE,
            field_geometry=RETINA_FIELD_GEOMETRY,
            radius_norm=RETINA_RADIUS_NORM,
            camera_model=camera,
            gaze_convention=GAZE_CONVENTION,
            device=device,
            **sampling,
        )
        transform.to(device).eval().requires_grad_(False)
        self._sampler = transform.sampler
        self.coords: SamplingCoords = self._sampler.coords  # the retina's sampling grid
        # The image centre the gaze turns from, which fovi otherwise builds on the host per
        # call: a host copy that a CUDA graph capture of the policy's tick refuses.
        self._fixation = torch.tensor((0.5, 0.5), device=device)

    @torch.inference_mode()
    def __call__(self, image: torch.Tensor, gaze_angles_deg: torch.Tensor) -> torch.Tensor:
        """Sample the foveated image at a gaze.

        Args:
            image: The lens's frames, shape (B, H, W, 3) uint8, of ``image_size``.
            gaze_angles_deg: (tilt, pan) [deg] from the optical axis, up and left positive,
                shape (B, 2).

        Returns:
            The foveated images, shape (B, res, res, 3) uint8, zero where the lens sees nothing.

        Raises:
            ValueError: The frames are not of the calibrated size.
        """
        if tuple(image.shape[1:3]) != self.image_size:
            raise ValueError(
                f"the retina samples the lens's calibrated {self.image_size} image, got frames "
                f"of {tuple(image.shape[1:3])}"
            )
        samples = self._sampler(
            image.permute(0, 3, 1, 2).contiguous(),
            fix_loc=self._fixation,
            rotation=gaze_rotations(gaze_angles_deg),
        )
        if samples.is_floating_point():
            # A pooled sample is a mean of bytes: round it to the nearest one.
            samples = samples.round().clamp(0, 255).to(torch.uint8)
        return self.coords.as_grid(samples).permute(0, 2, 3, 1).contiguous()
