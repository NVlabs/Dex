"""Each world's environment map behind the scene of a Newton camera.

Newton's renderers light the scene with a directional light and have no dome light, so a ray
that hits nothing carries the camera's clear color. Here that ray reads its world's
environment map where it points. A world's map, its rotation and its gain are its own, as an
RTX renderer's dome light is its env's, and the maps are stored once however many worlds read
them. A map shows behind the scene and does not light it.
"""

import numpy as np
import warp as wp

# Newton packs a pixel as ABGR and writes opaque alpha where a ray hits geometry.
_ALPHA_SHIFT = 24
OPAQUE = 0xFF000000
# The maps are stored as the camera's color image is, display-encoded, here by this power
# law: a gain g on the light is then the factor g ** (1 / DISPLAY_GAMMA) on a stored pixel.
DISPLAY_GAMMA = 2.2
# The intensity of an RTX dome light that shows an HDR map about as bright as gain 1 does:
# over the backgrounds of OVRTX's frames of the same draws, the median is near 1185.
DOME_INTENSITY_AT_UNIT_GAIN = 1200.0


def display_encoded(image: np.ndarray) -> np.ndarray:
    """A linear RGB image of shape (rows, columns, 3) as display-encoded half-float RGBA.
    A value above 1 stays above 1, for a gain below 1 to bring into range."""
    rows, columns, _ = image.shape
    encoded = np.ones((rows, columns, 4), dtype=np.float16)
    encoded[..., :3] = np.clip(image, 0.0, None) ** (1.0 / DISPLAY_GAMMA)
    return encoded


def dome_light_gain(intensity: np.ndarray) -> np.ndarray:
    """The gains that show HDR maps as RTX dome lights of these intensities do."""
    return intensity / DOME_INTENSITY_AT_UNIT_GAIN


@wp.func
def sample_environment_map(
    maps: wp.Texture2D,
    world_map: int,
    map_count: int,
    map_rows: int,
    direction: wp.vec3f,
    gain: float,
) -> wp.uint32:
    """One stacked map's color along a direction in the map's frame, packed as Newton's
    opaque ABGR pixel. An unrotated map shows its middle column along -x, and u grows
    toward +y."""
    x, y, z = direction[0], direction[1], direction[2]
    u = wp.atan2(y, -x) * (0.5 / wp.pi) + 0.5
    v = 0.5 - wp.atan2(z, wp.sqrt(x * x + y * y)) / wp.pi
    # Half a texel inside the map's own rows, so the filter reads no neighbour's.
    edge = 0.5 / float(map_rows)
    v = (float(world_map) + wp.clamp(v, edge, 1.0 - edge)) / float(map_count)
    rgb = wp.texture_sample(maps, wp.vec2f(u, v), dtype=wp.vec4f)
    red = wp.uint32(wp.clamp(rgb[0] * gain, 0.0, 1.0) * 255.0 + 0.5)
    green = wp.uint32(wp.clamp(rgb[1] * gain, 0.0, 1.0) * 255.0 + 0.5)
    blue = wp.uint32(wp.clamp(rgb[2] * gain, 0.0, 1.0) * 255.0 + 0.5)
    return wp.uint32(OPAQUE) | (blue << wp.uint32(16)) | (green << wp.uint32(8)) | red


@wp.kernel(enable_backward=False)
def _fill_missed_rays(
    color: wp.array3d(dtype=wp.uint32),
    camera_transforms: wp.array(dtype=wp.transformf),
    camera_rays: wp.array4d(dtype=wp.vec3f),
    maps: wp.Texture2D,
    map_count: int,
    map_rows: int,
    world_map: wp.array(dtype=wp.int32),
    world_rotation: wp.array(dtype=wp.quatf),
    world_gain: wp.array(dtype=wp.float32),
):
    world, row, column = wp.tid()
    # A miss carries the clear color, whose alpha the renderer cleared.
    if color[world, row, column] >> wp.uint32(_ALPHA_SHIFT) != wp.uint32(0):
        return
    direction = camera_rays[row, column, 0, 1]
    # A padded ray has no direction: it belongs to no pixel the camera reads.
    if wp.length_sq(direction) == 0.0:
        return
    direction_w = wp.transform_vector(camera_transforms[world], direction)
    color[world, row, column] = sample_environment_map(
        maps,
        world_map[world],
        map_count,
        map_rows,
        wp.quat_rotate_inv(world_rotation[world], direction_w),
        world_gain[world],
    )


class EnvironmentMaps:
    """Display-encoded equirectangular maps, and the one each world shows.

    A world starts on map 0, unrotated, at gain 1.

    Args:
        images: RGBA maps of one shape (rows, columns, 4) and one data type, their horizon
            at half height.
        num_worlds: How many worlds the cameras render.
        device: The cameras' device.

    Raises:
        ValueError: The maps differ in size.
    """

    def __init__(self, images: list[np.ndarray], num_worlds: int, device: str) -> None:
        shapes = {image.shape for image in images}
        if len(shapes) != 1:
            raise ValueError(f"The environment maps differ in size: {sorted(shapes)}")
        self._count = len(images)
        self._rows = images[0].shape[0]
        self._maps = wp.Texture2D(
            np.concatenate(images, axis=0),
            address_mode_u=wp.TextureAddressMode.WRAP,
            device=device,
        )
        # Host copies, edited at a reset and uploaded whole into the arrays the fill reads:
        # the arrays keep their memory, so a captured camera task sees the new values.
        self._map = np.zeros(num_worlds, dtype=np.int32)
        self._rotation = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (num_worlds, 1))
        self._stored_gain = np.ones(num_worlds, dtype=np.float32)
        self._world_map = wp.array(self._map, dtype=wp.int32, device=device, copy=True)
        self._world_rotation = wp.array(self._rotation, dtype=wp.quatf, device=device, copy=True)
        self._world_gain = wp.array(self._stored_gain, dtype=wp.float32, device=device, copy=True)

    def assign(
        self, worlds: np.ndarray, maps: np.ndarray, rotations_xyzw: np.ndarray, gains: np.ndarray
    ) -> None:
        """Give worlds their map, its rotation and its gain.

        Args:
            worlds: The worlds, shape (n,).
            maps: Each world's map, by its place among the images, shape (n,).
            rotations_xyzw: Each map's rotation in the world, as a dome light's orientation,
                shape (n, 4).
            gains: Each map's gain on its light, shape (n,).

        Raises:
            ValueError: A map names no image.
        """
        if maps.size and (maps.min() < 0 or maps.max() >= self._count):
            raise ValueError(
                f"Environment maps {maps.min()} to {maps.max()} were assigned; there are "
                f"{self._count}"
            )
        self._map[worlds] = maps
        self._rotation[worlds] = rotations_xyzw
        self._stored_gain[worlds] = gains ** (1.0 / DISPLAY_GAMMA)
        self._world_map.assign(self._map)
        self._world_rotation.assign(self._rotation)
        self._world_gain.assign(self._stored_gain)

    def fill(self, color: wp.array, camera_transforms: wp.array, camera_rays: wp.array) -> None:
        """Write each world's map into the pixels of ``color`` whose alpha is zero, in place.

        Args:
            color: Newton's ABGR color image, shape (worlds, rows, columns).
            camera_transforms: Each world's camera pose in the world, shape (worlds,).
            camera_rays: Each pixel's origin and direction in the camera frame, shared by
                every world, shape (rows, columns, 1, 2).
        """
        wp.launch(
            _fill_missed_rays,
            color.shape,
            [
                color,
                camera_transforms,
                camera_rays,
                self._maps,
                self._count,
                self._rows,
                self._world_map,
                self._world_rotation,
                self._world_gain,
            ],
            device=color.device,
        )
