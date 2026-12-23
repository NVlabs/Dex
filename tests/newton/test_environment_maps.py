"""Environment maps on a Newton camera: which pixels read a map, which map, and where from."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

wp = pytest.importorskip("warp")

from dextrah.newton.environment_maps import (  # noqa: E402
    OPAQUE,
    EnvironmentMaps,
    display_encoded,
)

RED, GREEN, BLUE = 0xFF, 0xFF00, 0xFF0000
# The pixel Newton writes for a hit: opaque, with a color no part of a map has.
HIT = OPAQUE | 0x123456
UNTURNED = (0.0, 0.0, 0.0, 1.0)


def _map_pixels() -> np.ndarray:
    """Red in the half of the map right of its middle column, green in its upper half: a
    direction's color tells which side of each it reads."""
    pixels = np.zeros((8, 16, 4), dtype=np.float32)
    pixels[:, 8:, 0] = 1.0
    pixels[:4, :, 1] = 1.0
    pixels[..., 3] = 1.0
    return pixels


def _plain(red: float, green: float, blue: float) -> np.ndarray:
    """A map of one color."""
    pixels = np.ones((4, 8, 4), dtype=np.float32)
    pixels[..., :3] = (red, green, blue)
    return pixels


def _fill(
    maps: EnvironmentMaps,
    directions: list[tuple[float, float, float]],
    *,
    worlds: int = 1,
    camera_turn_deg: float = 0.0,
) -> list[list[int]]:
    """Each world's pixels of one camera row after the fill: one missed ray per direction,
    in the frame of a camera turned ``camera_turn_deg`` about world z."""
    rays = np.zeros((1, len(directions), 1, 2, 3), dtype=np.float32)
    rays[0, :, 0, 1] = directions
    half = np.deg2rad(camera_turn_deg) / 2.0
    transform = [(0.0, 0.0, 0.0, 0.0, 0.0, np.sin(half), np.cos(half))] * worlds
    color = wp.zeros((worlds, 1, len(directions)), dtype=wp.uint32, device="cpu")
    maps.fill(
        color,
        wp.array(transform, dtype=wp.transformf, device="cpu"),
        wp.array(rays, dtype=wp.vec3f, device="cpu"),
    )
    return color.numpy()[:, 0].tolist()


def _turned(maps: EnvironmentMaps, rotation: Rotation) -> EnvironmentMaps:
    """``maps`` with world 0's map turned by ``rotation``."""
    maps.assign(np.array([0]), np.array([0]), rotation.as_quat()[None], np.ones(1))
    return maps


def test_a_missed_ray_reads_its_map_where_it_points() -> None:
    # Along -x an unturned map shows its middle column; +y is to its right, and up is its
    # upper half.
    [[left_down, right_down, left_up, right_up]] = _fill(
        EnvironmentMaps([_map_pixels()], 1, "cpu"),
        [(-1, -1, -1), (-1, 1, -1), (-1, -1, 1), (-1, 1, 1)],
    )

    assert left_down == OPAQUE
    assert right_down == OPAQUE | RED
    assert left_up == OPAQUE | GREEN
    assert right_up == OPAQUE | GREEN | RED


def test_a_map_turns_with_its_rotation_and_stays_put_under_the_camera() -> None:
    directions = [(-1, -0.5, -1), (-1, 0.5, -1)]
    quarter_turn = Rotation.from_euler("z", 90.0, degrees=True)

    # A quarter turn about world z carries the red half from +y round to -x and -y.
    turned = _turned(EnvironmentMaps([_map_pixels()], 1, "cpu"), quarter_turn)
    assert _fill(turned, directions) == [[OPAQUE | RED, OPAQUE | RED]]
    # The same rays in a camera turned half round point along +x, where an unturned map
    # shows its two ends: its right one, red, toward +y.
    unturned = EnvironmentMaps([_map_pixels()], 1, "cpu")
    assert _fill(unturned, directions, camera_turn_deg=180.0) == [[OPAQUE | RED, OPAQUE]]


def test_a_map_tips_over_with_a_rotation_off_the_vertical() -> None:
    # A quarter turn about world y lays the map's zenith along +x and its nadir along -x,
    # as a dome light so oriented shows them; +y stays the map's right.
    tipped = _turned(
        EnvironmentMaps([_map_pixels()], 1, "cpu"), Rotation.from_euler("y", 90.0, degrees=True)
    )

    assert _fill(tipped, [(1, 0.2, 0), (-1, 0.2, 0)]) == [[OPAQUE | GREEN | RED, OPAQUE | RED]]


def test_only_a_miss_with_a_direction_is_filled() -> None:
    rays = np.zeros((1, 3, 1, 2, 3), dtype=np.float32)
    rays[0, :2, 0, 1] = (-1.0, 1.0, 1.0)
    color = wp.array([[[HIT, 0, 0]]], dtype=wp.uint32, device="cpu")

    EnvironmentMaps([_map_pixels()], 1, "cpu").fill(
        color,
        wp.array([wp.transform_identity()], dtype=wp.transformf, device="cpu"),
        wp.array(rays, dtype=wp.vec3f, device="cpu"),
    )

    # The hit keeps its color, the miss reads the map, and the padded ray, which has no
    # direction, stays clear.
    assert color.numpy()[0, 0].tolist() == [HIT, OPAQUE | GREEN | RED, 0]


def test_each_world_reads_the_map_it_was_given_and_no_neighbours_rows() -> None:
    # Two maps of one color each, stacked. Straight up and straight down are a map's first
    # and last rows, which touch its neighbour's in the stack.
    maps = EnvironmentMaps([_plain(1, 0, 0), _plain(0, 0, 1)], 3, "cpu")
    directions = [(0.0, 0.0, 1.0), (-1.0, 0.0, 0.0), (0.0, 0.0, -1.0)]

    # Every world starts on the first map.
    assert _fill(maps, directions, worlds=3) == [[OPAQUE | RED] * 3] * 3

    maps.assign(np.array([1]), np.array([1]), np.array([UNTURNED]), np.ones(1))

    # World 1 alone moved to the second map.
    assert _fill(maps, directions, worlds=3) == [
        [OPAQUE | RED] * 3,
        [OPAQUE | BLUE] * 3,
        [OPAQUE | RED] * 3,
    ]


def test_a_recorded_fill_replays_what_its_maps_are_assigned_afterwards() -> None:
    # A camera's render is recorded once; a reset's assignment has to reach every replay.
    maps = EnvironmentMaps([_plain(1, 0, 0), _plain(0, 0, 1)], 1, "cpu")
    rays = np.zeros((1, 1, 1, 2, 3), dtype=np.float32)
    rays[0, 0, 0, 1] = (-1.0, 0.0, 0.0)
    color = wp.zeros((1, 1, 1), dtype=wp.uint32, device="cpu")
    transform = wp.array([wp.transform_identity()], dtype=wp.transformf, device="cpu")
    camera_rays = wp.array(rays, dtype=wp.vec3f, device="cpu")
    maps.fill(color, transform, camera_rays)  # the kernel loads before the recording
    with wp.ScopedCapture(device="cpu") as capture:
        maps.fill(color, transform, camera_rays)
    assert color.numpy().item() == OPAQUE | RED

    maps.assign(np.array([0]), np.array([1]), np.array([UNTURNED]), np.ones(1))
    color.zero_()
    wp.capture_launch(capture.graph)

    assert color.numpy().item() == OPAQUE | BLUE


def test_a_gain_on_the_light_shows_a_map_as_one_that_much_brighter() -> None:
    # Linear radiance, past 1 in its red: the half-float map keeps what an 8-bit one clips.
    radiance = np.array([4.0, 1.0, 0.02], dtype=np.float32)
    gain = 0.2
    lit = EnvironmentMaps([display_encoded(np.full((4, 8, 3), radiance))], 1, "cpu")
    lit.assign(np.array([0]), np.array([0]), np.array([UNTURNED]), np.array([gain]))
    scaled = EnvironmentMaps([display_encoded(np.full((4, 8, 3), gain * radiance))], 1, "cpu")

    [[at_gain]] = _fill(lit, [(-1.0, 0.0, 0.0)])
    [[at_unit_gain]] = _fill(scaled, [(-1.0, 0.0, 0.0)])
    [[clipped]] = _fill(
        EnvironmentMaps([display_encoded(np.full((4, 8, 3), radiance))], 1, "cpu"),
        [(-1.0, 0.0, 0.0)],
    )

    def channels(pixel: int) -> list[int]:
        return [(pixel >> shift) & 0xFF for shift in (0, 8, 16)]

    # 0.8, 0.2 and 0.004 of full scale, display-encoded.
    assert channels(at_unit_gain) == [230, 123, 21]
    assert np.abs(np.subtract(channels(at_gain), channels(at_unit_gain))).max() <= 1
    # At gain 1 the red is past full scale and shows as full scale.
    assert channels(clipped)[0] == 255


def test_maps_of_different_sizes_are_refused() -> None:
    small = np.ones((2, 4, 4), dtype=np.float32)

    with pytest.raises(ValueError, match="differ in size"):
        EnvironmentMaps([_map_pixels(), small], 1, "cpu")


def test_a_map_that_names_no_image_is_refused() -> None:
    maps = EnvironmentMaps([_map_pixels()], 2, "cpu")

    with pytest.raises(ValueError, match=r"1 to 1 were assigned; there are 1"):
        maps.assign(np.array([0]), np.array([1]), np.array([UNTURNED]), np.ones(1))
