"""Two object sources with identical geometry and point count and different
``pointcloud_seed`` receive different clouds, and the same seed twice the same cloud.

The sampler caches per prim geometry and point count across calls — one process's
resets — so a cache key without the seed handed the second source the first source's
cloud (red at the base: seed 31 sampled after seed 17 equalled seed 17). Real USD geometry
and the real sampler, with only the Kit stage access replaced (``cpu_pointcloud_sampler``).
"""

from __future__ import annotations

from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch

from dextrah.nodes.scene.object_geometry import object_point_cloud
from tests.program.test_mesh_spawn_frame import cpu_pointcloud_sampler  # noqa: F401 — the fixture

if TYPE_CHECKING:
    from pxr import Usd

NUM_POINTS = 16
CUBE_SIZE = 0.2


def _author_cube(stage: Usd.Stage, root: str) -> str:
    """One cube object under ``root`` (an ``env_0`` path); returns the source's per-env regex."""
    from pxr import UsdGeom

    UsdGeom.Xform.Define(stage, root)
    UsdGeom.Cube.Define(stage, root + "/geometry").CreateSizeAttr(CUBE_SIZE)
    return root.replace("env_0", "env_.*")


@pytest.fixture
def two_cubes(
    cpu_pointcloud_sampler: tuple[ModuleType, Usd.Stage],  # noqa: F811 — the imported fixture
) -> tuple[ModuleType, str, str]:
    """The isolated sampler with its caches clear, and two identical cubes authored where
    two object sources would look: their regexes."""
    sampler, stage = cpu_pointcloud_sampler
    sampler.clear_pointcloud_caches()
    first = _author_cube(stage, "/World/envs/env_0/object")
    second = _author_cube(stage, "/World/envs/env_0/other")
    return sampler, first, second


def _cloud(regex: str, seed: int) -> torch.Tensor:
    """The cloud an object source with this seed publishes for one env."""
    cfg = SimpleNamespace(pointcloud_num_points=NUM_POINTS, pointcloud_seed=seed)
    return object_point_cloud(cfg, 1, regex, "cpu")


def test_two_sources_with_identical_geometry_and_different_seeds_receive_different_clouds(
    two_cubes: tuple[ModuleType, str, str],
) -> None:
    sampler, first_regex, second_regex = two_cubes
    first = _cloud(first_regex, 17)
    second = _cloud(second_regex, 31)
    sampler.clear_pointcloud_caches()
    second_alone = _cloud(second_regex, 31)

    assert first.shape == second.shape == (1, NUM_POINTS, 3)
    assert not torch.equal(first, second)
    # The second source's cloud is its seed's cloud, whether or not another source
    # sampled the same geometry first.
    torch.testing.assert_close(second, second_alone, rtol=0, atol=0)


def test_the_same_seed_twice_receives_the_same_cloud(
    two_cubes: tuple[ModuleType, str, str],
) -> None:
    sampler, first_regex, second_regex = two_cubes
    first = _cloud(first_regex, 17)
    second = _cloud(second_regex, 17)  # the cache serves it: same geometry, points and seed
    sampler.clear_pointcloud_caches()
    second_alone = _cloud(second_regex, 17)

    torch.testing.assert_close(first, second, rtol=0, atol=0)
    torch.testing.assert_close(second, second_alone, rtol=0, atol=0)
