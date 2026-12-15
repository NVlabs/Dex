"""Physics preset defaults in the shared physics_cfg module."""

from dataclasses import MISSING

from dextrah.envs import physics_cfg
from tests.program.newton_capacity import TEST_TRIANGLE_PAIRS, stated_mjwarp


def test_presets_keep_their_defaults() -> None:
    cfg = physics_cfg.DextrahPhysicsCfg()

    assert cfg.physx.bounce_threshold_velocity == 0.2
    assert cfg.physx.gpu_max_rigid_patch_count == 16 * 5 * 2**15
    assert cfg.physx.gpu_max_rigid_contact_count == 4 * 2**23
    assert cfg.default == cfg.physx
    # Each Newton recipe states the capacity; the leaf leaves it unset.
    newton = cfg.newton_mjwarp
    assert isinstance(newton.collision_cfg.max_triangle_pairs, type(MISSING))
    newton.collision_cfg.max_triangle_pairs = TEST_TRIANGLE_PAIRS
    assert newton == stated_mjwarp()
