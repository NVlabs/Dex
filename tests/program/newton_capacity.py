"""The triangle-pair capacity a test states for a Newton cfg that no recipe configures."""

from dextrah.compat.isaaclab_presets import resolve_presets
from dextrah.envs.program_env_cfg import ProgramEnvCfg
from dextrah.newton.physics_cfg import DextrahMJWarpCfg, DextrahNewtonCfg

# Newton's own default: the CPU tests build no narrow phase, and the Newton smoke's few envs
# stay under it (its overflow check would refuse otherwise).
TEST_TRIANGLE_PAIRS = 1_000_000
CAPACITY_OVERRIDE = f"env.sim.physics.collision_cfg.max_triangle_pairs={TEST_TRIANGLE_PAIRS}"


def stated_mjwarp() -> DextrahMJWarpCfg:
    """The ``newton_mjwarp`` leaf with the test capacity stated."""
    physics = DextrahMJWarpCfg()
    physics.collision_cfg.max_triangle_pairs = TEST_TRIANGLE_PAIRS
    return physics


def resolve_stated(cfg: ProgramEnvCfg, *selected: str) -> ProgramEnvCfg:
    """``resolve_presets(cfg, selected)``, stating the test capacity when it selects Newton."""
    resolve_presets(cfg, selected=selected)
    if isinstance(cfg.sim.physics, DextrahNewtonCfg):
        cfg.sim.physics.collision_cfg.max_triangle_pairs = TEST_TRIANGLE_PAIRS
    return cfg
