"""Shared physics selection through the program environment configuration."""

import pytest

pytest.importorskip("isaaclab")
from isaaclab_isaacsim.physics import PhysxCfg
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, XPBDSolverCfg

from dextrah.compat.isaaclab_presets import resolve_presets
from dextrah.envs.kuka_allegro.lift.program_env_cfg import DextrahKukaAllegroLiftProgramEnvCfg
from dextrah.physics.backend import PhysicsBackend, physics_backend


@pytest.mark.parametrize("selection", ["default", "physx", "newton_mjwarp"])
def test_physics_selection(selection: str) -> None:
    cfg = resolve_presets(DextrahKukaAllegroLiftProgramEnvCfg(), selected=(selection,))
    if selection == "newton_mjwarp":
        assert isinstance(cfg.sim.physics, NewtonCfg)
        assert isinstance(cfg.sim.physics.solver_cfg, MJWarpSolverCfg)
        assert physics_backend(cfg.sim.physics) is PhysicsBackend.NEWTON
        assert cfg.sim.physics.num_substeps == 4
        assert cfg.sim.physics.collision_decimation == 0
        assert cfg.sim.physics.use_cuda_graph is True
        solver = cfg.sim.physics.solver_cfg
        assert (solver.njmax, solver.nconmax) == (1000, 500)
        assert (solver.solver, solver.integrator, solver.cone) == (
            "newton",
            "implicitfast",
            "pyramidal",
        )
        assert solver.impratio == 1.0
        assert solver.use_mujoco_contacts is False
    else:
        assert isinstance(cfg.sim.physics, PhysxCfg)
        assert physics_backend(cfg.sim.physics) is PhysicsBackend.PHYSX
        assert cfg.sim.physics.bounce_threshold_velocity == 0.2
        assert cfg.sim.physics.gpu_max_rigid_patch_count == 2621440
        assert cfg.sim.physics.gpu_max_rigid_contact_count == 33554432
    assert cfg.sim.dt == 1 / 120
    assert cfg.renderer_cfg.renderer_type == "isaac_rtx"


def test_backend_is_derived_and_read_only() -> None:
    cfg = resolve_presets(DextrahKukaAllegroLiftProgramEnvCfg())
    assert "physics_backend" not in cfg.to_dict()
    cfg.sim.physics = NewtonCfg(solver_cfg=MJWarpSolverCfg())
    assert physics_backend(cfg.sim.physics) is PhysicsBackend.NEWTON


def test_other_newton_solver_is_recognized_without_mjwarp_tuning() -> None:
    physics = NewtonCfg(solver_cfg=XPBDSolverCfg())
    assert physics_backend(physics) is PhysicsBackend.NEWTON
    assert not isinstance(physics.solver_cfg, MJWarpSolverCfg)


def test_unresolved_physics_rejected() -> None:
    with pytest.raises(ValueError, match="resolved"):
        physics_backend(DextrahKukaAllegroLiftProgramEnvCfg().sim.physics)
