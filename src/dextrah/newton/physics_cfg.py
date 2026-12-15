"""Declarative Newton presets and solver-specific validation."""

from dataclasses import MISSING, fields
from typing import TYPE_CHECKING

from dextrah.compat.isaaclab_cfg import (
    MJWarpSolverCfg,
    NewtonCfg,
    NewtonCollisionPipelineCfg,
    configclass,
)

if TYPE_CHECKING:
    from isaaclab.sim import SimulationCfg


@configclass
class DextrahNewtonCfg(NewtonCfg):
    """Shared Newton execution settings; solver tuning belongs to solver_cfg."""

    collision_decimation: int = 0
    use_cuda_graph: bool = True
    # Warp <= 1.19's tiled mesh query (Newton's mesh-vs-convex midphase) overflows its shared
    # traversal stack on deep trees such as cuBQL's on the 130k-triangle LW test tube rack:
    # CUDA 700, a device hang or missing contacts (NVIDIA/warp#2181, fixed by warp PR #2182).
    bvh_constructor_geometry: str = "cubql"
    # The narrow phase drops mesh contacts beyond max_triangle_pairs (dextrah.newton.contact_capacity
    # refuses that). The count scales with the scene's mesh pairs and the env count, so each recipe
    # states the capacity its measured peak needs.
    collision_cfg: NewtonCollisionPipelineCfg = NewtonCollisionPipelineCfg(
        max_triangle_pairs=MISSING
    )


@configclass
class DextrahMJWarpCfg(DextrahNewtonCfg):
    """MJWarp configuration qualified for Dextrah manipulation."""

    num_substeps: int = 4
    solver_cfg: MJWarpSolverCfg = MJWarpSolverCfg(
        njmax=1000,
        nconmax=500,
        solver="newton",
        integrator="implicitfast",
        impratio=1.0,
        cone="pyramidal",
        use_mujoco_contacts=False,
    )


def validate_mjwarp(sim: "SimulationCfg", sim_dt: float) -> None:
    """Reject unsupported solvers and changes to the qualified MJWarp experiment."""
    physics = sim.physics
    if not isinstance(physics, NewtonCfg) or not isinstance(physics.solver_cfg, MJWarpSolverCfg):
        raise ValueError("Dextrah tasks currently qualify only Newton MJWarp")
    expected = DextrahMJWarpCfg()
    for label, value in (("sim.dt", sim.dt), ("sim_dt", sim_dt)):
        if value != 1 / 120:
            raise ValueError(f"{label}={value} conflicts with the qualified MJWarp cadence")
    for name in ("num_substeps", "use_cuda_graph"):
        if getattr(physics, name) != getattr(expected, name):
            raise ValueError(f"sim.physics.{name} conflicts with the qualified MJWarp settings")
    if physics.collision_decimation not in (0, 1):
        raise ValueError("sim.physics.collision_decimation must be 0 (per tick) or 1 (per substep)")
    for name in (
        "njmax",
        "nconmax",
        "solver",
        "integrator",
        "impratio",
        "cone",
        "use_mujoco_contacts",
    ):
        if getattr(physics.solver_cfg, name) != getattr(expected.solver_cfg, name):
            raise ValueError(
                f"sim.physics.solver_cfg.{name} conflicts with the qualified MJWarp settings"
            )
    collision = physics.collision_cfg
    if not isinstance(collision, NewtonCollisionPipelineCfg):
        raise ValueError(
            f"sim.physics.collision_cfg={collision!r}: state a NewtonCollisionPipelineCfg"
        )
    capacity = collision.max_triangle_pairs
    if type(capacity) is not int or capacity <= 0:
        # configclass deep-copies MISSING into fresh sentinels, so the type is the test.
        shown = "unset" if isinstance(capacity, type(MISSING)) else repr(capacity)
        raise ValueError(
            f"sim.physics.collision_cfg.max_triangle_pairs is {shown}: the recipe states the "
            "Newton narrow phase's triangle-pair capacity, a positive integer sized from its "
            "measured peak"
        )
    for field in fields(collision):
        if field.name == "max_triangle_pairs":
            continue
        if getattr(collision, field.name) != getattr(expected.collision_cfg, field.name):
            raise ValueError(
                f"sim.physics.collision_cfg.{field.name} conflicts with the qualified "
                "Newton collision pipeline"
            )
