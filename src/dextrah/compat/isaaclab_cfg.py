"""Deploy-safe Isaac Lab imports: real Isaac Lab when installed, inert
cfg stand-ins otherwise.

The Kit-free robot deploy (``deployment.program.scaffold.program_scaffold``)
builds the REAL task cfg on machines without Isaac Lab.
The cfg class chain references Isaac Lab names at import time, but every
one of them only populates sim-side cfg fields — consumed exclusively by
privileged/scene members, which construct as InertNode in robot builds.
This module is the single import point for those names: training
environments get the real Isaac Lab; deploy machines get value-holding
stubs that raise if anything actually executes them
(see ``_isaaclab_stubs``).

Same pattern as the ``configclass`` shim in ``dextrah.compat.__init__``:
prefer real, fall back to vendored.

Usage — import FROM HERE instead of from isaaclab in any module the
robot-side deploy imports::

    from dextrah.compat.isaaclab_cfg import ArticulationCfg, mdp, sim_utils
"""

from typing import Any

from dextrah.compat import configclass  # noqa: F401  (one shim surface)

try:
    import isaaclab.envs.mdp as mdp  # noqa: F401
    import isaaclab.sim as sim_utils  # noqa: F401
    from isaaclab.actuators import ImplicitActuatorCfg  # noqa: F401
    from isaaclab.assets.articulation import ArticulationCfg  # noqa: F401
    from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg  # noqa: F401
    from isaaclab.managers import EventTermCfg, SceneEntityCfg  # noqa: F401
    from isaaclab.renderers.renderer_cfg import RendererCfg  # noqa: F401
    from isaaclab.scene import InteractiveSceneCfg  # noqa: F401
    from isaaclab.sim import SimulationCfg  # noqa: F401
    from isaaclab.utils.string import string_to_callable  # noqa: F401
    from isaaclab.utils.warp import ProxyArray  # noqa: F401

    HAS_ISAACLAB = True
except ImportError:
    from dextrah.compat import _isaaclab_stubs
    from dextrah.compat._isaaclab_stubs import (  # noqa: F401
        ArticulationCfg,
        DirectRLEnv,
        DirectRLEnvCfg,
        EventTermCfg,
        ImplicitActuatorCfg,
        InteractiveSceneCfg,
        RendererCfg,
        SceneEntityCfg,
        SimulationCfg,
    )

    # The stub machinery stays behind the private module name: this module
    # exports the SAME names on both hosts (tests/test_kit_free_deploy_surface.py
    # pins that), so a deploy module cannot import a name here that only
    # exists Kit-free and break where Isaac Lab is installed.
    mdp = _isaaclab_stubs.StubModule("isaaclab.envs.mdp", attrs_are_cfgs=False, mirrored={})
    # the spawner cfg the task cfg trees hold (the robot's spawn) is the
    # field-carrying stub; the cfgs node code constructs at build time mint
    sim_utils = _isaaclab_stubs.StubModule(
        "isaaclab.sim", attrs_are_cfgs=True, mirrored={"UsdFileCfg": _isaaclab_stubs.UsdFileCfg}
    )
    string_to_callable = _isaaclab_stubs.stub_callable("isaaclab.utils.string_to_callable")

    class ProxyArray:
        """isinstance-only stand-in: no ProxyArray exists off-sim, so
        checks like ``isinstance(output, ProxyArray)`` are simply False
        on Kit-free machines."""

    HAS_ISAACLAB = False

# Physics fragments must be real when simulation is installed. Only robot
# deployment without IsaacLab may replace them with inert config carriers.
try:
    from isaaclab_isaacsim.sim.schemas import (
        PhysxArticulationRootPropertiesCfg as ArticulationRootPropertiesCfg,
    )
    from isaaclab_isaacsim.sim.schemas import PhysxCollisionPropertiesCfg as CollisionPropertiesCfg
    from isaaclab_isaacsim.sim.schemas import (
        PhysxJointDrivePropertiesCfg as JointDrivePropertiesCfg,
    )
    from isaaclab_isaacsim.sim.schemas import (
        PhysxRigidBodyPropertiesCfg as RigidBodyPropertiesCfg,
    )
    from isaaclab_isaacsim.sim.spawners.materials import (
        PhysxRigidBodyMaterialCfg as RigidBodyMaterialCfg,
    )
except ImportError:
    if HAS_ISAACLAB:
        raise
    from dextrah.compat._isaaclab_stubs import (  # noqa: F401
        ArticulationRootPropertiesCfg,
        CollisionPropertiesCfg,
        JointDrivePropertiesCfg,
        RigidBodyMaterialCfg,
        RigidBodyPropertiesCfg,
    )


try:
    from isaaclab_isaacsim.physics import PhysxCfg  # noqa: F401
    from isaaclab_isaacsim.renderers import IsaacRtxRendererCfg  # noqa: F401
    from isaaclab_isaacsim.renderers.isaac_rtx_renderer_cfg import (  # noqa: F401
        IsaacRtxRendererGlobalSettingsCfg,
    )
except ImportError:
    if HAS_ISAACLAB:
        raise
    from dextrah.compat._isaaclab_stubs import (  # noqa: F401
        IsaacRtxRendererCfg,
        IsaacRtxRendererGlobalSettingsCfg,
        PhysxCfg,
    )

try:
    from isaaclab_ov.renderers.ovrtx_renderer_cfg import OVRTXRendererCfg  # noqa: F401
except ImportError:
    if HAS_ISAACLAB:
        raise
    from dextrah.compat._isaaclab_stubs import OVRTXRendererCfg  # noqa: F401


try:
    from isaaclab_newton.renderers import NewtonWarpRendererCfg  # noqa: F401
except ImportError:
    if HAS_ISAACLAB:
        raise
    from dextrah.compat._isaaclab_stubs import NewtonWarpRendererCfg  # noqa: F401


try:
    from isaaclab_newton.physics import (  # noqa: F401
        MJWarpSolverCfg,
        NewtonCfg,
        NewtonCollisionPipelineCfg,
    )
except ImportError:
    if HAS_ISAACLAB:
        raise
    from dextrah.compat._isaaclab_stubs import (  # noqa: F401
        MJWarpSolverCfg,
        NewtonCfg,
        NewtonCollisionPipelineCfg,
    )


def __getattr__(name: str) -> Any:
    # Scene-node imports must not register the upstream task catalog or load Hydra.
    if name in {
        "PresetCfg",
        "PresetTarget",
        "MultiBackendRendererCfg",
        "resolve_presets",
        "_resolve_presets_kit_free",
    }:
        from dextrah.compat import isaaclab_presets

        value = getattr(isaaclab_presets, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
