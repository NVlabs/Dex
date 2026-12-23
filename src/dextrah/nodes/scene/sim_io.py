"""Simulator access the scene sources share: backend selection, live entities and USD authoring."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from dextrah.physics.backend import PhysicsBackend

if TYPE_CHECKING:
    from pxr import Usd

    from dextrah.envs.dex_program_env import DexProgramEnv


def backend_sim(
    node: str, protocol: type, defaults: Mapping[PhysicsBackend, type], env: Any
) -> Any:
    """``defaults[env.physics_backend]()``: the env's backend implementation from a
    node's ``*_SIMS`` table, the one place a node's simulator behaviour depends on
    the backend. A backend the table lacks fails, naming the node."""
    try:
        backend = env.physics_backend
    except AttributeError as error:
        # Scene setup reads optional node properties with getattr(..., default); an
        # AttributeError from this required dependency would silently select the default.
        raise ValueError(f"{node}: env.physics_backend is required for scene setup") from error
    if backend not in defaults:
        raise ValueError(
            f"{node}: no {protocol.__name__} for physics={backend.value} "
            f"(implemented: {', '.join(sorted(b.value for b in defaults))})"
        )
    return defaults[backend]()


def resolve_sim_io(
    node: str,
    sim_io: object | None,
    protocol: type,
    defaults: Mapping[PhysicsBackend, type],
    env: Any,
) -> Any:
    """A source node's simulator dependency, resolved at construction: when
    none is injected, the env's backend implementation (``backend_sim``: the
    node's own Isaac Lab reads and writes on the env's simulator); an injected
    one must be ONE object carrying every operation of ``protocol`` as a
    callable, else the build fails here naming what is wrong. The backend is
    read here only when the default is used: an injected implementation serves
    whatever drives it. It replaces the protocol's operations only; a node's
    stage side (what it authors and binds on a live stage) is always the env
    backend's, resolved when the stage is authored."""
    if sim_io is None:
        return backend_sim(node, protocol, defaults, env)
    if isinstance(sim_io, (list, tuple)):
        raise TypeError(
            f"{node}: sim_io takes one {protocol.__name__}; got a {type(sim_io).__name__} of {len(sim_io)}"
        )
    missing = [
        name
        for name, member in vars(protocol).items()
        if callable(member)
        and not name.startswith("_")
        and not callable(getattr(sim_io, name, None))
    ]
    if missing:
        raise TypeError(
            f"{node}: sim_io {type(sim_io).__name__} is not a {protocol.__name__}; it lacks {', '.join(missing)}"
        )
    return sim_io


def live_scene_entity(
    env: DexProgramEnv, registry_name: str, entity_name: str, node_name: str
) -> Any:
    """Fetch a host-owned handle from the live ``InteractiveScene`` dicts —
    the bind_scene() lookup. The scene dicts ARE the wrap cache: handles
    (views, sensors) belong to the stage and outlive any one graph. A miss
    means the live stage cannot host the binding graph: reject loudly;
    authoring on the bind path is forbidden."""
    registry = getattr(env.scene, registry_name)
    handle = registry.get(entity_name)
    if handle is None:
        raise RuntimeError(
            f"{node_name}.bind_scene: entity '{entity_name}' not in live "
            f"scene.{registry_name} (live: {sorted(registry.keys())}) — the "
            f"stage does not satisfy this graph; stage rebuild (worker "
            f"restart) required"
        )
    return handle


def hull_mesh_colliders(spawn: Any) -> None:
    """Newton: ``spawn``'s mesh colliders are convex hulls, its other collision
    settings unchanged, instead of the importer's heterogeneous-source fallback."""
    from isaaclab.sim.schemas import CollisionBaseCfg, MeshCollisionBaseCfg

    if spawn.collision_props is None:
        spawn.collision_props = CollisionBaseCfg()
    spawn.collision_props.mesh_collision_property = MeshCollisionBaseCfg(
        mesh_approximation_name="convexHull"
    )


def ensure_env_object_xforms(num_envs: int, name: str) -> None:
    """Pre-author ``env_K/<name>`` as a def Xform on every env.

    Workaround for an upstream IsaacLab 3.0 ``cloner.usd_replicate``
    bug with depth-4 destinations (``env_K/object/grasp_object``):
    ``Sdf.CreatePrimInLayer`` auto-creates the missing intermediate
    ancestor as a typeless ``over``, which PhysX rigid-body discovery
    (an ``IsDefined``-filtered ``Usd.PrimRange``) treats as opaque —
    silently dropping every descendant. Pre-creating the wrapper as a
    defined Xform sidesteps it. Drop once the upstream fix lands.

    Args:
        num_envs: How many envs to author it on.
        name: The wrapper prim's name under each env.
    """
    import isaaclab.sim as sim_utils

    for k in range(num_envs):
        sim_utils.create_prim(f"/World/envs/env_{k}/{name}", "Xform")


class AuthoredAfterClone:
    """PhysX's side of the clone for a source with per-env prims: authored after
    cloning, outside the clone plan."""

    post_clone_setup = True

    def clone_groups(self, node: Any) -> list[tuple[list[str], str]]:
        return []


class AuthoredBeforeClone:
    """Newton's side of the clone for a source with per-env prims: the model is built
    from the replicated prototypes and never sees a post-clone prim, so each env's prim
    is authored before cloning as one prototype per world, and the round-robin clone
    assignment routes env_K <- prototype K (the node's ``_prototype_clone_groups``)."""

    post_clone_setup = False

    def clone_groups(self, node: Any) -> list[tuple[list[str], str]]:
        return node._prototype_clone_groups()


def scene_renderer_type(env_cfg: Any) -> str | None:
    """The renderer the scene nodes render with: the env cfg's resolved
    ``renderer_cfg.renderer_type``, or None for a headless build (``renderer_cfg``
    None, test builds only). A preset holder without a type fails here, at the build."""
    renderer_cfg = env_cfg.renderer_cfg
    return None if renderer_cfg is None else renderer_cfg.renderer_type


def disable_articulation_roots(root_prim: Usd.Prim) -> None:
    """Disable every articulation root authored under ``root_prim``: an insertion body
    is one rigid body even when its source asset carries a root."""
    from isaaclab.sim.schemas import (
        ArticulationRootBaseCfg,
        modify_articulation_root_properties,
    )
    from pxr import Usd, UsdPhysics

    for prim in Usd.PrimRange(root_prim):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            modify_articulation_root_properties(
                prim.GetPath().pathString,
                ArticulationRootBaseCfg(articulation_enabled=False),
            )
