"""Clone planning for the program scene lifecycle."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    # A scene node's clone group: its prototype paths and their destination template, and
    # optionally the prototype each env takes.
    CloneGroup = tuple[Sequence[str], str] | tuple[Sequence[str], str, Sequence[int]]


def _chosen_sources(groups: Sequence[CloneGroup], num_envs: int) -> np.ndarray:
    """Each env's source in each clone group, shape ``(num_envs, len(groups))``.

    A group is ``(sources, destination)`` or ``(sources, destination, source_indices)``.
    ``source_indices`` pins env K to ``sources[source_indices[K]]``. The groups without it
    share one round-robin walk over the product of their sources, so such a group's K-th
    source lands in env K (and every env K + n * count).

    Raises:
        ValueError: A group's ``source_indices`` does not hold one valid index per env.
    """
    pinned = {}
    walked_sizes = []
    for group_id, group in enumerate(groups):
        if len(group) == 2:
            walked_sizes.append(len(group[0]))
            continue
        indices = np.asarray(group[2], dtype=np.int64)
        if indices.shape != (num_envs,):
            raise ValueError(
                f"Clone group {group[1]!r}: source_indices must hold one index per env, got "
                f"shape {indices.shape} for {num_envs} envs"
            )
        if indices.min() < 0 or indices.max() >= len(group[0]):
            raise ValueError(
                f"Clone group {group[1]!r}: source_indices must index its {len(group[0])} "
                f"sources, got values in [{indices.min()}, {indices.max()}]"
            )
        pinned[group_id] = indices
        walked_sizes.append(1)
    combos = np.asarray(
        list(itertools.product(*[range(size) for size in walked_sizes])), dtype=np.int64
    )
    chosen = combos[np.arange(num_envs) % len(combos)]
    for group_id, indices in pinned.items():
        chosen[:, group_id] = indices
    return chosen


def resolve_clone_paths(prim_path: str, clone_template: str) -> tuple[str, str]:
    """Resolve an asset expression to its prototype and destination template."""
    from isaaclab.cloner import path

    matched = path.match(prim_path, clone_template)
    if matched is None:
        raise ValueError(f"Scene prim path {prim_path!r} is not under {clone_template!r}")
    return clone_template.format(0) + matched.suffix, clone_template + matched.suffix


def scene_global_paths(scene_nodes: Sequence[Any]) -> tuple[str, ...]:
    """Declare shared assets for both replication and collision filtering."""
    return tuple(
        dict.fromkeys(
            path for node in scene_nodes for path in getattr(node, "global_prim_paths", ())
        )
    )


def prepare_scene_clone_roots(scene: Any, num_envs: int) -> None:
    """Place environment roots before child prototypes are authored in their frames.

    Since Isaac Lab #7570, a bare InteractiveScene only positions env_0.
    Place every root before prototypes are authored so PhysX does not stack
    cloned assets at the origin. Native USD replication leaves these roots
    unchanged inside the stage-reuse scope.
    """
    from isaaclab import cloner

    positions, _ = cloner.grid_transforms(num_envs, scene.cfg.env_spacing)
    cloner.usd_replicate(
        scene.stage,
        [scene.env_prim_paths[0]],
        [scene.cloner_cfg.clone_template],
        np.arange(num_envs, dtype=np.int64),
        positions=positions,
    )


def clone_environments(scene: Any, scene_nodes: Sequence[Any], num_envs: int) -> None:
    """Replicate already-authored prototypes with explicit USD/physics routing.

    Each clone-group source is one asset prototype declared with its authored source path;
    a world is one source per group (``_chosen_sources``).
    """
    from isaaclab import cloner
    from isaaclab.assets import AssetBaseCfg, RigidObjectCollectionCfg
    from isaaclab.sim import SimulationContext, SpawnerCfg

    positions, _ = cloner.grid_transforms(num_envs, scene.cfg.env_spacing)
    sim = SimulationContext.instance()
    if sim is None:
        raise RuntimeError("Scene cloning requires an active SimulationContext")

    def _clone_groups() -> list[CloneGroup]:
        collected = []
        for node in scene_nodes:
            clone_groups = getattr(node, "clone_groups", None)
            if clone_groups is not None:
                collected.extend(clone_groups())
        return collected

    # Ordinary standalone installs do not expose the optional stage-reuse API.
    if hasattr(SimulationContext, "reuse_stage") and sim.is_reusing_stage:
        plan = sim.get_clone_plan()
        if plan is None:
            if not _clone_groups():
                return
            raise RuntimeError("Scene reuse requires a retained clone plan")
        if len(plan.topology.world_prototype_layout) != num_envs:
            raise RuntimeError(
                "Retained clone plan environment count differs from the requested build"
            )
        if not np.array_equal(plan.positions, positions):
            raise RuntimeError(
                "Retained clone plan environment positions differ from the requested grid; "
                "rebuild with a fresh simulation to change environment spacing"
            )
        cloner.replicate(plan)
        return
    if sim.get_clone_plan() is not None:
        raise RuntimeError("Scene cloning requires a simulation without an active clone plan")
    groups = _clone_groups()
    if not groups:
        return
    scene_names = tuple(scene.keys())
    seen_names = set()
    for name in scene_names:
        if name in seen_names:
            raise RuntimeError(
                f"Scene cloning found duplicate entity name {name!r} across asset families"
            )
        seen_names.add(name)

    physics_context = sim.backend_manager.clone_context_type
    scene_cfgs = []
    for name in scene_names:
        asset = scene[name]
        if asset is None:  # InteractiveScene lists an absent terrain too.
            continue
        # A collection has no root prim or cloning policy; each member owns both.
        if isinstance(asset.cfg, RigidObjectCollectionCfg):
            scene_cfgs.extend(asset.cfg.rigid_objects.values())
        else:
            scene_cfgs.append(asset.cfg)
    asset_cfgs = []
    group_assets = []
    for group in groups:
        sources, destination = group[0], group[1]
        # Manually authored prototypes need USD replication even without a spawn function;
        # physics follows the scene entities declared at the destination, none when none is.
        contexts = {cloner.UsdReplicateContext: None}
        for cfg in scene_cfgs:
            if cloner.path.match(cfg.prim_path, destination) is not None:
                contexts.update(dict.fromkeys(_cloning_contexts(cfg, physics_context)))
        # Native dispatch selects physics per asset, including explicit context declarations.
        if not scene.cfg.replicate_physics:
            contexts.pop(physics_context, None)
        first = len(asset_cfgs)
        # A spawner cfg also routes the source to every foreign render context.
        asset_cfgs.extend(
            AssetBaseCfg(
                prim_path=destination.format("[^/]+"),
                spawn=SpawnerCfg(spawn_path=source),
                cloning_contexts=tuple(contexts),
            )
            for source in sources
        )
        group_assets.append(range(first, len(asset_cfgs)))
    # Shared assets follow the same physics policy; native dispatch adds foreign renderers.
    first = len(asset_cfgs)
    shared_contexts = None if scene.cfg.replicate_physics else ()
    asset_cfgs.extend(
        AssetBaseCfg(prim_path=path, cloning_contexts=shared_contexts)
        for path in scene_global_paths(scene_nodes)
    )
    shared_assets = range(first, len(asset_cfgs))
    # Worlds that take the same source in every group share one world prototype.
    compositions, layout = np.unique(_chosen_sources(groups, num_envs), axis=0, return_inverse=True)
    layout = layout.reshape(-1)
    plan = cloner.make_clone_plan(
        asset_cfgs,
        tuple(
            tuple(assets[index] for assets, index in zip(group_assets, composition))
            for composition in compositions
        ),
        num_envs,
        shared_assets=shared_assets,
        # The worlds' compositions are decided above, pinned sources included.
        clone_strategy=lambda weights, num_worlds: layout,
        env_template=scene.cloner_cfg.clone_template,
        positions=positions,
    )
    sim.set_clone_plan(plan)
    cloner.replicate(plan)


def _cloning_contexts(cfg: Any, physics_context: type | None) -> tuple[type, ...]:
    """The clone contexts a scene entity declares; None inherits the active physics."""
    from isaaclab.utils.string import string_to_callable

    references = cfg.cloning_contexts
    if references is None:
        return () if physics_context is None else (physics_context,)
    contexts = tuple(string_to_callable(ref) if isinstance(ref, str) else ref for ref in references)
    for context in contexts:
        if not isinstance(context, type):
            raise TypeError("cloning_contexts must contain context classes")
    return contexts


def filter_scene_collisions(scene: Any, scene_nodes: Sequence[Any]) -> None:
    """Apply explicit filtering with the same shared roots used for replication."""
    scene.filter_collisions(global_prim_paths=list(scene_global_paths(scene_nodes)))
