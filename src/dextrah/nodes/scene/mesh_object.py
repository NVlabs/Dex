"""The mesh object source: per-env library meshes or one USD file, their spawn frame and colliders."""

from __future__ import annotations

import functools
import glob
import math
import os
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.assets.mesh_catalog import (
    MeshAssetSpec,
    load_mesh_asset_catalog,
    resolve_catalog_path,
)
from dextrah.assets.tree_paths import (
    DISTILLATION_TEXTURES_TREE,
    TREE_REFERENCE_PREFIX,
    check_file_reference,
    local_path,
    split_tree_reference,
    tree_file,
)
from dextrah.assets.trees import TREE_NAME_RULE, is_tree_name
from dextrah.compat.isaaclab_cfg import (
    ArticulationRootPropertiesCfg,
    CollisionPropertiesCfg,
    RigidBodyPropertiesCfg,
)
from dextrah.physics.backend import PhysicsBackend
from dextrah.physics.reads import isaaclab_array_to_torch, read_rigid_body_masses
from dextrah.program.bases import IdempotentPrivilegedNode, require_cfg
from dextrah.program.mesh_colliders import (
    AuthoredMeshHull,
    CommittedConvexParts,
    ConvexParts,
    NewtonCollider,
    load_convex_parts,
)
from dextrah.program.object_library import rest_spawn_height
from dextrah.robots.cell import arm_spawn_y, env_arm_index

from .object_geometry import (
    bbox_keypoint_offsets,
    check_local_geometry_cfg,
    check_unit_quat,
    check_usd_subprim,
    check_vector,
    draw_object_scales,
    object_point_cloud,
)
from .sim_io import (
    AuthoredAfterClone,
    AuthoredBeforeClone,
    backend_sim,
    disable_articulation_roots,
    ensure_env_object_xforms,
    hull_mesh_colliders,
    live_scene_entity,
    resolve_sim_io,
)
from .visual_randomization import OBJECT_TEXTURES

if TYPE_CHECKING:
    from isaaclab.assets import RigidObject

    from dextrah.envs.dex_program_env import DexProgramEnv
    from dextrah.newton.convex_parts import BodyMass


def _usd_half_extents_m(usd_path: str) -> tuple[float, float, float]:
    """Axis-aligned half extents of a USD asset's default prim in its own
    frame (metres), from the authored geometry — the footprint measure for
    libraries without a catalog (VisDex)."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    prim = stage.GetDefaultPrim() or stage.GetPseudoRoot()
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
        useExtentsHint=False,
    )
    # UNTRANSFORMED, like _usd_bounding_radius_m: the bound in the default
    # prim's OWN frame (the rigid body origin). The root prim's transform is
    # the spawner's to author per env (pose, scale), so the asset's geometry
    # is measured independently of whatever the file authors on its root
    box = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
    if box.IsEmpty():
        raise ValueError(f"_usd_half_extents_m: {usd_path} has no geometry bounds")
    mn, mx = box.GetMin(), box.GetMax()
    return tuple(0.5 * float(mx[k] - mn[k]) for k in range(3))


def _usd_bounding_radius_m(usd_path: str) -> float:
    """Origin-relative bounding radius of a USD asset's geometry: the
    farthest AABB corner from the prim ORIGIN, |abs(center) + half extents|
    (not the centred-box radius: mesh origins are not always centred)."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    prim = stage.GetDefaultPrim() or stage.GetPseudoRoot()
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
        useExtentsHint=False,
    )
    # UNTRANSFORMED: the bound in the default prim's OWN frame (the rigid
    # body origin), not the stage's world frame (a root xform would shift it)
    box = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
    if box.IsEmpty():
        raise ValueError(f"_usd_bounding_radius_m: {usd_path} has no geometry bounds")
    mn, mx = box.GetMin(), box.GetMax()
    return math.sqrt(sum(max(abs(float(mn[k])), abs(float(mx[k]))) ** 2 for k in range(3)))


def _library_signature(names, catalog_assets) -> tuple[tuple[str, str], ...]:
    """The ordered (name, identity) signature shared by the authoring and
    bind paths: catalog sha256 for catalog entries, the literal
    'objects_dir' for directory entries (their
    geometry identity is the directory contents; a hash gate is future
    work)."""
    return tuple(
        (str(name), asset.sha256 if asset is not None else "objects_dir")
        for name, asset in zip(names, catalog_assets)
    )


@dataclass(frozen=True)
class MeshSpawnFrame:
    """An explicit spawn frame for the mesh object: the object spawns at ``spawn_pos`` (env frame)
    plus the wired ``xy_offset`` and, when ``follow_table_translation``, the
    wired ``table_translation``, oriented ``base_quat`` (XYZW) with the wired
    ``spawn_rotation`` noise composed on top. ``mated_anchor``: the object is
    placed on the wired anchor pose exactly (a fixture's seat) — no offsets,
    no noise. Both pose fields are checked when the frame is built — three
    entries; a unit XYZW quaternion — as the fixture cfg's are, so a wrong
    frame fails naming its field instead of reaching the sim write."""

    spawn_pos: tuple[float, float, float]
    base_quat: tuple[float, float, float, float]
    follow_table_translation: bool
    mated_anchor: bool

    def __post_init__(self) -> None:
        check_vector(self, "spawn_pos", 3)
        check_unit_quat(self, "base_quat")


# The physics knobs a MeshSpawnFrame requires; the task cfg owns their values.
_MESH_FRAME_KNOBS = (
    "object_contact_offset",
    "linear_damping",
    "angular_damping",
    "solver_position_iterations",
    "solver_velocity_iterations",
    "stabilization_threshold",
    "max_depenetration_velocity",
    "max_linear_velocity",
    "max_angular_velocity",
)

# The spawn-centre knobs the lift spawn (the primitive source; the mesh source with
# frame None) requires. A mesh frame carries its own pose, so all
# four are None with one.
_LIFT_SPAWN_KNOBS = ("x_center", "y_center", "left_right_offset", "height_above_table")


# A spawn frame owns its pose; on-table placement only applies without one.
_LIFT_SPAWN_VARIANT_INPUTS = ("table_transforms",)


def _check_mesh_spawn_cfg(cfg: MeshObjectSourceNodeCfg) -> None:
    """The mesh object's spawn knobs agree with its spawn frame. Frame None
    (the lift spawn) takes the four spawn-centre knobs and either no physics
    knob or, with a ``lift_base_quat``, every one (the reposing FMB peg). A
    frame takes every physics knob and no spawn-centre knob or
    ``lift_base_quat``; a mated frame does not follow the table."""
    name = type(cfg).__name__
    frame = cfg.spawn_frame
    if frame is None:
        if cfg.lift_base_quat is None:
            set_knobs = [knob for knob in _MESH_FRAME_KNOBS if getattr(cfg, knob) is not None]
            if set_knobs:
                raise ValueError(
                    f"{name}: {', '.join(set_knobs)} set without a spawn_frame or a "
                    "lift_base_quat; the lift spawn keeps the asset's own physics properties"
                )
        else:
            require_cfg(cfg, *_MESH_FRAME_KNOBS)
            check_unit_quat(cfg, "lift_base_quat")
        require_cfg(cfg, *_LIFT_SPAWN_KNOBS)
        return
    require_cfg(cfg, *_MESH_FRAME_KNOBS)
    set_knobs = [
        knob for knob in (*_LIFT_SPAWN_KNOBS, "lift_base_quat") if getattr(cfg, knob) is not None
    ]
    if set_knobs:
        raise ValueError(
            f"{name}: {', '.join(set_knobs)} set with a spawn_frame; the frame "
            "carries the spawn pose, a spawn centre reaches nothing"
        )
    if frame.mated_anchor and frame.follow_table_translation:
        raise ValueError(
            f"{name}.spawn_frame: mated_anchor with follow_table_translation — a "
            "mated object sits on its anchor, the table translation reaches nothing"
        )


def _check_mesh_spawn_wiring(cfg: MeshObjectSourceNodeCfg, **wired: Ref | None) -> None:
    """Construction-time gate for the mesh object's spawn wiring (its knobs
    are checked when the cfg is built, ``_check_mesh_spawn_cfg``). Frame None
    (the lift spawn) takes exactly the three ADR width/rotation inputs; a
    frame takes ``spawn_rotation`` and ``xy_offset`` optionally;
    ``table_translation`` iff it follows the table; the two anchor inputs,
    and nothing else, iff it is mated. A wired input that would reach
    nothing is refused, by name."""
    name = type(cfg).__name__
    frame = cfg.spawn_frame
    present = {key for key, value in wired.items() if value is not None}
    if frame is None:
        required = {"spawn_x_width", "spawn_y_width", "spawn_rotation"}
        allowed = required | set(_LIFT_SPAWN_VARIANT_INPUTS)
    elif frame.mated_anchor:
        required = {"mated_anchor_pos", "mated_anchor_quat"}
        allowed = set(required)
    else:
        required = {"table_translation"} if frame.follow_table_translation else set()
        allowed = required | {"spawn_rotation", "xy_offset"}
    missing = sorted(required - present)
    if missing:
        raise ValueError(
            f"{name}: spawn_frame={'None' if frame is None else 'set'} needs the "
            f"input(s) {', '.join(missing)}; not wired"
        )
    unused = sorted(present - allowed)
    if unused:
        raise ValueError(
            f"{name}: input(s) {', '.join(unused)} wired but reach nothing with "
            f"spawn_frame={'None' if frame is None else 'set'}"
        )


def _mesh_physics_kwargs(cfg: MeshObjectSourceNodeCfg) -> dict[str, Any]:
    """The mesh object's spawn physics kwargs. A spawn frame or ``lift_base_quat``
    selects the task's rigid-body and collision parameters and enables contact sensors;
    otherwise the lift physics settings apply, with ``activate_contact_sensors`` from cfg."""
    if cfg.spawn_frame is None and cfg.lift_base_quat is None:
        return dict(
            rigid_props=RigidBodyPropertiesCfg(
                kinematic_enabled=False,
                disable_gravity=False,
                enable_gyroscopic_forces=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.005,
                stabilization_threshold=0.0025,
                max_depenetration_velocity=1000.0,
            ),
            activate_contact_sensors=cfg.activate_contact_sensors,
        )
    return dict(
        rigid_props=RigidBodyPropertiesCfg(
            kinematic_enabled=False,
            disable_gravity=False,
            enable_gyroscopic_forces=True,
            solver_position_iteration_count=cfg.solver_position_iterations,
            solver_velocity_iteration_count=cfg.solver_velocity_iterations,
            sleep_threshold=0.005,
            stabilization_threshold=cfg.stabilization_threshold,
            max_linear_velocity=cfg.max_linear_velocity,
            max_angular_velocity=cfg.max_angular_velocity,
            max_depenetration_velocity=cfg.max_depenetration_velocity,
            linear_damping=cfg.linear_damping,
            angular_damping=cfg.angular_damping,
        ),
        collision_props=CollisionPropertiesCfg(
            contact_offset=cfg.object_contact_offset, rest_offset=0.0
        ),
        activate_contact_sensors=True,
    )


def _check_mesh_catalog_cfg(cfg: MeshObjectSourceNodeCfg) -> None:
    """A verified catalog is one source for the object library, its canonical
    orientation and its keypoint boxes: a cfg naming a second source for any
    of them is refused, by field."""
    if cfg.object_catalog_path is None:
        return
    name = type(cfg).__name__
    for attr, what in (
        ("usd_path", "the object library"),
        ("lift_base_quat", "the canonical orientation"),
        ("keypoint_half_extent", "the keypoint boxes"),
    ):
        if getattr(cfg, attr) is not None:
            raise ValueError(
                f"{name}: object_catalog_path and {attr} are both set; the catalog supplies {what}"
            )


MESH_OBJECT_PRIM_TEMPLATE = "/World/envs/env_{}/object/grasp_object"
"""Where ``MeshObjectSourceNode`` authors the object: ``.format(i)`` is env ``i``'s prim,
``.format(".*")`` the regex every env's prim matches (its ``RigidObject``, a contact
sensor's manipulated-object path)."""


def _newton_collider(cfg: MeshObjectSourceNodeCfg) -> AuthoredMeshHull | ConvexParts:
    """The collider ``cfg.newton_collider`` states, its committed parts read and checked."""
    match cfg.newton_collider:
        case AuthoredMeshHull():
            return cfg.newton_collider
        case CommittedConvexParts():
            return load_convex_parts(cfg.newton_collider, cfg.usd_path)
    raise TypeError(f"MeshObjectSourceNodeCfg.newton_collider: unknown {cfg.newton_collider!r}")


class MeshObjectSim(Protocol):
    """The simulator side of ``MeshObjectSourceNode``. Each operation serves
    the node it is given. Reset: ``setup`` → ``spawn``; refresh: ``read_sim``;
    the apply-action hook: ``apply_wrench``."""

    def setup(self, node: MeshObjectSourceNode) -> None:
        """First-reset allocation of the owned buffers (idempotent)."""

    def spawn(self, node: MeshObjectSourceNode, env_ids: torch.Tensor | None) -> None:
        """Spawn the reset rows, read them back and refresh every env's mass."""

    def read_sim(self, node: MeshObjectSourceNode) -> None:
        """Every env's root pose and velocity into the node's outputs."""

    def apply_wrench(
        self, node: MeshObjectSourceNode, forces: torch.Tensor, torques: torch.Tensor
    ) -> None:
        """Write the permanent external wrench."""


class IsaacMeshObject(AuthoredAfterClone):
    """``MeshObjectSim``'s default: the node's own Isaac Lab reads and writes (Isaac
    Lab's RigidObject root-state writes, reads and permanent wrench serve either
    simulator). Its stage side (``prepare_spawn``, ``finish_spawn``, ``check_model``,
    ``masses``, the side of the clone per-env prims are authored on) is PhysX's: the
    colliders as the asset states them, whatever the cfg's ``newton_collider``, masses from
    the root view, per-env prims after cloning."""

    backend = PhysicsBackend.PHYSX

    def prepare_spawn(self, spawn_cfg: Any, collider: AuthoredMeshHull | ConvexParts) -> None:
        """Set up ``spawn_cfg`` before an object prim is spawned from it."""

    def finish_spawn(
        self, prim_path: str, collider: AuthoredMeshHull | ConvexParts
    ) -> BodyMass | None:
        """Author on the object prim just spawned at ``prim_path``; returns the mass
        properties ``check_model`` holds the built body to, or None."""
        return None

    def check_model(
        self, collider: AuthoredMeshHull | ConvexParts, hull_masses: dict[str, BodyMass | None]
    ) -> None:
        """Refuse a built simulation whose object bodies (``hull_masses``'s keys, one per
        env, each with its prototype's ``finish_spawn`` result) do not collide as
        ``collider``."""

    def check_bound_collider(self, stated: NewtonCollider, authored: NewtonCollider) -> None:
        """Refuse a swapped graph whose ``newton_collider`` record (``stated``) the live
        stage, authored under ``authored``, does not hold. PhysX authors neither."""

    def masses(self, obj: RigidObject, device: torch.device | str) -> torch.Tensor:
        return read_rigid_body_masses(obj, backend=self.backend, device=device)

    def setup(self, node: MeshObjectSourceNode) -> None:
        node._ensure_setup()

    def spawn(self, node: MeshObjectSourceNode, env_ids: torch.Tensor | None) -> None:
        node._spawn(env_ids)

    def read_sim(self, node: MeshObjectSourceNode) -> None:
        node._read_sim()

    def apply_wrench(
        self, node: MeshObjectSourceNode, forces: torch.Tensor, torques: torch.Tensor
    ) -> None:
        node._write_wrench(forces, torques)


class NewtonMeshObject(AuthoredBeforeClone, IsaacMeshObject):
    """``MeshObjectSim`` on Newton: the same Isaac Lab operations; the object collides as
    the cfg's ``newton_collider`` states — the convex hulls of its mesh colliders or
    committed convex parts, authored on each spawned prim with the hull build's mass
    properties and checked in the built model —
    masses come from the body data, and per-env prims are authored before cloning, one
    scaled prototype per world."""

    backend = PhysicsBackend.NEWTON

    def prepare_spawn(self, spawn_cfg: Any, collider: AuthoredMeshHull | ConvexParts) -> None:
        match collider:
            case AuthoredMeshHull():
                hull_mesh_colliders(spawn_cfg)
            case ConvexParts():
                pass  # finish_spawn authors the parts on the spawned prim

    def finish_spawn(
        self, prim_path: str, collider: AuthoredMeshHull | ConvexParts
    ) -> BodyMass | None:
        match collider:
            case AuthoredMeshHull():
                return None
            case ConvexParts():
                from isaaclab.sim.utils.stage import get_current_stage

                from dextrah.newton.convex_parts import (
                    author_convex_parts,
                    importer_body_mass,
                )

                stage = get_current_stage()
                # Read before the parts replace the authored mesh as the collider.
                hull_mass = importer_body_mass(stage, prim_path)
                author_convex_parts(stage, prim_path, collider, hull_mass)
                return hull_mass
        raise TypeError(f"NewtonMeshObject.finish_spawn: unknown collider {collider!r}")

    def check_model(
        self, collider: AuthoredMeshHull | ConvexParts, hull_masses: dict[str, BodyMass | None]
    ) -> None:
        match collider:
            case AuthoredMeshHull():
                pass  # Newton's importer builds the hull itself; nothing else is authored
            case ConvexParts():
                from isaaclab_newton.physics import NewtonManager

                from dextrah.newton.convex_parts import check_convex_parts

                check_convex_parts(
                    NewtonManager.get_model(),
                    list(hull_masses),
                    collider,
                    list(hull_masses.values()),
                )

    def check_bound_collider(self, stated: NewtonCollider, authored: NewtonCollider) -> None:
        if stated != authored:
            raise RuntimeError(
                f"MeshObjectSourceNode: the cfg states the Newton collider {stated!r}, but the "
                f"live stage's objects were authored with {authored!r}; stage rebuild required"
            )


MESH_OBJECT_SIMS = {PhysicsBackend.PHYSX: IsaacMeshObject, PhysicsBackend.NEWTON: NewtonMeshObject}


class MeshObjectSourceNode(IdempotentPrivilegedNode):
    """The mesh object: per-env meshes from the cfg's ``objects_dir`` library
    or, with the cfg's ``usd_path``, that one file on every env (the env cfg then
    declares no ``objects_dir``).
    Publishes ``multi_object_idx_onehot`` (N, num_unique_objects) and
    ``object_scale`` (N, 1) from scene setup, as ``PrimitiveObjectSourceNode``
    does; with ``usd_path`` the one-hot is (N, 1) ones. With a non-empty
    ``usd_subprim_path``, only that prim of ``usd_path`` is spawned
    (``UsdSubtreeFileCfg``), on the clone-plan path under RTX only.
    Spawn pose: with ``spawn_frame`` None (the lift) about the cfg's spawn
    centre — ``x_center``, ``y_center``, ``left_right_offset``,
    ``height_above_table``, all required — at the ADR widths/rotation (on
    ``lift_base_quat``, with the peg's physics knobs, for the reposing FMB
    peg); with a ``MeshSpawnFrame`` (the insertion FMB peg) in that
    frame, see ``_frame_pose``. Publishes the reset rows' spawn position,
    env frame, as ``object_reset_pos`` (N, 3), the insertion goal's anchor, as
    ``FixtureSourceNode`` publishes ``board_reset_pos``; the lift never
    reads it. Owns the object's sim-read pose/velocity/mass
    and, when configured, the local pointcloud / bbox keypoint constants
    (surface distances come from the warp mesh query over
    ``object_prim_paths``).

    A verified asset catalog (``object_catalog_path``) in place of
    ``objects_dir`` supplies the per-object canonical base orientation (in
    place of ``lift_base_quat``) and the keypoint boxes (in place of
    ``keypoint_half_extent``). With the lift spawn (frame None),
    ``table_transforms`` draws the drop on the env's own table and
    ``rest_pose_bank_paths`` selects a recorded settled pose on the table top.

    Two scene-setup modes, dispatched on the cfg's ``spawn_objects_per_env``:

    - Default (False) — IsaacLab 3.0 ClonePlan shared-prototype path
      (pre-clone). One prototype per unique object USD is authored at
      ``env_{i}/object/grasp_object`` and the plan's clone strategy
      round-robins prototype K % num_unique to every env. LIMITED
      heterogeneity: per-env object SELECTION but HOMOGENEOUS scale (the
      cloner authors only per-env translate+orient — it has no per-env
      scale field).

    - Opt-in (True) — FULLY-HETEROGENEOUS per-env spawn path. Authors a
      unique prim per env with its own SCALE baked at spawn, enabling
      continuous per-env object scale. Scale must be baked at spawn because
      it changes collision geometry (and mass, where the asset leaves mass
      to density) — a rigid body cannot be post-clone-rescaled the way a
      pose can. Not with the newton_warp
      renderer (no per-env texture binding). The backend picks the side of
      the clone: PhysX authors the prims after cloning, outside the plan;
      Newton before it, each env's prim the prototype of its own world
      (``AuthoredBeforeClone``), since its model is built from the plan.

    The ``MeshObjectSim`` reads and writes go through ``sim_io`` (None = the backend's,
    ``MESH_OBJECT_SIMS``); the stage side (the colliders ``prepare_spawn`` prepares, the
    ``masses`` read, the side of the clone) is always the env backend's (``_backend``)."""

    def __init__(
        self,
        cfg: MeshObjectSourceNodeCfg,
        env: DexProgramEnv,
        *,
        spawn_x_width: Ref | None = None,
        spawn_y_width: Ref | None = None,
        spawn_rotation: Ref | None = None,
        xy_offset: Ref | None = None,
        table_translation: Ref | None = None,
        mated_anchor_pos: Ref | None = None,
        mated_anchor_quat: Ref | None = None,
        table_transforms: Ref | None = None,
        sim_io: MeshObjectSim | None = None,
    ) -> None:
        self._sim_io = resolve_sim_io(
            type(self).__name__, sim_io, MeshObjectSim, MESH_OBJECT_SIMS, env
        )
        _check_mesh_spawn_wiring(
            cfg,
            spawn_x_width=spawn_x_width,
            spawn_y_width=spawn_y_width,
            spawn_rotation=spawn_rotation,
            xy_offset=xy_offset,
            table_translation=table_translation,
            mated_anchor_pos=mated_anchor_pos,
            mated_anchor_quat=mated_anchor_quat,
            table_transforms=table_transforms,
        )
        if cfg.usd_path is not None:
            check_file_reference(cfg.usd_path, "MeshObjectSourceNodeCfg.usd_path")
        # SPAWN ON THE TABLE: with spawn_table_half_extents_m
        # and the table_transforms input, the drop xy is drawn in the env's
        # own table frame, inside the table minus the object's half
        # footprint (the spawn widths can only shrink that), so a drop
        # never starts off the table however the table is randomized
        if (cfg.spawn_table_half_extents_m is None) != (table_transforms is None):
            raise ValueError(
                "MeshObjectSourceNode: spawn_table_half_extents_m and the table_transforms input come together"
            )
        self.table_transforms = table_transforms
        self.env = env
        self._frame = cfg.spawn_frame
        self.spawn_x_width = spawn_x_width
        self.spawn_y_width = spawn_y_width
        self.spawn_rotation = spawn_rotation
        self.xy_offset = xy_offset
        self.table_translation = table_translation
        self.mated_anchor_pos = mated_anchor_pos
        self.mated_anchor_quat = mated_anchor_quat
        self.object_root_pos = OutTensor()
        self.object_root_quat = OutTensor()
        self.object_root_vel = OutTensor()
        self.object_mass = OutTensor()
        self.object_reset_pos = OutTensor()
        self.multi_object_idx_onehot = OutTensor()
        # The same per-env selection as an integer index (long, (N,)).
        self.multi_object_idx = OutTensor()
        self.object_scale = OutTensor()
        if cfg.pointcloud_num_points is not None:
            self.object_pc_local = OutTensor()
        # symmetry-group constants per env (held after setup)
        self.object_yaw_symmetry_order = OutTensor()
        self.object_symmetry_axis_local = OutTensor()
        self.object_end_flip_symmetric = OutTensor()
        self.object_end_flip_axis_local = OutTensor()
        # Unscaled per-env geometry: physical AABB half extents and the base offset along
        # the symmetry axis (standing height of the origin above the table)
        self.object_half_extents = OutTensor()
        self.object_base_offset = OutTensor()
        # Catalog grasp offset in metres toward the base; zero without a spec.
        self.object_grasp_offset = OutTensor()
        if cfg.keypoint_half_extent is not None or cfg.object_catalog_path is not None:
            self.object_keypoint_offsets_local = OutTensor()
        self.spawn_objects_per_env = bool(cfg.spawn_objects_per_env)
        self._setup_done = False

    @functools.cached_property
    def _backend(self) -> IsaacMeshObject:
        """The env's backend implementation: the stage side always comes from it; an
        injected ``sim_io`` replaces only the ``MeshObjectSim`` operations."""
        return backend_sim(type(self).__name__, MeshObjectSim, MESH_OBJECT_SIMS, self.env)

    @property
    def post_clone_setup(self) -> bool:
        """The side of the clone the object prims are authored on (read by the env's
        scene setup, per instance): the clone plan's prototypes before cloning, per-env
        prims on the backend's side."""
        return self.spawn_objects_per_env and self._backend.post_clone_setup

    @property
    def object_prim_paths(self) -> list[list[str]]:
        """Authored prim paths, for the warp mesh query registry."""
        return self._object_prim_paths

    def setup_scene(self) -> None:
        """Author object prims; dispatches on the cfg's spawn mode."""
        # Read before anything spawns and on every backend (the record is the task's): a
        # missing or altered committed asset fails before the scene, naming its file.
        self._newton_collider = _newton_collider(self.cfg)
        if self.spawn_objects_per_env:
            self._setup_scene_per_env()
        else:
            self._setup_scene_clone_plan()

    def _resolve_object_library(
        self,
    ) -> tuple[tuple[str, ...], tuple[str, ...], tuple[MeshAssetSpec, ...] | None]:
        """Resolve the ordered object library for author and bind paths."""
        catalog_path = self.cfg.object_catalog_path
        if catalog_path is not None:
            return self._resolve_catalog_library(catalog_path)

        if self.cfg.usd_path is not None:
            # One asset gives every env the same object identity.
            name = os.path.splitext(os.path.basename(self.cfg.usd_path))[0]
            return (name,), (local_path(self.cfg.usd_path),), None
        names, usd_paths = self._resolve_objects_dir_library()
        return names, usd_paths, None

    def _resolve_catalog_library(
        self,
        catalog_path: str,
    ) -> tuple[tuple[str, ...], tuple[str, ...], tuple[MeshAssetSpec, ...]]:
        path = resolve_catalog_path(catalog_path)
        catalog_assets = load_mesh_asset_catalog(path).manipulated_objects()
        if not catalog_assets:
            raise ValueError(
                f"{type(self).__name__}: catalog {path} contains no manipulated_object assets"
            )
        if self.cfg.object_names is not None:
            requested_names = tuple(self.cfg.object_names)
            assets_by_name = {asset.name: asset for asset in catalog_assets}
            unknown_names = sorted(set(requested_names) - assets_by_name.keys())
            if unknown_names:
                raise ValueError(
                    f"{type(self).__name__}: object_names not found in catalog {path}: {unknown_names}"
                )
            catalog_assets = tuple(assets_by_name[name] for name in requested_names)
        names = tuple(asset.name for asset in catalog_assets)
        usd_paths = tuple(str(asset.usd_path) for asset in catalog_assets)
        return names, usd_paths, catalog_assets

    def _resolve_objects_dir_library(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        objects_dir = str(tree_file(self.cfg.objects_dir, "USD"))
        names = tuple(
            sorted(
                name
                for name in os.listdir(objects_dir)
                if os.path.isdir(os.path.join(objects_dir, name))
            )
        )
        if not names:
            raise ValueError(f"{type(self).__name__}: object library is empty: {objects_dir}")
        usd_paths = tuple(os.path.join(objects_dir, name, f"{name}.usd") for name in names)
        missing = [path for path in usd_paths if not os.path.isfile(path)]
        if missing:
            raise ValueError(
                f"{type(self).__name__}: object library is missing expected USD file(s): {missing}"
            )
        return names, usd_paths

    def _prepare_object_library(self, num_envs: int, device: torch.device | str) -> None:
        names, usd_paths, catalog_assets = self._resolve_object_library()
        self._object_names = names
        self._object_usd_paths = usd_paths
        self._catalog_assets = catalog_assets
        self._multi_object_idx = torch.remainder(torch.arange(num_envs), len(names)).to(device)
        self._multi_object_idx_onehot = torch.nn.functional.one_hot(
            self._multi_object_idx, len(names)
        ).float()

    @staticmethod
    def _catalog_geometry_constants(
        assets: tuple[MeshAssetSpec, ...],
        asset_idx: torch.Tensor,
        object_scale: torch.Tensor,
        device: torch.device | str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build per-env catalog orientations and scaled keypoint-box corners."""
        base_quat_values = []
        half_extent_values = []
        for asset in assets:
            if asset.keypoint_half_extents_m is None:
                raise ValueError(
                    f"mesh catalog manipulated object requires keypoint half-extents: {asset.name}"
                )
            base_quat_values.append(asset.canonical_quat_xyzw)
            half_extent_values.append(asset.keypoint_half_extents_m)
        base_quats = torch.tensor(
            base_quat_values,
            dtype=torch.float32,
            device=device,
        )[asset_idx]
        half_extents = torch.tensor(
            half_extent_values,
            dtype=torch.float32,
            device=device,
        )[asset_idx]
        half_extents = half_extents * object_scale
        signs = torch.tensor(
            [
                [-1.0, -1.0, -1.0],
                [1.0, -1.0, -1.0],
                [1.0, 1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0],
                [1.0, -1.0, 1.0],
                [1.0, 1.0, 1.0],
                [-1.0, 1.0, 1.0],
            ],
            dtype=torch.float32,
            device=device,
        )
        keypoints = half_extents.unsqueeze(1) * signs.unsqueeze(0)
        return base_quats, keypoints

    def _ensure_env_wrapper_xform(self) -> None:
        ensure_env_object_xforms(self.env.num_envs)

    def _setup_scene_clone_plan(self) -> None:
        """Author one prototype per unique object, then replicate via the plan.

        Default IsaacLab 3.0 ClonePlan shared-prototype path. Each unique
        object USD is spawned once under env_{i}/object/grasp_object
        (i < num_unique_objects) and the clone plan round-robins prototype
        K % num_unique to every env.
        """
        import isaaclab.sim as sim_utils
        from isaaclab.assets import RigidObject, RigidObjectCfg
        from isaaclab.utils import has_kit

        env = self.env
        num_envs = env.num_envs
        device = env.device

        self._prepare_object_library(num_envs, device)
        num_unique_objects = len(self._object_names)

        # The ClonePlan shared-prototype path replicates one prototype per
        # unique object identically across envs, so it provides only LIMITED
        # heterogeneity: per-env object selection but homogeneous scale.
        # Continuous per-env object scale needs the fully-heterogeneous
        # per-env spawn path (env.objects.spawn_per_env).
        scale_min = self.cfg.object_scale_min
        scale_max = self.cfg.object_scale_max
        if scale_min != scale_max:
            raise ValueError(
                "Heterogeneous per-env object scale requires the "
                "fully-heterogeneous spawn mode: set "
                "env.objects.spawn_per_env=True (RTX-only). The default "
                "ClonePlan path supports only limited heterogeneity (per-env "
                "object selection), not per-env scale."
            )
        s = float(scale_min)
        self._object_scale = torch.full((num_envs, 1), s, device=device)

        renderer_type = self.cfg.renderer_type
        object_textures = []
        if renderer_type == "newton_warp":
            object_textures = sorted(
                glob.glob(
                    os.path.join(
                        tree_file(DISTILLATION_TEXTURES_TREE, OBJECT_TEXTURES), "**", "*.png"
                    ),
                    recursive=True,
                )
            )

        # Pre-create the env_K/object wrapper Xform on every env (destination
        # is depth-4) to dodge the IL3 usd_replicate typeless-ancestor bug.
        self._ensure_env_wrapper_xform()

        # Author one prototype per unique object at env_{i}/object/grasp_object.
        self._proto_spawn_paths = []
        proto_masses = []
        num_to_spawn = min(num_envs, num_unique_objects)
        for i in range(num_to_spawn):
            obj_usd = self._object_usd_paths[i]
            spawn_path = MESH_OBJECT_PRIM_TEMPLATE.format(i)

            visual_material = None
            if renderer_type == "newton_warp":
                # Newton fallback material: texture binding below should
                # provide the actual appearance. Keep the base white and
                # non-emissive so textured renders are not dimmed or tinted.
                visual_material = sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(1.0, 1.0, 1.0),
                    emissive_color=(0.0, 0.0, 0.0),
                )

            spawn_kwargs = dict(
                usd_path=obj_usd,
                **_mesh_physics_kwargs(self.cfg),
                scale=(s, s, s),
                mass_props=sim_utils.MassPropertiesCfg(density=500.0),
            )
            if self.cfg.usd_subprim_path:
                # Reference only the configured prim; its articulation roots are disabled below.
                from dextrah.assets.usd_subtree import UsdSubtreeFileCfg

                spawn_cfg = UsdSubtreeFileCfg(
                    source_prim_path=self.cfg.usd_subprim_path, **spawn_kwargs
                )
            else:
                spawn_cfg = sim_utils.UsdFileCfg(
                    visual_material=visual_material,
                    # IL3: disable articulation at spawn time; a per-env baseLink
                    # attribute write cannot reach the prims before cloning.
                    articulation_props=ArticulationRootPropertiesCfg(articulation_enabled=False),
                    **spawn_kwargs,
                )
            self._backend.prepare_spawn(spawn_cfg, self._newton_collider)
            spawn_cfg.func(spawn_path, spawn_cfg)
            proto_masses.append(self._backend.finish_spawn(spawn_path, self._newton_collider))
            if self.cfg.usd_subprim_path:
                disable_articulation_roots(sim_utils.get_current_stage().GetPrimAtPath(spawn_path))
            # IsaacLab's UsdFile spawner skips the override without Kit;
            # its material authoring and binding APIs work directly on USD.
            if visual_material is not None and not has_kit():
                material_path = f"{spawn_path}/{spawn_cfg.visual_material_path}"
                visual_material.func(material_path, visual_material)
                sim_utils.bind_visual_material(spawn_path, material_path)
            self._proto_spawn_paths.append(spawn_path)

            if renderer_type == "newton_warp" and object_textures:
                from pxr import Gf, Sdf, UsdShade

                stage = sim_utils.get_current_stage()
                grasp_prim = stage.GetPrimAtPath(spawn_path)
                try:
                    shader_prim = grasp_prim.GetChildren()[0].GetChildren()[0].GetChildren()[0]
                except IndexError:
                    shader_prim = None
                if shader_prim is None or not shader_prim.IsValid():
                    raise ValueError(
                        "Newton object texture binding requires an OmniPBR "
                        f"shader under {spawn_path}, but none was found."
                    )

                tex = random.choice(object_textures)
                proto_attrs = [
                    ("diffuse_texture", Sdf.ValueTypeNames.Asset, tex),
                    ("project_uvw", Sdf.ValueTypeNames.Bool, True),
                    ("texture_scale", Sdf.ValueTypeNames.Float2, (2.0, 2.0)),
                    (
                        "diffuse_tint",
                        Sdf.ValueTypeNames.Color3f,
                        Gf.Vec3f(1.0, 1.0, 1.0),
                    ),
                ]
                prop_names = shader_prim.GetPropertyNames()
                shader = UsdShade.Shader(shader_prim)
                for attr_name, attr_type, value in proto_attrs:
                    full_name = f"inputs:{attr_name}"
                    if full_name not in prop_names:
                        shader.CreateInput(attr_name, attr_type)
                    shader_prim.GetAttribute(full_name).Set(value)

        self._destination_template = MESH_OBJECT_PRIM_TEMPLATE

        regex = MESH_OBJECT_PRIM_TEMPLATE.format(".*")
        self._object = RigidObject(RigidObjectCfg(prim_path=regex, spawn=None))
        self._object_regex_path = regex
        self._object_prim_paths = [[MESH_OBJECT_PRIM_TEMPLATE.format(i) for i in range(num_envs)]]
        # Each env body's finish_spawn result, which check_model holds the built model to:
        # its prototype's, env_K <- prototype K % num_unique (clone_groups).
        self._newton_hull_masses: dict[str, BodyMass | None] = {
            path: proto_masses[k % len(proto_masses)]
            for k, path in enumerate(self._object_prim_paths[0])
        }
        self._authored_stage = True

        # Register with env/scene: the env exposes the object asset and these attr names to
        # bind_scene's geometry guards, VisualRandomizationNode and tests
        env.object = self._object
        env._object_prim_paths = self._object_prim_paths
        env.multi_object_idx_onehot = self._multi_object_idx_onehot
        env.object_scale = self._object_scale
        env._mesh_object_newton_collider = self.cfg.newton_collider
        if self._catalog_assets is not None:
            env._mesh_object_asset_signature = _library_signature(
                self._object_names, self._catalog_assets
            )
        env.scene.rigid_objects[self.cfg.entity_name] = self._object

    def _setup_scene_per_env(self) -> None:
        """Author a unique per-env object prim with per-env baked scale.

        FULLY-HETEROGENEOUS spawn path (opt-in via
        env.objects.spawn_per_env=True). It authors each per-env prim's full
        path directly via DefinePrim (NOT via the cloner's usd_replicate), so
        it can bake a per-env object SCALE at spawn; the backend's side of the
        clone (``post_clone_setup``) decides whether the plan routes the prims
        (Newton) or never sees them (PhysX).

        Defensive ancestor handling: we pre-author the env_{i}/object
        wrapper Xform on every env before the spawn loop (via
        _ensure_env_wrapper_xform) so the depth-4 destination composes
        against a defined Xform ancestor rather than relying on DefinePrim's
        auto-created ancestor spec. Safe on either side of the clone: the
        env roots exist before any prototype is authored
        (``prepare_scene_clone_roots``), and env_{i}/object does not yet exist.
        """
        import isaaclab.sim as sim_utils
        from isaaclab.assets import RigidObject, RigidObjectCfg

        env = self.env
        num_envs = env.num_envs
        device = env.device

        self._prepare_object_library(num_envs, device)

        # Per-env object scale (heterogeneous scale supported here).
        self._object_scale = draw_object_scales(self.cfg, num_envs, device)

        # Defensively pre-author env_{i}/object as a defined Xform on every
        # env (depth-4 destination). See method docstring.
        self._ensure_env_wrapper_xform()

        # The authored pose until the first reset writes the spawn state.
        if self._frame is not None:
            init_pose = dict(pos=self._frame.spawn_pos, rot=self._frame.base_quat)
        elif self.cfg.lift_base_quat is not None:
            init_pose = dict(pos=(-0.5, 0.0, 0.5), rot=self.cfg.lift_base_quat)
        else:
            init_pose = dict(pos=(-0.5, 0.0, 0.5))
        prim_paths = [[]]
        # Each env body's finish_spawn result, which check_model holds the built model to.
        self._newton_hull_masses: dict[str, BodyMass | None] = {}
        self._authored_stage = True
        for i in range(num_envs):
            object_idx = int(self._multi_object_idx[i].item())
            obj_usd = self._object_usd_paths[object_idx]
            prim_path = MESH_OBJECT_PRIM_TEMPLATE.format(i)
            prim_paths[0].append(prim_path)
            s = self._object_scale[i].item()
            spawn_cfg = sim_utils.UsdFileCfg(
                usd_path=obj_usd,
                **_mesh_physics_kwargs(self.cfg),
                # A mesh object is one rigid body, even if its USD carries articulation metadata.
                articulation_props=ArticulationRootPropertiesCfg(articulation_enabled=False),
                scale=(s, s, s),
                mass_props=sim_utils.MassPropertiesCfg(density=500.0),
            )
            self._backend.prepare_spawn(spawn_cfg, self._newton_collider)
            RigidObject(
                RigidObjectCfg(
                    prim_path=prim_path,
                    spawn=spawn_cfg,
                    init_state=RigidObjectCfg.InitialStateCfg(**init_pose),
                )
            )
            self._newton_hull_masses[prim_path] = self._backend.finish_spawn(
                prim_path, self._newton_collider
            )
        regex = MESH_OBJECT_PRIM_TEMPLATE.format(".*")
        self._object = RigidObject(RigidObjectCfg(prim_path=regex, spawn=None))
        self._object_regex_path = regex
        self._object_prim_paths = prim_paths

        # Identical downstream env state to the ClonePlan path (physics I/O,
        # mesh queries, visual randomization).
        env.object = self._object
        env._object_prim_paths = self._object_prim_paths
        env.multi_object_idx_onehot = self._multi_object_idx_onehot
        env.object_scale = self._object_scale
        env._mesh_object_newton_collider = self.cfg.newton_collider
        if self._catalog_assets is not None:
            env._mesh_object_asset_signature = _library_signature(
                self._object_names, self._catalog_assets
            )
        env.scene.rigid_objects[self.cfg.entity_name] = self._object

    def clone_groups(self) -> list[tuple[list[str], str]]:
        # ClonePlan shared-prototype path: the clone strategy
        # round-robins env_K <- prototype K % num_unique. The per-env path's
        # groups are its backend's (none after cloning; one prototype per
        # world before it).
        if self.spawn_objects_per_env:
            return self._backend.clone_groups(self)
        return [(list(self._proto_spawn_paths), self._destination_template)]

    def _prototype_clone_groups(self) -> list[tuple[list[str], str]]:
        """Each env's prim as the prototype of its own world (``AuthoredBeforeClone``)."""
        return [(list(self._object_prim_paths[0]), MESH_OBJECT_PRIM_TEMPLATE)]

    def bind_scene(self) -> None:
        """Swap path: reuse the live regex RigidObject and RECOVER the
        authored stage state from the host aliases — object selection and
        scale are baked at authoring (scale changes collision geometry and
        mass) and, in the per-env spawn mode, randomly drawn, so they can
        never be recomputed from this graph's cfg. The env aliases written
        at setup_scene are the stage record. A cfg whose object library
        disagrees with the authored selection width is an env-spec
        mismatch: reject."""
        env = self.env

        self._object = live_scene_entity(
            env, "rigid_objects", self.cfg.entity_name, type(self).__name__
        )
        # Both author paths bind the view at this regex; the point-cloud
        # sampler reads it at the first reset.
        self._object_regex_path = MESH_OBJECT_PRIM_TEMPLATE.format(".*")
        for alias, attr in (
            ("_object_prim_paths", "_object_prim_paths"),
            ("multi_object_idx_onehot", "_multi_object_idx_onehot"),
            ("object_scale", "_object_scale"),
            ("_mesh_object_newton_collider", "_authored_newton_collider"),
        ):
            value = getattr(env, alias, None)
            if value is None:
                raise RuntimeError(
                    f"{type(self).__name__}.bind_scene: live stage has no "
                    f"'{alias}' record — the authoring graph had no object "
                    f"source; stage rebuild required"
                )
            setattr(self, attr, value)
        self._backend.check_bound_collider(self.cfg.newton_collider, self._authored_newton_collider)
        self._authored_stage = False  # _check_built_model: the authoring graph checked

        names, usd_paths, catalog_assets = self._resolve_object_library()
        self._object_names = names
        self._object_usd_paths = usd_paths
        self._catalog_assets = catalog_assets
        num_unique = len(names)
        authored_width = self._multi_object_idx_onehot.shape[1]
        if authored_width != num_unique:
            raise RuntimeError(
                f"{type(self).__name__}.bind_scene: object library has "
                f"{num_unique} unique objects "
                f"but the live stage authored {authored_width} — object "
                f"library changes are env-spec; stage rebuild required"
            )
        if catalog_assets is not None:
            expected_signature = _library_signature(names, catalog_assets)
            # recorded on the env by the author path; None = no mesh library authored
            authored_signature = getattr(env, "_mesh_object_asset_signature", None)
            if authored_signature != expected_signature:
                raise RuntimeError(
                    f"{type(self).__name__}.bind_scene: catalog signature "
                    "does not match the mesh assets baked into the live stage; "
                    "stage rebuild required"
                )
        self._multi_object_idx = torch.argmax(self._multi_object_idx_onehot, dim=1).to(env.device)

        env.object = self._object

    def _ensure_setup(self) -> None:
        """First-reset allocation: spawn-center params (the cfg's knobs),
        rotation unit vectors, and the owned state buffers. Runs after
        sim.reset() has populated the data buffers."""
        if self._setup_done:
            return
        env = self.env
        num_envs = env.num_envs
        device = env.device

        if self._frame is None:
            cfg = self.cfg
            self._x_center = cfg.x_center
            self._height_above_table = cfg.height_above_table

            # Y-center per env: base y_center + arm-side bias from left_right_offset.
            # y_center: global offset (e.g. 0.1 for KA camera visibility).
            # left_right_offset: arm-side bias for a dual-arm robot.
            # The arm each env drives picks the side (``env_arm_index``, ``arm_spawn_y``).
            self._y_center = torch.tensor(
                [
                    arm_spawn_y(arm, cfg.y_center, cfg.left_right_offset)
                    for arm in env_arm_index(self.profile.active_arms, num_envs)
                ],
                device=device,
            )
            # The canonical orientation under the noise, (1, 4) XYZW, or None.
            self._lift_base_quat = (
                None
                if cfg.lift_base_quat is None
                else torch.tensor(cfg.lift_base_quat, dtype=torch.float32, device=device).unsqueeze(
                    0
                )
            )
        else:
            # The explicit frame's pose, env frame, (1, 3) / (1, 4) XYZW.
            self._frame_pos = torch.tensor(
                self._frame.spawn_pos, dtype=torch.float32, device=device
            ).unsqueeze(0)
            self._frame_quat = torch.tensor(
                self._frame.base_quat, dtype=torch.float32, device=device
            ).unsqueeze(0)

        # Unit vectors for rotation randomization
        self._x_unit_tensor = (
            torch.tensor([1, 0, 0], dtype=torch.float, device=device)
            .unsqueeze(0)
            .expand(num_envs, -1)
        )
        self._y_unit_tensor = (
            torch.tensor([0, 1, 0], dtype=torch.float, device=device)
            .unsqueeze(0)
            .expand(num_envs, -1)
        )

        if self.table_transforms is not None:
            # the object's half footprint for the on-table spawn: the
            # larger xy physical half extent (conservative for any yaw),
            # scaled; both spawn paths have set the library and scale
            # bank rest poses are TILTED (any stable face) and yawed: the
            # orientation-independent bound of a centred box's xy footprint
            # is its bounding RADIUS |half extents| (a 45-degree square
            # already exceeds max(hx, hy)); the drop path keeps its xy rule
            bank = bool(self.cfg.rest_pose_bank_paths)

            def _bound(asset, pth) -> float:
                if bank:
                    # origin-relative radius: farthest AABB corner from the
                    # prim origin (USD); catalog physical extents are
                    # authored about the origin (centred box) by contract
                    if asset is None:
                        return _usd_bounding_radius_m(pth)
                    h = tuple(float(v) for v in asset.physical_half_extents_m)
                    return math.sqrt(h[0] ** 2 + h[1] ** 2 + h[2] ** 2)
                h = (
                    tuple(float(v) for v in asset.physical_half_extents_m)
                    if asset is not None
                    else _usd_half_extents_m(pth)
                )
                return max(h[0], h[1])

            assets = (
                self._catalog_assets
                if self._catalog_assets is not None
                else (None,) * len(self._object_usd_paths)
            )
            # Directory entries measure their footprint from USD bounds.
            half_xy_lib = [_bound(a, pth) for a, pth in zip(assets, self._object_usd_paths)]
            half_xy = torch.tensor(half_xy_lib, dtype=torch.float32, device=device)[
                self._multi_object_idx.to(device)
            ]
            self._spawn_half_xy = half_xy * self._object_scale[:, 0].to(device)

        # Owned state buffers
        self.object_root_pos = torch.zeros(num_envs, 3, device=device)
        quat = torch.zeros(num_envs, 4, device=device)
        quat[:, 3] = 1.0  # XYZW identity (IsaacLab 3.0)
        self.object_root_quat = quat
        self.object_root_vel = torch.zeros(num_envs, 6, device=device)
        self.object_mass = torch.ones(num_envs, 1, device=device)
        self.object_reset_pos = torch.zeros(num_envs, 3, device=device)
        self.multi_object_idx_onehot = self._multi_object_idx_onehot
        self.object_scale = self._object_scale
        if self.cfg.pointcloud_num_points is not None:
            # The mesh prims hold the per-env scale as a root xformOp the
            # sampler discards: restore it here.
            self.object_pc_local = object_point_cloud(
                self.cfg,
                num_envs,
                self._object_regex_path,
                device,
            ) * self._object_scale.unsqueeze(-1)
        if self.cfg.keypoint_half_extent is not None:
            self.object_keypoint_offsets_local = bbox_keypoint_offsets(
                self.cfg.keypoint_half_extent, num_envs, device
            )
        self.multi_object_idx = self._multi_object_idx
        # The catalog's per-object canonical orientation under the drop noise
        # (N, 4) XYZW, and its keypoint boxes; None without a catalog (no
        # identity composition, so the drop noise is the spawn orientation).
        self._object_base_quat_xyzw = None
        if self._catalog_assets is not None:
            base_quat, keypoint_offsets = self._catalog_geometry_constants(
                self._catalog_assets,
                self._multi_object_idx,
                self._object_scale,
                device,
            )
            self._object_base_quat_xyzw = base_quat
            self.object_keypoint_offsets_local = keypoint_offsets

        # per-env SYMMETRY constants for orientation errors modulo the
        # object's symmetry group (repose family with pegs):
        # catalog specs supply yaw_symmetry_order (0 = continuous),
        # insertion_axis_local and the end flip; objects without a spec
        # (VisDex) are treated as asymmetric (order 1, no flip)
        assets_for_sym = (
            self._catalog_assets
            if self._catalog_assets is not None
            else (None,) * len(self._object_names)
        )
        order_lib, axis_lib, flip_lib, flip_axis_lib = [], [], [], []
        for a in assets_for_sym:
            order_lib.append(
                int(a.yaw_symmetry_order)
                if a is not None and a.yaw_symmetry_order is not None
                else 1
            )
            axis_lib.append(
                tuple(float(v) for v in a.insertion_axis_local)
                if a is not None and a.insertion_axis_local is not None
                else (0.0, 0.0, 1.0)
            )
            flip_lib.append(
                bool(a.end_flip_symmetric)
                if a is not None and a.end_flip_symmetric is not None
                else False
            )
            flip_axis_lib.append(
                tuple(float(v) for v in a.end_flip_axis_local)
                if a is not None and a.end_flip_axis_local is not None
                else (1.0, 0.0, 0.0)
            )
        idx_dev = self._multi_object_idx.to(device)
        half_lib, base_lib, grasp_lib = [], [], []
        for a, pth in zip(assets_for_sym, self._object_usd_paths):
            h = (
                tuple(float(v) for v in a.physical_half_extents_m)
                if a is not None
                else tuple(float(v) for v in _usd_half_extents_m(pth))
            )
            half_lib.append(h)
            if a is not None:
                b = float(a.base_offset_m)
            else:
                ax = axis_lib[len(base_lib)]
                b = sum(abs(float(c)) * float(e) for c, e in zip(ax, h))
            base_lib.append(float(b))
            g = a.grasp_offset_m if a is not None else None
            if g is not None and float(g) < 0.0:
                raise ValueError(f"MeshObjectSourceNode: {a.name!r} grasp_offset_m must be >= 0")
            grasp_lib.append(float(g) if g is not None else 0.0)
        self.object_half_extents = torch.tensor(half_lib, dtype=torch.float32, device=device)[
            idx_dev
        ]
        self.object_base_offset = torch.tensor(base_lib, dtype=torch.float32, device=device)[
            idx_dev
        ]
        self.object_grasp_offset = torch.tensor(grasp_lib, dtype=torch.float32, device=device)[
            idx_dev
        ]
        self.object_yaw_symmetry_order = torch.tensor(order_lib, dtype=torch.long, device=device)[
            idx_dev
        ]
        self.object_symmetry_axis_local = torch.tensor(
            axis_lib, dtype=torch.float32, device=device
        )[idx_dev]
        self.object_end_flip_symmetric = torch.tensor(flip_lib, dtype=torch.bool, device=device)[
            idx_dev
        ]
        self.object_end_flip_axis_local = torch.tensor(
            flip_axis_lib, dtype=torch.float32, device=device
        )[idx_dev]

        # rest-pose bank: settled poses replace the mid-air drop;
        # validated once here, sampled per reset on device
        self._rest_table = None
        if self.cfg.rest_pose_bank_paths:
            # loaded ONCE per env process and kept on the env: a behavior
            # swap rebuilds this node and must not re-read the npz banks
            # (a measurable share of the swap setup time otherwise)
            key = (
                tuple(self.cfg.rest_pose_bank_paths),
                tuple(self._object_names),
                str(device),
                int(self.cfg.rest_pose_min_poses),
            )
            tables = getattr(env, "_rest_pose_tables", None)
            if tables is None:  # first mesh source on this env creates the cache
                tables = {}
                env._rest_pose_tables = tables
            table = tables.get(key)
            if table is None:
                from dextrah.assets.rest_pose_bank import RestPoseBank

                bank = None
                for raw in self.cfg.rest_pose_bank_paths:
                    part = RestPoseBank.load(local_path(raw))
                    bank = part if bank is None else bank.merge(part)
                table = bank.tensors(
                    self._object_names, device, min_poses=int(self.cfg.rest_pose_min_poses)
                )
                tables[key] = table
            self._rest_table = table
            self._table_half_z = float(self.cfg.table_half_extents[2])

        self._check_built_model()
        self._setup_done = True

    def _check_built_model(self) -> None:
        """The build boundary, once before the first episode: the built model's object
        bodies collide as the cfg states. Only the graph that authored the stage checks; a
        graph a swap bound (``bind_scene``) holds the record the stage was authored under,
        and mass randomization may have moved the bodies' masses since the first check."""
        if self._authored_stage:
            self._backend.check_model(self._newton_collider, self._newton_hull_masses)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Spawn the reset rows through ``_spawn`` (the lift spawn, or the
        explicit frame) and read them back. The untouched rows keep their last
        pull: the same row-wise read-back, and the same known limit, as
        ``PrimitiveObjectSourceNode.reset`` — on a reset step where nothing
        pulled the object channels between the tick and a partial reset, the
        untouched envs serve the previous cycle's reading for that one step."""
        self._sim_io.setup(self)
        self._sim_io.spawn(self, env_ids)

    def _frame_pose(self, env_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The explicit spawn frame's env-frame pose for ``env_ids``: ``spawn_pos`` plus the
        wired XY offset, plus the wired table translation; ``base_quat`` with
        the orientation noise on top — ``quat_mul(quat_mul(q_x, q_y), base)``
        — when ``spawn_rotation`` is wired, else exactly ``base_quat``. A
        mated frame is the wired anchor pose, exactly."""
        from isaaclab.utils.math import quat_from_angle_axis, quat_mul, sample_uniform

        if self._frame.mated_anchor:
            return self.mated_anchor_pos[env_ids], self.mated_anchor_quat[env_ids]
        n = env_ids.shape[0]
        pos = self._frame_pos.expand(n, -1).clone()
        if self.xy_offset is not None:
            pos[:, :2] += self.xy_offset[env_ids]
        if self.table_translation is not None:
            pos += self.table_translation[env_ids]
        quat = self._frame_quat.expand(n, -1)
        if self.spawn_rotation is not None:
            rotation = self.spawn_rotation
            rot_noise = sample_uniform(-rotation, rotation, (n, 2), device=pos.device)
            q_x = quat_from_angle_axis(rot_noise[:, 0] * torch.pi, self._x_unit_tensor[env_ids])
            q_y = quat_from_angle_axis(rot_noise[:, 1] * torch.pi, self._y_unit_tensor[env_ids])
            quat = quat_mul(quat_mul(q_x, q_y), quat)
        return pos, quat

    def _spawn(self, env_ids: torch.Tensor | None) -> None:
        """Randomize and write the object spawn state to sim, then read it
        back — ``IsaacMeshObject.spawn``. Frame None: ``_lift_spawn``. A
        frame: ``_frame_pose``."""
        env = self.env
        obj = self._object
        num_envs = env.num_envs
        device = env.device

        if env_ids is None:
            env_ids = torch.arange(num_envs, device=device)

        N = num_envs

        object_start_state = torch.zeros(N, 13, device=device)

        if self._frame is not None:
            pos, quat = self._frame_pose(env_ids)
            object_start_state[env_ids, :3] = pos
            object_start_state[env_ids, 3:7] = quat
        else:
            self._lift_spawn(object_start_state, env_ids)

        # Publish the goal anchor in the env frame before converting the sim write to world frame.
        self.object_reset_pos[env_ids] = object_start_state[env_ids, :3]
        object_default_state = object_start_state[env_ids]
        object_default_state[:, 0:3] += env.scene.env_origins[env_ids]
        # Use explicit pose/velocity writes instead of the deprecated combined API.
        obj.write_root_pose_to_sim_index(root_pose=object_default_state[:, :7], env_ids=env_ids)
        obj.write_root_velocity_to_sim_index(
            root_velocity=object_default_state[:, 7:], env_ids=env_ids
        )

        # Pull fresh state (IsaacLab 3.0: wrap warp reads, then index)
        self.object_root_pos[env_ids] = isaaclab_array_to_torch(obj.data.root_pos_w)[env_ids]
        self.object_root_quat[env_ids] = isaaclab_array_to_torch(obj.data.root_quat_w)[env_ids]
        self.object_root_vel[env_ids] = isaaclab_array_to_torch(obj.data.root_vel_w)[env_ids]

        # ADR randomizes masses for every env before the partial reset.
        masses = self._backend.masses(obj, device)
        self.object_mass.copy_(masses)

    def _lift_spawn(self, object_start_state: torch.Tensor, env_ids: torch.Tensor) -> None:
        """The lift spawn (frame None) of ``env_ids`` into ``object_start_state``:
        ADR widths about the cfg's spawn centre (or on the env's own table),
        table-relative height and
        ADR orientation noise on the canonical orientation (``lift_base_quat``
        or the catalog's), or a rest-pose bank's settled pose."""
        from isaaclab.utils.math import quat_from_angle_axis, quat_mul, sample_uniform

        env = self.env
        device = env.device
        num_ids = env_ids.shape[0]

        # ADR device scalars, broadcast into the sampled tensors (no host sync).
        x_width_spawn = self.spawn_x_width
        y_width_spawn = self.spawn_y_width
        rotation = self.spawn_rotation
        # XY position
        object_xy = torch.rand(num_ids, 2, device=device) - 0.5
        if self.table_transforms is not None:
            # the env's own table minus the object's half footprint,
            # capped by the spawn widths; drawn in the table frame
            from dextrah.program.table_frame import (
                table_pose_local,
                table_to_env_xy,
            )

            hx, hy = (float(v) for v in self.cfg.spawn_table_half_extents_m)
            obj_half = self._spawn_half_xy[env_ids]
            half_x = torch.clamp(torch.minimum(0.5 * x_width_spawn, hx - obj_half), min=0.0)
            half_y = torch.clamp(torch.minimum(0.5 * y_width_spawn, hy - obj_half), min=0.0)
            center, yaw = table_pose_local(self.table_transforms, env.scene.env_origins, env_ids)
            half_xy = torch.stack((half_x, half_y), dim=-1)

            def _draw(unit: torch.Tensor) -> torch.Tensor:
                return table_to_env_xy(2.0 * unit * half_xy, center.to(device), yaw.to(device))

            object_xy = _draw(object_xy)
        else:
            object_xy[:, 0] *= x_width_spawn
            object_xy[:, 0] += self._x_center
            object_xy[:, 1] *= y_width_spawn
            object_xy[:, 1] += self._y_center[env_ids]
        object_start_state[env_ids, :2] = object_xy

        # Z from table (single source of truth -- read from Isaac Lab API).
        # IsaacLab 3.0: table.data.root_pos_w is a warp array; wrap before the
        # subtraction with the torch env_origins.
        table_z_rel = (
            isaaclab_array_to_torch(env.table.data.root_pos_w)[:, 2] - env.scene.env_origins[:, 2]
        )
        if self._rest_table is not None:
            # bank rest pose: recorded settled orientation (xyzw, random
            # yaw applied by the sampler) resting on the table top
            q_rest, h_unit = self._rest_table.sample(self._multi_object_idx[env_ids])
            object_start_state[env_ids, 2] = rest_spawn_height(
                table_z_rel[env_ids],
                self._table_half_z,
                h_unit,
                self._object_scale[env_ids, 0],
                float(self.cfg.rest_pose_gap_m),
            )
            object_start_state[env_ids, 3:7] = q_rest
        else:
            object_start_state[:, 2] = table_z_rel + self._height_above_table

            # Rotation
            rot_noise = sample_uniform(-rotation, rotation, (num_ids, 2), device=device)
            q_x = quat_from_angle_axis(rot_noise[:, 0] * torch.pi, self._x_unit_tensor[env_ids])
            q_y = quat_from_angle_axis(rot_noise[:, 1] * torch.pi, self._y_unit_tensor[env_ids])
            quat = quat_mul(q_x, q_y)
            if self._lift_base_quat is not None:
                quat = quat_mul(quat, self._lift_base_quat.expand(num_ids, -1))
            elif self._object_base_quat_xyzw is not None:
                quat = quat_mul(quat, self._object_base_quat_xyzw[env_ids])
            object_start_state[env_ids, 3:7] = quat

    def adopt(self) -> None:
        """Swap-continuity seed: read the object's CURRENT sim pose/vel/mass
        into the owned buffers instead of respawning it (see
        ArticulationSourceNode.adopt). Read-only, idempotent."""
        self._sim_io.setup(self)
        self._sim_io.read_sim(self)
        self.object_mass.copy_(self._backend.masses(self._object, self.env.device))

    def refresh(self) -> None:
        self._sim_io.read_sim(self)

    def _read_sim(self) -> None:
        """Pull fresh root state from the RigidObject — ``IsaacMeshObject.read_sim``."""

        obj = self._object
        # IsaacLab 3.0: asset.data.* are warp arrays — wrap reads in wp.to_torch.
        self.object_root_pos.copy_(isaaclab_array_to_torch(obj.data.root_pos_w))
        self.object_root_quat.copy_(isaaclab_array_to_torch(obj.data.root_quat_w))
        self.object_root_vel.copy_(isaaclab_array_to_torch(obj.data.root_vel_w))

    # The wrench's sim write lives on the object's owner.
    def apply_wrench(self, forces: torch.Tensor, torques: torch.Tensor) -> None:
        self._sim_io.apply_wrench(self, forces, torques)

    def _write_wrench(self, forces: torch.Tensor, torques: torch.Tensor) -> None:
        """``IsaacMeshObject.apply_wrench``."""
        self._object.permanent_wrench_composer.set_forces_and_torques_index(
            forces=forces, torques=torques
        )


@dataclass(kw_only=True)
class MeshObjectSourceNodeCfg(NodeCfg):
    class_type = MeshObjectSourceNode
    # Scene entity key used to bind the spawned mesh object.
    entity_name: str = "object"
    # The asset tree holding the mesh library as ``USD/<name>/<name>.usd`` (a library task's
    # ``objects.dir``; None for a task that spawns its spec's USD): the objects without a
    # catalog or usd_path.
    objects_dir: str | None = None
    # One object USD on every env in place of the objects_dir library; None = the library.
    # Set, the file must exist and
    # objects_dir must be None (the env cfg must not declare one).
    usd_path: str | None = None
    # The scene-setup mode (the env cfg's spawn_objects_per_env; the node's
    # docstring): True authors one prim per env post-clone, False the clone plan.
    spawn_objects_per_env: bool
    # What Newton collides (mesh_colliders): the authored mesh's convex hull, or committed
    # convex parts of usd_path's collision mesh. Every task states it; PhysX keeps the
    # collider the asset authors.
    newton_collider: NewtonCollider
    # The env's renderer (renderer_cfg.renderer_type, scene_renderer_type); None = a
    # headless build. newton_warp refuses the per-env spawn and the sub-prim spawn.
    renderer_type: str | None = None
    # One prim of usd_path spawned alone, an absolute path such as "/World/Male";
    # "" = the whole file. Clone-plan path, RTX only.
    usd_subprim_path: str
    # Object scale randomization (per-env, fixed at scene creation).
    # When min == max, all objects use that scale (no randomization).
    object_scale_min: float = 1.0
    # Dimensionless upper endpoint of the fixed per-env geometry scale.
    object_scale_max: float = 1.0
    # Optional verified catalog. Relative paths resolve from src/dextrah/assets.
    # Catalog mode provides canonical orientation plus reposing geometry.
    object_catalog_path: str | None = None
    # Optional explicit catalog subset, preserved in the requested order.
    object_names: tuple[str, ...] | None = None
    # Contact sensors on the lift spawn's bodies; a spawn_frame or a
    # lift_base_quat always activates them (_mesh_physics_kwargs).
    activate_contact_sensors: bool = False
    # (x, y) half extents of the table: the drop spawn is drawn on the env's
    # own table (table_transforms input) instead of the env-frame rectangle
    spawn_table_half_extents_m: tuple[float, float] | None = None
    # rest-pose bank(s) (.npz, dextrah.assets.rest_pose_bank format 2; asset-tree
    # references or absolute paths): when set, the drop spawn
    # takes a recorded settled pose (random yaw) placed at the table TOP +
    # height_unit * scale + rest_pose_gap_m instead of the mid-air drop;
    # every library object needs >= rest_pose_min_poses rows (fail loud)
    rest_pose_bank_paths: tuple[str, ...] | None = None
    # Gap between a recorded resting pose's underside and the table top.
    rest_pose_gap_m: float = 0.001
    # Minimum bank rows required for every object in the selected library.
    rest_pose_min_poses: int = 1
    # the env's table slab half extents (x, y, half thickness; the env cfg's
    # table_half_extents): required with rest_pose_bank_paths, whose half
    # thickness locates the table top
    table_half_extents: tuple[float, float, float] | None = None
    # Explicit spawn frame (the FMB peg); None = the lift spawn about the four
    # spawn-centre knobs below, with lift physics settings unless lift_base_quat is set.
    spawn_frame: MeshSpawnFrame | None = None
    # Lift spawn centre (_LIFT_SPAWN_KNOBS): all required without a spawn_frame,
    # all None with one. x_center / y_center plus the arm-side left_right_offset
    # centre the ADR-width draw; height_above_table is over the live table top.
    x_center: float | None = None
    # Metres, nominal lift-spawn Y in the env frame before the arm-side offset.
    y_center: float | None = None
    # Metres of signed Y displacement for the active arm's spawn side.
    left_right_offset: float | None = None
    # Metres above the live table top for the lift reset spawn.
    height_above_table: float | None = None
    # The lift spawn's canonical orientation (XYZW) under its ADR orientation
    # noise, composed quat_mul(quat_mul(q_x, q_y), base) at reset and the
    # per-env spawn's initial rotation. Without a spawn_frame it and the
    # nine physics knobs are all-or-none; None uses the catalog's canonical
    # orientation, or identity without a catalog, beneath the ADR noise.
    lift_base_quat: tuple[float, float, float, float] | None = None
    # Physics knobs: all required with a spawn_frame or a lift_base_quat, all
    # None without both (_MESH_FRAME_KNOBS); the task cfg owns their values.
    # Metres from the collision surface at which contacts begin.
    object_contact_offset: float | None = None
    # Rigid-body linear-velocity damping passed to the physics backend.
    linear_damping: float | None = None
    # Rigid-body angular-velocity damping passed to the physics backend.
    angular_damping: float | None = None
    # Position-solver iterations requested for each object body.
    solver_position_iterations: int | None = None
    # Velocity-solver iterations requested for each object body.
    solver_velocity_iterations: int | None = None
    # Mass-normalized kinetic-energy threshold for physics stabilization.
    stabilization_threshold: float | None = None
    # Maximum contact-separation speed in metres per second.
    max_depenetration_velocity: float | None = None
    # Object speed limit in metres per second.
    max_linear_velocity: float | None = None
    # Object angular-speed limit passed to the rigid-body physics config.
    max_angular_velocity: float | None = None
    # Optional local-geometry constants (see object_point_cloud / bbox_keypoint_offsets);
    # None = not produced.
    pointcloud_num_points: int | None = None  # with pointcloud_seed: object_pc_local (N, K, 3)
    # Seed for deterministic local-surface sampling when a point cloud is requested.
    pointcloud_seed: int | None = None
    keypoint_half_extent: float | None = None  # object_keypoint_offsets_local (N, 8, 3)

    def __post_init__(self) -> None:
        super().__post_init__()
        name = type(self).__name__
        _check_mesh_spawn_cfg(self)
        check_local_geometry_cfg(self)
        _check_mesh_catalog_cfg(self)
        check_usd_subprim(self)
        if self.objects_dir is not None and not is_tree_name(self.objects_dir):
            raise ValueError(
                f"{name}.objects_dir={self.objects_dir!r} must name an asset tree "
                f"({TREE_NAME_RULE}): the library is read from that tree's USD/ directory"
            )
        if self.usd_path is not None and self.objects_dir is not None:
            # The file replaces the library: a cfg naming both names two sources
            # for one object.
            raise ValueError(
                f"{name}.usd_path={self.usd_path!r} and the env cfg's "
                f"objects.dir={self.objects_dir!r} are both set: the file replaces the "
                "library, so the env cfg must not declare objects.dir"
            )
        if isinstance(self.newton_collider, CommittedConvexParts) and (
            self.usd_path is None or self.usd_subprim_path
        ):
            # The parts decompose one file's collision mesh: a library has no one file, and
            # a sub-prim spawn places that mesh elsewhere in the object.
            raise ValueError(
                f"{name}.newton_collider={self.newton_collider!r} needs the whole usd_path "
                f"spawned; received usd_path={self.usd_path!r}, "
                f"usd_subprim_path={self.usd_subprim_path!r}"
            )
        if self.spawn_objects_per_env and self.renderer_type == "newton_warp":
            raise ValueError(
                "spawn_objects_per_env=True is incompatible with the newton_warp renderer: "
                "per-env object texture binding is not supported. Render per-env objects with isaac_rtx "
                "or ovrtx"
            )
        if self.usd_subprim_path:
            # The sub-prim spawn exists on the clone-plan path only: the per-env path
            # and the newton_warp material/texture binding would each need their own.
            if self.usd_path is None:
                raise ValueError(
                    f"{name}.usd_subprim_path={self.usd_subprim_path!r} "
                    "needs usd_path: a prim of the object library has no one file to name"
                )
            if self.spawn_objects_per_env:
                raise ValueError(
                    f"{name}.usd_subprim_path={self.usd_subprim_path!r} "
                    "spawns on the clone-plan path only; the env cfg sets "
                    "objects.spawn_per_env=True"
                )
            if self.renderer_type == "newton_warp":
                raise ValueError(
                    f"{name}.usd_subprim_path={self.usd_subprim_path!r} "
                    "has no newton_warp material or texture binding; render with RTX"
                )
        if self.spawn_table_half_extents_m is not None and any(
            float(v) <= 0.0 for v in self.spawn_table_half_extents_m
        ):
            raise ValueError(
                f"{name}.spawn_table_half_extents_m must be two "
                f"positive half extents; received {self.spawn_table_half_extents_m!r}"
            )
        if self.rest_pose_bank_paths and self.table_half_extents is None:
            raise ValueError(
                f"{name}: rest_pose_bank_paths needs table_half_extents (the slab half thickness locates the table top)"
            )
        if self.object_names is not None:
            if self.object_catalog_path is None:
                raise ValueError(f"{name}: object_names requires object_catalog_path")
            if not self.object_names:
                raise ValueError(f"{name}: object_names must not be empty")
            if len(self.object_names) != len(set(self.object_names)):
                raise ValueError(f"{name}: object_names must be unique")
        for bank_path in self.rest_pose_bank_paths or ():
            if bank_path.startswith(TREE_REFERENCE_PREFIX):
                split_tree_reference(bank_path)
            elif not os.path.isabs(bank_path):
                raise ValueError(
                    f"{name}.rest_pose_bank_paths: {bank_path!r} must be an "
                    f"{TREE_REFERENCE_PREFIX}<tree>/<path> reference or an absolute path"
                )
