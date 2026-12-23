"""Scene source for language-conditioned clutter: several named objects per environment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.assets.object_nouns import (
    OBJECT_NOUNS_FILE,
    assign_objects,
    load_object_nouns,
    object_usd_file,
)
from dextrah.compat.isaaclab_cfg import RigidBodyPropertiesCfg
from dextrah.nodes.clutter import object_origin_z_on_table, sample_positions_on_table
from dextrah.physics.backend import PhysicsBackend
from dextrah.physics.reads import isaaclab_array_to_torch
from dextrah.program.bases import IdempotentPrivilegedNode
from dextrah.program.table_frame import table_pose_local

from .clutter_usd import (
    apply_clutter_object_color,
    apply_clutter_object_material_binding_schemas,
    clutter_object_origin_to_bottom_m,
    use_convex_hulls_for_clutter_object_collisions,
)
from .sim_io import disable_articulation_roots, ensure_env_object_xforms, resolve_sim_io

if TYPE_CHECKING:
    from isaaclab.assets import RigidObjectCollection, RigidObjectCollectionCfg

    from dextrah.envs.dex_program_env import DexProgramEnv

OBJECTS_ROOT_NAME = "objects"
OBJECTS_ROOT_TEMPLATE = "/World/envs/env_{}/" + OBJECTS_ROOT_NAME
# Uniform draws tried per object for one that keeps the minimum separation.
PLACEMENT_CANDIDATES = 64

# One object slot's clone group: its prototype paths, its destination template and the
# prototype each env takes.
SlotCloneGroup = tuple[list[str], str, tuple[int, ...]]


class ClutterCollectionSim(Protocol):
    """The simulator's view of every env's objects."""

    def make_collection(self, cfg: RigidObjectCollectionCfg) -> RigidObjectCollection:
        """The collection that reads and writes the objects ``cfg`` names."""
        ...


class PhysxClutterCollection:
    def make_collection(self, cfg: RigidObjectCollectionCfg) -> RigidObjectCollection:
        from isaaclab.assets import RigidObjectCollection

        return RigidObjectCollection(cfg)


class NewtonClutterCollectionSim:
    def make_collection(self, cfg: RigidObjectCollectionCfg) -> RigidObjectCollection:
        from dextrah.newton.clutter_collection import NewtonClutterCollection

        return NewtonClutterCollection(cfg)


CLUTTER_COLLECTION_SIMS = {
    PhysicsBackend.PHYSX: PhysxClutterCollection,
    PhysicsBackend.NEWTON: NewtonClutterCollectionSim,
}


def slot_prim_path(env_id: int, object_id: int) -> str:
    """The prim reserved for object slot ``object_id`` of env ``env_id``."""
    return f"{OBJECTS_ROOT_TEMPLATE.format(env_id)}/object_{object_id}"


def sample_object_orientations(
    tilt_limit: torch.Tensor | float, num_bodies: int, device: torch.device | str
) -> torch.Tensor:
    """Draw each object's orientation: a uniform yaw about z, then a bounded tilt.

    Args:
        tilt_limit: The tilt about x and about y is uniform in ``[-tilt_limit, tilt_limit]``
            half-turns; zero keeps the objects upright.
        num_bodies: How many orientations to draw.
        device: The torch device.

    Returns:
        Quaternions (x, y, z, w), shape (num_bodies, 4).
    """
    from isaaclab.utils.math import quat_from_angle_axis, quat_mul, sample_uniform

    axes = torch.eye(3, device=device)
    tilt = sample_uniform(-tilt_limit, tilt_limit, (num_bodies, 2), device)
    q_x = quat_from_angle_axis(tilt[:, 0] * torch.pi, axes[0].expand(num_bodies, -1))
    q_y = quat_from_angle_axis(tilt[:, 1] * torch.pi, axes[1].expand(num_bodies, -1))
    yaw = 2.0 * torch.pi * torch.rand(num_bodies, device=device)
    q_z = quat_from_angle_axis(yaw, axes[2].expand(num_bodies, -1))
    return quat_mul(quat_mul(q_x, q_y), q_z)


def clutter_object_clone_sources(
    object_names: tuple[tuple[str, ...], ...],
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    """Choose each slot's prototypes: the first env that holds each object in that slot.

    A prototype is cloned into its own env's slot, which a physics world built from its own
    env's prototypes requires, so an object two slots share has one prototype per slot.

    Args:
        object_names: Each env's object per slot, shape (num_envs, num_objects).

    Returns:
        Per slot, the env ids that host its prototypes, and per slot, each env's index into them.
    """
    source_envs_by_object: list[tuple[int, ...]] = []
    selections_by_object: list[tuple[int, ...]] = []
    for names in zip(*object_names, strict=True):
        index_by_name: dict[str, int] = {}
        source_envs: list[int] = []
        selections: list[int] = []
        for env_id, name in enumerate(names):
            if name not in index_by_name:
                index_by_name[name] = len(source_envs)
                source_envs.append(env_id)
            selections.append(index_by_name[name])
        source_envs_by_object.append(tuple(source_envs))
        selections_by_object.append(tuple(selections))
    return tuple(source_envs_by_object), tuple(selections_by_object)


class ClutterObjectSourceNode(IdempotentPrivilegedNode):
    """Several objects per environment, one of them the episode's target.

    Each env holds ``num_objects`` objects of different nouns (``object_names``, with every
    object's noun in ``nouns``), fixed for the run by the seeded assignment and all of the
    cfg's colour. A reset draws each one's place uniformly over the part of the env's own
    table the hand reaches, a minimum distance from the others, sets it there at its own yaw,
    and draws the target among them. The ``object_*`` outputs are the target's, under the
    names the single-object sources publish, so the shared sensing and reward parts read the
    target; the ``all_object_*`` outputs hold every slot in physical order.

    The prims are authored before cloning: one prototype per object per slot, with each env
    pinned to its own (``clone_groups``).

    The collection comes from ``sim_io`` (a ``ClutterCollectionSim``; None = the backend's,
    ``CLUTTER_COLLECTION_SIMS``).
    """

    post_clone_setup = False

    def __init__(
        self,
        cfg: ClutterObjectSourceNodeCfg,
        env: DexProgramEnv,
        *,
        spawn_rotation: Ref,
        table_transforms: Ref,
        sim_io: ClutterCollectionSim | None = None,
    ) -> None:
        self.env = env
        self._sim_io = resolve_sim_io(
            type(self).__name__, sim_io, ClutterCollectionSim, CLUTTER_COLLECTION_SIMS, env
        )
        self.spawn_rotation = spawn_rotation
        self.table_transforms = table_transforms
        self.object_root_pos = OutTensor()
        self.object_root_quat = OutTensor()
        self.object_root_vel = OutTensor()
        self.object_mass = OutTensor()
        self.all_object_root_pos = OutTensor()
        self.all_object_root_quat = OutTensor()
        self.all_object_root_vel = OutTensor()
        self.target_object_index = OutTensor()
        if cfg.seed is None:
            raise ValueError(
                "The clutter lift assigns each env's objects from env.seed; it is None"
            )
        self.nouns: dict[str, str] = load_object_nouns(OBJECT_NOUNS_FILE)
        self.object_names: tuple[tuple[str, ...], ...] = assign_objects(
            self.nouns, num_envs=self.info.num_envs, num_objects=cfg.num_objects, seed=cfg.seed
        )
        self._clone_groups: list[SlotCloneGroup] = []
        self._setup_done = False

    def setup_scene(self) -> None:
        """Author each slot's prototypes and the collection that reads every env's objects."""
        from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg

        # The assets are read here, not at construction: a host that builds the program
        # without a scene (a robot, a Kit-free check) mounts no object tree.
        self._origin_to_bottom_m = {
            name: clutter_object_origin_to_bottom_m(object_usd_file(name))
            for name in sorted({name for row in self.object_names for name in row})
        }
        num_objects = self.cfg.num_objects
        ensure_env_object_xforms(self.info.num_envs, OBJECTS_ROOT_NAME)
        source_envs, selections = clutter_object_clone_sources(self.object_names)
        for object_id in range(num_objects):
            for env_id in source_envs[object_id]:
                self._spawn_clutter_object(env_id, object_id)
            self._clone_groups.append(
                (
                    [slot_prim_path(env_id, object_id) for env_id in source_envs[object_id]],
                    f"{OBJECTS_ROOT_TEMPLATE}/object_{object_id}",
                    selections[object_id],
                )
            )
        collection_cfg = RigidObjectCollectionCfg(
            rigid_objects={
                f"object_{object_id}": RigidObjectCfg(
                    prim_path=f"/World/envs/env_.*/objects/object_{object_id}", spawn=None
                )
                for object_id in range(num_objects)
            }
        )
        self._collection: RigidObjectCollection = self._sim_io.make_collection(collection_cfg)
        self.env.scene.rigid_object_collections[self.cfg.entity_name] = self._collection

    def bind_scene(self) -> None:
        """Swap path: refused.

        Raises:
            RuntimeError: Always. Which object each env's slots hold is authored geometry,
                and a live stage keeps no record of it for this graph's assignment to be
                checked against.
        """
        raise RuntimeError(
            f"{type(self).__name__}.bind_scene: a live stage does not record which objects "
            "it holds; stage rebuild required"
        )

    def adopt(self) -> None:
        """Swap-continuity seed: refused.

        Raises:
            RuntimeError: Always. Which object an episode targets is this node's draw, not
                the simulator's, so a graph that takes over a running episode cannot name
                its target.
        """
        raise RuntimeError(
            f"{type(self).__name__}.adopt(): a running episode's target object is not "
            "recoverable from the simulator. Swap with env_state='reset' on this graph."
        )

    def _spawn_clutter_object(self, env_id: int, object_id: int) -> None:
        """Author env ``env_id``'s object in slot ``object_id``, in the cfg's colour."""
        import isaaclab.sim as sim_utils
        from isaaclab.utils import has_kit

        color = self.cfg.color
        spawn_cfg = sim_utils.UsdFileCfg(
            usd_path=object_usd_file(self.object_names[env_id][object_id]),
            visual_material_path="material",
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.8),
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
            mass_props=sim_utils.MassPropertiesCfg(density=self.cfg.density),
        )
        asset_prim = spawn_cfg.func(slot_prim_path(env_id, object_id), spawn_cfg)
        if not has_kit():
            apply_clutter_object_color(asset_prim, color, spawn_cfg.visual_material.roughness)
        apply_clutter_object_material_binding_schemas(asset_prim)
        disable_articulation_roots(asset_prim)
        use_convex_hulls_for_clutter_object_collisions(asset_prim)

    def clone_groups(self) -> list[SlotCloneGroup]:
        return self._clone_groups

    def collision_mesh_prim_paths(self) -> dict[str, str]:
        """One authored collision mesh per assigned object: its first env and slot's."""
        paths: dict[str, str] = {}
        for env_id, row in enumerate(self.object_names):
            for object_id, name in enumerate(row):
                if name not in paths:
                    paths[name] = slot_prim_path(env_id, object_id) + "/baseLink/collisions"
        return paths

    def _ensure_setup(self) -> None:
        """First-reset allocation: the per-run constants and the owned buffers."""
        if self._setup_done:
            return
        num_envs, num_objects, device = self.info.num_envs, self.cfg.num_objects, self.info.device
        self._rows = torch.arange(num_envs, device=device)
        self._origin_to_bottom = torch.tensor(
            [[self._origin_to_bottom_m[name] for name in row] for row in self.object_names],
            device=device,
        )
        self._wrench_forces = torch.zeros(num_envs, num_objects, 3, device=device)
        self._wrench_torques = torch.zeros(num_envs, num_objects, 3, device=device)

        self.all_object_root_pos = torch.zeros(num_envs, num_objects, 3, device=device)
        quat = torch.zeros(num_envs, num_objects, 4, device=device)
        quat[..., 3] = 1.0
        self.all_object_root_quat = quat
        self.all_object_root_vel = torch.zeros(num_envs, num_objects, 6, device=device)
        self.target_object_index = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.object_root_pos = torch.zeros(num_envs, 3, device=device)
        self.object_root_quat = quat[:, 0].clone()
        self.object_root_vel = torch.zeros(num_envs, 6, device=device)
        self.object_mass = torch.ones(num_envs, 1, device=device)
        self._setup_done = True

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Place the reset envs' objects on the table, each turned to its own random yaw, and
        draw their targets."""
        self._ensure_setup()
        env, device, num_objects = self.env, self.info.device, self.cfg.num_objects
        if env_ids is None:
            env_ids = self._rows
        num_ids = env_ids.shape[0]

        pose = torch.zeros(num_ids, num_objects, 7, device=device)
        cfg = self.cfg
        table_center, table_yaw = table_pose_local(
            self.table_transforms, env.scene.env_origins, env_ids
        )
        pose[..., :2] = sample_positions_on_table(
            cfg.reach_x,
            cfg.reach_y,
            table_center,
            table_yaw,
            cfg.table_half_extents[:2],
            cfg.table_edge_margin,
            num_objects,
            cfg.min_separation,
            PLACEMENT_CANDIDATES,
        )
        table_z = self.table_transforms[env_ids, 2] - env.scene.env_origins[env_ids, 2]
        pose[..., 2] = object_origin_z_on_table(
            table_z,
            table_half_height=cfg.table_half_extents[2],
            origin_to_bottom_m=self._origin_to_bottom[env_ids],
        )
        pose[..., :3] += env.scene.env_origins[env_ids, None, :]

        pose[..., 3:7] = sample_object_orientations(
            self.spawn_rotation, num_ids * num_objects, device
        ).view(num_ids, num_objects, 4)

        self.target_object_index[env_ids] = torch.randint(num_objects, (num_ids,), device=device)

        self._collection.write_body_link_pose_to_sim_index(body_poses=pose, env_ids=env_ids)
        self._collection.write_body_link_velocity_to_sim_index(
            body_velocities=torch.zeros(num_ids, num_objects, 6, device=device), env_ids=env_ids
        )
        self._read_collection()

    def refresh(self) -> None:
        self._read_collection()

    def _read_collection(self) -> None:
        """Read every object's state from the simulator and select the targets'."""
        pose = isaaclab_array_to_torch(self._collection.data.body_link_pose_w)
        self.all_object_root_pos.copy_(pose[..., :3])
        self.all_object_root_quat.copy_(pose[..., 3:7])
        self.all_object_root_vel.copy_(
            isaaclab_array_to_torch(self._collection.data.body_link_vel_w)
        )
        target = self.target_object_index
        self.object_root_pos.copy_(self.all_object_root_pos[self._rows, target])
        self.object_root_quat.copy_(self.all_object_root_quat[self._rows, target])
        self.object_root_vel.copy_(self.all_object_root_vel[self._rows, target])
        mass = isaaclab_array_to_torch(self._collection.data.body_mass)
        self.object_mass.copy_(mass[self._rows, target].unsqueeze(-1))

    def apply_wrench(self, forces: torch.Tensor, torques: torch.Tensor) -> None:
        """Apply the wrench to each env's target and clear it on every other object.

        Args:
            forces: Target forces [N] in the body frame, shape (num_envs, 1, 3).
            torques: Target torques [N·m] in the body frame, shape (num_envs, 1, 3).
        """
        target = self.target_object_index
        self._wrench_forces.zero_()
        self._wrench_torques.zero_()
        self._wrench_forces[self._rows, target] = forces[:, 0]
        self._wrench_torques[self._rows, target] = torques[:, 0]
        self._collection.permanent_wrench_composer.set_forces_and_torques_index(
            forces=self._wrench_forces, torques=self._wrench_torques
        )


@dataclass(kw_only=True)
class ClutterObjectSourceNodeCfg(NodeCfg):
    class_type = ClutterObjectSourceNode
    # The scene entity the collection registers as: the asset the cfg's object physics terms
    # randomize.
    entity_name: str
    num_objects: int
    # The env's seed. A robot's build states this cfg without building the node and has no
    # seed, so the node refuses None, not the cfg.
    seed: int | None
    # Every object's diffuse colour (r, g, b), each in [0, 1].
    color: tuple[float, float, float]
    # Object centres are drawn uniformly [m] where the env's own table, table_edge_margin inside
    # its edge, meets the rectangle the hand reaches (env frame), min_separation apart.
    reach_x: tuple[float, float]
    reach_y: tuple[float, float]
    table_edge_margin: float
    # The table's half sizes [m] along its own x, y and z.
    table_half_extents: tuple[float, float, float]
    min_separation: float
    density: float

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.num_objects <= 0:
            raise ValueError(f"num_objects must be positive, got {self.num_objects}.")
        if len(self.color) != 3 or any(not 0.0 <= channel <= 1.0 for channel in self.color):
            raise ValueError(f"color must be (r, g, b) in [0, 1], got {self.color}.")
        for name, (low, high) in (("reach_x", self.reach_x), ("reach_y", self.reach_y)):
            if not low < high:
                raise ValueError(
                    f"{name} must be an increasing (low, high) pair, got {(low, high)}."
                )
        if self.min_separation <= 0.0:
            raise ValueError(f"min_separation must be positive, got {self.min_separation}.")
        if any(half <= 0.0 for half in self.table_half_extents):
            raise ValueError(f"table_half_extents must be positive, got {self.table_half_extents}.")
        if not 0.0 <= self.table_edge_margin < min(self.table_half_extents[:2]):
            raise ValueError(
                "table_edge_margin must be non-negative and smaller than the table's half "
                f"sizes {self.table_half_extents[:2]}, got {self.table_edge_margin}."
            )
        if self.density <= 0.0:
            raise ValueError(f"density must be positive, got {self.density}.")
