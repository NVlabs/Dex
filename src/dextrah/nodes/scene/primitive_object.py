"""The primitive object source: the reposing primitive shapes, spawned round-robin across envs."""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.compat.isaaclab_cfg import CollisionPropertiesCfg, RigidBodyPropertiesCfg
from dextrah.physics.backend import PhysicsBackend
from dextrah.physics.reads import isaaclab_array_to_torch, read_rigid_body_masses
from dextrah.program.bases import IdempotentPrivilegedNode
from dextrah.robots.cell import arm_spawn_y, env_arm_index

from .object_geometry import (
    bbox_keypoint_offsets,
    check_local_geometry_cfg,
    draw_object_scales,
    object_point_cloud,
)
from .sim_io import (
    AuthoredAfterClone,
    AuthoredBeforeClone,
    backend_sim,
    ensure_env_object_xforms,
    live_scene_entity,
)

if TYPE_CHECKING:
    from isaaclab.assets import RigidObject

    from dextrah.envs.dex_program_env import DexProgramEnv


def _convert_primitives_to_meshes(prim_paths: Sequence[str]) -> None:
    """Newton: every non-mesh Gprim under ``prim_paths`` becomes a convex-hull mesh,
    the collider type MJWarp shares across worlds,
    keeping each world's own scaled geometry."""
    from isaaclab.sim.utils.stage import get_current_stage
    from pxr import Usd, UsdGeom

    from dextrah.newton.primitive_mesh import _convert_primitive_to_mesh

    stage = get_current_stage()
    for path in prim_paths:
        for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
            if prim.IsA(UsdGeom.Gprim) and not prim.IsA(UsdGeom.Mesh):
                _convert_primitive_to_mesh(prim)


# Primitive shape library: (type, dimensions in metres), assigned round-robin to envs.
PRIMITIVE_SHAPES: tuple[tuple[str, dict[str, Any]], ...] = (
    ("cuboid", {"size": (0.05, 0.1, 0.1)}),
    ("cuboid", {"size": (0.05, 0.05, 0.1)}),
    ("cuboid", {"size": (0.025, 0.1, 0.1)}),
    ("cuboid", {"size": (0.025, 0.05, 0.1)}),
    ("cuboid", {"size": (0.025, 0.025, 0.1)}),
    ("cuboid", {"size": (0.01, 0.1, 0.1)}),
    ("sphere", {"radius": 0.05}),
    ("sphere", {"radius": 0.025}),
    ("capsule", {"radius": 0.04, "height": 0.025}),
    ("capsule", {"radius": 0.04, "height": 0.01}),
    ("capsule", {"radius": 0.04, "height": 0.1}),
    ("capsule", {"radius": 0.025, "height": 0.1}),
    ("capsule", {"radius": 0.025, "height": 0.2}),
    ("capsule", {"radius": 0.01, "height": 0.2}),
    ("cone", {"radius": 0.05, "height": 0.1}),
    ("cone", {"radius": 0.025, "height": 0.1}),
)
# The shape types PrimitiveObjectSourceNode's spawner builds.
PRIMITIVE_SHAPE_TYPES = ("cuboid", "sphere", "capsule", "cone")

# FMB peg uses a 180 deg X flip in the native FMB tasks. When the peg USD
# is swapped in for zeroshot experiments, keep that same canonical
# orientation so board contact semantics match the real FMB scene: the
# reposing peg spawns on MeshObjectSourceNode's lift spawn with that flip as
# its lift_base_quat (the reposing spec's FMB_PEG_BASE_QUAT_XYZW).


class PrimitiveObjectSim(Protocol):
    """The simulator side of ``PrimitiveObjectSourceNode``: its stage only (the node
    takes no injected dependency). ``setup_scene``: ``prepare_stage`` → the per-env
    spawns → ``finish_prims``; ``clone_groups`` and ``post_clone_setup`` place them
    on a side of the clone; ``masses`` reads every env's mass."""

    post_clone_setup: bool

    def prepare_stage(self, num_envs: int) -> None:
        """Before the per-env spawns."""

    def finish_prims(self, prim_paths: Sequence[str]) -> None:
        """After the per-env spawns, on their prims."""

    def clone_groups(self, node: PrimitiveObjectSourceNode) -> list[tuple[list[str], str]]:
        """The node's clone-plan groups."""

    def masses(self, obj: RigidObject, device: torch.device | str) -> torch.Tensor:
        """Every env's mass."""


class IsaacPrimitiveObject(AuthoredAfterClone):
    """``PrimitiveObjectSim`` on PhysX: the per-env primitives as authored, after cloning."""

    backend = PhysicsBackend.PHYSX

    def prepare_stage(self, num_envs: int) -> None:
        pass

    def finish_prims(self, prim_paths: Sequence[str]) -> None:
        pass

    def masses(self, obj: RigidObject, device: torch.device | str) -> torch.Tensor:
        return read_rigid_body_masses(obj, backend=self.backend, device=device)


class NewtonPrimitiveObject(AuthoredBeforeClone, IsaacPrimitiveObject):
    """``PrimitiveObjectSim`` on Newton: one scaled
    prototype per world before cloning, each primitive converted to the convex-hull mesh
    collider MJWarp shares across worlds."""

    backend = PhysicsBackend.NEWTON

    def prepare_stage(self, num_envs: int) -> None:
        ensure_env_object_xforms(num_envs, "object")

    def finish_prims(self, prim_paths: Sequence[str]) -> None:
        _convert_primitives_to_meshes(prim_paths)


PRIMITIVE_OBJECT_SIMS = {
    PhysicsBackend.PHYSX: IsaacPrimitiveObject,
    PhysicsBackend.NEWTON: NewtonPrimitiveObject,
}


class PrimitiveObjectSourceNode(IdempotentPrivilegedNode):
    """Primitive-shape object source: spawns the reposing primitive set
    (cuboids, spheres, capsules, cones) round-robin across envs — each env
    gets its own per-env RigidObject spawner, with a single regex
    RigidObject for batch state I/O. Owns the object's sim-read
    pose/velocity/mass plus the per-run constants (round-robin shape
    one-hot, per-env scale, the setup-sampled local pointcloud, bbox
    keypoint offsets) — constants are seeded at first reset and never
    change. Physics material and mass randomization are the env's
    ``physics_dr`` event terms, not this node's.

    The side of the clone, the collider and the mass read are the env backend's
    ``PrimitiveObjectSim`` (``PRIMITIVE_OBJECT_SIMS``): PhysX authors the per-env
    prims after cloning; Newton authors them before it, one scaled prototype per
    world, converted to the mesh collider MJWarp shares across worlds."""

    def __init__(
        self,
        cfg: PrimitiveObjectSourceNodeCfg,
        env: DexProgramEnv,
        *,
        spawn_x_width: Ref,
        spawn_y_width: Ref,
        spawn_rotation: Ref,
    ) -> None:
        self.env = env
        self.spawn_x_width = spawn_x_width
        self.spawn_y_width = spawn_y_width
        self.spawn_rotation = spawn_rotation
        self.object_root_pos = OutTensor()
        self.object_root_quat = OutTensor()
        self.object_root_vel = OutTensor()
        self.object_mass = OutTensor()
        self.multi_object_idx_onehot = OutTensor()
        self.object_scale = OutTensor()
        if cfg.pointcloud_num_points is not None:
            self.object_pc_local = OutTensor()
        if cfg.keypoint_half_extent is not None:
            self.object_keypoint_offsets_local = OutTensor()
        self._setup_done = False

    @functools.cached_property
    def _backend(self) -> PrimitiveObjectSim:
        return backend_sim(type(self).__name__, PrimitiveObjectSim, PRIMITIVE_OBJECT_SIMS, self.env)

    @property
    def post_clone_setup(self) -> bool:
        """The side of the clone the per-env prims are authored on (read by the env's
        scene setup, per instance)."""
        return self._backend.post_clone_setup

    def setup_scene(self) -> None:
        """Spawn primitive shapes round-robin and a regex RigidObject."""
        import isaaclab.sim as sim_utils
        from isaaclab.assets import RigidObject, RigidObjectCfg

        from dextrah.compat.isaaclab_cfg import RigidBodyMaterialCfg

        env = self.env
        num_envs = env.num_envs
        device = env.device
        cfg = self.cfg

        shapes = cfg.primitive_shapes
        num_shapes = len(shapes)

        # Per-env round-robin assignment
        self._shape_idx = torch.remainder(torch.arange(num_envs), num_shapes).to(device)

        # 1D constant one-hot (single "class"): the one-hot stays one column
        # wide whatever the shape diversity, so the observation width is fixed.
        self._multi_object_idx_onehot = torch.ones(num_envs, 1, device=device)

        # Per-env scale (deterministic). When min == max, constant.
        self._object_scale = draw_object_scales(cfg, num_envs, device)

        mass = float(cfg.object_mass)
        friction = float(cfg.object_friction)
        spawn_pos = (float(cfg.x_center), float(cfg.y_center), float(cfg.spawn_z))

        common_rigid_props = RigidBodyPropertiesCfg(
            kinematic_enabled=False,
            disable_gravity=False,
            enable_gyroscopic_forces=True,
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=0,
        )
        collision_props = CollisionPropertiesCfg(
            contact_offset=0.001,
            rest_offset=0.0,
        )

        def _make_spawner(shape_type: str, kw: dict[str, Any], s: float) -> sim_utils.ShapeCfg:
            if shape_type == "cuboid":
                return sim_utils.CuboidCfg(
                    size=(kw["size"][0] * s, kw["size"][1] * s, kw["size"][2] * s),
                    rigid_props=common_rigid_props,
                    mass_props=sim_utils.MassPropertiesCfg(mass=mass),
                    collision_props=collision_props,
                    physics_material=RigidBodyMaterialCfg(static_friction=friction),
                    activate_contact_sensors=True,
                )
            if shape_type == "sphere":
                return sim_utils.SphereCfg(
                    radius=kw["radius"] * s,
                    rigid_props=common_rigid_props,
                    mass_props=sim_utils.MassPropertiesCfg(mass=mass),
                    collision_props=collision_props,
                    physics_material=RigidBodyMaterialCfg(static_friction=friction),
                    activate_contact_sensors=True,
                )
            if shape_type == "capsule":
                return sim_utils.CapsuleCfg(
                    radius=kw["radius"] * s,
                    height=kw["height"] * s,
                    rigid_props=common_rigid_props,
                    mass_props=sim_utils.MassPropertiesCfg(mass=mass),
                    collision_props=collision_props,
                    physics_material=RigidBodyMaterialCfg(static_friction=friction),
                    activate_contact_sensors=True,
                )
            if shape_type == "cone":
                return sim_utils.ConeCfg(
                    radius=kw["radius"] * s,
                    height=kw["height"] * s,
                    rigid_props=common_rigid_props,
                    mass_props=sim_utils.MassPropertiesCfg(mass=mass),
                    collision_props=collision_props,
                    physics_material=RigidBodyMaterialCfg(static_friction=friction),
                    activate_contact_sensors=True,
                )
            raise ValueError(f"Unknown primitive shape type: {shape_type}")

        self._backend.prepare_stage(num_envs)
        prim_paths: list[list[str]] = [[]]
        for i in range(num_envs):
            idx = int(self._shape_idx[i].item())
            shape_type, shape_kwargs = shapes[idx]
            s = float(self._object_scale[i].item())

            prim_path = f"/World/envs/env_{i}/object/reposing_obj"
            prim_paths[0].append(prim_path)

            spawner = _make_spawner(shape_type, shape_kwargs, s)
            obj_cfg = RigidObjectCfg(
                prim_path=prim_path,
                spawn=spawner,
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=spawn_pos,
                    rot=(0.0, 0.0, 0.0, 1.0),
                ),
            )
            RigidObject(obj_cfg)
        self._backend.finish_prims(prim_paths[0])
        # Regex RigidObject for batch state I/O
        regex = "/World/envs/env_.*/object/reposing_obj"
        self._object = RigidObject(RigidObjectCfg(prim_path=regex, spawn=None))
        self._object_prim_paths = prim_paths
        self._object_regex_path = regex

        # Register with env/scene: the env exposes the object asset and these attr names to
        # bind_scene's geometry guards, VisualRandomizationNode and tests.
        # _object_primitive_shapes is the stage record for bind_scene's
        # geometry guard: shapes, like scale, are baked collision geometry.
        env.object = self._object
        env._object_prim_paths = self._object_prim_paths
        env._object_primitive_shapes = list(cfg.primitive_shapes)
        env.multi_object_idx_onehot = self._multi_object_idx_onehot
        env.object_scale = self._object_scale
        env.scene.rigid_objects[self.cfg.entity_name] = self._object

    def clone_groups(self) -> list[tuple[list[str], str]]:
        return self._backend.clone_groups(self)

    def _prototype_clone_groups(self) -> list[tuple[list[str], str]]:
        """Each env's prim as the prototype of its own world (``AuthoredBeforeClone``)."""
        from dextrah.nodes.scene.cloning import resolve_clone_paths

        _, destination = resolve_clone_paths(
            "/World/envs/env_.*/object/reposing_obj", self.env.scene.cloner_cfg.clone_template
        )
        return [(list(self._object_prim_paths[0]), destination)]

    def bind_scene(self) -> None:
        """Swap path: reuse the live regex RigidObject and recompute the
        cfg-derived constants (shape assignment and scale are deterministic
        — fixed-seed draw off a dedicated generator, never the live RNG
        streams). Shapes and scale are BAKED into the authored collision
        geometry, so a recompute that disagrees with the stage record
        (``env.object_scale`` / ``env._object_primitive_shapes``) means
        this graph's cfg does not match the authored stage: reject."""
        env = self.env
        num_envs = env.num_envs
        device = env.device
        cfg = self.cfg

        self._object = live_scene_entity(
            env, "rigid_objects", self.cfg.entity_name, type(self).__name__
        )

        # the author path records the spawned library on the env; None =
        # this stage was authored by no primitive source
        authored_shapes = getattr(env, "_object_primitive_shapes", None)
        if authored_shapes is None or list(cfg.primitive_shapes) != authored_shapes:
            raise RuntimeError(
                f"{type(self).__name__}.bind_scene: this graph's "
                f"primitive_shapes do not match the shapes baked into the "
                f"live stage — shape changes are collision geometry, an "
                f"env-spec change; stage rebuild required"
            )
        self._shape_idx = torch.remainder(torch.arange(num_envs), len(cfg.primitive_shapes)).to(
            device
        )
        self._multi_object_idx_onehot = torch.ones(num_envs, 1, device=device)
        self._object_scale = draw_object_scales(cfg, num_envs, device)
        authored_scale = getattr(
            env, "object_scale", None
        )  # the author path's record, same as above
        if authored_scale is None or not torch.equal(self._object_scale, authored_scale.to(device)):
            raise RuntimeError(
                f"{type(self).__name__}.bind_scene: this graph's object "
                f"scale cfg does not match the scales baked into the live "
                f"stage — scale changes collision geometry and mass, so "
                f"this is an env-spec change; stage rebuild required"
            )
        self._object_prim_paths = [
            [f"/World/envs/env_{i}/object/reposing_obj" for i in range(num_envs)]
        ]
        self._object_regex_path = "/World/envs/env_.*/object/reposing_obj"

        env.object = self._object
        env._object_prim_paths = self._object_prim_paths
        env.multi_object_idx_onehot = self._multi_object_idx_onehot
        env.object_scale = self._object_scale

    def _ensure_setup(self) -> None:
        """First-reset allocation: spawn-center params, owned state buffers,
        the per-run constant outputs, and the local pointcloud sample."""
        if self._setup_done:
            return
        env = self.env
        num_envs = env.num_envs
        device = env.device
        cfg = self.cfg

        # Spawn centre (the cfg's knobs)
        self._x_center = cfg.x_center
        self._height_above_table = cfg.height_above_table

        # Y-center per env: the base moved to the side of the arm the env drives.
        self._y_center = torch.tensor(
            [
                arm_spawn_y(arm, cfg.y_center, cfg.left_right_offset)
                for arm in env_arm_index(self.profile.active_arms, num_envs)
            ],
            device=device,
        )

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

        # Owned state buffers
        self.object_root_pos = torch.zeros(num_envs, 3, device=device)
        quat = torch.zeros(num_envs, 4, device=device)
        quat[:, 3] = 1.0
        self.object_root_quat = quat
        self.object_root_vel = torch.zeros(num_envs, 6, device=device)
        self.object_mass = torch.ones(num_envs, 1, device=device)

        # Per-run constants computed at setup_scene
        self.multi_object_idx_onehot = self._multi_object_idx_onehot
        self.object_scale = self._object_scale
        if self.cfg.pointcloud_num_points is not None:
            # The shape sizes above already carry the per-env scale.
            self.object_pc_local = object_point_cloud(
                self.cfg, num_envs, self._object_regex_path, device
            )
        if self.cfg.keypoint_half_extent is not None:
            self.object_keypoint_offsets_local = bbox_keypoint_offsets(
                self.cfg.keypoint_half_extent, num_envs, device
            )

        self._setup_done = True

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Spawn the reset rows — the lift spawn: ADR widths about the spawn
        centre, table-relative height, ADR orientation noise — write them to
        sim and read them back. The untouched rows keep their last pull.

        A tick arms this node's refresh and a completed reset cancels it for
        the whole node (``refresh_after_reset`` is off), while the read-back
        covers the reset rows only: on a reset step where nothing pulled the
        object channels between the tick and a partial reset, the untouched
        envs serve the previous cycle's pose, orientation and velocity for
        that one step. The registered lifts pull the channels in their reward
        wave, before the reset, so they read the post-step state; a task that
        does not pull first reads it one step late on the untouched envs.
        ``ArticulationSourceNode`` and ``FixtureSourceNode`` read every env
        back at reset instead; the object sources do not yet — a known limit,
        stated here."""
        from isaaclab.utils.math import quat_from_angle_axis, quat_mul, sample_uniform

        self._ensure_setup()
        env = self.env
        obj = self._object
        num_envs = env.num_envs
        device = env.device

        if env_ids is None:
            env_ids = torch.arange(num_envs, device=device)
        num_ids = env_ids.shape[0]
        N = num_envs

        # ADR device scalars, broadcast into the sampled tensors (no host sync).
        x_width_spawn = self.spawn_x_width
        y_width_spawn = self.spawn_y_width
        rotation = self.spawn_rotation

        object_start_state = torch.zeros(N, 13, device=device)

        # XY position
        object_xy = torch.rand(num_ids, 2, device=device) - 0.5
        object_xy[:, 0] *= x_width_spawn
        object_xy[:, 0] += self._x_center
        object_xy[:, 1] *= y_width_spawn
        object_xy[:, 1] += self._y_center[env_ids]
        object_start_state[env_ids, :2] = object_xy

        # Z from table
        table_z_rel = (
            isaaclab_array_to_torch(env.table.data.root_pos_w)[:, 2] - env.scene.env_origins[:, 2]
        )
        object_start_state[:, 2] = table_z_rel + self._height_above_table

        # Rotation
        rot_noise = sample_uniform(-rotation, rotation, (num_ids, 2), device=device)
        q_x = quat_from_angle_axis(rot_noise[:, 0] * torch.pi, self._x_unit_tensor[env_ids])
        q_y = quat_from_angle_axis(rot_noise[:, 1] * torch.pi, self._y_unit_tensor[env_ids])
        random_rot = quat_mul(q_x, q_y)
        object_start_state[env_ids, 3:7] = random_rot

        # Write to sim (world frame = env-frame + env_origins)
        object_default_state = object_start_state[env_ids]
        object_default_state[:, 0:3] += env.scene.env_origins[env_ids]
        # Preserve the combined writer's root-link pose and COM velocity frames.
        obj.write_root_link_pose_to_sim_index(
            root_pose=object_default_state[:, :7], env_ids=env_ids
        )
        obj.write_root_com_velocity_to_sim_index(
            root_velocity=object_default_state[:, 7:], env_ids=env_ids
        )

        # Refresh owned state from the written sim values
        self.object_root_pos[env_ids] = isaaclab_array_to_torch(obj.data.root_pos_w)[env_ids]
        self.object_root_quat[env_ids] = isaaclab_array_to_torch(obj.data.root_quat_w)[env_ids]
        self.object_root_vel[env_ids] = isaaclab_array_to_torch(obj.data.root_vel_w)[env_ids]

        masses = self._backend.masses(obj, device)
        # ADR randomizes masses for every env before the partial reset.
        self.object_mass.copy_(masses)

    def adopt(self) -> None:
        """Swap-continuity seed: read the object's CURRENT sim pose/vel/mass
        into the owned buffers instead of respawning it (see
        ArticulationSourceNode.adopt). Read-only, idempotent."""
        self._ensure_setup()
        obj = self._object
        self.object_root_pos.copy_(isaaclab_array_to_torch(obj.data.root_pos_w))
        self.object_root_quat.copy_(isaaclab_array_to_torch(obj.data.root_quat_w))
        self.object_root_vel.copy_(isaaclab_array_to_torch(obj.data.root_vel_w))
        self.object_mass.copy_(self._backend.masses(obj, self.env.device))

    def refresh(self) -> None:
        obj = self._object
        self.object_root_pos.copy_(isaaclab_array_to_torch(obj.data.root_pos_w))
        self.object_root_quat.copy_(isaaclab_array_to_torch(obj.data.root_quat_w))
        self.object_root_vel.copy_(isaaclab_array_to_torch(obj.data.root_vel_w))

    # The wrench's sim write lives on the object's owner.
    def apply_wrench(self, forces: torch.Tensor, torques: torch.Tensor) -> None:
        self._object.permanent_wrench_composer.set_forces_and_torques_index(
            forces=forces, torques=torques
        )


@dataclass(kw_only=True)
class PrimitiveObjectSourceNodeCfg(NodeCfg):
    class_type = PrimitiveObjectSourceNode
    # Scene entity key used to bind the spawned primitive.
    entity_name: str = "object"
    # Primitive shape set, assigned round-robin over envs.
    primitive_shapes: tuple[tuple[str, dict[str, Any]], ...] = PRIMITIVE_SHAPES
    # Spawn centre (_LIFT_SPAWN_KNOBS): x_center / y_center plus the arm-side
    # left_right_offset centre every reset's ADR-width draw; height_above_table is over
    # the live table top. x_center / y_center / spawn_z are also the one-time
    # setup_scene pose.
    x_center: float
    # Metres, nominal spawn Y in the env frame before the arm-side offset.
    y_center: float
    # Metres of signed Y displacement for the active arm's spawn side.
    left_right_offset: float
    # Metres above the live table top for the reset spawn.
    height_above_table: float
    # Metres, initial scene-setup Z before reset places the object over the table.
    spawn_z: float = 0.4
    # Per-env scale randomization (fixed at scene creation)
    object_scale_min: float = 1.0
    # Dimensionless upper endpoint of the fixed per-env geometry scale.
    object_scale_max: float = 1.0
    # Physics
    # Kilograms assigned to each primitive before physics randomization.
    object_mass: float = 0.2
    # Dimensionless static friction coefficient; dynamic friction keeps the material default.
    object_friction: float = 0.5
    # Optional local-geometry constants (see object_point_cloud / bbox_keypoint_offsets);
    # None = not produced.
    pointcloud_num_points: int | None = None  # with pointcloud_seed: object_pc_local (N, K, 3)
    # Seed for deterministic local-surface sampling when a point cloud is requested.
    pointcloud_seed: int | None = None
    keypoint_half_extent: float | None = None  # object_keypoint_offsets_local (N, 8, 3)

    def __post_init__(self) -> None:
        super().__post_init__()
        for shape_type, _ in self.primitive_shapes:
            if shape_type not in PRIMITIVE_SHAPE_TYPES:
                raise ValueError(f"Unknown primitive shape type: {shape_type}")
        check_local_geometry_cfg(self)
