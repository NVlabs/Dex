"""The table source: the table body, its per-env pose perturbation and its nominal size and pose."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch
from dex_tensors.engine import NodeCfg, OutTensor

from dextrah.assets.tree_paths import SCENE_OBJECTS_TREE, tree_file
from dextrah.compat.isaaclab_cfg import RigidBodyPropertiesCfg
from dextrah.physics.backend import PhysicsBackend
from dextrah.physics.reads import isaaclab_array_to_torch
from dextrah.program.bases import IdempotentPrivilegedNode

from .sim_io import live_scene_entity, resolve_sim_io

if TYPE_CHECKING:
    from isaaclab.assets import RigidObject

    from dextrah.envs.dex_program_env import DexProgramEnv


class TableSim(Protocol):
    """The simulator side of ``TableSourceNode``, read once at the first reset:
    ``seed_pose`` then ``seed_translation``. Each operation serves the node it
    is given."""

    def seed_pose(self, node: TableSourceNode) -> torch.Tensor:
        """The per-env table WORLD pose, (N, 7) XYZW, once written to the sim."""

    def seed_translation(self, node: TableSourceNode) -> torch.Tensor | None:
        """The table's (N, 3) translation off the yaml nominal, or None when no
        pose was drawn (``table_translation`` then stays unpublished)."""


class IsaacTable:
    """``TableSim``'s default: the node's own sim write and read-back, and the
    translation ``setup_scene`` drew."""

    def seed_pose(self, node: TableSourceNode) -> torch.Tensor:
        return node._seed_pose()

    def seed_translation(self, node: TableSourceNode) -> torch.Tensor | None:
        return node._table_translation_local


# Backend-neutral (resolve_sim_io): one root-pose write and read-back on either simulator.
TABLE_SIMS = {PhysicsBackend.PHYSX: IsaacTable, PhysicsBackend.NEWTON: IsaacTable}


class TableSourceNode(IdempotentPrivilegedNode):
    """table_transforms is a per-run constant: seeded at (first) reset from
    the table's sim pose, never refreshed (held — no refresh()). Owns the
    table scene lifecycle: setup_scene() authors the prototype and draws
    the per-env pose perturbation; the first reset writes the perturbed
    per-env pose (post-clone) and reads it back into table_transforms.
    table_half_extents (N, 3) holds the local XYZ half sizes in meters from
    the world YAML shared with the fabric collision model. table_translation
    (N, 3) is the table's translation off the world yaml's nominal (robot
    base z included; env frame) — the frame a follower's nominal pose is
    authored in — in both branches: sampled, the per-env jitter draw;
    declared (``declared_pose``), the calibration delta, the same for
    every env (zero only when the declared pose is the nominal), so a
    follower sits on the declared table as it does on the jittered one.
    Translation only — a follower does not turn with the table's yaw. Drawn
    in setup_scene with the pose, published at the first reset with the
    pose, held thereafter. Both reach the first reset through ``sim_io`` (a
    ``TableSim``; None = ``IsaacTable``). A translation the dependency does
    not give (a pose that reaches reset without setup_scene, or a playback
    without one) is not published: the first follower read fails loud with
    the engine's "has no value" (a replay of followers seeds it through
    ``TableSim.seed_translation``; never a zero that reads as "not
    jittered"). The input a fixture or a mesh spawn frame that follows the
    table adds at reset."""

    refresh = None  # held: shadows the base refresh

    # IsaacLab 3.0: the table prototype must exist pre-clone so it gets a
    # clone group. The per-env random pose perturbation can no longer be
    # baked into the prototype init_state, so it is applied post-clone in
    # reset() via write_root_pose_to_sim_index.
    post_clone_setup = False

    def __init__(
        self, cfg: TableSourceNodeCfg, env: DexProgramEnv, *, sim_io: TableSim | None = None
    ) -> None:
        self._sim_io = resolve_sim_io(type(self).__name__, sim_io, TableSim, TABLE_SIMS, env)
        self.env = env
        self.table_transforms = OutTensor()
        self.table_half_extents = OutTensor()
        self.table_translation = OutTensor()
        # The drawn offset: None until setup_scene draws the pose, and then
        # the output is published; a pose seeded any other way leaves the
        # output unpublished, so a follower's read refuses loud.
        self._table_translation_local: torch.Tensor | None = None
        self._setup_done = False

    @property
    def table(self) -> RigidObject:
        return self._table

    def setup_scene(self) -> None:
        """Author one table prototype at env_0; per-env pose written post-clone.

        Reads the nominal table position from the fabrics-sim world dict (single
        source of truth shared with the fabric collision model) and spawns ONE
        kinematic prototype at env_0 (nominal pose). The per-env random
        translation/rotation perturbation can no longer be baked into a single
        prototype's init_state, so it is stashed here and written per-env in
        reset() (post-clone) via write_root_pose_to_sim_index.
        """
        import isaaclab.sim as sim_utils
        import yaml
        from fabrics_sim.utils.path_utils import get_world_path
        from fabrics_sim.utils.rotation_utils import (
            euler_to_matrix,
            matrix_to_quaternion,
        )
        from isaaclab.assets import RigidObject, RigidObjectCfg

        env = self.env
        cfg = self.cfg
        N = env.num_envs
        device = env.device

        # Nominal table position from the world dict, the one source the
        # fabric collision model also reads, so the two tables coincide
        world_path = get_world_path(self.cfg.world_yaml_name)
        with open(world_path, "r") as f:
            world_dict = yaml.safe_load(f)
        nominal_transform = [float(x) for x in world_dict["table"]["transform"].split()]
        # The world yaml's nominal (robot base z included): the frame the
        # followers' nominal poses are authored in, and table_translation's
        # one reference in both branches below.
        nominal_pos_world = torch.tensor(nominal_transform[:3], device=device)
        nominal_pos_world[2] += env.profile.cfg.robot_base_pos[2]

        override = cfg.declared_pose
        if override is not None:
            # Deployment: the table pose is DECLARED (the plan's frozen
            # nominal / the cell's calibration), not sampled. One value,
            # one direction: plan -> here -> prim -> table_transforms; the
            # fabric process pins the identical plan value. Row format
            # [x y z qx qy qz qw] (XYZW), env-local, robot base z included
            # — the same frame the perturbed path produces. The prototype
            # is authored at the declared row.
            row = torch.tensor([float(v) for v in override[0]], device=device)
            prototype_pos = row[:3].clone()
            rand_trans = row[:3].expand(N, 3).clone()
            rand_rot_quat_xyzw = row[3:7].expand(N, 4).clone()
        else:
            # Nominal + per-env random perturbation, drawn here and stashed
            # for the post-clone write.
            prototype_pos = nominal_pos_world
            rand_trans = nominal_pos_world + cfg.max_trans * (
                2.0 * torch.rand(N, 3, device=device) - 1.0
            )
            random_rotations = torch.zeros(N, 3, device=device)
            random_rotations[:, 0] = cfg.max_z_rotation * (2.0 * torch.rand(N, device=device) - 1.0)
            rot_matrix = euler_to_matrix(random_rotations)
            # fabrics-sim matrix_to_quaternion outputs WXYZ; IL3 expects XYZW.
            rand_rot_quat_wxyz = matrix_to_quaternion(rot_matrix)
            rand_rot_quat_xyzw = rand_rot_quat_wxyz[:, [1, 2, 3, 0]]
        self._table_pos_local = rand_trans  # env-local perturbed position
        self._table_rot_xyzw = rand_rot_quat_xyzw  # XYZW
        # The table's translation off the yaml nominal, for the followers:
        # the per-env jitter draw when sampled, the calibration delta (the
        # same for every env) when declared. A follower translates without turning
        # with the table's yaw.
        self._table_translation_local = rand_trans - nominal_pos_world

        # Single kinematic table prototype at env_0 (nominal pose). The view
        # stays bound to the regex prim_path; the clone plan replicates the
        # env_0 prototype, and reset() writes the per-env perturbed pose.
        table_cfg = RigidObjectCfg(
            prim_path="/World/envs/env_.*/table",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(tree_file(SCENE_OBJECTS_TREE, self.cfg.table_usd)),
                rigid_props=RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                # the contact reporter API when a program measures the
                # object-TABLE force on the table (place impact penalty)
                activate_contact_sensors=bool(self.cfg.activate_contact_sensors),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(prototype_pos.cpu().tolist())),
        )
        from dextrah.nodes.scene.cloning import resolve_clone_paths

        self._spawn_path, self._destination_template = resolve_clone_paths(
            table_cfg.prim_path, env.scene.cloner_cfg.clone_template
        )
        table_cfg.spawn.spawn_path = self._spawn_path
        self._table = RigidObject(table_cfg)
        if self.cfg.collision_half_extents_m is not None:
            self._check_collision_box(self._spawn_path)

        # The fabric world dict and the object spawn Z read the table through env.table
        env.table = self._table
        env.scene.rigid_objects[self.cfg.entity_name] = self._table

    def _check_collision_box(self, spawn_path: str) -> None:
        """The table's collision box half extents are a config constant
        consumers (the catalog fixture's table-relative placement) rely on:
        verify it against the authored prototype's collision Cube
        (size x scale / 2) so the asset and the constant cannot drift."""
        import isaaclab.sim as sim_utils
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = sim_utils.get_current_stage()
        root = stage.GetPrimAtPath(spawn_path)
        found = []
        for prim in Usd.PrimRange(root):
            if prim.IsA(UsdGeom.Cube) and prim.HasAPI(UsdPhysics.CollisionAPI):
                size = float(UsdGeom.Cube(prim).GetSizeAttr().Get())
                scale = (1.0, 1.0, 1.0)
                for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
                    if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                        scale = tuple(float(v) for v in op.Get())
                found.append(tuple(0.5 * size * v for v in scale))
        if len(found) != 1:
            raise RuntimeError(
                f"{type(self).__name__}: expected one collision Cube under "
                f"{spawn_path} to verify collision_half_extents_m; found "
                f"{len(found)}"
            )
        expected = tuple(float(v) for v in self.cfg.collision_half_extents_m)
        if any(abs(a - b) > 1e-3 for a, b in zip(found[0], expected)):
            raise RuntimeError(
                f"{type(self).__name__}: collision_half_extents_m {expected} "
                f"does not match the table asset's collision box {found[0]} "
                f"({self.cfg.table_usd})"
            )

    def bind_scene(self) -> None:
        """Swap path: reuse the live table view and READ BACK the perturbed
        per-env pose the stage already holds (tables are kinematic and
        seeded once — re-drawing the perturbation would silently move
        collision geometry under the fabric model). Marks setup done so
        reset() never re-seeds. The half extents come from the world yaml as
        at reset; no pose was drawn, so table_translation stays unpublished
        (a follower's read fails loud, as for any pose seeded without
        setup_scene)."""
        from dextrah.physics.reads import isaaclab_array_to_torch

        env = self.env
        self._table = live_scene_entity(
            env, "rigid_objects", self.cfg.entity_name, type(self).__name__
        )
        env.table = self._table
        pos = isaaclab_array_to_torch(self._table.data.root_pos_w, name="table.data.root_pos_w")
        quat = isaaclab_array_to_torch(self._table.data.root_quat_w, name="table.data.root_quat_w")
        self.table_transforms = torch.cat([pos, quat], dim=-1)
        self.table_half_extents = torch.tensor(
            nominal_table_half_extents(self.cfg.world_yaml_name),
            device=self.info.device,
            dtype=torch.float32,
        ).repeat(self.info.num_envs, 1)
        self._setup_done = True

    def clone_groups(self) -> list[tuple[list[str], str]]:
        # Depth-3 destination (env_K/table) — no _ensure_env_wrapper_xform needed.
        return [([self._spawn_path], self._destination_template)]

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """First reset: write the per-env perturbed table pose, then read it
        into table_transforms. Later resets: no-op (tables never
        re-randomize).

        Runs after clone + sim.reset() populated the view.
        write_root_pose_to_sim_index writes through to the data buffer (and
        invalidates derived state), so the read-back reflects the perturbed
        pose. table_transforms must hold the perturbed per-env WORLD poses so
        FabricNode and the object source (spawn Z from env.table.data.root_pos_w)
        see the randomized table: the fabric's collision table and the object
        spawn height must match the simulated one.
        """
        if self._setup_done:
            return
        self.table_transforms = self._sim_io.seed_pose(self)
        self.table_half_extents = torch.tensor(
            nominal_table_half_extents(self.cfg.world_yaml_name),
            device=self.info.device,
            dtype=torch.float32,
        ).repeat(self.info.num_envs, 1)
        translation = self._sim_io.seed_translation(self)
        if translation is not None:
            self.table_translation = translation
        self._setup_done = True

    def adopt(self) -> None:
        """Swap-continuity seed: nothing to do — on the swap path
        bind_scene() already read the live perturbed pose into
        table_transforms and marked setup done; tables never re-randomize."""

    def _seed_pose(self) -> torch.Tensor:
        """``IsaacTable.seed_pose``."""
        env = self.env
        table = self._table

        # Per-env perturbed WORLD pose: env-local perturbed pos + env origin.
        world_pos = self._table_pos_local + env.scene.env_origins
        root_pose = torch.cat([world_pos, self._table_rot_xyzw], dim=-1)  # (N, 7) XYZW
        table.write_root_pose_to_sim_index(root_pose=root_pose)

        # Read back the (now perturbed) world pose. IsaacLab 3.0: data.* are
        # warp arrays — wrap in wp.to_torch.
        pos = isaaclab_array_to_torch(table.data.root_pos_w)
        quat = isaaclab_array_to_torch(table.data.root_quat_w)
        return torch.cat([pos, quat], dim=-1)


@dataclass(kw_only=True)
class TableSourceNodeCfg(NodeCfg):
    class_type = TableSourceNode
    # Scene entity key used to bind the table.
    entity_name: str = "table"
    # Fabric collision-world name supplying the nominal table pose.
    world_yaml_name: str
    # Table asset path beneath the scene_objects asset directory.
    table_usd: str
    # The per-env pose jitter setup_scene samples, up to max_trans (metres, each
    # axis) and max_z_rotation (radians, yaw) off the nominal (the env cfg's
    # table_max_trans / table_max_z_rotation).
    max_trans: float
    # Symmetric yaw-jitter bound in radians around the nominal table pose.
    max_z_rotation: float
    # A deploy host's declared table pose (the env cfg's runtime
    # table_pose_override, through declared_table_pose): one
    # [x y z qx qy qz qw] row, env frame, robot base z included, placed in
    # place of the jitter draw. None samples the jitter.
    declared_pose: Sequence[Sequence[float]] | None = None
    # the asset's collision box half extents (x, y, half thickness), when a
    # consumer needs them (catalog fixture table-relative placement):
    # verified against the authored prototype at setup_scene
    collision_half_extents_m: tuple[float, float, float] | None = None
    # contact reporter on the (kinematic) table: required when a
    # ContactSensorSourceNode names the table as its target_object_contact_path
    activate_contact_sensors: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.world_yaml_name:
            raise ValueError(
                "TableSourceNodeCfg.world_yaml_name is required. "
                "Set it in the env cfg (e.g. world_yaml_name='kuka_allegro_boxes')."
            )
        if not self.table_usd:
            raise ValueError(
                "TableSourceNodeCfg.table_usd is required. Set it in the env cfg (e.g. table_usd='table.usd')."
            )


def nominal_table_half_extents(world_yaml_name: str) -> list[float]:
    """Local XYZ half sizes in meters from the fabric collision world."""
    import yaml
    from fabrics_sim.utils.path_utils import get_world_path

    with open(get_world_path(world_yaml_name), "r") as f:
        world_dict = yaml.safe_load(f)
    return [float(size) / 2 for size in world_dict["table"]["scaling"].split()]


def nominal_table_transform(world_yaml_name: str, robot_base_z: float) -> list[list[float]]:
    """The table pose with ZERO randomization, as a 1-row [x y z qx qy qz qw].

    Reads the fabrics-sim world YAML (the single source of truth the table
    prototype and the fabric collision model both use) and applies the robot
    base height offset, exactly as setup_scene does before perturbing. This
    is the deploy nominal for the ``table_transforms`` frozen port.
    """
    import yaml
    from fabrics_sim.utils.path_utils import get_world_path

    with open(get_world_path(world_yaml_name), "r") as f:
        world_dict = yaml.safe_load(f)
    t = [float(x) for x in world_dict["table"]["transform"].split()]
    return [[t[0], t[1], t[2] + float(robot_base_z), t[3], t[4], t[5], t[6]]]
