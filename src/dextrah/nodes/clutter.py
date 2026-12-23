"""A clutter of several objects on the table: where they are placed, and the privileged
observations of them (the goal over the table, every object's state and the hand's distance
to the target)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.nodes.scene.sim_io import resolve_sim_io
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.bases import PrivilegedNode

if TYPE_CHECKING:
    import warp as wp

    from dextrah.envs.dex_program_env import DexProgramEnv
    from dextrah.nodes.scene.clutter_objects import ClutterObjectSourceNode

# Per object in a clutter state channel: position (3), orientation (4) and velocity (6).
CLUTTER_OBJECT_STATE_DIM = 13

# The largest share of a region, grown by half a separation on each side, that the objects'
# separation discs may fill for sequential uniform draws to find room reliably.
MAX_PLACEMENT_DENSITY = 0.4
# Independent placements each env draws at once, keeping the first that fits every object.
PLACEMENT_ATTEMPTS = 8


def check_placement_region(
    region_x: tuple[float, float],
    region_y: tuple[float, float],
    num_objects: int,
    min_separation: float,
) -> None:
    """Refuse a region too small for ``num_objects`` centres ``min_separation`` apart.

    Raises:
        ValueError: A range is not increasing, or the objects' separation discs fill more
            than ``MAX_PLACEMENT_DENSITY`` of the region.
    """
    for name, (low, high) in (("region_x", region_x), ("region_y", region_y)):
        if not low < high:
            raise ValueError(f"{name} must be an increasing (low, high) pair, got {(low, high)}.")
    if num_objects <= 0 or not math.isfinite(min_separation) or min_separation <= 0.0:
        raise ValueError("Object count and minimum separation must be positive.")
    width, height = region_x[1] - region_x[0], region_y[1] - region_y[0]
    discs = num_objects * math.pi * (min_separation / 2.0) ** 2
    room = (width + min_separation) * (height + min_separation)
    if discs > MAX_PLACEMENT_DENSITY * room:
        raise ValueError(
            f"Clutter region {region_x} by {region_y} is too small for {num_objects} objects "
            f"{min_separation} m apart: their discs fill {discs / room:.2f} of it, above "
            f"{MAX_PLACEMENT_DENSITY}."
        )


def table_reach_region(
    reach_x: tuple[float, float],
    reach_y: tuple[float, float],
    table_center_xy: tuple[float, float],
    table_half_xy: tuple[float, float],
    edge_margin: float,
    table_slack: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """The part of the reach rectangle that lies on an unturned table, inside its edge.

    Args:
        reach_x: The x range [m] the hand reaches, in the frame of ``table_center_xy``.
        reach_y: The y range [m] the hand reaches.
        table_center_xy: The table's nominal centre [m].
        table_half_xy: The table's half sizes [m] along its own x and y.
        edge_margin: How far inside the table's edge [m] a centre must stay.
        table_slack: How far each table edge can come in from its nominal place [m]: zero for
            the nominal table, the pose jitter's reach for the part on every table.

    Returns:
        The region's x range and y range [m]; a range is empty when its low is not below its
        high.
    """
    ranges = []
    for (low, high), center, half in zip(
        (reach_x, reach_y), table_center_xy, table_half_xy, strict=True
    ):
        inset = half - edge_margin - table_slack
        ranges.append((max(low, center - inset), min(high, center + inset)))
    return ranges[0], ranges[1]


def sample_positions_on_table(
    reach_x: tuple[float, float],
    reach_y: tuple[float, float],
    table_center_xy: torch.Tensor,
    table_yaw: torch.Tensor,
    table_half_xy: tuple[float, float],
    edge_margin: float,
    num_objects: int,
    min_separation: float,
    num_candidates: int,
) -> torch.Tensor:
    """Draw each env's object centres uniformly over the reachable part of its own table.

    A centre is allowed where it is inside the reach rectangle, at least ``edge_margin``
    inside the edge of the env's table as that table lies, and ``min_separation`` from the
    env's other centres. The objects are placed one after another, each taking the first of
    ``num_candidates`` uniform draws over the reach rectangle that is allowed, so the centres
    are uniform over the room left to them. The first objects can leave no room for the last,
    so each env makes ``PLACEMENT_ATTEMPTS`` independent attempts at once and keeps the first
    that places every object. The places are then dealt to the objects at random.

    Args:
        reach_x: The x range [m] the hand reaches, env frame.
        reach_y: The y range [m] the hand reaches, env frame.
        table_center_xy: Each env's table centre [m], env frame, shape (num_envs, 2).
        table_yaw: Each env's table yaw [rad], shape (num_envs,).
        table_half_xy: The table's half sizes [m] along its own x and y.
        edge_margin: How far inside the table's edge [m] a centre must stay.
        num_objects: Objects per env.
        min_separation: The least distance [m] between two centres.
        num_candidates: Uniform draws tried per object.

    Returns:
        Object centres [m] in the env frame, shape (num_envs, num_objects, 2).
    """
    device = table_center_xy.device
    num_envs = table_center_xy.shape[0]
    low = torch.tensor((reach_x[0], reach_y[0]), device=device)
    span = torch.tensor((reach_x[1] - reach_x[0], reach_y[1] - reach_y[0]), device=device)
    inset_x, inset_y = table_half_xy[0] - edge_margin, table_half_xy[1] - edge_margin
    num_tries = num_envs * PLACEMENT_ATTEMPTS
    tries = torch.arange(num_tries, device=device)
    center = table_center_xy.repeat_interleave(PLACEMENT_ATTEMPTS, dim=0)[:, None]
    yaw = table_yaw.repeat_interleave(PLACEMENT_ATTEMPTS)[:, None]
    cos, sin = torch.cos(yaw), torch.sin(yaw)
    positions = torch.empty(num_tries, num_objects, 2, device=device)
    placed = torch.ones(num_tries, dtype=torch.bool, device=device)
    for index in range(num_objects):
        candidates = low + span * torch.rand(num_tries, num_candidates, 2, device=device)
        offset = candidates - center
        along_x = cos * offset[..., 0] + sin * offset[..., 1]
        along_y = -sin * offset[..., 0] + cos * offset[..., 1]
        free = (along_x.abs() <= inset_x) & (along_y.abs() <= inset_y)
        if index > 0:
            nearest = torch.cdist(candidates, positions[:, :index]).min(dim=-1).values
            free &= nearest >= min_separation
        placed &= free.any(dim=-1)
        positions[:, index] = candidates[tries, free.float().argmax(dim=-1)]
    placed = placed.view(num_envs, PLACEMENT_ATTEMPTS)
    torch._assert_async(
        placed.any(dim=-1).all(),
        "No attempt placed every object on the table with the minimum separation.",
    )
    chosen = placed.float().argmax(dim=-1)
    rows = torch.arange(num_envs, device=device)
    positions = positions.view(num_envs, PLACEMENT_ATTEMPTS, num_objects, 2)[rows, chosen]
    # The places found first are freer than those found last; which object takes which is
    # shuffled so that every object has the same distribution over the region.
    order = torch.rand(num_envs, num_objects, device=device).argsort(dim=1)
    return positions[rows[:, None], order]


def finite_mean(values: torch.Tensor) -> torch.Tensor:
    """The mean of the finite entries of ``values``, zero when there are none."""
    finite = torch.isfinite(values)
    return torch.where(finite, values, 0.0).sum() / finite.sum().clamp_min(1)


def target_first_permutation(
    target_indices: torch.Tensor,
    num_objects: int,
) -> torch.Tensor:
    """Return target-first object indices with stable physical order afterward."""
    if target_indices.ndim != 1:
        raise ValueError(
            f"target_indices must be one-dimensional, got shape {tuple(target_indices.shape)}."
        )
    if num_objects <= 0:
        raise ValueError(f"num_objects must be positive, got {num_objects}.")
    # This helper runs on every physics update; validate without a host read.
    torch._assert_async(
        torch.all((target_indices >= 0) & (target_indices < num_objects)),
        f"target_indices must be in [0, {num_objects}).",
    )
    # Skip the target arithmetically. Boolean indexing needs a device-to-host
    # size query even though the result always has exactly num_objects - 1 slots.
    physical_indices = torch.arange(num_objects - 1, device=target_indices.device)
    distractors = physical_indices + (physical_indices >= target_indices[:, None]).long()
    return torch.cat((target_indices[:, None], distractors), dim=1)


def object_origin_z_on_table(
    table_center_z: torch.Tensor,
    *,
    table_half_height: float,
    origin_to_bottom_m: torch.Tensor,
) -> torch.Tensor:
    """Place each rigid-body origin so its collision bottom touches the table.

    Args:
        table_center_z: Table centre heights [m], shape (num_envs,).
        table_half_height: Half the table's thickness [m].
        origin_to_bottom_m: Each object's origin height above its collision bottom [m], shape
            (num_envs, num_objects).

    Returns:
        Object origin heights [m] in ``table_center_z``'s frame, shape (num_envs, num_objects).
    """
    if table_center_z.ndim != 1:
        raise ValueError(f"table_center_z must have shape (num_envs,), got {table_center_z.shape}.")
    if origin_to_bottom_m.ndim != 2 or origin_to_bottom_m.shape[0] != table_center_z.shape[0]:
        raise ValueError(
            f"origin_to_bottom_m must have shape ({table_center_z.shape[0]}, num_objects), "
            f"got {origin_to_bottom_m.shape}."
        )
    if table_half_height <= 0.0:
        raise ValueError(f"table_half_height must be positive, got {table_half_height}.")
    return table_center_z[:, None] + table_half_height + origin_to_bottom_m


class TableRelativeGoalNode(PrivilegedNode):
    """The lift goal, held over the spawn centre at a fixed height above the live table top.

    The goal follows each env's table jitter: its x and y move with the table off the table's
    nominal centre, and its height is measured from the table's top. In the robot base frame.
    """

    def __init__(
        self,
        cfg: TableRelativeGoalNodeCfg,
        env: DexProgramEnv,
        *,
        table_transforms: Ref,
        table_half_extents: Ref,
        env_origins: Ref,
    ) -> None:
        self.table_transforms = table_transforms
        self.table_half_extents = table_half_extents
        self.env_origins = env_origins
        self.object_goal = OutTensor()

    def compute(self) -> None:
        cfg = self.cfg
        table = self.table_transforms[:, :3] - self.env_origins
        goal = torch.empty_like(table)
        goal[:, 0] = cfg.x_center + table[:, 0] - cfg.table_x_center
        goal[:, 1] = cfg.y_center + table[:, 1] - cfg.table_y_center
        goal[:, 2] = (
            table[:, 2] - cfg.robot_height + self.table_half_extents[:, 2] + cfg.height_above_table
        )
        self.object_goal = goal


@dataclass(kw_only=True)
class TableRelativeGoalNodeCfg(NodeCfg):
    class_type = TableRelativeGoalNode
    # The goal's x and y over the nominal table [m], robot base frame.
    x_center: float
    y_center: float
    # The nominal table centre the live table's offset is measured from [m], env frame.
    table_x_center: float
    table_y_center: float
    height_above_table: float
    robot_height: float


class ClutterStateNode(PrivilegedNode):
    """Every object's state, target first, for the teacher and the critic.

    Each object contributes ``CLUTTER_OBJECT_STATE_DIM`` values: position (3, robot base frame),
    orientation (4, xyzw) and velocity (6). The target leads and the others follow in physical
    slot order. The noisy copy perturbs the positions and orientations with the curriculum's
    object noise, one draw per object.
    """

    def __init__(
        self,
        cfg: ClutterStateNodeCfg,
        env: DexProgramEnv,
        *,
        all_object_root_pos: Ref,
        all_object_root_quat: Ref,
        all_object_root_vel: Ref,
        target_object_index: Ref,
        env_origins: Ref,
        pos_noise_bias: Ref,
        pos_noise_width: Ref,
        rot_noise_bias: Ref,
        rot_noise_width: Ref,
    ) -> None:
        self.all_object_root_pos = all_object_root_pos
        self.all_object_root_quat = all_object_root_quat
        self.all_object_root_vel = all_object_root_vel
        self.target_object_index = target_object_index
        self.env_origins = env_origins
        self.pos_noise_bias = pos_noise_bias
        self.pos_noise_width = pos_noise_width
        self.rot_noise_bias = rot_noise_bias
        self.rot_noise_width = rot_noise_width
        self.clutter_object_states = OutTensor()
        self.clutter_object_states_noisy = OutTensor()

    def compute(self) -> None:
        positions = self.all_object_root_pos - self.env_origins[:, None]
        positions[..., 2] -= self.cfg.robot_height
        rotations = self.all_object_root_quat
        velocities = self.all_object_root_vel
        noisy_positions = (
            positions
            + self.pos_noise_bias[:, None]
            + self.pos_noise_width[:, None] * (2.0 * torch.rand_like(positions) - 1.0)
        )
        noisy_rotations = torch.nn.functional.normalize(
            rotations
            + self.rot_noise_bias[:, None]
            + self.rot_noise_width[:, None] * (2.0 * torch.rand_like(rotations) - 1.0),
            dim=-1,
        )
        num_objects = positions.shape[1]
        order = target_first_permutation(self.target_object_index, num_objects)
        rows = torch.arange(positions.shape[0], device=positions.device)[:, None]
        state = torch.cat((positions, rotations, velocities), dim=-1)
        noisy_state = torch.cat((noisy_positions, noisy_rotations, velocities), dim=-1)
        self.clutter_object_states = state[rows, order].flatten(start_dim=1)
        self.clutter_object_states_noisy = noisy_state[rows, order].flatten(start_dim=1)


@dataclass(kw_only=True)
class ClutterStateNodeCfg(NodeCfg):
    class_type = ClutterStateNode
    robot_height: float


def clutter_state_width(num_objects: int) -> int:
    """The width of a clutter state channel for ``num_objects`` objects."""
    return num_objects * CLUTTER_OBJECT_STATE_DIM


class TargetMeshQuery(Protocol):
    """The simulator side of ``TargetMeshDistanceNode``: the objects' meshes once, then one
    query per compute. It serves the node it is given."""

    def mesh_ids(self, node: TargetMeshDistanceNode) -> torch.Tensor:
        """Each env's mesh id per object slot, shape (num_envs, num_objects), int64."""
        ...

    def query(
        self,
        node: TargetMeshDistanceNode,
        query_points: torch.Tensor,
        mesh_ids: torch.Tensor,
        transforms: torch.Tensor,
    ) -> torch.Tensor:
        """Distances [m] from ``query_points`` (num_envs, P, 3) to the surface of each env's
        mesh ``mesh_ids`` (num_envs, 1), posed by ``transforms`` (num_envs, 1, 7), xyzw, in
        the points' frame. Shape (num_envs, P), saturating at the node's ``max_depth``."""
        ...


class WarpTargetMeshQuery:
    """``TargetMeshQuery``'s default: one Warp mesh per assigned object, built from the
    stage's collision meshes as authored, and Warp's closest-point query on it."""

    def __init__(self) -> None:
        # Warp meshes are referenced by id in the query, so this keeps them alive.
        self._meshes: dict[str, wp.Mesh] = {}
        self._unit_scales: torch.Tensor | None = None
        self._distances: tuple[torch.Tensor, torch.Tensor] | None = None

    def mesh_ids(self, node: TargetMeshDistanceNode) -> torch.Tensor:
        from isaaclab.sim import get_current_stage

        from dextrah.geometry.object_meshes import make_warp_mesh

        stage = get_current_stage()
        device = node.info.device
        object_source = node.object_source
        self._meshes = {
            name: make_warp_mesh(stage.GetPrimAtPath(path), device=device)
            for name, path in object_source.collision_mesh_prim_paths().items()
        }
        return torch.tensor(
            [[self._meshes[name].id for name in row] for row in object_source.object_names],
            dtype=torch.int64,
            device=device,
        )

    def query(
        self,
        node: TargetMeshDistanceNode,
        query_points: torch.Tensor,
        mesh_ids: torch.Tensor,
        transforms: torch.Tensor,
    ) -> torch.Tensor:
        from dextrah.geometry.closest_points import query_min_distances

        if self._unit_scales is None:
            num_envs, num_points = query_points.shape[:2]
            device = query_points.device
            # The meshes hold the objects at the size they are authored, so the query
            # scales nothing.
            self._unit_scales = torch.ones(num_envs, 1, device=device)
            # The query's outputs, held across computes: the least distance over the meshes
            # queried, which is the one target's, and the distance to each.
            self._distances = (
                torch.empty(num_envs, num_points, device=device),
                torch.empty(num_envs, num_points, 1, device=device),
            )
        target_distances, _ = query_min_distances(
            query_points,
            mesh_ids,
            transforms,
            self._unit_scales,
            node.cfg.max_depth,
            out=self._distances,
        )
        return target_distances


# Backend-neutral: the query reads the authored USD meshes, not the simulator.
TARGET_MESH_QUERIES = {
    PhysicsBackend.PHYSX: WarpTargetMeshQuery,
    PhysicsBackend.NEWTON: WarpTargetMeshQuery,
}


class TargetMeshDistanceNode(PrivilegedNode):
    """Distances from the hand's FK points to the surface of each env's target object.

    The meshes come from ``sim_io`` (a ``TargetMeshQuery``; None = ``WarpTargetMeshQuery``,
    ``TARGET_MESH_QUERIES``) on the first compute, one id per object slot of every env; each
    compute then hands it the target's mesh and pose alone. ``object_source`` is the clutter
    source, which knows the objects each env holds and their authored prims.

    Outputs: ``dists`` (num_envs, num_points) [m], saturating at ``max_depth``.
    """

    def __init__(
        self,
        cfg: TargetMeshDistanceNodeCfg,
        env: DexProgramEnv,
        *,
        fk_all_pos: Ref,
        all_object_root_pos: Ref,
        all_object_root_quat: Ref,
        target_object_index: Ref,
        env_origins: Ref,
        object_source: ClutterObjectSourceNode,
        sim_io: TargetMeshQuery | None = None,
    ) -> None:
        self._sim_io = resolve_sim_io(
            type(self).__name__, sim_io, TargetMeshQuery, TARGET_MESH_QUERIES, env
        )
        self.fk_all_pos = fk_all_pos
        self.all_object_root_pos = all_object_root_pos
        self.all_object_root_quat = all_object_root_quat
        self.target_object_index = target_object_index
        self.env_origins = env_origins
        self.object_source = object_source
        self._mesh_ids: torch.Tensor | None = None
        self.dists = OutTensor()

    def compute(self) -> None:
        if self._mesh_ids is None:
            # The first compute: the stage the meshes are read from is live by now.
            self._mesh_ids = self._sim_io.mesh_ids(self)
            num_envs, device = self._mesh_ids.shape[0], self._mesh_ids.device
            # The target's mesh id (num_envs, 1) and pose in the robot base frame
            # (num_envs, 1, 7), xyzw, held across computes.
            self._target_mesh_ids = torch.empty(num_envs, 1, dtype=torch.int64, device=device)
            self._target_transforms = torch.empty(num_envs, 1, 7, device=device)
        target = self.target_object_index[:, None]
        torch.gather(self._mesh_ids, 1, target, out=self._target_mesh_ids)
        transforms = self._target_transforms
        slot = target[:, :, None]
        torch.gather(self.all_object_root_pos, 1, slot.expand(-1, -1, 3), out=transforms[..., :3])
        torch.gather(self.all_object_root_quat, 1, slot.expand(-1, -1, 4), out=transforms[..., 3:])
        transforms[:, 0, :3] -= self.env_origins
        transforms[:, 0, 2] -= self.cfg.robot_height
        fk_pos = self.fk_all_pos
        self.dists = self._sim_io.query(
            self, fk_pos.view(fk_pos.shape[0], -1, 3), self._target_mesh_ids, transforms
        )


@dataclass(kw_only=True)
class TargetMeshDistanceNodeCfg(NodeCfg):
    class_type = TargetMeshDistanceNode
    max_depth: float  # [m]; distances saturate here
    robot_height: float
