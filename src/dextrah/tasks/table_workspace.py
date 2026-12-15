"""The table workspace: the out-of-bounds box a task's success chain terminates on, derived
from the table and the object spawn box.

The box is never typed by hand: ``TableWorkspace`` derives it from the table at its
worst-case randomized pose (or at the pose a deploy host declared) and the widest spawn box
over the ADR range around every spawn centre — ``OOB_XY_MARGIN`` past that hull in xy,
``OOB_Z_MARGIN`` under the lowest tabletop — so an object resting on the table or lying
anywhere it can spawn never terminates the episode. Both margins are this module's own.
``from_world`` reads the world yaml through ``dextrah.fabric.world.load_fabric_table_geometry``,
the reader the fabric collision model shares.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from dextrah.robots.cell import arm_spawn_y, env_arm_blocks

if TYPE_CHECKING:
    from dextrah.envs.program_env_cfg import ProgramEnvCfg

OOB_XY_MARGIN = 0.03
"""Metres past the hull of the table's worst-case footprint and the widest spawn box, on
each of the four xy faces, before an object is out of bounds: 3 cm, so an object nudged
off its spawn but still on the table stays in play. Tuned independently of ``OOB_Z_MARGIN``."""

OOB_Z_MARGIN = 0.03
"""Metres under the lowest point of the tabletop at the table's lowest shift before an
object is out of bounds: 3 cm, so an object resting on a dropped, tilted table stays in
play. This module's own floor."""

IDENTITY_XYZW = (0.0, 0.0, 0.0, 1.0)
"""The upright table: the world yaml's rotation, which ``load_fabric_table_geometry`` checks."""

TABLE_POSE_OVERRIDE_FIELD = "table_pose_override"
"""The runtime cfg field a deploy host writes with the cell's declared table pose: one
``[x y z qx qy qz qw]`` row, env frame, robot base height included. ``program_env_cfg``'s
``RUNTIME_FIELDS`` permits the write, ``deployment/program/sim_worker.py`` writes the plan's frozen
nominal and ``TableSourceNode`` places it (its cfg's ``declared_pose``); training never sets
it. The builders spell the key here once and read it only through ``declared_table_pose``;
the protocol and the plant still spell their own, so one key shared by all three is a named
follow-up."""


def declared_table_pose(cfg: ProgramEnvCfg) -> Sequence[Sequence[float]] | None:
    """The table pose a deploy host declared on ``cfg``, or ``None`` when none is declared:
    an absent field and ``None`` both mean "no declared pose", the rule ``TableSourceNode``
    applies. A runtime field is not declared on the cfg class, so the object's namespace is
    probed — the sanctioned read for a runtime-written field, not a cfg fallback."""
    return vars(cfg).get(TABLE_POSE_OVERRIDE_FIELD)


def spawn_centers_xy(
    center_xy: Sequence[float], left_right_offset: float, active_arms: Sequence[int]
) -> tuple[tuple[float, float], ...]:
    """The object spawn centres the spawn nodes use (``PrimitiveObjectSourceNode`` and
    ``MeshObjectSourceNode`` in ``nodes/scene/``), one per block of envs in env order, by
    the same two rules: which arm a block drives (``env_arm_blocks``) and the side that arm
    spawns on (``arm_spawn_y``)."""
    x, y, offset = float(center_xy[0]), float(center_xy[1]), float(left_right_offset)
    return tuple((x, arm_spawn_y(arm, y, offset)) for arm in env_arm_blocks(active_arms))


def widest_spawn_width(width_range: Sequence[float]) -> float:
    """The widest full spawn width over an ADR ``[start, end]`` pair, as the spawn nodes
    apply it: the object spawns at ``centre + (rand - 0.5) * width``, so a width's sign only
    mirrors the box about its centre and its spread is ``|width|``. The widest box over the
    curriculum is therefore the pair's largest magnitude, not its signed ``max`` — a pair
    such as ``(-0.15, 0.15)`` (the RS FMB spawn) is 0.15 wide at both ends."""
    return max(abs(float(w)) for w in width_range)


def _widest(a: float, b: float, yaw: float) -> float:
    """``max(a·cos θ + b·sin θ)`` over ``|θ| <= yaw`` for ``a, b >= 0``: the axis-aligned half
    extent of a rectangle with half sides ``a`` (along the axis) and ``b`` (across it) yawed
    by at most ``yaw``. The maximum sits at the yaw bound until the bound passes the diagonal
    angle ``atan2(b, a)``, where the extent peaks at the half diagonal."""
    return math.hypot(a, b) if yaw >= math.atan2(b, a) else a * math.cos(yaw) + b * math.sin(yaw)


def _rotation_rows_xyzw(q: Sequence[float]) -> tuple[tuple[float, float, float], ...]:
    """The three rows of the rotation matrix of a unit XYZW quaternion."""
    x, y, z, w = q
    return (
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
        (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
        (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
    )


@dataclass(frozen=True)
class TableWorkspace:
    """What the out-of-bounds box is derived from: the table at its worst-case randomized pose
    and the widest spawn box over the ADR range, in the robot-base frame — the frame
    ``ObjectStateNode`` expresses the ``object_pos`` the bounds check reads in (env origin
    and robot base height removed), so a robot base height never moves the box.

    The frame is the env frame lowered by the profile's *nominal* base height
    (``robot_base_pos[2]``, the constant the object-state node subtracts), never the live
    root: the box and ``object_pos`` are both fixed in the env, so a floating root that
    sways, sinks or walks off moves neither, and the box stays the table's. The world yaml
    states the table in that frame (the table node places it at the yaml pose raised by the
    same constant), which holds for a fixed base and a floating one alike; nothing here
    assumes the root stays at that height.

    ``table_center`` / ``table_half_extents`` / ``table_rotation_xyzw`` are the table as
    placed before any jitter: the world yaml's upright pose (already the robot-base frame),
    or the pose a deploy host declared (``at_declared_pose``). ``table_max_trans`` is the
    per-env ± translation jitter per axis in metres and ``table_max_z_rotation`` the ± yaw
    jitter in radians, as the table node applies them in training; the envelope keeps them
    at a declared pose too, so the plant's box is the training box carried to its table
    (identical to training when the plan's nominal is declared). ``spawn_centers_xy``
    are the spawn centres, one per arm side (``spawn_centers_xy``), and ``spawn_widths_xy``
    the widest full spawn widths over the ADR range (``widest_spawn_width`` of each ADR
    pair — the curriculum interpolates between the pair's ends and the spawn nodes scale a
    signed width): the object spawns at ``center + (rand - 0.5) * width``.
    """

    table_center: tuple[float, float, float]
    table_half_extents: tuple[float, float, float]
    table_rotation_xyzw: tuple[float, float, float, float]
    table_max_trans: float
    table_max_z_rotation: float
    spawn_centers_xy: tuple[tuple[float, float], ...]
    spawn_widths_xy: tuple[float, float]

    def __post_init__(self) -> None:
        if len(self.table_center) != 3 or len(self.table_half_extents) != 3:
            raise ValueError(
                "TableWorkspace: table_center and table_half_extents are xyz triples; got "
                f"{self.table_center!r} and {self.table_half_extents!r}"
            )
        if any(h <= 0.0 for h in self.table_half_extents):
            raise ValueError(
                f"TableWorkspace: table_half_extents must be positive; got {self.table_half_extents!r}"
            )
        q = self.table_rotation_xyzw
        if len(q) != 4 or not math.isclose(math.hypot(*q), 1.0, abs_tol=1e-6):
            raise ValueError(
                f"TableWorkspace: table_rotation_xyzw is a unit XYZW quaternion; got {q!r}"
            )
        if not all(
            math.isfinite(v) and v >= 0.0 for v in (self.table_max_trans, self.table_max_z_rotation)
        ):
            raise ValueError(
                "TableWorkspace: table_max_trans and table_max_z_rotation are ± half ranges, "
                "finite and never negative; got "
                f"{self.table_max_trans!r} and {self.table_max_z_rotation!r}"
            )
        if (
            not self.spawn_centers_xy
            or any(len(c) != 2 for c in self.spawn_centers_xy)
            or len(self.spawn_widths_xy) != 2
            or any(w < 0.0 for w in self.spawn_widths_xy)
        ):
            raise ValueError(
                "TableWorkspace: spawn_centers_xy is one or more xy pairs and spawn_widths_xy an xy "
                f"pair of non-negative widths; got {self.spawn_centers_xy!r} and "
                f"{self.spawn_widths_xy!r}"
            )

    @classmethod
    def from_world(
        cls,
        world_yaml_name: str,
        *,
        table_max_trans: float,
        table_max_z_rotation: float,
        spawn_center_xy: Sequence[float],
        left_right_offset: float,
        active_arms: Sequence[int],
        spawn_widths_xy: Sequence[float],
    ) -> TableWorkspace:
        """The workspace of a task's fabric world: the table's nominal pose and size from the
        world yaml, the single source the table node and the fabric collision model share
        (``load_fabric_table_geometry`` also checks that table is upright, so the yaw jitter
        applies). The yaml pose is the robot-base frame, so no base height enters: the table
        node adds the height to place the table in the world and the object-state node
        subtracts it again from the object position. The spawn centres follow the spawn
        nodes' arm-side rule (``spawn_centers_xy``)."""
        from dextrah.fabric.world import load_fabric_table_geometry

        position, size = load_fabric_table_geometry(world_yaml_name)
        return cls(
            table_center=(float(position[0]), float(position[1]), float(position[2])),
            table_half_extents=(float(size[0]) / 2.0, float(size[1]) / 2.0, float(size[2]) / 2.0),
            table_rotation_xyzw=IDENTITY_XYZW,
            table_max_trans=float(table_max_trans),
            table_max_z_rotation=float(table_max_z_rotation),
            spawn_centers_xy=spawn_centers_xy(spawn_center_xy, left_right_offset, active_arms),
            spawn_widths_xy=(float(spawn_widths_xy[0]), float(spawn_widths_xy[1])),
        )

    def at_declared_pose(
        self, table_pose_override: Sequence[Sequence[float]], *, robot_base_z: float
    ) -> TableWorkspace:
        """This workspace with the table where a deploy host declared it: the one
        ``[x y z qx qy qz qw]`` row the sim plant writes to the ``TABLE_POSE_OVERRIDE_FIELD``
        runtime field (``declared_table_pose`` reads it; env frame, robot base height
        included), moved into the robot-base frame by
        ``robot_base_z``. Only the centre and the rotation change: the jitter slack and the
        spawn box stay, so the plant terminates on the training envelope carried to its table
        — the training box itself when the plan's nominal is declared — never on a tighter
        box the policy did not train against (the table node does place a declared pose
        exactly; the slack is the envelope's, not the table's)."""
        # Shape only, as the table source reads it (``override[0]``, ``float(v)`` per entry):
        # a list, a tuple, a numpy array or a tensor of one 7-row all pass; a value without a
        # length raises its own TypeError naming the value.
        if len(table_pose_override) != 1 or len(table_pose_override[0]) != 7:
            raise ValueError(
                "TableWorkspace: a declared table pose is one [x y z qx qy qz qw] row, as the table "
                f"node reads it; got {table_pose_override!r}"
            )
        x, y, z, qx, qy, qz, qw = (float(v) for v in table_pose_override[0])
        return replace(
            self, table_center=(x, y, z - float(robot_base_z)), table_rotation_xyzw=(qx, qy, qz, qw)
        )

    def out_of_bounds(self) -> dict[str, float]:
        """The ``OutOfBoundsNodeCfg`` bounds: in xy the hull of the table's worst-case footprint
        (its axis-aligned extent at its orientation, yawed by up to ``table_max_z_rotation``,
        shifted by up to ``table_max_trans``) and the widest spawn box around every spawn
        centre, ``OOB_XY_MARGIN`` wider on each face. The yaw sweep is taken around the
        table's axis-aligned footprint: exact for the upright table (the yaml's) and for zero
        yaw jitter, a superset — never under — for a tilted declared table. ``z_min`` is
        ``OOB_Z_MARGIN`` under the lowest point an object resting on the table can reach —
        the lowest corner of the tabletop, at the table's lowest shift."""
        cx, cy, cz = self.table_center
        hx, hy, hz = self.table_half_extents
        rx, ry, rz = _rotation_rows_xyzw(self.table_rotation_xyzw)
        ax = abs(rx[0]) * hx + abs(rx[1]) * hy + abs(rx[2]) * hz
        ay = abs(ry[0]) * hx + abs(ry[1]) * hy + abs(ry[2]) * hz
        top_z = cz + abs(rz[2]) * hz - abs(rz[0]) * hx - abs(rz[1]) * hy
        ex = _widest(ax, ay, self.table_max_z_rotation) + self.table_max_trans
        ey = _widest(ay, ax, self.table_max_z_rotation) + self.table_max_trans
        wx, wy = self.spawn_widths_xy
        spawn_xs = [sx + d * wx / 2.0 for sx, _ in self.spawn_centers_xy for d in (-1.0, 1.0)]
        spawn_ys = [sy + d * wy / 2.0 for _, sy in self.spawn_centers_xy for d in (-1.0, 1.0)]
        return dict(
            x_min=min(cx - ex, *spawn_xs) - OOB_XY_MARGIN,
            x_max=max(cx + ex, *spawn_xs) + OOB_XY_MARGIN,
            y_min=min(cy - ey, *spawn_ys) - OOB_XY_MARGIN,
            y_max=max(cy + ey, *spawn_ys) + OOB_XY_MARGIN,
            z_min=top_z - self.table_max_trans - OOB_Z_MARGIN,
        )
