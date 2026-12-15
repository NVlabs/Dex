"""The single-relation insertion spec types, their pure derivations and the FMB kit.

The relation's field names match the mesh catalog's ``MeshInsertionSpec`` /
``MeshAssetSpec`` names so both describe the same seated geometry.
The program block ``tasks/insertion_scene.py`` is the
specs' consumer; the insertion task (``tasks/insertion.py``) consumes the goal, reward
and penalty specs. The task instances live beside their cfgs (each insertion task's
``spec.py``); the FMB peg, board and reward both robot cells use live here.

What is a derivation lives in a function here, not in a field: the seat and the goal
offset in the env frame (``seat_in_env_frame``, ``goal_offset_in_env_frame``), the
scene-spawn ADR table (``scene_spawn_adr_table``), the spawn envelope the out-of-bounds
box is built from (``spawn_envelope``), the seat's XY and z envelopes over the curriculum
(``seat_envelope``, ``seat_z_range``). All float math on XYZW quaternions; a torch node that
publishes the same quantity (``FixtureSourceNode``) is held equal by test.

Every spec validates itself when built: a wrong length, a non-unit quaternion, a zero
insertion axis, a non-finite entry, a missing USD file, a sub-prim path without a leading
``/``, an empty scale range or a negative penalty scale raises naming the spec class and
the field.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

from dextrah.assets.tree_paths import (
    FMB_OBJECTS_TREE,
    check_file_reference,
    tree_reference,
)
from dextrah.program.mesh_colliders import CommittedConvexParts, NewtonCollider

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]
QuatXYZW = tuple[float, float, float, float]
Range1 = tuple[float, float]
RangeXY = tuple[Range1, Range1]

# The ADR group and parameters the scene-spawn offsets interpolate on: the block reads
# ``adr.<group>_<param>`` off the curriculum's value provider, each a (lo, hi) bound of
# one spawn axis of one body.
SCENE_SPAWN_ADR_GROUP = "scene_spawn_offsets"
SCENE_SPAWN_ADR_PARAMS = (
    "peg_x_lo",
    "peg_x_hi",
    "peg_y_lo",
    "peg_y_hi",
    "board_x_lo",
    "board_x_hi",
    "board_y_lo",
    "board_y_hi",
)


# ── validation ────────────────────────────────────────────────────────────────────


def _where(owner: object, field: str) -> str:
    return f"{type(owner).__name__}.{field}"


def _finite_tuple(owner: object, field: str, value: object, length: int) -> tuple[float, ...]:
    if isinstance(value, (str, bytes)) or not hasattr(value, "__len__"):
        raise TypeError(f"{_where(owner, field)} must be a tuple of {length} floats; got {value!r}")
    if len(value) != length:
        raise ValueError(f"{_where(owner, field)} must have {length} entries; got {value!r}")
    try:
        floats = tuple(float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{_where(owner, field)} must be a tuple of floats; got {value!r}") from exc
    if not all(math.isfinite(v) for v in floats):
        raise ValueError(f"{_where(owner, field)} must be finite; got {value!r}")
    return floats


def _check_vector(owner: object, field: str, length: int) -> None:
    _finite_tuple(owner, field, getattr(owner, field), length)


def _check_unit_quat(owner: object, field: str) -> None:
    q = _finite_tuple(owner, field, getattr(owner, field), 4)
    norm = math.hypot(*q)
    if not math.isclose(norm, 1.0, abs_tol=1e-6):
        raise ValueError(
            f"{_where(owner, field)} must be a unit XYZW quaternion; got {q!r} (norm {norm:.6f})"
        )


def _check_direction(owner: object, field: str) -> None:
    v = _finite_tuple(owner, field, getattr(owner, field), 3)
    if math.hypot(*v) == 0.0:
        raise ValueError(f"{_where(owner, field)} must be a non-zero direction; got {v!r}")


def _check_positive_vector(owner: object, field: str, length: int) -> None:
    v = _finite_tuple(owner, field, getattr(owner, field), length)
    if any(e <= 0.0 for e in v):
        raise ValueError(f"{_where(owner, field)} must be positive on every axis; got {v!r}")


def _check_unit_interval_vector(owner: object, field: str, length: int) -> None:
    v = _finite_tuple(owner, field, getattr(owner, field), length)
    if any(e < 0.0 or e > 1.0 for e in v):
        raise ValueError(
            f"{_where(owner, field)} must lie in [0, 1] on every channel; got {v!r} "
            "(use None for no tint; (-1, -1, -1) is not a colour)"
        )


def _check_number(owner: object, field: str, *, minimum: float, strict: bool) -> None:
    value = getattr(owner, field)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{_where(owner, field)} must be a number; got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{_where(owner, field)} must be finite; got {value!r}")
    if (value <= minimum) if strict else (value < minimum):
        bound = f"> {minimum}" if strict else f">= {minimum}"
        raise ValueError(f"{_where(owner, field)} must be {bound}; got {value!r}")


def _check_int(owner: object, field: str, *, minimum: int) -> None:
    value = getattr(owner, field)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{_where(owner, field)} must be an int; got {value!r}")
    if value < minimum:
        raise ValueError(f"{_where(owner, field)} must be >= {minimum}; got {value!r}")


def _check_bool(owner: object, field: str) -> None:
    value = getattr(owner, field)
    if not isinstance(value, bool):
        raise TypeError(f"{_where(owner, field)} must be a bool; got {value!r}")


def _check_scale_range(owner: object, lo_field: str, hi_field: str) -> None:
    _check_number(owner, lo_field, minimum=0.0, strict=True)
    _check_number(owner, hi_field, minimum=0.0, strict=True)
    lo, hi = getattr(owner, lo_field), getattr(owner, hi_field)
    if lo > hi:
        raise ValueError(f"{_where(owner, lo_field)}={lo!r} exceeds {hi_field}={hi!r}")


def _check_range_xy(owner: object, field: str) -> None:
    value = getattr(owner, field)
    if isinstance(value, (str, bytes)) or not hasattr(value, "__len__") or len(value) != 2:
        raise ValueError(
            f"{_where(owner, field)} must be ((x_lo, x_hi), (y_lo, y_hi)); got {value!r}"
        )
    for axis in value:
        lo, hi = _finite_tuple(owner, field, axis, 2)
        if lo > hi:
            raise ValueError(f"{_where(owner, field)} has lo > hi on an axis; got {value!r}")


def _check_usd(owner: object, field: str) -> None:
    path = getattr(owner, field)
    if not isinstance(path, str) or not path:
        raise TypeError(f"{_where(owner, field)} must be a non-empty path string; got {path!r}")
    check_file_reference(path, _where(owner, field))


def _check_usd_subprim(owner: object, field: str) -> None:
    value = getattr(owner, field)
    if not isinstance(value, str):
        raise TypeError(
            f'{_where(owner, field)} must be a string ("" = the whole file); got {value!r}'
        )
    if value and not value.startswith("/"):
        raise ValueError(
            f"{_where(owner, field)} must be an absolute prim path of the USD file, starting with "
            f"'/' (\"\" = the whole file); got {value!r}"
        )


def _check_part(owner: object, field: str, kind: type) -> None:
    value = getattr(owner, field)
    if not isinstance(value, kind):
        raise TypeError(f"{_where(owner, field)} must be a {kind.__name__}; got {value!r}")


# ── the specs ─────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class InsertionRelation:
    """The object's seat in the fixture frame: where the object sits when inserted
    (``object_position_in_fixture_m``, authored at fixture scale 1.0, and
    ``object_quat_in_fixture_xyzw``) plus the insertion direction
    ``insertion_axis_local``, **also in the fixture frame** — the frame of
    ``object_position_in_fixture_m`` and of ``FixtureSourceNodeCfg.insertion_axis_local``;
    the seat rotation does not turn it (``seat_in_env_frame`` and ``FixtureSourceNode``
    both apply the fixture rotation alone). One relation serves every robot cell that
    uses the same pair; the cell's fixture pose moves it into the env frame
    (``seat_in_env_frame``)."""

    name: str
    object_position_in_fixture_m: Vec3
    object_quat_in_fixture_xyzw: QuatXYZW
    insertion_axis_local: Vec3

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise TypeError(f"{_where(self, 'name')} must be a non-empty string; got {self.name!r}")
        _check_vector(self, "object_position_in_fixture_m", 3)
        _check_unit_quat(self, "object_quat_in_fixture_xyzw")
        _check_direction(self, "insertion_axis_local")


@dataclass(frozen=True)
class ObjectPhysicsSpec:
    """The mesh object's physics authoring knobs required by ``MeshSpawnFrame``."""

    contact_offset: float
    linear_damping: float
    angular_damping: float
    solver_position_iterations: int
    solver_velocity_iterations: int
    stabilization_threshold: float
    max_depenetration_velocity: float
    max_linear_velocity: float
    max_angular_velocity: float

    def __post_init__(self) -> None:
        _check_number(self, "contact_offset", minimum=0.0, strict=True)
        _check_number(self, "linear_damping", minimum=0.0, strict=False)
        _check_number(self, "angular_damping", minimum=0.0, strict=False)
        _check_int(self, "solver_position_iterations", minimum=1)
        _check_int(self, "solver_velocity_iterations", minimum=1)
        _check_number(self, "stabilization_threshold", minimum=0.0, strict=False)
        _check_number(self, "max_depenetration_velocity", minimum=0.0, strict=True)
        _check_number(self, "max_linear_velocity", minimum=0.0, strict=True)
        _check_number(self, "max_angular_velocity", minimum=0.0, strict=True)


@dataclass(frozen=True)
class FixtureSpec:
    """The fixture (the board): its USD, its env-frame pose, its scale range and the
    ``FixtureSourceNode`` knobs. ``position_m`` / ``quat_xyzw`` are the nominal pose
    before the scene-spawn XY offset and, when ``follow_table_translation``, the
    table's sampled translation. ``footprint_xy_m`` is the full XY size the spawn
    sampler keeps apart from the object's. ``diffuse_tint`` is an RGB colour in [0, 1]
    written onto the board's shaders, or None for untouched. ``usd_subprim_path`` is the
    one prim of ``usd_path`` spawned as the fixture (for a pair authored in one file),
    or ``""`` for the whole file."""

    usd_path: str
    position_m: Vec3
    quat_xyzw: QuatXYZW
    scale_min: float
    scale_max: float
    collision_enabled: bool
    contact_offset: float
    follow_table_translation: bool
    footprint_xy_m: Vec2
    diffuse_tint: Vec3 | None
    usd_subprim_path: str = ""

    def __post_init__(self) -> None:
        _check_usd(self, "usd_path")
        _check_usd_subprim(self, "usd_subprim_path")
        _check_vector(self, "position_m", 3)
        _check_unit_quat(self, "quat_xyzw")
        _check_scale_range(self, "scale_min", "scale_max")
        _check_bool(self, "collision_enabled")
        _check_number(self, "contact_offset", minimum=0.0, strict=True)
        _check_bool(self, "follow_table_translation")
        _check_positive_vector(self, "footprint_xy_m", 2)
        if self.diffuse_tint is not None:
            _check_unit_interval_vector(self, "diffuse_tint", 3)


@dataclass(frozen=True)
class ObjectSpec:
    """The manipulated object (the peg): its USD, its free-spawn pose (the
    ``MeshSpawnFrame``), its scale range, the geometry the task reads and its physics.
    ``spawn_position_m`` / ``spawn_quat_xyzw`` are the nominal spawn before the
    scene-spawn XY offset, the ADR orientation noise and, when
    ``follow_table_translation``, the table's sampled translation.
    ``physical_half_extents_m`` is the object's extent and the box of the reward and goal
    keypoints — the one a task's ``KeypointNode`` takes;
    ``aux_keypoint_half_extents_m`` is the tight box of the auxiliary keypoint
    observation only (``peg_tight_keypoints``), never the reward's. ``grasp_offset_m`` is
    the grasp frame's height above the object origin. ``usd_subprim_path`` is the one prim
    of ``usd_path`` spawned as the object,
    or ``""`` for the whole file. ``newton_collider`` is what Newton collides (PhysX keeps
    the collider the USD authors)."""

    usd_path: str
    spawn_position_m: Vec3
    spawn_quat_xyzw: QuatXYZW
    scale_min: float
    scale_max: float
    follow_table_translation: bool
    footprint_xy_m: Vec2
    physical_half_extents_m: Vec3
    aux_keypoint_half_extents_m: Vec3
    grasp_offset_m: float
    physics: ObjectPhysicsSpec
    newton_collider: NewtonCollider
    usd_subprim_path: str = ""

    def __post_init__(self) -> None:
        _check_usd(self, "usd_path")
        _check_usd_subprim(self, "usd_subprim_path")
        _check_vector(self, "spawn_position_m", 3)
        _check_unit_quat(self, "spawn_quat_xyzw")
        _check_scale_range(self, "scale_min", "scale_max")
        _check_bool(self, "follow_table_translation")
        _check_positive_vector(self, "footprint_xy_m", 2)
        _check_positive_vector(self, "physical_half_extents_m", 3)
        _check_positive_vector(self, "aux_keypoint_half_extents_m", 3)
        _check_number(self, "grasp_offset_m", minimum=0.0, strict=False)
        _check_part(self, "physics", ObjectPhysicsSpec)
        if not isinstance(self.newton_collider, NewtonCollider):
            raise TypeError(
                f"{_where(self, 'newton_collider')} must be a NewtonCollider record; got {self.newton_collider!r}"
            )


@dataclass(frozen=True)
class SceneSpawnSpec:
    """The scene-spawn sampler (``SceneSpawnOffsetsNode``): per body the XY offset range
    at the curriculum's start and at its end — ``((x_lo, x_hi), (y_lo, y_hi))`` about
    the nominal pose — and the rejection sampling that keeps the two footprints apart
    (``rejection_sampling_max_tries`` 0 = none)."""

    peg_initial_range: RangeXY
    peg_max_range: RangeXY
    board_initial_range: RangeXY
    board_max_range: RangeXY
    rejection_sampling_max_tries: int
    rejection_sampling_padding: float

    def __post_init__(self) -> None:
        for field in (
            "peg_initial_range",
            "peg_max_range",
            "board_initial_range",
            "board_max_range",
        ):
            _check_range_xy(self, field)
        _check_int(self, "rejection_sampling_max_tries", minimum=0)
        _check_number(self, "rejection_sampling_padding", minimum=0.0, strict=False)


@dataclass(frozen=True)
class InsertionRewardSpec:
    """The static reward weights;
    the ADR-interpolated pairs are the curriculum's, not the spec's."""

    object_to_goal_weight: float
    lift_sharpness: float
    hand_to_object_weight: float
    hand_to_object_sharpness: float

    def __post_init__(self) -> None:
        for field in (f.name for f in fields(self)):
            _check_number(self, field, minimum=0.0, strict=False)


@dataclass(frozen=True)
class InsertionPenaltySpec:
    """The optional penalties, off at zero scale: contact (``contact_penalty_scale``,
    with its rich region and reduction scalar), receptacle contact and the fingertip
    force penalty with its threshold and the schedule ``ContactForcePenaltyNode``
    applies whenever that scale is non-zero: the effective scale ramps from zero at
    ``fingertip_force_penalty_adr_start`` to the full scale at
    ``fingertip_force_penalty_adr_end`` (ADR increments), and the penalty is clamped
    at ``fingertip_force_penalty_max`` when set (None: uncapped). Typed and validated
    here; the insertion task (``tasks/insertion.py``) builds each penalty whose scale is
    non-zero into its reward, and the contact forces come from
    ``ContactSensorSourceNode`` (``nodes/contact.py``)."""

    contact_penalty_scale: float
    contact_penalty_rich_region_size: float
    receptacle_contact_penalty_scale: float
    reduction_scalar: float
    fingertip_force_penalty_scale: float
    fingertip_force_penalty_threshold: float
    fingertip_force_penalty_adr_start: float
    fingertip_force_penalty_adr_end: float
    fingertip_force_penalty_max: float | None

    def __post_init__(self) -> None:
        for field in (f.name for f in fields(self)):
            if field != "fingertip_force_penalty_max":
                _check_number(self, field, minimum=0.0, strict=False)
        if self.fingertip_force_penalty_adr_end <= self.fingertip_force_penalty_adr_start:
            raise ValueError(
                f"{_where(self, 'fingertip_force_penalty_adr_end')}="
                f"{self.fingertip_force_penalty_adr_end} must exceed "
                f"fingertip_force_penalty_adr_start={self.fingertip_force_penalty_adr_start}; "
                "the effective scale ramps up between them"
            )
        if self.fingertip_force_penalty_max is not None:
            _check_number(self, "fingertip_force_penalty_max", minimum=0.0, strict=True)

    @property
    def receptacle_contact_penalty_built(self) -> bool:
        """Whether the task builds the receptacle-contact penalty (its sensor, node and
        graph-name suffix): exactly at a non-zero scale."""
        return self.receptacle_contact_penalty_scale != 0.0

    @property
    def fingertip_force_penalty_built(self) -> bool:
        """Whether the task builds the fingertip-force penalty (its node and graph-name
        suffix): exactly at a non-zero scale."""
        return self.fingertip_force_penalty_scale != 0.0


@dataclass(frozen=True)
class InsertionGoalSpec:
    """The goal path and success criterion (``InsertionGoalNodeCfg`` and the success
    chain): the approach height over the seat, the goal-height annealing (initial
    height, midpoint and final ADR increments), the tolerance annealed from
    ``tolerance_initial`` to ``tolerance_final``, whether the path itself anneals,
    the success hold time and whether success truncates the episode."""

    above_height: float
    initial_goal_height: float
    midpoint_increment: int
    max_increment: int
    tolerance_initial: float
    tolerance_final: float
    anneal_goal_path: bool
    success_timeout: float
    truncate_on_success: bool

    def __post_init__(self) -> None:
        _check_number(self, "above_height", minimum=0.0, strict=False)
        _check_number(self, "initial_goal_height", minimum=0.0, strict=False)
        _check_int(self, "midpoint_increment", minimum=0)
        _check_int(self, "max_increment", minimum=1)
        if self.midpoint_increment >= self.max_increment:
            raise ValueError(
                f"{_where(self, 'midpoint_increment')}={self.midpoint_increment} must be below "
                f"max_increment={self.max_increment}"
            )
        _check_number(self, "tolerance_initial", minimum=0.0, strict=True)
        _check_number(self, "tolerance_final", minimum=0.0, strict=True)
        if self.tolerance_final > self.tolerance_initial:
            raise ValueError(
                f"{_where(self, 'tolerance_final')}={self.tolerance_final} exceeds "
                f"tolerance_initial={self.tolerance_initial}; the tolerance anneals down"
            )
        _check_bool(self, "anneal_goal_path")
        _check_number(self, "success_timeout", minimum=0.0, strict=False)
        _check_bool(self, "truncate_on_success")


NO_PENALTIES = InsertionPenaltySpec(
    contact_penalty_scale=0.0,
    contact_penalty_rich_region_size=0.005,
    receptacle_contact_penalty_scale=0.0,
    reduction_scalar=0.001,
    fingertip_force_penalty_scale=0.0,
    fingertip_force_penalty_threshold=0.0,
    fingertip_force_penalty_adr_start=20.0,
    fingertip_force_penalty_adr_end=50.0,
    fingertip_force_penalty_max=None,
)
"""Every optional penalty disabled by a zero scale."""


@dataclass(frozen=True)
class InsertionSpec:
    """One insertion task's data for one robot cell: the relation, the two assets,
    the scene spawn, the reward weights, the goal and the optional penalties (off
    unless stated)."""

    name: str
    relation: InsertionRelation
    fixture: FixtureSpec
    object: ObjectSpec
    spawn: SceneSpawnSpec
    reward: InsertionRewardSpec
    goal: InsertionGoalSpec
    penalty: InsertionPenaltySpec = NO_PENALTIES

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise TypeError(f"{_where(self, 'name')} must be a non-empty string; got {self.name!r}")
        _check_part(self, "relation", InsertionRelation)
        _check_part(self, "fixture", FixtureSpec)
        _check_part(self, "object", ObjectSpec)
        _check_part(self, "spawn", SceneSpawnSpec)
        _check_part(self, "reward", InsertionRewardSpec)
        _check_part(self, "goal", InsertionGoalSpec)
        _check_part(self, "penalty", InsertionPenaltySpec)


# ── derivations ───────────────────────────────────────────────────────────────────


def _quat_mul(a: QuatXYZW, b: QuatXYZW) -> QuatXYZW:
    """Hamilton product ``a ⊗ b`` of XYZW quaternions (apply ``b`` first, then ``a``)."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _quat_rotate(q: QuatXYZW, v: Vec3) -> Vec3:
    """``R(q) · v`` for a unit XYZW quaternion."""
    qx, qy, qz, qw = q
    vx, vy, vz = v
    # t = 2 q_vec × v ; v' = v + qw t + q_vec × t
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )


def seat_in_env_frame(
    relation: InsertionRelation,
    fixture_position_m: Vec3,
    fixture_quat_xyzw: QuatXYZW,
    scale: float = 1.0,
) -> tuple[Vec3, QuatXYZW, Vec3]:
    """The seat in the env frame for a fixture at ``(fixture_position_m,
    fixture_quat_xyzw)`` scaled ``scale`` — ``FixtureSourceNode``'s rule in floats:
    position ``p_f + R(q_f) · (scale · seat)``, orientation ``q_f ⊗ q_seat``,
    insertion axis ``R(q_f) · unit(axis)``. Scale moves the hole with the USD; the
    rotation and the direction are scale-free. Returns ``(position, quat_xyzw, axis)``."""
    sx, sy, sz = relation.object_position_in_fixture_m
    position = _quat_rotate(fixture_quat_xyzw, (scale * sx, scale * sy, scale * sz))
    px, py, pz = fixture_position_m
    seat_position = (px + position[0], py + position[1], pz + position[2])
    seat_quat = _quat_mul(fixture_quat_xyzw, relation.object_quat_in_fixture_xyzw)
    ax, ay, az = relation.insertion_axis_local
    norm = math.hypot(ax, ay, az)
    axis = _quat_rotate(fixture_quat_xyzw, (ax / norm, ay / norm, az / norm))
    return seat_position, seat_quat, axis


def goal_offset_in_env_frame(relation: InsertionRelation, fixture_quat_xyzw: QuatXYZW) -> Vec3:
    """The seat translation in the env frame at fixture scale 1.0: ``R(q_f) · seat`` —
    ``InsertionGoalNodeCfg.final_goal_offset`` takes this value and scales it per env."""
    return _quat_rotate(fixture_quat_xyzw, relation.object_position_in_fixture_m)


def scene_spawn_adr_table(spec: InsertionSpec) -> dict[str, Range1]:
    """The ``SCENE_SPAWN_ADR_GROUP`` parameters of ``spec``'s scene spawn
    (``spawn_adr_table``)."""
    return spawn_adr_table(spec.spawn)


def spawn_adr_table(spawn: SceneSpawnSpec) -> dict[str, Range1]:
    """The ``SCENE_SPAWN_ADR_GROUP`` parameters as ``(initial, final)`` ADR bounds, one
    per ``SCENE_SPAWN_ADR_PARAMS`` entry: the curriculum interpolates each spawn-axis
    bound from the spawn's initial range to its max range. It takes the spawn alone so a
    cfg whose spec is built at task build (its USDs mounted, not in the repository) can
    state its curriculum at import.

    ``ADRValueProviderNode`` evaluates each bound as
    ``initial + (final - initial) * level / num_adr_increments``. The final range is
    reached at ``num_adr_increments``; at level 49 of 50 the interpolation fraction is 0.98."""
    table: dict[str, Range1] = {}
    for body, initial, final in (
        ("peg", spawn.peg_initial_range, spawn.peg_max_range),
        ("board", spawn.board_initial_range, spawn.board_max_range),
    ):
        for axis, (initial_axis, final_axis) in zip(
            ("x", "y"), zip(initial, final, strict=True), strict=True
        ):
            table[f"{body}_{axis}_lo"] = (float(initial_axis[0]), float(final_axis[0]))
            table[f"{body}_{axis}_hi"] = (float(initial_axis[1]), float(final_axis[1]))
    assert tuple(table) == SCENE_SPAWN_ADR_PARAMS
    return table


def spawn_table_at_max(table: dict[str, Range1]) -> dict[str, Range1]:
    """``table``'s spawn bounds held at their max range, every pair ``(final, final)``: the
    curriculum samples the max spawn from the first reset at every level."""
    return {param: (float(final), float(final)) for param, (_, final) in table.items()}


def spawn_envelope(
    nominal_xy: Vec2, initial_range: RangeXY, max_range: RangeXY
) -> tuple[Vec2, Vec2]:
    """The XY box every spawn over the curriculum falls in, as a ``(center_xy,
    widths_xy)`` pair for ``TableWorkspace``: per axis the union of the initial and the
    max offset range about the nominal — centre ``nominal + (lo + hi) / 2``, full width
    ``hi - lo``."""
    centers = []
    widths = []
    for nominal, initial, final in zip(nominal_xy, initial_range, max_range, strict=True):
        lo = min(float(initial[0]), float(final[0]))
        hi = max(float(initial[1]), float(final[1]))
        centers.append(float(nominal) + 0.5 * (lo + hi))
        widths.append(hi - lo)
    return (centers[0], centers[1]), (widths[0], widths[1])


def seat_envelope(spec: InsertionSpec) -> tuple[Vec2, Vec2]:
    """The XY box the seat falls in over the curriculum, as a ``(center_xy, widths_xy)``
    pair: the board's spawn box (``spawn_envelope`` of the fixture's nominal XY over the
    board ranges) shifted by the seat offset ``R(q_f) · seat`` (``goal_offset_in_env_frame``)
    swept over the fixture's scale range — the offset scales with the fixture, so per axis
    the sweep adds ``[min, max](scale_min · d, scale_max · d)``. No yaw term: the fixture's
    orientation is the spec's, never sampled. The table's translation is not included: a
    following board moves with it by up to the task's ``table_max_trans``, which the block
    adds where it checks the seat against the out-of-bounds box."""
    center, widths = spawn_envelope(
        spec.fixture.position_m[:2], spec.spawn.board_initial_range, spec.spawn.board_max_range
    )
    offset = goal_offset_in_env_frame(spec.relation, spec.fixture.quat_xyzw)
    centers = []
    swept_widths = []
    for c, w, d in zip(center, widths, offset[:2], strict=True):
        lo = min(spec.fixture.scale_min * d, spec.fixture.scale_max * d)
        hi = max(spec.fixture.scale_min * d, spec.fixture.scale_max * d)
        centers.append(c + 0.5 * (lo + hi))
        swept_widths.append(w + (hi - lo))
    return (centers[0], centers[1]), (swept_widths[0], swept_widths[1])


def seat_z_range(spec: InsertionSpec) -> tuple[float, float]:
    """The env-frame z range the seat falls in over the curriculum, as ``(lo, hi)``: the
    fixture's nominal height plus the z of the seat offset ``R(q_f) · seat``
    (``goal_offset_in_env_frame``) swept over the fixture's scale range — ``[min, max](scale_min
    · dz, scale_max · dz)``. The board's spawn offsets are XY and the fixture's orientation
    is the spec's, so no other term moves the seat in z; the table's translation is not
    included, as in ``seat_envelope`` (the block adds it where it checks the seat against
    the out-of-bounds floor)."""
    dz = goal_offset_in_env_frame(spec.relation, spec.fixture.quat_xyzw)[2]
    lo = min(spec.fixture.scale_min * dz, spec.fixture.scale_max * dz)
    hi = max(spec.fixture.scale_min * dz, spec.fixture.scale_max * dz)
    return spec.fixture.position_m[2] + lo, spec.fixture.position_m[2] + hi


# ── the FMB kit both robot cells use ──────────────────────────────────────────────

PEG93_BOARD571 = InsertionRelation(
    name="peg93_board571",
    # Seated peg origin in the board frame, in metres.
    object_position_in_fixture_m=(-0.07268, 0.07098, 0.05),
    # Rotate the peg's canonical axis into the board's insertion alignment.
    object_quat_in_fixture_xyzw=(1.0, 0.0, 0.0, 0.0),
    # The goal path descends along the board's -z axis onto the seat.
    insertion_axis_local=(0.0, 0.0, -1.0),
)
"""The FMB peg 93 in board 571: one relation for both robot cells."""

PEG93_USD = tree_reference(FMB_OBJECTS_TREE, "USD/peg93.usd")
BOARD571_USD = tree_reference(FMB_OBJECTS_TREE, "USD/board571.usd")

PEG93_PHYSICS = ObjectPhysicsSpec(
    contact_offset=0.001,
    linear_damping=0.1,
    angular_damping=0.1,
    solver_position_iterations=32,
    solver_velocity_iterations=1,
    stabilization_threshold=0.001,
    max_depenetration_velocity=5.0,
    max_linear_velocity=100.0,
    max_angular_velocity=100.0,
)
"""Peg 93's physics authoring, shared by every task that spawns that peg."""

# Newton collides peg93 as its committed convex decomposition: one convex hull of the authored
# (concave) mesh does not enter the board's slot, which the peg does on PhysX.
PEG93_CONVEX_PARTS = CommittedConvexParts(
    tree_reference(FMB_OBJECTS_TREE, "colliders/peg93_convex_parts/manifest.json")
)
"""Peg 93's Newton collider in the FMB insertion tasks."""

FMB_SPAWN_INITIAL_RANGE: RangeXY = ((-0.025, 0.025), (-0.025, 0.025))  # XY offset bounds, metres
FMB_PEG_HALF_EXTENTS: Vec3 = (0.05, 0.03, 0.20)  # reward/goal keypoint box, metres
# Tight box used only by the auxiliary keypoint observation, in metres.
FMB_PEG_TIGHT_AUX_HALF_EXTENTS: Vec3 = (0.0264, 0.0099, 0.0750)
FMB_PEG_FOOTPRINT_XY: Vec2 = (0.10, 0.06)  # spawn overlap footprint, metres
FMB_BOARD_FOOTPRINT_XY: Vec2 = (0.18, 0.18)  # spawn overlap footprint, metres

FMB_REWARD = InsertionRewardSpec(
    object_to_goal_weight=5.0,
    lift_sharpness=8.5,
    hand_to_object_weight=1.0,
    hand_to_object_sharpness=10.0,
)


def fmb_goal(*, anneal_goal_path: bool, truncate_on_success: bool) -> InsertionGoalSpec:
    return InsertionGoalSpec(
        above_height=0.2,
        initial_goal_height=0.5,
        midpoint_increment=24,
        max_increment=49,
        tolerance_initial=0.030,
        tolerance_final=0.020,
        anneal_goal_path=anneal_goal_path,
        success_timeout=2.0,
        truncate_on_success=truncate_on_success,
    )
