"""Reposing spec types, validation and values shared by both robot cells.

Task instances live beside their cfgs in spec.py and curricula.py. Object kind
and hand action mode are structural facts read by the builder; cfgs do not
restate them as launch knobs. A student's TeacherRecord declares its network's
input layout and action convention, checked when the student builds.

Specs validate their values at construction. The family checks wiring and
profile-dependent constraints at build time. Non-gravity curricula omit the
gravity group because an unread ADR entry is an error. Gravity variants derive
their range from GRAVITY_ANNEAL.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, replace

from dextrah.physics.backend import PhysicsBackend
from dextrah.program.obs_layout import ObsLayout

from .insertion import (
    ObjectPhysicsSpec,
    QuatXYZW,
    Range1,
    Vec3,
    _check_bool,
    _check_number,
    _check_part,
    _check_positive_vector,
    _check_scale_range,
    _check_unit_quat,
    _check_usd,
    _finite_tuple,
    _where,
)

HAND_ACTION_MODES = ("relative", "absolute_hand")
OBJECT_KINDS = ("primitive", "fmb_peg")
GOAL_KINDS = ("sampled", "fixed")
ERROR_MEASURES = ("keypoint", "center")

# Diagnostic sphere set in the primitive source's primitive_shapes format.
SPHERES_ONLY_SHAPES = (
    ("sphere", {"radius": 0.05}),
    ("sphere", {"radius": 0.025}),
)

# The ReposingObjectSpec fields only the FMB peg takes.
_PEG_FIELDS = (
    "fmb_peg_usd_path",
    "peg_base_quat_xyzw",
    "peg_physics",
    "aux_keypoint_half_extents_m",
)


# ── validation ────────────────────────────────────────────────────────────────────


def _check_choice(owner: object, field: str, choices: tuple[str, ...]) -> None:
    value = getattr(owner, field)
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{_where(owner, field)} must be one of {choices}; got {value!r}")


def _check_real(owner: object, field: str) -> None:
    _check_number(owner, field, minimum=-math.inf, strict=False)


def _real_tuple(owner: object, field: str, value: object, length: int) -> tuple[float, ...]:
    """``_finite_tuple`` with every entry a number by type, as ``_check_number`` holds a
    scalar: a bool or a numeric string is refused, never coerced."""
    floats = _finite_tuple(owner, field, value, length)
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value):
        raise TypeError(f"{_where(owner, field)} must be a tuple of numbers; got {value!r}")
    return floats


def _check_range(owner: object, field: str) -> None:
    lo, hi = _real_tuple(owner, field, getattr(owner, field), 2)
    if lo > hi:
        raise ValueError(f"{_where(owner, field)} has lo > hi; got {getattr(owner, field)!r}")


def _check_none(owner: object, field: str, reason: str) -> None:
    value = getattr(owner, field)
    if value is not None:
        raise ValueError(f"{_where(owner, field)} must be None {reason}; got {value!r}")


def _check_name(owner: object, field: str) -> None:
    value = getattr(owner, field)
    if not isinstance(value, str) or not value:
        raise TypeError(f"{_where(owner, field)} must be a non-empty string; got {value!r}")


def _check_optional_part(owner: object, field: str, kind: type) -> None:
    if getattr(owner, field) is not None:
        _check_part(owner, field, kind)


def _check_hand_mode(owner: object, field: str) -> None:
    if getattr(owner, field) is None:
        raise ValueError(
            f"{_where(owner, field)} is required: 'relative' or 'absolute_hand' — there is no default"
        )
    _check_choice(owner, field, HAND_ACTION_MODES)


# ── the specs ─────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ReposingObjectSpec:
    """The manipulated object: the primitive shape set through the primitive source
    (``spheres_only`` narrows it to ``SPHERES_ONLY_SHAPES``) or the FMB peg through the
    mesh source, from ``fmb_peg_usd_path``. The peg
    spawns in its canonical orientation ``peg_base_quat_xyzw`` (the spawn's orientation
    noise composed on top) with the PhysX authoring ``peg_physics``, both required;
    ``aux_keypoint_half_extents_m`` is the box of a student's peg aux keypoints (None: no
    such label). A primitive takes none of the four peg fields."""

    kind: str
    spheres_only: bool
    fmb_peg_usd_path: str | None
    peg_base_quat_xyzw: QuatXYZW | None = None
    peg_physics: ObjectPhysicsSpec | None = None
    aux_keypoint_half_extents_m: Vec3 | None = None

    def __post_init__(self) -> None:
        _check_choice(self, "kind", OBJECT_KINDS)
        _check_bool(self, "spheres_only")
        if self.kind == "primitive":
            for field in _PEG_FIELDS:
                _check_none(self, field, "for a primitive object")
        else:
            if self.spheres_only:
                raise ValueError(
                    f"{_where(self, 'spheres_only')} selects primitive shapes; the FMB peg has none"
                )
            _check_usd(self, "fmb_peg_usd_path")
            for field in ("peg_base_quat_xyzw", "peg_physics"):
                if getattr(self, field) is None:
                    raise ValueError(
                        f"{_where(self, field)} is required for the FMB peg; "
                        "state its canonical orientation and physics explicitly"
                    )
            _check_unit_quat(self, "peg_base_quat_xyzw")
            _check_part(self, "peg_physics", ObjectPhysicsSpec)
            if self.aux_keypoint_half_extents_m is not None:
                _check_positive_vector(self, "aux_keypoint_half_extents_m", 3)


@dataclass(frozen=True)
class ReposingSpawnSpec:
    """Table-relative spawn centre, drop height and per-env scale range.

    The env cfg states ``spawn_objects_per_env`` explicitly. PhysX needs per-env
    spawning for heterogeneous scales; Newton authors one scaled prototype per world
    before cloning. Table jitter belongs to the env cfg's ``table`` record.
    """

    x_center_m: float
    y_center_m: float
    height_above_table_m: float
    scale_min: float
    scale_max: float

    def __post_init__(self) -> None:
        _check_real(self, "x_center_m")
        _check_real(self, "y_center_m")
        _check_number(self, "height_above_table_m", minimum=0.0, strict=True)
        _check_scale_range(self, "scale_min", "scale_max")

    def validate_spawn_mode(self, per_env: bool, backend: PhysicsBackend) -> None:
        """Validate the stated mode without deriving a value from the backend."""
        if not isinstance(per_env, bool):
            raise ValueError(f"spawn_objects_per_env must be an explicit bool; got {per_env!r}")
        if backend is PhysicsBackend.PHYSX and not per_env and self.scale_min != self.scale_max:
            raise ValueError(
                "spawn_objects_per_env must be True on PhysX for a heterogeneous "
                f"scale range ({self.scale_min}, {self.scale_max}); the shared-prototype "
                "spawn bakes one scale"
            )


@dataclass(frozen=True)
class ReposingStartSpec:
    """The robot's start: a per-joint randomized band (``joint_pos_lower`` /
    ``joint_pos_upper``, profile joint order) or, with ``randomize_joint_pos`` False, the
    profile home and no band. The band's length against the profile is the family's
    check (it holds the profile)."""

    randomize_joint_pos: bool
    joint_pos_lower: tuple[float, ...] | None
    joint_pos_upper: tuple[float, ...] | None

    def __post_init__(self) -> None:
        _check_bool(self, "randomize_joint_pos")
        if not self.randomize_joint_pos:
            _check_none(self, "joint_pos_lower", "without randomize_joint_pos (the profile home)")
            _check_none(self, "joint_pos_upper", "without randomize_joint_pos (the profile home)")
            return
        lower, upper = self.joint_pos_lower, self.joint_pos_upper
        if lower is None or upper is None:
            raise ValueError(
                f"{_where(self, 'joint_pos_lower')} and joint_pos_upper are required with randomize_joint_pos"
            )
        if isinstance(lower, (str, bytes)) or not hasattr(lower, "__len__") or len(lower) == 0:
            raise ValueError(
                f"{_where(self, 'joint_pos_lower')} must be a non-empty tuple; got {lower!r}"
            )
        lo = _real_tuple(self, "joint_pos_lower", lower, len(lower))
        hi = _real_tuple(self, "joint_pos_upper", upper, len(lower))
        bad = [i for i, (a, b) in enumerate(zip(lo, hi, strict=True)) if a > b]
        if bad:
            raise ValueError(
                f"{_where(self, 'joint_pos_lower')} exceeds joint_pos_upper at joints {bad}"
            )


@dataclass(frozen=True)
class ReposingGoalSpec:
    """The object goal. ``sampled``: a position drawn in the spawn footprint pulled in by
    ``inset_m`` (the box is ``dextrah.nodes.reposing.goal_box`` over the curriculum's spawn
    widths, at the family's call site) within ``z_range_m``. ``fixed``: the one position
    ``fixed_position_m``. The orientation is drawn per axis from the roll / pitch / yaw
    ranges (``(v, v)`` pins an axis; a fixed goal pins all three). ``resample_threshold_m``
    redraws the goal once the object is that close (0 holds it); a fixed goal cannot
    resample — the redraw is the same pose."""

    kind: str
    inset_m: float | None
    z_range_m: Range1 | None
    fixed_position_m: Vec3 | None
    roll_range_rad: Range1
    pitch_range_rad: Range1
    yaw_range_rad: Range1
    resample_threshold_m: float

    def __post_init__(self) -> None:
        _check_choice(self, "kind", GOAL_KINDS)
        for field in ("roll_range_rad", "pitch_range_rad", "yaw_range_rad"):
            _check_range(self, field)
        _check_number(self, "resample_threshold_m", minimum=0.0, strict=False)
        if self.kind == "sampled":
            _check_number(self, "inset_m", minimum=0.0, strict=False)
            _check_range(self, "z_range_m")
            _check_none(self, "fixed_position_m", "for a sampled goal")
            return
        _check_none(self, "inset_m", "for a fixed goal")
        _check_none(self, "z_range_m", "for a fixed goal")
        _real_tuple(self, "fixed_position_m", self.fixed_position_m, 3)
        for field in ("roll_range_rad", "pitch_range_rad", "yaw_range_rad"):
            lo, hi = getattr(self, field)
            if lo != hi:
                raise ValueError(
                    f"{_where(self, field)} must pin one value (v, v) for a fixed goal; got {(lo, hi)!r}"
                )
        if self.resample_threshold_m != 0.0:
            raise ValueError(
                f"{_where(self, 'resample_threshold_m')}={self.resample_threshold_m}: a fixed "
                "goal cannot resample — the redraw is the same pose; state 0.0"
            )


@dataclass(frozen=True)
class ReposingErrorSpec:
    """The object-to-goal error the reward and success read: ``keypoint`` — the mean
    distance of the object's eight cube keypoints (half extent ``keypoint_half_extent_m``,
    the same box for every shape) to their goal-pose images, pose-aware; ``center`` — the
    centre distance, position only."""

    measure: str
    keypoint_half_extent_m: float | None

    def __post_init__(self) -> None:
        if self.measure not in ERROR_MEASURES:
            raise ValueError(
                f"{_where(self, 'measure')} must be 'keypoint' or 'center'; got {self.measure!r}"
            )
        if self.measure == "keypoint":
            _check_number(self, "keypoint_half_extent_m", minimum=0.0, strict=True)
        else:
            _check_none(self, "keypoint_half_extent_m", "for the center error")


@dataclass(frozen=True)
class ReposingActionSpec:
    """The cspace action mapping: the arm is always relative (``max_delta_rad`` per step
    off the fabric's own q); the hand is ``relative`` the same way or ``absolute_hand`` — the
    raw action lerped into the hand's joint limits. Both choices are explicit."""

    hand_action_mode: str
    max_delta_rad: float

    def __post_init__(self) -> None:
        _check_hand_mode(self, "hand_action_mode")
        _check_number(self, "max_delta_rad", minimum=0.0, strict=True)

    @property
    def hand_absolute(self) -> bool:
        """The ``ActionFabric(hand_absolute=…)`` argument."""
        return self.hand_action_mode == "absolute_hand"


@dataclass(frozen=True)
class ContactGateSpec:
    """The contact-gated reward (``ContactGatedReposingRewardNode``): the gate is on when
    the ``thumb`` and at least one of ``other_fingers`` press the object harder than
    ``threshold_n``; it scales the object-to-goal term and pays ``good_contact_weight``."""

    threshold_n: float
    good_contact_weight: float
    thumb: str
    other_fingers: tuple[str, ...]

    def __post_init__(self) -> None:
        _check_number(self, "threshold_n", minimum=0.0, strict=False)
        _check_number(self, "good_contact_weight", minimum=0.0, strict=False)
        _check_name(self, "thumb")
        others = self.other_fingers
        if (
            not isinstance(others, tuple)
            or not others
            or not all(isinstance(f, str) and f for f in others)
            or len(set(others)) != len(others)
            or self.thumb in others
        ):
            raise ValueError(
                f"{_where(self, 'other_fingers')} must be a non-empty tuple of distinct finger "
                f"names without the thumb; got {others!r}"
            )


@dataclass(frozen=True)
class GravityAnnealSpec:
    """Gravity annealed over the curriculum (``GravityAnnealNode``): the z component's
    ADR range ``(start, end)``."""

    z_component: Range1

    def __post_init__(self) -> None:
        _real_tuple(self, "z_component", self.z_component, 2)


@dataclass(frozen=True)
class FingertipForcePenaltySpec:
    """Optional fingertip-force penalty with a positive effective scale.

    The scale ramps from zero at adr_start to scale at adr_end. Forces below
    threshold newtons are free; max caps the penalty, or None leaves it uncapped."""

    scale: float
    threshold: float
    adr_start: float
    adr_end: float
    max: float | None

    def __post_init__(self) -> None:
        _check_number(self, "scale", minimum=0.0, strict=True)
        _check_number(self, "threshold", minimum=0.0, strict=False)
        _check_number(self, "adr_start", minimum=0.0, strict=False)
        _check_number(self, "adr_end", minimum=0.0, strict=False)
        if self.adr_end <= self.adr_start:
            raise ValueError(
                f"{_where(self, 'adr_end')}={self.adr_end} must exceed adr_start="
                f"{self.adr_start}; the effective scale ramps up between them"
            )
        if self.max is not None:
            _check_number(self, "max", minimum=0.0, strict=True)


@dataclass(frozen=True)
class TeacherRecord:
    """A reposing teacher a student imitates: the policy observation layout its network reads
    (the robot's reposing teacher input, ``cspace_reposing/obs_layouts.py``) and the
    hand action mode it acts in."""

    policy_layout: ObsLayout
    hand_action_mode: str

    def __post_init__(self) -> None:
        _check_part(self, "policy_layout", ObsLayout)
        _check_hand_mode(self, "hand_action_mode")


@dataclass(frozen=True)
class ReposingSpec:
    """One reposing task's data for one robot cell. ``contact_sensing``: the robot's
    contact sensors against the object (the force observations and the blocks that read
    forces). The optional blocks are None when off: ``contact_gate``, ``gravity_anneal``,
    ``fingertip_force_penalty``."""

    name: str
    object: ReposingObjectSpec
    spawn: ReposingSpawnSpec
    start: ReposingStartSpec
    goal: ReposingGoalSpec
    error: ReposingErrorSpec
    action: ReposingActionSpec
    contact_sensing: bool
    contact_gate: ContactGateSpec | None
    gravity_anneal: GravityAnnealSpec | None
    fingertip_force_penalty: FingertipForcePenaltySpec | None

    def __post_init__(self) -> None:
        _check_name(self, "name")
        _check_part(self, "object", ReposingObjectSpec)
        _check_part(self, "spawn", ReposingSpawnSpec)
        _check_part(self, "start", ReposingStartSpec)
        _check_part(self, "goal", ReposingGoalSpec)
        _check_part(self, "error", ReposingErrorSpec)
        _check_part(self, "action", ReposingActionSpec)
        _check_bool(self, "contact_sensing")
        _check_optional_part(self, "contact_gate", ContactGateSpec)
        _check_optional_part(self, "gravity_anneal", GravityAnnealSpec)
        _check_optional_part(self, "fingertip_force_penalty", FingertipForcePenaltySpec)
        for field in ("fingertip_force_penalty", "contact_gate"):
            if getattr(self, field) is not None and not self.contact_sensing:
                raise ValueError(
                    f"{_where(self, field)} requires contact_sensing; it reads the contact forces"
                )


# ── values both cells share ─────────────────────────────────────────────────────

# Goal Euler-angle sampling ranges in radians, shared by both robots.
GOAL_ROLL_RANGE: Range1 = (-3.14159, 3.14159)
GOAL_PITCH_RANGE: Range1 = (-3.14159, 3.14159)
GOAL_YAW_RANGE: Range1 = (0.0, 0.0)

KEYPOINT_ERROR = ReposingErrorSpec(
    measure="keypoint",
    keypoint_half_extent_m=0.15,
)
CENTER_ERROR = ReposingErrorSpec(
    measure="center",
    keypoint_half_extent_m=None,
)

SAMPLED_GOAL = ReposingGoalSpec(
    kind="sampled",
    inset_m=0.05,
    z_range_m=(0.30, 0.95),
    fixed_position_m=None,
    roll_range_rad=GOAL_ROLL_RANGE,
    pitch_range_rad=GOAL_PITCH_RANGE,
    yaw_range_rad=GOAL_YAW_RANGE,
    resample_threshold_m=0.0,
)

RELATIVE_ACTIONS = ReposingActionSpec(
    hand_action_mode="relative",
    max_delta_rad=0.1,
)

GRAVITY_ANNEAL = GravityAnnealSpec(
    z_component=(0.0, -9.81),
)
"""Gravity Z range in m/s² shared by both robots."""


# ── family curriculum parts ─────────────────────────────────────────────────────

AdrTable = dict[str, dict[str, tuple[float, float]]]


def with_gravity(table: AdrTable) -> AdrTable:
    """Copy the table and add the gravity range from GRAVITY_ANNEAL."""
    return {**copy.deepcopy(table), "gravity": {"z_component": GRAVITY_ANNEAL.z_component}}


def at_full_arm_speed(table: AdrTable) -> AdrTable:
    """Copy the table with full arm speed at every ADR level."""
    adr = copy.deepcopy(table)
    adr["fabric_params"]["arm_speed_scale"] = (1.0, 1.0)
    return adr


# ── static reward weights ─────────────────────────────────────────────────────

# Shared static weights and kernel sharpness for reposing reward terms.
REPOSING_STATIC = {
    "reward_weights": {
        "object_to_goal_weight": 5.0,
        "lift_sharpness": 8.5,
        "hand_to_object_weight": 1.0,
        "hand_to_object_sharpness": 5.0,
    },
}

# Robot physics ranges shared by both cells; tasks supply their object physics ranges.
ROBOT_PHYSICS_ADR = {
    "robot_physics_material": {
        "static_friction_range": (0.5, 1.2),
        "dynamic_friction_range": (0.3, 1.0),
        "restitution_range": (0.8, 1.0),
    },
    "robot_joint_stiffness_and_damping": {
        "stiffness_distribution_params": (0.5, 2.0),
        "damping_distribution_params": (0.5, 2.0),
    },
    "robot_joint_friction": {"friction_distribution_params": (0.0, 5.0)},
    "robot_joint_armature": {"armature_distribution_params": (0.01, 1.0)},
}


def reposing_variant(spec: ReposingSpec, suffix: str, **blocks: object) -> ReposingSpec:
    """``spec`` renamed ``<name>_<suffix>`` with ``blocks`` replaced: one registered variant."""
    return replace(spec, name=f"{spec.name}_{suffix}", **blocks)
