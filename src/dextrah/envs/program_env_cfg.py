"""``ProgramEnvCfg``: the protocol every env-program task cfg is written on.

A program cfg is a ``DirectRLEnvCfg`` (Isaac Lab reads ``sim``, ``scene``,
``decimation``, ``episode_length_s`` and the space placeholders) that also
carries the flat ADR curriculum (``CurriculumCfg``, including the two max-ADR
pin flags the deploy-sim plant and a dex-rl recipe override assign), the robot
identity (``profile_cfg``, ``robot_cfg``) and ``PROGRAM``, the registry name of
the program builder the task builds. A write to a name the cfg does not
declare raises: a host's assignment must land on a field some reader reads.
Three declarations the runtime needs must stay out of the run's ``to_dict()``
record: ``physics_dr()`` (the scene-physics randomizer terms, as data),
``structural_fields()`` (the names an ``env.*`` override may not change) and
``program_inputs()`` (the builder's arguments besides the env: the cell, the
observation layout, the task spec). They are methods because Isaac Lab's
``configclass`` copies every non-callable class member onto the instance and
into ``to_dict()``, and evaluates properties while constructing.
``obs_layouts()`` is one more: every task returns its one table, and
``observation_contract`` records the built program's structural observation
contract from it, which a checkpoint sidecar carries and every host compares
before weights load; the table's layout names are display labels.

The free functions are the lifecycle a host runs, in order, once its
overrides have landed: ``resolve_adr_start`` with the teacher's level (the
distillation bridge: the checkpoint pin, advancement off),
``validate_program_cfg`` (runs the task's ``derive_task_cfg``, settles the
flag pin — the start is at max while ``start_at_max_adr`` is set — then every problem at once; the cfg it leaves behind is the run's
record), ``freeze`` (the cfg's own attributes refuse writes after the record
is taken; the nested Isaac Lab cfgs and the curriculum tables are not
guarded — the host records immediately before it freezes and writes nothing
after) and, inside ``build_program``, ``assemble_runtime_cfg`` (the Isaac Lab
event terms and the ADR dict, built after the cfg was dumped so OmegaConf
never sees them; it re-runs the flag pin, a no-op after validation, so a
deploy host that never validates still gets the pin at build). The flag pin
is the one value a host that dumps without validating records before it
takes effect (the build pins the start).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import MISSING, FrozenInstanceError, dataclass, replace
from typing import TYPE_CHECKING, Any

from dextrah.adr.events import (
    CURRENT_RANGE_MATERIAL,
    is_isaac_material_randomizer,
    material_range_problems,
    samples_material_ranges,
)
from dextrah.adr.ranges import is_adr_range, is_finite_real
from dextrah.compat.isaaclab_cfg import (
    ArticulationCfg,
    DirectRLEnvCfg,
    EventTermCfg,
    NewtonCfg,
    PhysxCfg,
    PresetCfg,
    SceneEntityCfg,
    configclass,
)
from dextrah.envs.observation_basis import observation_coordinate
from dextrah.nodes.camera_rig import CameraStreamCfg
from dextrah.physics.backend import PhysicsBackend, physics_backend
from dextrah.program.contract import NOISE_MODES
from dextrah.program.obs_layout import check_observation_annealing
from dextrah.program.registry import get_program_builder
from dextrah.robots.base import RobotProfileCfg, create_action_layout

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from dex_tensors.engine import (
        IdempotentStatefulNode,
        Node,
        Program,
        ProgressiveStatefulNode,
    )
    from torch import Tensor

    from dextrah.envs.dex_program_env import DexProgramEnv
    from dextrah.envs.renderer_cfg import DextrahRendererCfg
    from dextrah.program.obs_layout import ObservationRecord, RoleObs
    from dextrah.robots.base import RobotProfile

    # a node class of any engine kind
    NodeClass = type[Node | IdempotentStatefulNode | ProgressiveStatefulNode]

# An ADR-interpolated pair: (value at ADR level 0, value at max ADR). Start
# and end, not lower and upper — reward weights anneal downwards.
AdrRange = tuple[float, float]

# Fields an ``env.*`` override may not replace on any program cfg: they decide
# what robot the trained artifact is built for and the program it builds. The
# two robot fields are cfgs, so their own fields (actuator gains, the active
# arms, the base pose) stay launch knobs; ``PROGRAM`` and
# a data member a task adds through ``ProgramEnvCfg.structural_fields`` (a dict
# or list) are refused at any depth.
STRUCTURAL_FIELDS = frozenset({"profile_cfg", "robot_cfg", "PROGRAM"})

# The scene entities a PhysicsDRCfg term may randomize; ``assemble_runtime_cfg``
# refuses any other and puts the robot's terms in ``events`` before the object's.
ROBOT_ASSET = "robot"
OBJECT_ASSET = "object"

# The object terms every program randomizes on the curriculum: a task leaving
# one out of ``physics_adr_ranges`` would run it at its initial range all run.
OBJECT_ADR_TERMS = ("object_physics_material", "object_scale_mass")

# What ``assemble_runtime_cfg`` writes (the first two: derived from the frozen
# fields) and the deploy hosts' two writes (``deploy_build``,
# ``table_pose_override``, undeclared on the cfg), so a frozen cfg still
# accepts them.
RUNTIME_FIELDS = frozenset(
    {
        "events",
        "adr_cfg_dict",
        "deploy_build",
        "table_pose_override",
    }
)

# What the env stack assigns while it builds (DirectRLEnv.__init__ seeds and
# configures the gym spaces; DexProgramEnv sets the action and observation
# spaces from the program). A frozen cfg accepts these too.
ENV_CONSTRUCTION_WRITES = frozenset(
    {"seed", "num_rerenders_on_reset", "action_space", "observation_space", "state_space"}
)
FROZEN_WRITABLE = RUNTIME_FIELDS | ENV_CONSTRUCTION_WRITES

# The freeze flag lives in an instance's __dict__ under a dunder name: both
# ``to_dict()`` and configclass skip "__"-prefixed members, so the record never
# carries it.
_FROZEN_FLAG = "__frozen__"

# Retired physics fields: a write names the selector that replaced them in the
# ``sim.physics`` preset (DextrahPhysicsCfg).
RETIRED_PHYSICS_FIELDS = frozenset({"physics_backend", "newton_profile"})
# NewtonCfg carries manager import paths so the robot can reconstruct the cfg without
# importing Isaac Lab. Program runs replace the stock manager with its graph-safe variant.
NEWTON_MANAGER = "isaaclab_newton.physics.newton_manager:NewtonManager"
GRAPH_SAFE_MANAGER = "dextrah.newton.capture:NewtonGraphSafeMJWarpManager"


@configclass
class CurriculumCfg:
    """The ADR curriculum, one flat field per fact the ADR nodes read.

    Inherited by ``ProgramEnvCfg`` so the fields sit at the top level of the
    cfg — the program stack reads them by these names.
    """

    enable_adr: bool = True
    # Gates automatic advancement while ADR-driven interpolation still runs at
    # the current starting_adr_increments level.
    enable_adr_advancement: bool = True
    # ADR level at which all declared ranges reach their final endpoints.
    num_adr_increments: int = MISSING
    # Initial ADR level before teacher pinning or restored run state.
    starting_adr_increments: int = 0
    success_for_adr: float = MISSING
    # Env steps the ADR stepper waits between curriculum advances. Every task
    # states it; a run that changes the episode timing states its own too,
    # since nothing re-derives it from the timing.
    min_steps_for_dr_change: int = MISSING
    # Minimum env steps between episode-reset physics randomizations. Curriculum
    # transitions refresh all envs independently of this scheduling choice.
    physics_reset_dwell: int = MISSING
    truncate_episodes_on_success: bool = False
    # The max-ADR pin, read by resolve_adr_start (the curriculum starts at
    # num_adr_increments while it is set). A teacher's recipe may set it. A
    # distillation student trains at its teacher's checkpoint level and never
    # advances, because it purely imitates the teacher; a run that sets the
    # flag on one is refused (src/dextrah/training/teacher_adr.py). Deploy
    # replay sets it for a student run.
    start_at_max_adr: bool = False
    # Max ranges for scene physics randomization, keyed by physics_dr term name
    # and then by that term's param; interpolated as ADR advances.
    physics_adr_ranges: dict[str, dict[str, AdrRange]] = MISSING
    # Where those ranges start, keyed alike; assemble_runtime_cfg starts the
    # event terms there. A task states every ADR-range param of its
    # physics_dr terms (physics_dr_initial_ranges of its terms constant), so
    # the pristine record carries every key a recipe may override, including
    # the initial ranges widened by the RS superset recipe.
    physics_adr_initial_ranges: dict[str, dict[str, AdrRange]] = MISSING
    # Scalar curriculum (noise, reward weights, fabric params, spawn ranges).
    adr_custom_cfg_dict: dict[str, dict[str, AdrRange]] = MISSING
    # Group -> parameter -> fixed scalar, exported by StaticParameterNode.
    static_params_dict: dict[str, dict[str, float]] = MISSING


# ── Builder knob records ──
# A task's builder reads its knobs as ``cfg.<record>.<field>`` and a recipe sets them by the
# same path (``env.table.max_trans``): one key, one field. A family states every value
# (``table = TableCfg(max_trans=0.05, max_z_rotation=...)``), and a record subclass adds the
# fields one family reads, so a key naming no field of its record fails loud. A cfg class also
# carries the records of the class it subclasses, read or not: a teacher id carries the
# ``visual_dr`` its family base declares for the student builders, which alone read it. A key
# on such an unread record is accepted and reaches no node.


class KnobRecord:
    """The base of every builder knob record. A write to a name the record does not declare
    raises, as on the cfg itself, and ``freeze`` freezes a cfg's records with the cfg, so
    ``cfg.table.max_trans = x`` after the record is taken raises as a top-level write does."""

    def __setattr__(self, name: str, value: Any) -> None:
        # The dunder names are the freeze flag and the dataclass machinery's own.
        if not name.startswith("__") and name not in type(self).__dataclass_fields__:
            raise AttributeError(
                f"{type(self).__name__} declares no field {name!r}: every reader would "
                f"silently miss the write (fields: "
                f"{', '.join(sorted(type(self).__dataclass_fields__))})"
            )
        if self.__dict__.get(_FROZEN_FLAG, False):
            raise FrozenInstanceError(
                f"{type(self).__name__} is frozen: cannot set {name!r} after freeze() — the run's record was taken"
            )
        object.__setattr__(self, name, value)


@configclass
class TableCfg(KnobRecord):
    """The table's pose jitter (``TableSourceNodeCfg``): drawn once per env at setup and held
    across resets."""

    max_trans: float = MISSING  # metres, along each of x, y and z
    max_z_rotation: float = MISSING  # radians about z


@configclass
class JointResetCfg(KnobRecord):
    """The per-episode joint-pose reset band, profile joint order
    (``ArticulationSourceNodeCfg``). None (both bounds) resets the robot to its home pose
    plus the ``robot_spawn`` ADR noise."""

    lower: list[float] | tuple[float, ...] | None = MISSING  # radians
    upper: list[float] | tuple[float, ...] | None = MISSING  # radians


@configclass
class ObjectSpawnCfg(KnobRecord):
    """How the object source spawns its prims."""

    # True: one prim per env (per-env scale baked at spawn); False: the ClonePlan shared
    # prototype, enough for a homogeneous scale.
    spawn_per_env: bool = MISSING


@configclass
class ObjectSetCfg(ObjectSpawnCfg):
    """A lift task's objects: one primitive, or the ``dir`` mesh library."""

    dir: str = MISSING  # the mesh library under the assets root
    use_mesh: bool = MISSING  # True: the ``dir`` library (MeshObjectSourceNode)
    # The per-env geometry scale's bounds.
    scale_min: float = MISSING
    scale_max: float = MISSING


@configclass
class SpawnCenterCfg(KnobRecord):
    """Where a lift task spawns its object: the centre of the spawn box the ``object_spawn``
    ADR widths open around, per arm."""

    x_center: float = MISSING  # metres, env frame
    y_center: float = MISSING  # metres, env frame
    left_right_offset: float = MISSING  # each arm's y offset from y_center
    height_above_table: float = MISSING  # metres above the live table top


@configclass
class GoalCfg(KnobRecord):
    """The success region around the goal (``InSuccessRegionNodeCfg``)."""

    tolerance: float = (
        MISSING  # metres, on the task's goal error (centre or mean keypoint distance)
    )


@configclass
class FixedGoalCfg(GoalCfg):
    """A fixed goal point and its success region."""

    position: tuple[float, float, float] = MISSING  # env frame


@configclass
class GoalPathCfg(KnobRecord):
    """The insertion goal's lift-to-insert path (``InsertionGoalNodeCfg.anneal_goal_path``;
    a held increment through ``HeldPathFractionNodeCfg``)."""

    anneal: bool = MISSING  # False: the goal is the seat at every ADR level
    # A held goal-path increment; tolerance still follows the live ADR level. None: the path
    # follows the ADR level.
    step_override: int | None = MISSING


@configclass
class SceneSpawnCfg(KnobRecord):
    """The insertion scene's spawn randomization."""

    # True holds the scene-spawn ADR ranges at their max from the first reset.
    full_from_start: bool = MISSING


@configclass
class WrenchCfg(KnobRecord):
    """When the object disturbance wrench fires (``WrenchNodeCfg``)."""

    dist_threshold: float = MISSING  # metres from the object
    trigger_every: int = MISSING  # env steps


@configclass
class VisualDRCfg(KnobRecord):
    """The student's visual domain randomization (``VisualRandomizationNodeCfg``)."""

    # Resample fixture materials; requires a fixture wired into the visual DR node.
    randomize_board_materials: bool = MISSING
    # Accept Newton's reduced randomization set (texture and tint only): Newton Warp does not
    # represent the full RTX lighting and PBR material distribution. False when an experiment
    # needs full RTX parity.
    allow_partial_newton: bool = MISSING
    # True samples the whole texture pool from ADR level 0; False grows it with the ADR level.
    texture_curriculum_full_from_start: bool = MISSING


@configclass
class SphereLightVisualDRCfg(VisualDRCfg):
    """The visual domain randomization plus each env's sphere light."""

    randomize_sphere_light: bool = MISSING


@configclass
class TactileCfg(KnobRecord):
    """The Sharpa TacMap rig (``SharpaTactileSourceNodeCfg``)."""

    resolution_step: int = MISSING  # map stride over the sensor's 240x240
    # the block's age when the policy reads it (``dextrah.nodes.delay``): whole control steps (lo, hi)
    # and a sub-step fraction (lo, hi) in [0, 1), each drawn per env at reset
    delay_steps: tuple[int, int] = MISSING
    delay_fraction: tuple[float, float] = MISSING
    # per finger, drawn per env at reset: the (lo, hi) probability its map is one frame older
    # than the block's each step (fingers update at their own rates)
    finger_delay_fraction: tuple[float, float] = MISSING


@configclass
class FingerCurlGateCfg(KnobRecord):
    """The finger-curl regularizer's hand-object proximity gate."""

    # The penalty applies only while the hand is farther than this from the object; None
    # keeps it always on.
    min_dist: float | None = MISSING


@dataclass(frozen=True)
class PhysicsDRCfg:
    """One scene-physics randomization term, declared as data.

    ``assemble_runtime_cfg`` builds the reset-mode Isaac Lab event term from
    it. ``params`` are the term's initial parameters; the ADR stepper writes
    the ``physics_adr_ranges`` interpolation into them as the curriculum
    advances, so only a param declared as a range may carry one (the
    validator refuses a curriculum on ``num_buckets``, ``operation`` or
    ``distribution``). A ``randomize_rigid_body_material`` term samples its
    material buckets once, at construction, and never reads the widened
    ranges, so ``assemble_runtime_cfg`` runs every such term on
    ``CurrentRangeRigidBodyMaterial`` (``adr/material_event.py``), which re-samples
    them whenever the ADR stepper moves the ranges. ``func`` is the term's callable, or its
    ``"<module>:<name>"`` import path where the callable's module imports Isaac Lab.
    """

    func: str | Callable[..., None]
    # Scene entity name passed to the randomizer's SceneEntityCfg.
    asset: str
    params: dict[str, AdrRange | int | str]
    # Body-name selector passed to SceneEntityCfg, or None for its default selection.
    body_names: str | None = None
    # Joint-name selector passed to SceneEntityCfg, or None for its default selection.
    joint_names: str | None = None


def physics_dr_initial_ranges(terms: dict[str, PhysicsDRCfg]) -> dict[str, dict[str, AdrRange]]:
    """The initial ranges ``terms`` declare: each term's ADR-range params, by
    term and then param — what a task states as its ``physics_adr_initial_ranges``
    launch knob, so the knob holds no copy of the terms' values."""
    return {
        name: {param: value for param, value in term.params.items() if is_adr_range(value)}
        for name, term in terms.items()
    }


def with_initial_ranges(
    terms: dict[str, PhysicsDRCfg], initial_ranges: dict[str, dict[str, AdrRange]]
) -> dict[str, PhysicsDRCfg]:
    """``terms`` starting from ``initial_ranges`` (a cfg's
    ``physics_adr_initial_ranges``): each listed param's range replaces the
    term's declared one, so the event term samples it at ADR level 0 and the
    ADR stepper interpolates from it to ``physics_adr_ranges``. ``terms`` itself
    when no listed range moves, so a run that overrides none builds the
    declared terms.

    Raises:
        ValueError: one message naming every entry that names no term, a param
            the term does not declare as an ADR range, or a value that is not
            two finite numbers.
    """
    if not isinstance(initial_ranges, dict):
        raise ValueError(
            f"physics_adr_initial_ranges={initial_ranges!r}: must be a mapping of term -> param -> range"
        )
    problems = []
    for name, ranges in initial_ranges.items():
        where = f"physics_adr_initial_ranges[{name!r}]"
        if name not in terms:
            problems.append(f"{where} names no physics_dr term (declared: {sorted(terms)})")
            continue
        if not isinstance(ranges, dict):
            problems.append(f"{where}={ranges!r}: must be a mapping of param -> range")
            continue
        declared = terms[name].params
        for param, value in ranges.items():
            if param not in declared:
                problems.append(
                    f"{where}[{param!r}] is not a param of that term ({sorted(declared)})"
                )
            elif not is_adr_range(declared[param]):
                problems.append(
                    f"{where}[{param!r}]: the term declares {param}={declared[param]!r}, not an ADR range"
                )
            elif not is_adr_range(value):
                problems.append(f"{where}[{param!r}]={value!r}: must be two finite numbers")
    if problems:
        raise ValueError("\n  ".join(problems))
    moved = {
        name: {param: tuple(value) for param, value in ranges.items()}
        for name, ranges in initial_ranges.items()
        if any(tuple(value) != tuple(terms[name].params[param]) for param, value in ranges.items())
    }
    if not moved:
        return terms
    return {
        name: replace(term, params={**term.params, **moved[name]}) if name in moved else term
        for name, term in terms.items()
    }


class AssembledEventCfg:
    """The Isaac Lab event-manager cfg: one attribute per assembled term (the
    EventManager iterates the cfg's ``__dict__``)."""

    def __init__(self, terms: dict[str, EventTermCfg]) -> None:
        for name, term in terms.items():
            setattr(self, name, term)


@configclass
class ProgramEnvCfg(DirectRLEnvCfg, CurriculumCfg):
    """The protocol: Isaac Lab's env cfg plus the flat curriculum and the robot.

    A task cfg subclasses it, sets every ``MISSING`` field, declares its
    physics randomization in ``physics_dr()``, names its program builder in
    ``PROGRAM`` and passes that builder its arguments in ``program_inputs()``.
    """

    # The registry name of the task's program builder; a base cfg that builds
    # none leaves it empty and ``build_program`` refuses it.
    PROGRAM: str = ""
    profile_cfg: RobotProfileCfg = MISSING
    robot_cfg: ArticulationCfg = MISSING
    # Read by every host before the env exists: the launcher decides from
    # renderer_cfg.renderer_type whether Kit is needed (simulation_runtime.py),
    # and the dex-rl host writes sim_dt into the deployment manifest. sim_dt
    # restates sim.dt for those flat readers; the validator holds them equal.
    renderer_cfg: DextrahRendererCfg = MISSING
    # Physics step in seconds for artifact readers; must equal sim.dt.
    sim_dt: float = MISSING
    # Object-only resets: the articulation node re-spawns the robot on the
    # first reset only (deploy-sim arm hold).
    reset_robots_on_first_only: bool = False
    # Opt in only for policies whose executor requests decision-boundary observations.
    policy_observations_at_decision_steps: bool = False
    # The object orientation's noise mode (NoiseNode states both): "additive",
    # the observation every registered task was trained on,
    # or "so3", a rotation composed with the true orientation. The families
    # hand it to RobotSensing; a run that never sets it, and a run recorded
    # before it existed, builds "additive".
    object_rot_noise_mode: str = "additive"
    # The cameras the task renders, keyed by stream name (``camera_rig.CameraStreamCfg``: the
    # robot cell camera, its pose parent and the render choices), in construction order —
    # a parent before its children. Empty: no cameras (teacher tasks); cameras switch the
    # fabric to its eager substep loop. Each stream states whether its mount is an obstacle.
    cameras: dict[str, CameraStreamCfg] = MISSING
    # The fixed cell cameras on the rig that no stream renders, by cell camera key: each
    # mount is a Fabric obstacle at its calibrated pose (``ResolvedCameraRig.collision_specs``).
    # Empty: the rendered streams' ``fabric_obstacle`` states every mount obstacle.
    fabric_camera_mounts: tuple[str, ...] = ()
    # No extra render on reset: a camera renders lazily at its first read after the step, so
    # its frame on an env's reset step already shows the post-reset scene, which the
    # observation delay serves live (``dextrah.nodes.delay``). Stated here rather than inherited
    # from Isaac Lab; ``Vision`` refuses another value.
    num_rerenders_on_reset: int = 0

    # Gym spaces — placeholders the env assigns at construction.
    action_space = 0
    observation_space = 0
    state_space = 0

    def __setattr__(self, name: str, value: Any) -> None:
        if name in RETIRED_PHYSICS_FIELDS:
            raise ValueError(
                f"env.{name} was removed; select physics=newton_mjwarp or physics=physx"
            )
        if not self._declares(name):
            raise AttributeError(
                f"{type(self).__name__} declares no field {name!r}: every reader would "
                f"silently miss the write (beyond its fields and methods a host may assign only "
                f"{', '.join(sorted(FROZEN_WRITABLE))})"
            )
        if self.__dict__.get(_FROZEN_FLAG, False) and name not in FROZEN_WRITABLE:
            raise FrozenInstanceError(
                f"{type(self).__name__} is frozen: cannot set {name!r} after freeze() — "
                f"the run's record was taken; only the runtime fields "
                f"({', '.join(sorted(FROZEN_WRITABLE))}) are assigned after it"
            )
        object.__setattr__(self, name, value)

    def _declares(self, name: str) -> bool:
        # Declared fields and methods, the runtime and construction writes,
        # and the dunder freeze flag.
        return (
            name.startswith("__")
            or name in FROZEN_WRITABLE
            or name in type(self).__dataclass_fields__
            or hasattr(type(self), name)
        )

    def derive_task_cfg(self) -> None:
        """Derive the task's recorded fields from its own knobs once overrides have
        landed; a no-op here.

        Runs before validation and the record (``validate_program_cfg``) and again
        at build (``assemble_runtime_cfg``, for a deploy host that never
        validates). An override assigns only a value that differs from the one the
        cfg holds, so the build's re-run on a frozen cfg writes nothing, and a
        derivation the record does not carry is refused by the freeze.
        """

    def spawns_objects_per_env(self) -> bool:
        """The object sources' scene-setup mode: True authors one object prim per env, with
        its own scale (after the clone on PhysX, before it as the prototype of its own world
        on Newton), False the shared-prototype clone plan. A family returns its
        ``objects.spawn_per_env``, a reposing family its explicit ``spawn_objects_per_env``
        field."""
        raise NotImplementedError(f"{type(self).__name__} declares no spawns_objects_per_env")

    def non_robot_action_dim(self) -> int:
        """The width of the action's trailing part that the robot's action layout does not
        cover, which the task's program consumes itself (a gaze, for one). The env's action
        is the layout's width plus this. The base program takes none."""
        return 0

    def post_clone_scene_nodes(self) -> tuple[NodeClass, ...]:
        """The scene node classes the task's program authors after cloning on every
        backend. Newton never sees such a prim, so ``validate_program_cfg`` refuses a
        Newton cfg that declares any, and the env's scene setup refuses the node again.
        The base program declares none."""
        return ()

    def curriculum_tracks(self) -> dict[str, dict[str, int | float]]:
        """Independent curriculum tracks built by the task, keyed by node name.

        Families with tracks expose their existing configuration here so training
        hosts can detect progress dependence without importing task builders.
        Each track carries ``starting_increments`` (its initial position) and
        ``num_increments`` (its final position).
        The base program declares none.
        """
        return {}

    def physics_dr(self) -> dict[str, PhysicsDRCfg]:
        """The task's physics randomization terms, by the names
        ``physics_adr_ranges`` uses."""
        raise NotImplementedError(f"{type(self).__name__} declares no physics_dr")

    def structural_fields(self) -> frozenset[str]:
        """Fields an ``env.*`` override may not replace (the trained artifact
        is built from the registered task's robot; a cfg-typed one keeps its
        own fields overridable, a data member is refused at any depth); a
        task unions its own."""
        return STRUCTURAL_FIELDS

    def program_inputs(self) -> dict[str, Any]:
        """The keyword arguments ``PROGRAM``'s builder takes besides the env
        (its cell, observation layout and task spec, as that builder declares
        them); none here. Called at build, after ``assemble_runtime_cfg``."""
        return {}

    def build_program(self, env: DexProgramEnv) -> Program:
        """Assemble the runtime cfg and build the program ``PROGRAM`` names on
        ``env``, with the cfg's ``program_inputs()``.

        The builder is resolved by name at build time: cold code never imports
        the hot task subtree, and a snapshot push re-registers the name, so a
        callable cached on the cfg would pin stale code. A deploy host selects
        its process by assigning ``deploy_build`` (and the sim plant
        ``table_pose_override``) on the cfg before this call;
        ``assemble_runtime_cfg`` leaves those writes alone.

        Raises:
            ValueError: the cfg declares no ``PROGRAM``, before anything is built.
        """
        if not self.PROGRAM:
            raise ValueError(
                f"{type(self).__name__} declares no PROGRAM (the registry name of the program builder it constructs)"
            )
        assemble_runtime_cfg(self)
        return get_program_builder(self.PROGRAM)(env, **self.program_inputs())

    def obs_layouts(self) -> RoleObs:
        """The task's observation table: the builder packs and checks its roles from it, and
        ``observation_contract`` records its channels from the built program. Its layout
        names are display labels, never compared for checkpoint compatibility."""
        raise NotImplementedError(f"{type(self).__name__} declares no obs_layouts")

    def observation_contract(
        self,
        program: Program,
        profile: RobotProfile,
        *,
        roles: Sequence[str] | None = None,
        observations: Mapping[str, Tensor | Mapping[str, Tensor]] | None = None,
    ) -> ObservationRecord:
        """The structural record of the built program's network inputs: this cfg's table, the
        observed tensors' event shapes and dtypes, the action width and the coordinates
        (``observation_coordinate``) the selected roles' channels name.

        Args:
            program: the built program; its dry cycle (``Program.setup``) ran unless
                ``observations`` is given.
            profile: the robot profile the program was built for.
            roles: the roles to record; None records every declared role. A deploy host
                names the roles its own process produces.
            observations: role-keyed tensors resolved by a host that runs no dry cycle; None
                reads the dry cycle's ``get_observations``.

        Raises:
            ValueError: a role, channel order, width or coordinate the tensors or the robot
                do not match (``RoleObs.contract``, ``observation_coordinate``).
        """
        table = self.obs_layouts()
        if observations is None:
            observations, _aux = program.warmup_returns["get_observations"]
        selected = tuple(table.roles) if roles is None else tuple(roles)
        keys = sorted(
            {key for role in selected for part in table.layout(role).parts for key in part.basis}
        )
        basis = {key: observation_coordinate(self, profile, key) for key in keys}
        return table.contract(
            observations,
            action_dim=create_action_layout(profile).total_dim,
            basis=basis,
            roles=roles,
        )


def _material_terms(terms: dict[str, PhysicsDRCfg]) -> list[str]:
    """The names of ``terms`` on Isaac Lab's rigid-body material randomizer."""
    return [name for name, term in terms.items() if is_isaac_material_randomizer(term.func)]


def _material_range_problems(
    terms: dict[str, PhysicsDRCfg], final_ranges: dict[str, Any]
) -> list[str]:
    # ``terms`` start at the cfg's initial ranges (with_initial_ranges).
    problems = []
    for name in (name for name, term in terms.items() if samples_material_ranges(term.func)):
        for table, ranges in (
            ("physics_adr_initial_ranges", terms[name].params),
            ("physics_adr_ranges", final_ranges[name] if name in final_ranges else {}),
        ):
            if not isinstance(ranges, dict):
                continue  # reported by _adr_table_problems
            problems += material_range_problems(f"{table}[{name!r}]", ranges)
    return problems


def validate_program_cfg(cfg: ProgramEnvCfg) -> None:
    """Every problem with ``cfg`` at once, before the env is built.

    The host's pre-record step: runs the task's ``derive_task_cfg``, refuses an
    unresolved physics preset, runs the configclass ``validate()`` (a ``MISSING``
    anywhere; each is reported alone), settles the flag pin so the record carries the
    start the run begins at and the frozen cfg needs no later write, then the
    protocol's observation-table, range, ADR-table, observation-annealing, physics-DR and
    noise-mode checks.

    Raises:
        TypeError: ``cfg`` is not a ``ProgramEnvCfg``.
        ValueError: one message naming every problem found.
    """
    if not isinstance(cfg, ProgramEnvCfg):
        raise TypeError(f"{type(cfg).__name__} is not a ProgramEnvCfg")
    cfg.derive_task_cfg()
    if isinstance(cfg.sim.physics, PresetCfg):
        # The unresolved holder still carries every leaf, whose recipe-stated fields
        # (the Newton triangle-pair capacity) only the selected one must state.
        raise ValueError(
            f"{type(cfg).__name__} is not a valid program cfg:\n  "
            + _unresolved_physics(cfg.sim.physics)
        )
    try:
        cfg.validate()
    except (TypeError, ValueError) as exc:
        # A MISSING field cannot be range-checked: report the configclass
        # findings alone and let the fixed cfg reach the checks below.
        raise ValueError(f"{type(cfg).__name__} is not a valid program cfg:\n{exc}") from exc
    resolve_adr_start(cfg, None)
    adr_table_problems = _adr_table_problems(cfg)
    problems = (
        _obs_layouts_problems(cfg)
        + _range_problems(cfg)
        # the annealing range is read only from a well-formed table
        + (adr_table_problems or _observation_annealing_problems(cfg))
        + _physics_dr_problems(cfg)
        + _noise_mode_problems(cfg)
        + _physics_problems(cfg)
        + _post_clone_scene_problems(cfg)
    )
    if problems:
        raise ValueError(
            f"{type(cfg).__name__} is not a valid program cfg:\n  " + "\n  ".join(problems)
        )
    derive_physics(cfg)


def freeze(cfg: ProgramEnvCfg) -> None:
    """Refuse every later write to the cfg's own attributes except the runtime
    fields ``assemble_runtime_cfg`` derives and the names the env stack assigns
    while building, and every write to a knob record the cfg holds
    (``cfg.table.max_trans``).

    The guards are ``ProgramEnvCfg.__setattr__`` and ``KnobRecord.__setattr__``,
    so they see writes to the cfg and its records alone: a nested Isaac Lab cfg
    (``sim.dt``, ``scene.num_envs``, ``robot_cfg.*``) and an in-place edit of
    ``physics_adr_ranges``, ``physics_adr_initial_ranges`` or
    ``adr_custom_cfg_dict`` still land. The lifecycle keeps the record honest
    by order, not by depth: the host takes its record immediately before
    ``freeze`` and writes nothing after it.
    """
    for name in type(cfg).__dataclass_fields__:
        value = getattr(cfg, name)
        if isinstance(value, KnobRecord):
            object.__setattr__(value, _FROZEN_FLAG, True)
    object.__setattr__(cfg, _FROZEN_FLAG, True)


def assemble_runtime_cfg(cfg: ProgramEnvCfg) -> None:
    """Write the runtime-only fields the program stack reads.

    Called from ``build_program`` — after the host dumped the cfg, so the
    Isaac Lab event terms never meet OmegaConf, and before ``DirectRLEnv``
    builds its EventManager from ``cfg.events``. Idempotent: a deploy host
    re-runs ``build_program`` on a live env.

    Every material term runs on ``CurrentRangeRigidBodyMaterial``, which
    re-samples the backend's materials from the ranges the ADR stepper writes
    into the term; every other term keeps its declared func. The material func
    is the import path ``CURRENT_RANGE_MATERIAL``, resolved by the EventManager
    the env builds, so a deploy host that builds none (the robot process)
    never imports it and the cfg is the training host's.

    Raises:
        ValueError: a ``physics_dr`` term names an asset that is neither the
            robot nor the object, ``physics_adr_ranges`` leaves out an object term
            (``OBJECT_ADR_TERMS``; a GraphHost swap builds without validating), or
            the terms refuse the cfg's initial ranges (``with_initial_ranges``).
    """
    # A no-op after validate_program_cfg; a deploy host sets its flags after
    # construction and never validates, so the build is where they take
    # effect (the ADR nodes read the start at setup). The task's derivation
    # does run (a deploy host never validates); after validate_program_cfg it
    # writes nothing.
    cfg.derive_task_cfg()
    resolve_adr_start(cfg, None)
    derive_physics(cfg)
    object_problems = _object_range_problems(cfg)
    if object_problems:
        raise ValueError(object_problems[0])
    robot_terms: dict[str, EventTermCfg] = {}
    object_terms: dict[str, EventTermCfg] = {}
    terms = with_initial_ranges(cfg.physics_dr(), cfg.physics_adr_initial_ranges)
    material = set(_material_terms(terms))
    for name, declared in terms.items():
        term = EventTermCfg(
            func=CURRENT_RANGE_MATERIAL if name in material else declared.func,
            mode="reset",
            min_step_count_between_reset=cfg.physics_reset_dwell,
            params={
                "asset_cfg": SceneEntityCfg(
                    declared.asset, body_names=declared.body_names, joint_names=declared.joint_names
                ),
                **declared.params,
            },
        )
        if declared.asset == ROBOT_ASSET:
            robot_terms[name] = term
        elif declared.asset == OBJECT_ASSET:
            object_terms[name] = term
        else:
            raise ValueError(
                f"physics_dr[{name!r}].asset={declared.asset!r}: must be {ROBOT_ASSET!r} or {OBJECT_ASSET!r}"
            )
    cfg.events = AssembledEventCfg({**robot_terms, **object_terms})
    # The ADR event dict: the curriculum length plus each term's max ranges.
    cfg.adr_cfg_dict = {"num_increments": cfg.num_adr_increments, **cfg.physics_adr_ranges}


def resolve_adr_start(cfg: ProgramEnvCfg, ckpt_start: int | None) -> int:
    """Where the curriculum starts; the one home of the ADR pins.

    ``ckpt_start``, the teacher checkpoint's ADR increment count, pins a
    distillation student there with advancement off (imitation is only
    in-distribution at the teacher's curriculum position); ``None`` leaves the
    cfg's own ``starting_adr_increments`` and advancement in force. Then the
    flag pin: while ``start_at_max_adr`` is set the start
    is ``num_adr_increments`` — the start only, so a checkpoint-pinned student
    stays frozen and a deploy host's declared advancement stands — which is
    what the lift cfg's runtime assembly did after the bridge had pinned.

    Returns:
        The increment count the env starts at.

    Raises:
        ValueError: ``ckpt_start`` lies outside this env's curriculum.
    """
    if ckpt_start is not None:
        if not 0 <= ckpt_start <= cfg.num_adr_increments:
            raise ValueError(
                f"teacher ADR increments {ckpt_start} lie outside this env's curriculum 0..{cfg.num_adr_increments}"
            )
        cfg.starting_adr_increments = ckpt_start
        cfg.enable_adr_advancement = False
    if cfg.start_at_max_adr:
        # Re-run by assemble_runtime_cfg on the cfg validate_program_cfg
        # settled and the host then froze: an unchanged start is not a write.
        if cfg.starting_adr_increments != cfg.num_adr_increments:
            cfg.starting_adr_increments = cfg.num_adr_increments
    return cfg.starting_adr_increments


def program_physics_backend(cfg: ProgramEnvCfg) -> PhysicsBackend:
    """The backend the resolved ``cfg.sim.physics`` leaf selects.

    Every host resolves the ``DextrahPhysicsCfg`` preset before the env is built (Isaac
    Lab's ``register_task``: ``physics=physx|newton_mjwarp``, else its ``default``), as it
    resolves the renderer preset; a direct caller runs ``resolve_presets`` first. ``None``
    is Isaac Lab's own default, ``PhysxCfg()``. Raises ``ValueError`` for an unresolved
    preset or any other leaf (``compat.physics.physics_backend``).
    """
    physics = cfg.sim.physics
    if physics is None:
        return PhysicsBackend.PHYSX
    if isinstance(physics, PresetCfg):
        raise ValueError(_unresolved_physics(physics))
    return physics_backend(physics)


def _unresolved_physics(physics: PresetCfg) -> str:
    return (
        f"sim.physics is the unresolved {type(physics).__name__} preset: select "
        f"physics=physx or physics=newton_mjwarp (a direct caller runs resolve_presets)"
    )


def derive_physics(cfg: ProgramEnvCfg) -> None:
    """Apply the physics backend's requirements to the program cfg.

    Newton MJWarp runs only the qualified experiment (``validate_mjwarp``: the
    1/120 s cadence every program family runs, the qualified solver settings),
    replicates physics (its replication context builds one physics world per env,
    so it has no non-replicated mode), and runs a manager whose captured physics
    graph owns no memory (``NewtonGraphSafeMJWarpManager``: solver allocation and
    collection stay outside graph ownership). Isaac Lab owns eager startup and capture
    for every renderer. PhysX is left as the cfg states it.
    Run by ``validate_program_cfg`` before the record and again by
    ``assemble_runtime_cfg`` for a host that never validates; the second run writes
    nothing. A behaviour swap (``GraphHost``) runs it on the incoming cfg before
    comparing that with the live stage.

    Raises:
        ValueError: the leaf is neither PhysX nor Newton, the MJWarp settings are not
            the qualified ones, or the manager cannot be selected.
    """
    problems = _physics_problems(cfg)
    if problems:
        raise ValueError("\n  ".join(problems))
    if program_physics_backend(cfg) is not PhysicsBackend.NEWTON:
        return
    cfg.scene.replicate_physics = True
    _select_mjwarp_manager(cfg.sim.physics, GRAPH_SAFE_MANAGER)


def _select_mjwarp_manager(physics: Any, selected: str) -> None:
    # Select by import path so the robot side reconstructs it without Isaac Lab:
    # only the stock Newton manager (or the selected one, on the second run) may be
    # replaced. The solver keeps its independent class_type. Isaac Lab carries
    # the paths as lazy ResolvableStrings that
    # SimulationContext resolves, the Kit-free stubs as plain strings: the selected
    # path takes the field's own string type.
    manager = physics.class_type
    if not isinstance(manager, str) or manager not in (NEWTON_MANAGER, selected):
        raise ValueError(
            f"sim.physics.class_type={manager!r}: the program env's {selected} replaces "
            f"only the Newton manager ({NEWTON_MANAGER})"
        )
    replacement = type(manager)(selected)
    physics.class_type = replacement


def _range_problems(cfg: ProgramEnvCfg) -> list[str]:
    checks = (
        (cfg.num_adr_increments >= 1, f"num_adr_increments={cfg.num_adr_increments}: must be >= 1"),
        (
            0 <= cfg.starting_adr_increments <= cfg.num_adr_increments,
            f"starting_adr_increments={cfg.starting_adr_increments}: must lie in 0..{cfg.num_adr_increments}",
        ),
        (
            0 < cfg.success_for_adr <= 1,
            f"success_for_adr={cfg.success_for_adr}: must lie in (0, 1]",
        ),
        (cfg.decimation >= 1, f"decimation={cfg.decimation}: must be >= 1"),
        (cfg.episode_length_s > 0, f"episode_length_s={cfg.episode_length_s}: must be > 0"),
        (cfg.sim.dt > 0, f"sim.dt={cfg.sim.dt}: must be > 0"),
        (cfg.sim_dt == cfg.sim.dt, f"sim_dt={cfg.sim_dt} disagrees with sim.dt={cfg.sim.dt}"),
        (cfg.scene.num_envs >= 1, f"scene.num_envs={cfg.scene.num_envs}: must be >= 1"),
        (
            cfg.min_steps_for_dr_change >= 1,
            f"min_steps_for_dr_change={cfg.min_steps_for_dr_change}: must be >= 1",
        ),
    )
    return [message for ok, message in checks if not ok]


def _noise_mode_problems(cfg: ProgramEnvCfg) -> list[str]:
    if cfg.object_rot_noise_mode in NOISE_MODES:
        return []
    return [
        f"object_rot_noise_mode={cfg.object_rot_noise_mode!r}: must be one of {', '.join(NOISE_MODES)}"
    ]


def _post_clone_scene_problems(cfg: ProgramEnvCfg) -> list[str]:
    """Newton refuses a scene node authored after cloning, here before the env and its
    stage exist; the env's scene setup refuses it again for a host that never validates."""
    late = cfg.post_clone_scene_nodes()
    if not late or not isinstance(cfg.sim.physics, NewtonCfg):
        return []
    names = ", ".join(node.__name__ for node in late)
    return [
        f"physics=newton_mjwarp: the {cfg.PROGRAM!r} program authors {names} after "
        "cloning, which the Newton model never sees; select physics=physx"
    ]


def _physics_problems(cfg: ProgramEnvCfg) -> list[str]:
    dwell = cfg.physics_reset_dwell
    if type(dwell) is not int or dwell < 0:
        return [f"physics_reset_dwell={dwell!r}: must be an explicit integer >= 0"]
    physics = cfg.sim.physics
    if isinstance(physics, NewtonCfg):
        from dextrah.newton.physics_cfg import validate_mjwarp

        try:
            validate_mjwarp(cfg.sim, cfg.sim_dt)
        except ValueError as exc:
            return [str(exc)]
    elif isinstance(physics, PresetCfg):
        return [_unresolved_physics(physics)]
    elif physics is not None and not isinstance(physics, PhysxCfg):
        return [
            f"sim.physics={type(physics).__name__}: the program runs PhysX or Newton MJWarp "
            f"(physics=physx or physics=newton_mjwarp)"
        ]
    try:
        # A family with no declared spawn mode must still fail cfg validation.
        cfg.spawns_objects_per_env()
    except ValueError as exc:
        return [str(exc)]
    return []


def _adr_table_problems(cfg: ProgramEnvCfg) -> list[str]:
    problems = []
    for table_name, table, leaf_ok, expectation in (
        ("physics_adr_ranges", cfg.physics_adr_ranges, is_adr_range, "two finite numbers"),
        ("adr_custom_cfg_dict", cfg.adr_custom_cfg_dict, is_adr_range, "two finite numbers"),
        ("static_params_dict", cfg.static_params_dict, is_finite_real, "a finite number"),
    ):
        # An env override can replace a table or a group wholesale (null, a
        # list): report it as a problem, never crash on its .items().
        if not isinstance(table, dict):
            problems.append(f"{table_name}={table!r}: must be a mapping of group -> param -> value")
            continue
        for group, entries in table.items():
            if not isinstance(entries, dict):
                problems.append(
                    f"{table_name}.{group}={entries!r}: must be a mapping of param -> value"
                )
                continue
            for key, value in entries.items():
                if not leaf_ok(value):
                    problems.append(f"{table_name}.{group}.{key}={value!r}: must be {expectation}")
    return problems


def _obs_layouts_problems(cfg: ProgramEnvCfg) -> list[str]:
    # Every build needs a table to validate its observation contract; report an absent
    # declaration before constructing the environment.
    try:
        cfg.obs_layouts()
    except NotImplementedError as exc:
        return [str(exc)]
    return []


def _observation_annealing_problems(cfg: ProgramEnvCfg) -> list[str]:
    try:
        check_observation_annealing(cfg.adr_custom_cfg_dict)
    except ValueError as exc:
        return [str(exc)]
    return []


def _object_range_problems(cfg: ProgramEnvCfg) -> list[str]:
    missing = [name for name in OBJECT_ADR_TERMS if name not in cfg.physics_adr_ranges]
    if not missing:
        return []
    return [
        f"physics_adr_ranges has no entry for the object terms {missing}: every program "
        f"randomizes its object's material and mass on the curriculum"
    ]


def _physics_dr_problems(cfg: ProgramEnvCfg) -> list[str]:
    try:
        declared = with_initial_ranges(cfg.physics_dr(), cfg.physics_adr_initial_ranges)
    except (NotImplementedError, ValueError) as exc:
        # No physics_dr, or initial ranges its terms refuse.
        return [str(exc)]
    problems = []
    for name, term in declared.items():
        if term.asset not in (ROBOT_ASSET, OBJECT_ASSET):
            problems.append(
                f"physics_dr[{name!r}].asset={term.asset!r}: must be {ROBOT_ASSET!r} or {OBJECT_ASSET!r}"
            )
    if not isinstance(cfg.physics_adr_ranges, dict):
        return problems  # reported by _adr_table_problems
    problems += _object_range_problems(cfg)
    problems += _material_range_problems(declared, cfg.physics_adr_ranges)
    for name, ranges in cfg.physics_adr_ranges.items():
        if name not in declared:
            problems.append(
                f"physics_adr_ranges[{name!r}] names no physics_dr term (declared: {sorted(declared)})"
            )
            continue
        if not isinstance(ranges, dict):
            continue  # reported by _adr_table_problems
        for param in ranges:
            if param not in declared[name].params:
                problems.append(
                    f"physics_adr_ranges[{name!r}][{param!r}] is not a param of that term "
                    f"({sorted(declared[name].params)})"
                )
            elif not is_adr_range(declared[name].params[param]):
                # Interpolating a fixed param (num_buckets, operation) hands
                # Isaac Lab a float where it expects an int or a mode name.
                problems.append(
                    f"physics_adr_ranges[{name!r}][{param!r}]: the term declares "
                    f"{param}={declared[name].params[param]!r}, not an ADR range"
                )
    return problems
