"""Robot cell: the robot, its hands, its base, its rigs and its table world as one declarative config.

A cell carries the robot and rig facts that have an importable home and are not task
logic: the profile and articulation cfgs, the base kind, one hand rig per arm (palm FK
body, idle pose, PCA synergy basis and limits, contact and tactile rigs), the calibrated
cameras of the rig and the table world the program families build on. One constant per
robot (``KUKA_ALLEGRO_CELL`` in ``kuka_allegro/cell.py``, ``RIZON_SHARPA_CELL`` in
``rizon_sharpa/cell.py``) imports today's constants; a cell never restates a value.
``dextrah.robots.robot_cell`` finds a cell by its profile name — the one robots index the
families, the action layout and deployment read.

**Hands.** ``hands`` is keyed by ``ArmConfig.name``, one ``HandRigCfg`` per arm of the
profile (KA and RS ``primary``). A hand's PCA basis, offset and limits live together in its
``HandPcaCfg``: ``create_action_layout`` reads the pose_pca hand limits from it, and the
fabric reads the basis. A task drives the hand of its
profile's one active arm (``active_hand``); no family drives two hands yet.

**Base.** ``FixedBaseCfg``: the root is welded to the world at the profile's
``robot_base_pos`` / ``robot_base_rot``, which stay the profile's (the task states them,
the scene spawns there). ``FloatingBaseCfg``: a free root that spawns
at the same profile pose; the program families build on either kind, and nothing in them
drives or re-poses a free root (the articulation reset restores joints only). Locomotion
facts (actuators, feet, collision bounds) are robot-level modules, never cell fields.

**Arms.** Which arm an env drives is ``env_arm_blocks``' one rule (one active arm drives
every env, two split the envs in halves) and which side of the spawn centre it uses is
``ARM_SPAWN_SIDE``; the program nodes and the out-of-bounds box read both, never an arm
index of their own. A program family senses, names and builds on the profile's one active
arm (``active_arm``). Its cspace action chains need a robot whose joints are exactly that arm
and its hand; pose_pca builds on any arm. No family drives a two-arm fabric yet: the fabric
adapter takes one target per fabric arm part.

**World.** ``world`` is the robot's table cell: the fabric collision world, the table USD
and the robot's and the table's material shaders the students' visual randomization
re-colours. The lift, reposing and insertion families read the same world per robot, so it
is a robot fact; a family that needs another world declares that departure where it does.
``None`` for a robot with no table world, which a family refuses (``table_world``).

Not cell fields, because each is the task's choice; a task builder states them:

- the out-of-bounds box: ``tasks/success_chain.py`` derives it from the
  fabric world's table and the task cfg's spawn box (``TableWorkspace``);
- each camera stream's render size, image flip and pose jitter: the ``CameraStreamCfg``
  entries of the env cfgs (``nodes/camera_rig.py``). A flip is a physical
  camera's, not an eye slot's: the KA left+right pair flips the upside-down right Realsense
  (``"rotate180"``), the KA left+center FMB pair and the RS pair leave both eyes ``"none"``.
  A measured K is resized to the render size per axis; a mounted camera and a fisheye
  render only their measured K, so they keep the sensor aspect of
  ``intrinsics_source_resolution`` (validated by ``CameraSourceNodeCfg`` when the rig is
  resolved).

Experiment context rides in ``profile_cfg`` as the robot profile ships it: ``action_mode``
(``pose_pca`` for KA and RS), ``active_arms`` and the robot base pose are the task's to
state on the profile the cell hands it. The lift pose variant runs
the profile unchanged; the cspace tasks (reposing, FMB, the KA lift program task) do
``cell.profile_cfg.replace(action_mode="cspace")`` — so a builder reads the task's
profile and finds the cell by its name (``robot_cell(profile_cfg.name)``); the cell's own
``profile_cfg`` carries the profile's action space, not the task's.

Kit-free: every indexed cell reaches Isaac Lab only through ``dextrah.compat`` and loads
on a machine without it; ``tests/program/test_cells.py`` pins each.

Derived, not stored: action groups are ``ArmConfig.arm_joint_slice`` / ``hand_joint_slice``
on ``profile_cfg.arm_configs``; the SHM robot type is
``dextrah.deployment.sim_shm.robot_type_for_profile(profile_cfg.name)``.
"""

import dataclasses
from collections.abc import Sequence

from dextrah.compat import configclass
from dextrah.compat.isaaclab_cfg import ArticulationCfg
from dextrah.robots.base import MISSING, RobotProfile, RobotProfileCfg
from dextrah.sensors.camera import CameraLens, require_lens_intrinsics


def _is_missing(value: object) -> bool:
    """``configclass`` deep-copies ``MISSING`` into fresh sentinels, so the type is the test."""
    return isinstance(value, type(MISSING))


@configclass
class CellCameraCfg:
    """Calibration facts shared by the fixed and mounted cameras of a rig.

    ``intrinsic_matrix`` is a measured 3x3 K in pixels at ``intrinsics_source_resolution``
    (width, height); the camera node resizes it to the task's render size. Both are given
    together or both are ``None``, which keeps the focal-length / aperture pinhole; half a
    pair is refused here, as the camera node refuses it. ``lens`` is the projection about
    that K: a ``PinholeLens`` (zero distortion) or an ``OpenCvFisheyeLens``, which needs the
    measured K and a field-of-view bound that holds its image. A field left ``MISSING`` is
    ``validate()``'s to report.
    """

    # Pinhole focal length, used when no measured K is supplied.
    focal_length_mm: float = MISSING
    # Pinhole horizontal film aperture paired with the focal length.
    horizontal_aperture_mm: float = MISSING
    # Measured zero-distortion 3x3 K in calibration-image pixels, or None.
    intrinsic_matrix: tuple[tuple[float, ...], ...] | None = MISSING
    # Calibration image (width, height), in pixels; paired with measured K.
    intrinsics_source_resolution: tuple[int, int] | None = MISSING
    # Projection about K: PinholeLens (zero distortion) or OpenCvFisheyeLens.
    lens: CameraLens = MISSING

    def __post_init__(self) -> None:
        matrix, source = self.intrinsic_matrix, self.intrinsics_source_resolution
        if _is_missing(matrix) or _is_missing(source) or _is_missing(self.lens):
            return
        if (matrix is None) != (source is None):
            raise ValueError(
                "intrinsic_matrix and intrinsics_source_resolution are given together or both None"
            )
        require_lens_intrinsics(self.lens, matrix, source)


@configclass
class FixedCameraCfg(CellCameraCfg):
    """A camera fixed in the cell.

    ``robot_T_cam`` is the flat row-major 4x4 pose of the camera in the robot base frame,
    the calibration constant itself.
    """

    # Row-major 4x4 optical-camera pose in the robot base frame; translation in metres.
    robot_T_cam: tuple[float, ...] = MISSING


@configclass
class MountedCameraCfg(CellCameraCfg):
    """A camera riding a robot link.

    ``parent_T_cam`` is the flat row-major 4x4 pose of the camera in the ``parent_body``
    link frame (the calibrated correction to the URDF optical frame). A measured K is
    resized per axis, so the task that picks the render size keeps the sensor aspect of
    ``intrinsics_source_resolution`` (validated by ``CameraSourceNodeCfg``).
    """

    # Robot link carrying the calibrated camera mount.
    parent_body: str = MISSING
    # Row-major 4x4 optical-camera pose in the link frame; translation in metres.
    parent_T_cam: tuple[float, ...] = MISSING


@configclass
class ContactRigCfg:
    """Contact-sensor bodies by name and the finger observation order over those names.

    ``bodies`` may carry a ``palm`` entry that ``order`` leaves out: the finger forces are
    stacked in ``order``, the palm force is its own observation (the Rizon-Sharpa rig).
    """

    # Logical contact name -> robot body name for sensor construction.
    bodies: dict[str, str] = MISSING
    # Logical contact names in the force-observation column order.
    order: tuple[str, ...] = MISSING


@configclass
class TactileRigCfg:
    """TacMap rig: elastomer bodies, map/anchor order and the ray-cast sensor model.

    Each finger's sensor casts one ray per TacMap map point, from the elastomer surface
    along the negated map normal, against the object mesh; the hit depth is quantized to
    the finger's uint8 deformation map.
    """

    # Finger name -> elastomer link the finger's sensor rides on.
    finger_bodies: dict[str, str] = MISSING
    # Order of the F maps in sharpa_tactile_deform_raw; each finger needs a TacMap map file.
    finger_order: tuple[str, ...] = MISSING
    # Order of the F maps on the robot driver's TacMap stream (its SDK channel order), the
    # same names as finger_order; the deploy boundary matches the two by name.
    driver_finger_order: tuple[str, ...] = MISSING
    # Fingertip link per finger, in finger_order, whose FK pose is the map's anchor frame.
    anchor_link_names: tuple[str, ...] = MISSING
    # Gaussian blur of the uint8 map after subsampling (~9 full-resolution taxels wide).
    blur: bool = MISSING
    # Ray-cast range in meters from the elastomer surface; no hit within it reads 0.
    max_distance: float = MISSING
    # Range in meters of the reverse cast back from each hit; a hit it misses reads 0.
    cpd_max_dist: float = MISSING
    # Scale from map-file point units to meters (1e-3: the map points are millimeters).
    correction_scale: float = MISSING
    # Shift in meters of every ray origin along its ray direction, after scaling.
    pts_offsets: float = MISSING
    # Map-point mount position (meters) and rotation in the elastomer link frame.
    offset_pos: tuple[float, float, float] = MISSING
    offset_rot_xyzw: tuple[float, float, float, float] = MISSING
    # Isaac Lab ray-caster grid spacing (m) and extent (m, m);
    # its base cfg requires them, but the TacMap rays replace that grid.
    pattern_resolution: float = MISSING
    pattern_size: tuple[float, float] = MISSING


@configclass
class HandPcaCfg:
    """One hand's synergy (PCA) action space: the basis and offset the fabric maps a PCA
    target through, and the coefficient limits the action layout lerps into.

    ``limits`` is ``(mins, maxs)``, one entry per coefficient.
    """

    # PCA basis, one row per coefficient with columns in hand-joint order, mapping
    # coefficients to joint-angle offsets.
    eigenvectors: list[list[float]] = MISSING
    # Sparse (joint index, radians) offset added after the PCA projection.
    offset: list[tuple[int, float]] = MISSING
    # Coefficient-space (minimums, maximums) used to decode normalized actions.
    limits: tuple[list[float], list[float]] = MISSING


@configclass
class FkPointOffsetCfg:
    """A primary FK point moved off its body's origin by a fixed offset in another body's frame.

    ``point_body`` is the FK body whose point moves, ``frame_body`` the body whose frame
    ``offset_m`` (metres, xyz) is expressed in. The frame may be another body's because no
    frame of the point's own body reproduces the shift: a parallel gripper's finger points
    move along the gripper axis, a direction that rotates relative to the finger links as
    the gripper closes.
    """

    point_body: str = MISSING
    frame_body: str = MISSING
    offset_m: tuple[float, float, float] = MISSING


@configclass
class HandRigCfg:
    """One hand of the cell, keyed in ``RobotCellCfg.hands`` by its arm's ``ArmConfig.name``.

    ``palm_body`` is the palm's entry in that arm's primary FK bodies. ``idle_q`` is the
    hand pose the finger-curl regularizer pulls toward (KA's curled hand, RS's open hand).
    ``postures`` names other recorded hand poses, which no registered
    task reads; empty for a hand that records none.
    ``pca`` is ``None`` for a hand with no synergy basis, which ``pose_pca`` refuses. A rig
    the cell does not record is ``None``, and the cell says why. ``fk_point_offsets`` moves
    primary FK points off their bodies' origins, and is empty for a hand whose FK points are
    the body origins (KA and RS).
    """

    # Palm link in this arm's primary FK list.
    palm_body: str = MISSING
    # Finger-curl regularizer target, radians in hand-joint order.
    idle_q: tuple[float, ...] = MISSING
    # Named alternative regularizer targets, radians in hand-joint order.
    postures: dict[str, tuple[float, ...]] = MISSING
    # Synergy action basis, or None when this hand has no PCA control mode.
    pca: HandPcaCfg | None = MISSING
    # Contact bodies and observation order, or None when the rig has no contacts.
    contacts: ContactRigCfg | None = MISSING
    # TacMap sensor geometry and map order, or None when the hand has no tactile rig.
    tactile: TactileRigCfg | None = MISSING
    fk_point_offsets: tuple[FkPointOffsetCfg, ...] = MISSING


@configclass
class FixedBaseCfg:
    """The root is welded to the world at the profile's ``robot_base_pos`` / ``robot_base_rot``."""


@configclass
class FloatingBaseCfg:
    """The root is a free body that spawns at the profile's ``robot_base_pos`` /
    ``robot_base_rot``; nothing in the program env drives or re-poses it."""


@configclass
class TableWorldCfg:
    """The robot's table cell, which every program family builds on.

    ``world_yaml_name`` is the fabrics-sim collision world, ``table_usd`` the table asset's
    path in the ``scene_objects`` asset tree, ``robot_shader_subpaths`` the robot's material
    shaders (under the robot prim) the students' visual randomization re-colours, and
    ``table_shader_subpath`` the table's shader (under the env prim) it re-colours, which
    depends on how the table USD nests its material.
    """

    # Fabric collision-world name supplying the table's nominal pose.
    world_yaml_name: str = MISSING
    # Table asset path in the scene-objects asset tree.
    table_usd: str = MISSING
    # Material shader paths relative to the robot prim for visual randomization.
    robot_shader_subpaths: tuple[str, ...] = MISSING
    table_shader_subpath: str = MISSING


@configclass
class RobotCellCfg:
    """One robot cell: the robot and rig facts a task builder reads instead of restating.

    ``hands`` holds one ``HandRigCfg`` per arm of ``profile_cfg``, keyed by
    ``ArmConfig.name``. ``cameras`` is keyed by the physical camera of the rig (KA ``left`` /
    ``center`` / ``right``, RS ``left`` / ``center`` / ``wrist``); a task's layout maps its
    image streams onto those keys. ``world`` is ``None`` for a robot without a table world.
    ``base`` is a ``FixedBaseCfg`` or a ``FloatingBaseCfg``; every root setting the
    articulation's spawn states must say the same — the spawner's own ``fix_root_link``, a
    legacy ``articulation_props`` cfg's, and a URDF/MJCF converter's ``fix_base``
    (``fix_root_link=None``, what KA and RS ship, leaves the root joint to the USD). The facts
    a cell does not carry are listed in the module docstring.
    """

    # Kinematics, action layout and base-pose facts used by task builders.
    profile_cfg: RobotProfileCfg = MISSING
    # Articulation asset and actuator settings used to spawn the cell's robot.
    robot_cfg: ArticulationCfg = MISSING
    # Fixed or floating root contract, validated against the articulation spawn.
    base: FixedBaseCfg | FloatingBaseCfg = MISSING
    # Hand rigs keyed by the profile's arm names.
    hands: dict[str, HandRigCfg] = MISSING
    # Calibrated camera records keyed by physical camera name.
    cameras: dict[str, FixedCameraCfg | MountedCameraCfg] = MISSING
    # Table and collision-world facts, or None for a cell without a table world.
    world: TableWorldCfg | None = MISSING

    def __post_init__(self) -> None:
        if not _is_missing(self.base):
            self._check_base()
        if _is_missing(self.profile_cfg) or _is_missing(self.hands):
            return
        arms = [arm.name for arm in self.profile_cfg.arm_configs]
        if sorted(self.hands) != sorted(arms):
            raise ValueError(
                f"cell {self.profile_cfg.name!r}: hands {sorted(self.hands)} must be keyed by "
                f"the profile's arms {arms}, one hand per arm"
            )

    def _check_base(self) -> None:
        if not isinstance(self.base, (FixedBaseCfg, FloatingBaseCfg)):
            raise TypeError(
                "RobotCellCfg.base is a FixedBaseCfg or a FloatingBaseCfg; got "
                f"{type(self.base).__name__}: {self.base!r}"
            )
        if _is_missing(self.robot_cfg) or self.robot_cfg.spawn is None:
            return
        for field, fixed in _stated_root_fixes(self.robot_cfg.spawn):
            if fixed is not None and fixed != isinstance(self.base, FixedBaseCfg):
                raise ValueError(
                    f"RobotCellCfg: base is {type(self.base).__name__} but robot_cfg.spawn."
                    f"{field}={fixed}; the two state the same root"
                )


def _stated_root_fixes(spawn: object) -> list[tuple[str, bool | None]]:
    """Every root setting a robot spawn cfg states, with its field path.

    Isaac Lab's file spawners (``UsdFileCfg``, ``UrdfFileCfg``, ``MjcfFileCfg``) spell
    ``fix_root_link`` two ways. The spawner-level field applies when ``articulation_props``
    is ``None`` or fragments (one, a list or a pattern mapping); a legacy articulation-root
    cfg owns its own ``fix_root_link`` and the spawner ignores its field
    (``isaaclab.sim.spawners.from_files.from_files._apply_articulation_schema_properties``).
    ``UrdfFileCfg`` and ``MjcfFileCfg`` also carry their converter's ``fix_base``, applied at
    import before either ``fix_root_link`` runs: ``True`` welds the root to the world, ``False``
    floats it (the importer removes every world-anchoring joint), so MJCF's default ``False``
    states a floating root. URDF's ``fix_base`` has no default; an unset one states nothing
    here, and the converter's ``validate()`` refuses it before import. All stated settings are
    returned, so none can contradict the base, even one that a later setting overrides: a
    ``fix_root_link`` opposing ``fix_base`` is refused, never read as the root.

    A field is read only where the cfg declares it: every file spawner and legacy
    articulation-root cfg (and their Kit-free mirrors) declares ``fix_root_link``; no
    articulation fragment does, and neither does the inert stub a Kit-free cfg tree mints for
    an unmirrored spawner, which spawns nothing.
    """
    stated = []
    if _declares(spawn, "fix_root_link"):
        stated.append(("fix_root_link", spawn.fix_root_link))
    if _declares(spawn, "articulation_props") and _declares(
        spawn.articulation_props, "fix_root_link"
    ):
        stated.append(("articulation_props.fix_root_link", spawn.articulation_props.fix_root_link))
    # A bool only: an unset URDF ``fix_base`` holds MISSING, which the converter refuses.
    if _declares(spawn, "fix_base") and isinstance(spawn.fix_base, bool):
        stated.append(("fix_base", spawn.fix_base))
    return stated


def _declares(cfg: object, field: str) -> bool:
    """Whether ``cfg`` is a dataclass instance with the field ``field``."""
    return dataclasses.is_dataclass(cfg) and field in {f.name for f in dataclasses.fields(cfg)}


def active_arm(profile_cfg: RobotProfileCfg) -> int:
    """The index of the profile's one active arm: the arm a task drives, senses and names.

    Raises:
        ValueError: the profile drives more than one arm (no family drives two arms yet).
    """
    active = RobotProfile(profile_cfg).active_arms
    if len(active) != 1:
        raise ValueError(
            f"profile {profile_cfg.name!r}: the task drives arms {active}; a task drives one "
            "active arm (set profile_cfg.active_arms)"
        )
    return active[0]


def active_hand(profile_cfg: RobotProfileCfg) -> HandRigCfg:
    """The hand of the profile's one active arm (``active_arm``), from the profile's cell in
    the robots index.

    The index is the one ``create_action_layout`` reads the pose_pca limits from, so the
    hand's basis and those limits share one source.

    Raises:
        ValueError: the profile's robot has no cell, or the profile drives more than one arm.
    """
    from dextrah.robots import robot_cell

    cell = robot_cell(profile_cfg.name)
    return cell.hands[profile_cfg.arm_configs[active_arm(profile_cfg)].name]


def table_world(cell: RobotCellCfg) -> TableWorldCfg:
    """The cell's table world, whatever its base kind (a floating robot can stand at a table).

    Raises:
        ValueError: the cell records no table world.
    """
    if cell.world is None:
        raise ValueError(
            f"cell {cell.profile_cfg.name!r} records no table world (cell.world is None)"
        )
    return cell.world


ARM_SPAWN_SIDE = (1.0, -1.0)
"""The side of the spawn centre each arm's envs use, per arm index: arm 0 (the left arm of a
two-armed robot, the only arm of KA and RS) spawns at ``y_center + left_right_offset``, arm 1
at ``y_center - left_right_offset``. Two sides, so two arms at most."""


def env_arm_blocks(active_arms: Sequence[int]) -> tuple[int, ...]:
    """The arm each block of envs drives, in env order: the envs split into one equal,
    contiguous block per active arm (block ``k`` holds envs ``[k * N // n, (k + 1) * N // n)``
    of ``N`` envs and ``n`` arms), the highest arm first — one active arm drives every env, two
    put arm 1 on the first half and arm 0 on the second. The program
    nodes that place or tag an env by its arm (the active-arm one-hot, the object spawn
    centres) and the out-of-bounds box all read this one rule.

    Args:
        active_arms: the profile's decoded active arms (``RobotProfile.active_arms``).

    Raises:
        ValueError: no active arm, an arm listed twice, or an arm index outside
            ``ARM_SPAWN_SIDE``.
    """
    arms = tuple(sorted(active_arms, reverse=True))
    if not arms or len(set(arms)) != len(arms) or not set(arms) <= set(range(len(ARM_SPAWN_SIDE))):
        raise ValueError(
            f"active_arms {list(active_arms)!r}: the program nodes place one or two distinct "
            f"arms, indices 0..{len(ARM_SPAWN_SIDE) - 1}"
        )
    return arms


def env_arm_index(active_arms: Sequence[int], num_envs: int) -> list[int]:
    """The arm each env drives, one entry per env, by ``env_arm_blocks``'s split."""
    arms = env_arm_blocks(active_arms)
    bounds = [k * num_envs // len(arms) for k in range(len(arms) + 1)]
    return [arm for k, arm in enumerate(arms) for _ in range(bounds[k], bounds[k + 1])]


def arm_spawn_y(arm: int, y_center: float, left_right_offset: float) -> float:
    """The spawn centre's y for an env driving ``arm``: ``y_center`` moved to the arm's side
    (``ARM_SPAWN_SIDE``) by ``left_right_offset``, summed in Python floats."""
    return y_center + ARM_SPAWN_SIDE[arm] * left_right_offset
