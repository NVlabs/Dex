"""Insertion scene: the robot rig plus one fixture and one mesh object in a seat relation.

Registers (in order): ``ground``, ``lighting``, ``articulation``, ``table``,
``spawn_offsets``, ``board``, ``obj`` — reset order: the table's sampled translation
exists before the followers read it, the spawn offsets before the two bodies they move,
the board's seat before a mated object reads it. Built from an ``InsertionSpec``
(``src/dextrah/program/specs/insertion.py``) and the task facts the family passes; the
scene reads nothing off ``env.cfg``.

- ``board`` — ``FixtureSourceNode`` at the spec's fixture pose plus the sampled board XY
  offset and, when the fixture follows the table, the table's sampled translation; its
  seat is the spec's relation, so ``board.seated_object_pos`` / ``seated_object_quat`` /
  ``seated_insertion_axis`` are the env-frame seat (``specs.insertion.seat_in_env_frame``
  in floats, held equal by test). The spec's ``usd_subprim_path`` is forwarded as is,
  so one prim of the file is the fixture when it is non-empty (the power socket).
- ``obj`` — ``MeshObjectSourceNode`` on a ``MeshSpawnFrame``: free spawn at the spec's
  pose plus the sampled peg XY offset,
  the curriculum's orientation noise (``adr.object_spawn_rotation``) and, when the
  object follows the table, the table's translation; or, ``seat_object=True``, mated on
  the board's seat exactly (the seated start of the GPU smoke). The nine physics knobs
  are the spec's; the four lift spawn-centre knobs stay unset (a frame carries its pose).
  The object is the spec's own ``usd_path``, forwarded as the source's ``usd_path``:
  one file on every env, so its ``multi_object_idx_onehot`` is one column of ones. The
  builder passes no mesh library (an insertion cfg declares none) and the source refuses one
  beside a ``usd_path``, which leaves the spec as the object's one source. The spec's ``usd_subprim_path`` is forwarded as is (the
  power plug is one prim of the file it shares with its socket). With
  ``pointcloud_num_points`` / ``pointcloud_seed`` the source also publishes the object's
  local point cloud ``object_pc_local`` (none by default).
- ``spawn_offsets`` — ``SceneSpawnOffsetsNode`` about the two nominal XY positions with
  the spec's footprints and rejection sampling, its eight bounds the curriculum's
  ``scene_spawn_offsets`` group. That group is checked against the spec at
  construction: the provider's authored table (``adr.cfg.adr_custom_cfg_dict``) must
  equal ``specs.insertion.scene_spawn_adr_table(spec)`` exactly (held at its max with
  ``spawn_at_max``, ``specs.insertion.spawn_table_at_max``) — a missing group, a
  differing or an extra parameter is refused naming it — so the sampler's bounds and the
  ``workspace`` envelope below come from the one spec and cannot drift apart. In the
  mated build (``seat_object=True``) the sampler runs with
  ``rejection_sampling_max_tries=0``: the peg takes the seat exactly, so its draw reaches
  nothing (``peg_xy_offset`` has no reader there) and the separation test is vacuous —
  the board offset is the plain uniform of the spec's ranges, never a draw conditioned
  on a phantom peg; ``rejections_exhausted`` then counts that unused pair's overlaps and
  is no signal (nothing here reads it).
- ``workspace`` — the ``TableWorkspace`` of the cell's table and the peg's spawn
  envelope over the curriculum (``specs.insertion.spawn_envelope``), widened per XY axis
  by ±the spawn reach when the object follows the table — |``table_max_trans``| plus the
  declared table pose's |delta| on that axis (``_spawn_reach_xy``; zero at the plan's
  nominal declaration) — since it spawns at nominal + offset + the table's draw while the
  box's spawn term stays at the spec nominal, so that is its reachable set. It is
  published at the declared table when a host declares one (``TableWorkspace.
  at_declared_pose``, the form the lift family applies to its own workspace: the table
  term moves, the jitter slack and the spawn term stay), so the task feeds
  ``workspace.out_of_bounds()`` straight to its success chain and cannot read a box the
  scene did not check (re-applying the row is idempotent). The scene checks the bodies
  against that same box at construction, each where the table carries it. The seat is no
  term of the box: the seat envelope over the curriculum (``specs.insertion.seat_envelope``
  in XY, ``seat_z_range`` in z — the board's spawn range, the relation rotated by the
  fixture quat at the fixture's scale range), shifted by the declared delta and widened
  by the jitter a following board rides, must lie strictly inside the box on every face
  it has, in the box's robot-base frame, else the build is refused naming the face — a
  correctly seated peg never terminates as out of bounds, and a mated object starts
  there. In the free build the object starts at its spawn, whose height is no term of the
  box either (its XY is the box's own hull term): the spawn, carried the same way, must
  clear the box's floor in the same frame, else the build is refused naming the face — a
  peg never starts out of bounds. The free-spawn box stays a hull term in the mated
  build: the same box for both builds, a declared superset.

Board material randomization reads ``board`` as a declared dependency: the insertion
students hand it to ``tasks/vision.py`` with the task's stated
``visual_dr.randomize_board_materials``, and ``Vision`` wires the board as the randomizer's
``fixture=`` only when that flag is true; its ``board_prim_paths`` name the shaders
(``nodes/scene/``). The RS FMB students state it true and recolour the board with the
objects.

The robot (``ground``, ``lighting``, ``articulation``) is the shared ``RobotRig``; the
table, board and object are this scene's own, in its own order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from dextrah.nodes.fixture import FixtureSourceNodeCfg, SceneSpawnOffsetsNodeCfg
from dextrah.nodes.scene.mesh_object import MeshObjectSourceNodeCfg, MeshSpawnFrame
from dextrah.nodes.scene.table import TableSourceNodeCfg, nominal_table_transform
from dextrah.program.specs.insertion import (
    SCENE_SPAWN_ADR_GROUP,
    SCENE_SPAWN_ADR_PARAMS,
    InsertionSpec,
    scene_spawn_adr_table,
    seat_envelope,
    seat_z_range,
    spawn_envelope,
    spawn_table_at_max,
)

from .robot_rig import RobotRig
from .table_workspace import TableWorkspace

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from dex_tensors.engine import Tick
    from isaaclab.assets import ArticulationCfg

    from dextrah.envs.dex_program_env import DexProgramEnv
    from dextrah.nodes.fixture import FixtureSim
    from dextrah.nodes.scene.articulation import ArticulationSim
    from dextrah.nodes.scene.mesh_object import MeshObjectSim
    from dextrah.nodes.scene.table import TableSim

    from .nodes.adr import ADRValueProviderNode

BOARD_ENTITY = "board"
"""The fixture's scene entity and the prim name under its wrapper Xform."""


class InsertionScene:
    """The insertion scene's sources, all privileged (they own Isaac Lab scene objects).

    Args:
        env: the Isaac Lab env.
        spec: the insertion spec (relation, fixture, object, scene spawn).
        tick: the sim tick the sources refresh on.
        adr: the curriculum's value provider (robot spawn noise, object orientation
            noise and the ``scene_spawn_offsets`` bounds).
        reset_robots_on_first_only: the env cfg's flag, passed to the ``RobotRig``.
        robot_cfg / renderer_type: the env cfg's robot asset and renderer
            (``scene_renderer_type``, None = headless), passed to the ``RobotRig``; the
            renderer also to the object source.
        joint_rand_lower / joint_rand_upper: per-joint reset bounds, or None.
        ground_visible: whether the ``RobotRig``'s ground draws: False for a task whose
            cameras render RGB.
        objects_dir / spawn_objects_per_env: the mesh library (None: the spec's USD is the
            object) and the env cfg's scene-setup mode (``objects.spawn_per_env``), passed to
            the object source.
        world_yaml_name: the fabric world the table pose comes from.
        table_usd: the table asset.
        table_max_trans / table_max_z_rotation: **the env cfg's** ``table.max_trans`` /
            ``table.max_z_rotation`` (metres; radians) — the per-env jitter the table
            source samples, handed to its cfg here — for the workspace envelope's
            out-of-bounds floor and, when the object follows the table, its XY widening:
            one value for both, so the floor sits under a table drawn at its lowest
            shift. A non-zero ``table_max_trans`` is
            refused unless every body follows the table — the fixture, and the object
            unless it is mated (the seat follows through the board): the node shifts the
            table on all three axes while a non-following body stays at its nominal pose,
            sunk into or floating over the top by up to that shift. The yaw is
            not keyed: it turns the table about z and leaves the top's height alone.
            A declared table pose is the other translation source, keyed through
            ``declared_table_pose`` below by the shift it declares.
        declared_table_pose: the table pose the env cfg declares, or None: the
            ``table_pose_override`` row a deploy host writes (training never sets it),
            ``declared_table_pose(cfg)`` (``table_workspace.py``) passed verbatim; one
            ``[x y z qx qy qz qw]`` row, env frame, robot base height included, the shape
            ``TableWorkspace.at_declared_pose`` and the table node read; any other shape
            is refused naming the value. The node then places the table at the row and
            publishes its translation off the world yaml's nominal as
            ``table_translation``, so a following body sits on the declared table while a
            non-following one stays at its spec nominal — refused like a sampled shift,
            keyed on that delta, exact per axis (``_declared_table_delta``: the row's xyz
            minus ``nominal_table_transform`` of this scene's ``world_yaml_name`` and the
            profile's robot base height, the node's own reference). Today's one writer,
            the sim plant (``deployment/program/sim_worker.py``), declares the plan's frozen
            nominal, which ``tasks/deploy_plan.py`` fills from the same helper: that
            delta is zero, and a nominal declaration builds with non-following bodies
            (the registered KA spec); a measured calibration of a cell would be a non-zero
            delta, the only one refused. The row's rotation is not keyed (as the yaw is
            not). The scene publishes ``workspace`` at the pose
            (``TableWorkspace.at_declared_pose``, as the lift family applies it to its
            own) — the box's table term moves, its spawn-box term does not — so the
            task reads it straight through, the free-spawn widening adds |delta|
            per XY axis (``_spawn_reach_xy``: the following spawn shifts against a fixed
            spawn term), and the seat check and the floor guard read the box at the
            declared pose with the bodies shifted by the delta: where the table term
            holds a face the delta cancels (the floor always); where the spawn term holds
            it the shift counts in the mated build only, the free build's widening carrying
            that face by |delta| too; nothing at the nominal.
        seat_object: spawn the object mated on the board's seat instead of at the
            spec's free-spawn pose. Refused with an object that follows the table (the
            seat already follows it through the board; the mesh source's own rule). The
            spawn sampler then runs without rejection: the board offset is the spec's
            plain uniform, the unused peg draw conditions nothing (module docstring).
        spawn_at_max: the curriculum's ``scene_spawn_offsets`` group is the spec's table
            held at its max (``spawn_table_at_max``): the sampler draws from the max range
            at every level. The
            group check then asks for that table instead of the annealed one.
        pointcloud_num_points / pointcloud_seed: the object's local point cloud
            (``object_pc_local``, ``(N, K, 3)``), forwarded to the mesh source, which
            requires the two together; None = none.
        articulation_io / table_io / fixture_io / object_io: the sources' ``sim_io``
            (the lift's ``LiftScene`` pattern, plus the board's); None = the real sim.
    """

    def __init__(
        self,
        env: DexProgramEnv,
        *,
        spec: InsertionSpec,
        tick: Tick,
        adr: ADRValueProviderNode,
        reset_robots_on_first_only: bool,
        robot_cfg: ArticulationCfg,
        renderer_type: str | None,
        joint_rand_lower: list[float] | None,
        joint_rand_upper: list[float] | None,
        ground_visible: bool,
        objects_dir: str | None,
        spawn_objects_per_env: bool,
        world_yaml_name: str,
        table_usd: str,
        table_max_trans: float,
        table_max_z_rotation: float,
        declared_table_pose: Sequence[Sequence[float]] | None,
        seat_object: bool = False,
        spawn_at_max: bool = False,
        pointcloud_num_points: int | None = None,
        pointcloud_seed: int | None = None,
        articulation_io: ArticulationSim | None = None,
        table_io: TableSim | None = None,
        fixture_io: FixtureSim | None = None,
        object_io: MeshObjectSim | None = None,
    ) -> None:
        if not isinstance(spec, InsertionSpec):
            raise TypeError(f"InsertionScene: spec must be an InsertionSpec; got {spec!r}")
        if seat_object and spec.object.follow_table_translation:
            raise ValueError(
                "InsertionScene: seat_object=True with ObjectSpec.follow_table_translation=True; a "
                "mated object takes the seat exactly and the seat already follows the table through "
                "the board, so the flag would reach nothing (the mesh source refuses the pair)"
            )
        declared_delta = _declared_table_delta(declared_table_pose, world_yaml_name, env)
        _check_table_following(spec, table_max_trans, seat_object, declared_delta)

        robot_rig = RobotRig(
            env,
            tick=tick,
            adr=adr,
            reset_robots_on_first_only=reset_robots_on_first_only,
            robot_cfg=robot_cfg,
            renderer_type=renderer_type,
            joint_rand_lower=joint_rand_lower,
            joint_rand_upper=joint_rand_upper,
            ground_visible=ground_visible,
            sim_io=articulation_io,
        )
        self.ground, self.lighting, self.articulation = (
            robot_rig.ground,
            robot_rig.lighting,
            robot_rig.articulation,
        )
        self.table = TableSourceNodeCfg(
            world_yaml_name=world_yaml_name,
            table_usd=table_usd,
            max_trans=table_max_trans,
            max_z_rotation=table_max_z_rotation,
            declared_pose=declared_table_pose,
        ).make(env, sim_io=table_io)

        fixture, obj, relation = spec.fixture, spec.object, spec.relation
        _check_spawn_adr_group(spec, adr.cfg.adr_custom_cfg_dict, spawn_at_max)
        self.spawn_offsets = SceneSpawnOffsetsNodeCfg(
            peg_nominal_xy=obj.spawn_position_m[:2],
            board_nominal_xy=fixture.position_m[:2],
            peg_footprint_xy_size=obj.footprint_xy_m,
            board_footprint_xy_size=fixture.footprint_xy_m,
            # A mated peg takes the seat exactly: its draw reaches nothing and the
            # separation test is vacuous, so the board offset is the plain uniform of
            # the spec's ranges (0 = no rejection, the node's own rule).
            rejection_sampling_max_tries=0
            if seat_object
            else spec.spawn.rejection_sampling_max_tries,
            rejection_sampling_padding=spec.spawn.rejection_sampling_padding,
        ).make(
            env,
            **{
                param: getattr(adr, f"{SCENE_SPAWN_ADR_GROUP}_{param}")
                for param in SCENE_SPAWN_ADR_PARAMS
            },
        )

        self.board = FixtureSourceNodeCfg(
            entity_name=BOARD_ENTITY,
            board_prim_name=BOARD_ENTITY,
            usd_path=fixture.usd_path,
            usd_subprim_path=fixture.usd_subprim_path,
            board_pos=fixture.position_m,
            board_rot=fixture.quat_xyzw,
            board_scale_min=fixture.scale_min,
            board_scale_max=fixture.scale_max,
            collision_enabled=fixture.collision_enabled,
            contact_offset=fixture.contact_offset,
            follow_table_translation=fixture.follow_table_translation,
            diffuse_tint=fixture.diffuse_tint,
            seat_pos_local=relation.object_position_in_fixture_m,
            seat_quat_local=relation.object_quat_in_fixture_xyzw,
            insertion_axis_local=relation.insertion_axis_local,
        ).make(
            env,
            refresh_on=tick.tick,
            xy_offset=self.spawn_offsets.board_xy_offset,
            table_translation=self.table.table_translation
            if fixture.follow_table_translation
            else None,
            sim_io=fixture_io,
        )

        physics = obj.physics
        object_cfg = MeshObjectSourceNodeCfg(
            usd_path=obj.usd_path,
            usd_subprim_path=obj.usd_subprim_path,
            newton_collider=obj.newton_collider,
            objects_dir=objects_dir,
            spawn_objects_per_env=spawn_objects_per_env,
            renderer_type=renderer_type,
            object_scale_min=obj.scale_min,
            object_scale_max=obj.scale_max,
            spawn_frame=MeshSpawnFrame(
                spawn_pos=obj.spawn_position_m,
                base_quat=obj.spawn_quat_xyzw,
                follow_table_translation=obj.follow_table_translation,
                mated_anchor=seat_object,
            ),
            object_contact_offset=physics.contact_offset,
            linear_damping=physics.linear_damping,
            angular_damping=physics.angular_damping,
            solver_position_iterations=physics.solver_position_iterations,
            solver_velocity_iterations=physics.solver_velocity_iterations,
            stabilization_threshold=physics.stabilization_threshold,
            max_depenetration_velocity=physics.max_depenetration_velocity,
            max_linear_velocity=physics.max_linear_velocity,
            max_angular_velocity=physics.max_angular_velocity,
            pointcloud_num_points=pointcloud_num_points,
            pointcloud_seed=pointcloud_seed,
        )
        if seat_object:
            object_wiring = dict(
                mated_anchor_pos=self.board.seated_object_pos,
                mated_anchor_quat=self.board.seated_object_quat,
            )
        else:
            object_wiring = dict(
                xy_offset=self.spawn_offsets.peg_xy_offset,
                spawn_rotation=adr.object_spawn_rotation,
            )
            if obj.follow_table_translation:
                object_wiring["table_translation"] = self.table.table_translation
        self.obj = object_cfg.make(env, refresh_on=tick.tick, **object_wiring, sim_io=object_io)

        center_xy, widths_xy = spawn_envelope(
            obj.spawn_position_m[:2], spec.spawn.peg_initial_range, spec.spawn.peg_max_range
        )
        if obj.follow_table_translation:
            # The object rides the table's per-env draw (nominal + offset + translation),
            # so its reachable spawn set is the curriculum envelope ± the spawn reach per
            # axis — the sampled jitter and a declared pose's delta. The declared term is
            # the box's spawn term's to carry: the family's TableWorkspace.at_declared_pose
            # moves the box's table term only, the spawn-box term stays at the spec nominal
            # while the object shifts with the table (the seat guard's caveat, below).
            reach_x, reach_y = _spawn_reach_xy(table_max_trans, declared_delta)
            widths_xy = (widths_xy[0] + 2.0 * reach_x, widths_xy[1] + 2.0 * reach_y)
        self.workspace = TableWorkspace.from_world(
            world_yaml_name,
            table_max_trans=table_max_trans,
            table_max_z_rotation=table_max_z_rotation,
            spawn_center_xy=center_xy,
            left_right_offset=0.0,  # the frame has no arm-side bias: one spawn pose per spec
            active_arms=env.profile.active_arms,
            spawn_widths_xy=widths_xy,
        )
        robot_base_z = float(env.profile.cfg.robot_base_pos[2])
        if declared_table_pose is not None:
            # The box the task's success chain reads is at the declared table, the form the
            # lift family applies to its own workspace (TableWorkspace.at_declared_pose).
            # Published so applied, the task passes `workspace` straight through and cannot
            # read a box the guards below did not check (re-applying the row is idempotent).
            self.workspace = self.workspace.at_declared_pose(
                declared_table_pose, robot_base_z=robot_base_z
            )
        # The guards check each body against that box, where the declared table carries it.
        box = self.workspace.out_of_bounds()
        shift = (0.0, 0.0, 0.0) if declared_delta is None else declared_delta
        _check_seat_in_bounds(spec, box, table_max_trans, shift, robot_base_z=robot_base_z)
        if not seat_object:
            _check_free_spawn_above_floor(
                spec, box, table_max_trans, shift[2], robot_base_z=robot_base_z
            )


def _declared_table_delta(
    declared: Sequence[Sequence[float]] | None, world_yaml_name: str, env: DexProgramEnv
) -> tuple[float, float, float] | None:
    """The declared table pose's translation off the world yaml's nominal (robot base height
    included), per axis in metres, or None when no pose is declared. The nominal is
    ``nominal_table_transform`` of the world and the profile's robot base height — the value
    the deploy plan freezes and ``TableSourceNode`` subtracts — so the plan's own row gives
    exactly zero (JSON round-trips floats exactly); exact, no tolerance: a tolerance would
    hide a calibrated shift. The shape is the one ``[x y z qx qy qz qw]`` row the table node
    and ``TableWorkspace.at_declared_pose`` read, checked before anything is read off ``env``;
    a value without a length raises its own TypeError."""
    if declared is None:
        return None
    if len(declared) != 1 or len(declared[0]) != 7:
        raise ValueError(
            "InsertionScene: declared_table_pose is None or one [x y z qx qy qz qw] row, as the "
            f"table node reads it; got {declared!r}"
        )
    x, y, z = (float(v) for v in declared[0][:3])
    nominal = nominal_table_transform(world_yaml_name, float(env.profile.cfg.robot_base_pos[2]))[0]
    return (x - nominal[0], y - nominal[1], z - nominal[2])


def _spawn_reach_xy(
    table_max_trans: float, declared_delta: tuple[float, float, float] | None
) -> tuple[float, float]:
    """How far from its nominal, per XY axis, a following free spawn can sit once the table
    is placed: the sampled jitter's |``table_max_trans``| plus the declared table pose's
    |delta| on that axis (``_declared_table_delta``; nothing without a declaration or at
    the plan's nominal row). The free-spawn widening reads it, and only it: the box's
    spawn term stays at the spec nominal under ``TableWorkspace.at_declared_pose`` while
    the object shifts with the table, so the term grows by the reach on both sides — a
    superset of the training box, never a tighter one — and holds the shifted spawn set.
    The seat check and the floor guard do not add it: they read the box at the declared
    pose with the bodies shifted by the delta (``_check_seat_in_bounds``). Absolute on
    both terms; a body that does not follow has zero reach, ``_check_table_following``
    having refused either source."""
    jitter = abs(table_max_trans)
    if declared_delta is None:
        return (jitter, jitter)
    dx, dy, _ = declared_delta
    return (jitter + abs(dx), jitter + abs(dy))


def _check_table_following(
    spec: InsertionSpec,
    table_max_trans: float,
    seat_object: bool,
    declared_delta: tuple[float, float, float] | None,
) -> None:
    """Refuse a table translation that a body does not follow: ``TableSourceNode`` moves the
    table — on all three axes by up to ``table_max_trans`` when it samples the jitter, by
    ``declared_delta`` (the declared row off the world yaml's nominal,
    ``_declared_table_delta``) when a pose is declared — while a non-following board or peg
    stays at its nominal pose, sunk into or floating over the top by that much. Keyed on the
    two translation sources only (the yaw, and a declared rotation, leave the top's height
    alone) and on the delta, not the declaration: a declared nominal — every row the deploy
    path writes today — moves nothing and builds with non-following bodies. A mated object
    takes the seat, which follows through the board."""
    causes = []
    if table_max_trans != 0.0:
        causes.append(
            f"table_max_trans={table_max_trans!r} samples the table's translation (up to "
            f"{abs(table_max_trans)} m per axis)"
        )
    if declared_delta is not None and any(d != 0.0 for d in declared_delta):
        causes.append(
            f"the declared table pose shifts the table by {declared_delta} m off the world yaml's nominal"
        )
    if not causes:
        return
    cause = " and ".join(causes)
    if not spec.fixture.follow_table_translation:
        raise ValueError(
            f"InsertionScene: {cause}, but FixtureSpec.follow_table_translation is False: the board "
            "would stay at its nominal pose while the table moves (sunk or floating); set the field, "
            "or pass table_max_trans=0.0 and declare the table at its nominal (or no pose)"
        )
    if not seat_object and not spec.object.follow_table_translation:
        raise ValueError(
            f"InsertionScene: {cause}, but ObjectSpec.follow_table_translation is False and the object "
            "is not mated (seat_object=False): the peg would spawn at its nominal height while the "
            "table moves; set the field, mate the object, or pass table_max_trans=0.0 and declare "
            "the table at its nominal (or no pose)"
        )


def _check_seat_in_bounds(
    spec: InsertionSpec,
    box: Mapping[str, float],
    table_max_trans: float,
    declared_delta: tuple[float, float, float],
    *,
    robot_base_z: float,
) -> None:
    """Refuse a seat the out-of-bounds box does not contain, on every face the box has. The
    box is the one the task hands ``OutOfBoundsNode`` (``TableWorkspace.out_of_bounds``,
    at the declared table when a host declares one): its hull is the table's footprint and
    the peg's free-spawn box in XY and the lowest tabletop under ``OOB_Z_MARGIN`` in z,
    none a term the seat enters, so a board range or a relation reaching the table's edge
    — or a relation recessed below the tabletop — would put the goal, and a mated
    object's start, outside the box and terminate a correctly seated peg with no error.
    The seat envelope over the curriculum (``specs.insertion.seat_envelope`` in XY,
    ``seat_z_range`` in z: the board's spawn range, the relation rotated by the fixture
    quat at the fixture's scale range) is checked where a following board carries it:
    shifted by the declared pose's ``declared_delta`` (zero without a declaration or at
    the plan's nominal) and widened per axis by the sampled jitter |``table_max_trans``|
    the board rides inside a box fixed at the table's worst case (both zero for a fixed
    board, by ``_check_table_following``); it must lie strictly inside the box. The box is
    in the robot-base frame (the yaml table pose; the object-state node subtracts the base
    height before ``OutOfBoundsNode`` compares) and the spec's fixture pose is the env
    frame, so ``robot_base_z`` moves the seat into the box's frame. The box's table term
    carries the jitter and moves with the declared table (``at_declared_pose``), so on a
    face it holds — the floor always — jitter and delta cancel and the verdict is the
    nominal seat against the nominal table's edge or top under the margin. On a face the
    spawn term holds the shift counts in the mated build only: its spawn term is the peg's
    free-spawn box at the spec nominal, unwidened (the mated object does not follow, and
    ``_check_table_following`` admits no other non-following body under a shift), so a
    calibrated table carrying the seat toward such a face is refused exactly when the seat
    would leave the box. In the free build both bodies follow and the widening
    (``_spawn_reach_xy``) carries the spawn-held face by |delta| as well, so the delta
    cancels there too and the verdict is the nominal one on every face. A refusal, not a
    wider box: the workspace is one spawn box, and a seat past the table's edge or under
    its top is a spec error."""
    (cx, cy), (wx, wy) = seat_envelope(spec)
    z_lo, _ = seat_z_range(spec)
    dx, dy, dz = declared_delta
    jitter = abs(table_max_trans)
    seat = dict(
        x_min=cx + dx - wx / 2.0 - jitter,
        x_max=cx + dx + wx / 2.0 + jitter,
        y_min=cy + dy - wy / 2.0 - jitter,
        y_max=cy + dy + wy / 2.0 + jitter,
        z_min=z_lo + dz - jitter - robot_base_z,
    )
    uncovered = sorted(set(box) - set(seat))
    if uncovered:
        raise ValueError(
            "InsertionScene: the out-of-bounds box has faces the seat envelope does not cover: "
            f"{uncovered} — extend _check_seat_in_bounds with the box"
        )
    outside = [
        f"{face}: seat reaches {seat[face]:.4f}, box {box[face]:.4f}"
        for face in box
        if (seat[face] <= box[face] if face.endswith("min") else seat[face] >= box[face])
    ]
    if outside:
        raise ValueError(
            "InsertionScene: the seat envelope over the curriculum (the board's spawn range, the "
            "relation at the fixture's scale range, where the table carries a following board: "
            "its declared pose's delta ± its jitter) is not inside the out-of-bounds box on "
            + "; ".join(outside)
            + " — a seated "
            "peg would terminate as out of bounds; shrink the board spawn range or move the fixture "
            "onto the table"
        )


def _check_free_spawn_above_floor(
    spec: InsertionSpec,
    box: Mapping[str, float],
    table_max_trans: float,
    declared_dz: float,
    *,
    robot_base_z: float,
) -> None:
    """Refuse a free spawn the out-of-bounds floor does not clear. In the free build the
    object starts at ``ObjectSpec.spawn_position_m`` plus its sampled XY offset and, for a
    following object, the table's draw; a start under ``out_of_bounds()["z_min"]`` is
    terminated by ``OutOfBoundsNode`` on every env's first step with no error. The floor is
    the one face to check: in XY the box is the hull of the spawn envelope (widened by the
    spawn reach for a following object, ``_spawn_reach_xy``) plus ``OOB_XY_MARGIN``, so
    the spawn is inside by construction. The start is checked where the table carries a
    following object, as the seat guard checks the seat: shifted by the declared pose's z
    delta (``declared_dz``) and lowered by the sampled jitter |``table_max_trans``|, both
    zero for a non-following object by ``_check_table_following``. The box is the task's
    (``_check_seat_in_bounds``): its floor carries the jitter and moves with the declared
    table, so both cancel and the verdict is the nominal spawn against the nominal
    tabletop under ``OOB_Z_MARGIN``; a declared pose reaches it only through a declared
    rotation, which lowers the box's floor to the tilted top's lowest corner.
    ``robot_base_z`` moves the env-frame spawn into the box's robot-base frame. A mated
    object starts at the seat (``_check_seat_in_bounds``) and its free-spawn height is
    unused, so the mated build does not run this guard."""
    floor = box["z_min"]
    spawn_z = spec.object.spawn_position_m[2] + declared_dz - abs(table_max_trans) - robot_base_z
    if spawn_z <= floor:
        raise ValueError(
            "InsertionScene: the object's free spawn (ObjectSpec.spawn_position_m, where the table "
            "carries a following object: its declared pose's z delta, less its jitter) is not "
            "inside the out-of-bounds box on "
            f"z_min: spawn reaches {spawn_z:.4f}, box {floor:.4f} — the peg would start out of "
            "bounds and every env would terminate on its first step; raise the spawn above the "
            "tabletop"
        )


def _check_spawn_adr_group(
    spec: InsertionSpec,
    adr_custom_cfg_dict: dict[str, dict[str, tuple[float, float]]] | None,
    spawn_at_max: bool,
) -> None:
    """Refuse a curriculum whose ``scene_spawn_offsets`` group is not exactly
    ``scene_spawn_adr_table(spec)`` (held at its max under ``spawn_at_max``): the sampler's
    bounds and the workspace envelope must come from the one spec."""
    expected = scene_spawn_adr_table(spec)
    if spawn_at_max:
        expected = spawn_table_at_max(expected)
    authored = (adr_custom_cfg_dict or {}).get(SCENE_SPAWN_ADR_GROUP)
    if authored is None:
        raise ValueError(
            f"InsertionScene: the curriculum has no {SCENE_SPAWN_ADR_GROUP!r} ADR group; register "
            f"scene_spawn_adr_table(spec) under it"
        )
    for param, want in expected.items():
        got = authored.get(param)
        if got is None or tuple(float(v) for v in got) != want:
            raise ValueError(
                f"InsertionScene: ADR group {SCENE_SPAWN_ADR_GROUP!r} parameter {param!r} is {got!r}, "
                f"but the spec's spawn table gives {want!r} under "
                f"env.scene_spawn.full_from_start={spawn_at_max}; a run that flips the flag restates "
                f"every pair of the group"
            )
    extra = sorted(set(authored) - set(expected))
    if extra:
        raise ValueError(
            f"InsertionScene: ADR group {SCENE_SPAWN_ADR_GROUP!r} has parameters the spec does not define: "
            f"{extra}; the group is exactly scene_spawn_adr_table(spec)"
        )
