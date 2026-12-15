"""Insertion scene sources: the kinematic fixture and the peg/board spawn offsets.

- ``FixtureSourceNode`` — the board: one kinematic
  ``RigidObject`` per env, scaled per env at authoring, reset to its cfg pose
  plus the wired offsets; every env's pose is read back after each reset,
  partial ones included, and on refresh. The
  object's seat is ONE fixture-frame relation in the cfg (``seat_pos_local``,
  ``seat_quat_local``, ``insertion_axis_local``); the node publishes it in the
  env frame as ``seated_object_pos`` / ``seated_object_quat`` /
  ``seated_insertion_axis`` from the live board pose and the per-env board
  scale, so the same cfg seats the object on any robot's board.
- ``SceneSpawnOffsetsNode`` — the peg/board XY spawn offsets, drawn at reset inside
  ADR-interpolated bounds that arrive as device scalars, with footprint-overlap
  rejection vectorised: every round redraws for the still-overlapping envs
  only, no early exit, no host sync; an env still overlapping after the last
  round keeps its last draw and is counted in ``rejections_exhausted``.

Quaternions are XYZW (Isaac Lab 3.0); the seat composes them with the
shared quaternion helpers, ``dextrah.geometry.transforms.quat_apply_xyzw`` / ``quat_mul_xyzw``
(pinned against Isaac Lab's in ``tests/program/test_keypoint_nodes.py``). The
Isaac Lab-dependent bodies (``setup_scene``, the sim writes/reads) run at the
training smokes; the offset sampler and the seat composition are pure torch,
unit-tested CPU-side.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.assets.tree_paths import local_path
from dextrah.compat.isaaclab_cfg import CollisionPropertiesCfg, RigidBodyPropertiesCfg
from dextrah.geometry.transforms import identity_quat_xyzw, quat_apply_xyzw, quat_mul_xyzw
from dextrah.nodes.scene.object_geometry import check_unit_quat, check_usd_subprim
from dextrah.nodes.scene.sim_io import (
    AuthoredAfterClone,
    AuthoredBeforeClone,
    backend_sim,
    disable_articulation_roots,
    resolve_sim_io,
)
from dextrah.physics.backend import PhysicsBackend
from dextrah.physics.reads import isaaclab_array_to_torch
from dextrah.program.bases import IdempotentPrivilegedNode

if TYPE_CHECKING:
    from isaaclab.assets import RigidObject

    from dextrah.envs.dex_program_env import DexProgramEnv

# XOR-ed into the run seed for the rejection-redraw stream (SceneSpawnOffsetsNode).
_REDRAW_STREAM_SALT = 0x5CE_E5EED


def board_prim_regex(entity_name: str, board_prim_name: str) -> str:
    """The per-env prim regex of an insertion fixture's board: the path
    ``FixtureSourceNode.setup_scene`` binds its ``RigidObject`` to and the one
    the contact sensors filter on (``contact.fixture_contact_path``),
    spelled once."""
    return f"/World/envs/env_.*/{entity_name}/{board_prim_name}"


def _check_scale_range(cfg: NodeCfg, lo_field: str, hi_field: str) -> None:
    lo, hi = float(getattr(cfg, lo_field)), float(getattr(cfg, hi_field))
    if lo <= 0.0 or hi < lo:
        raise ValueError(
            f"{type(cfg).__name__} scale range must satisfy 0 < {lo_field} <= {hi_field}, got [{lo}, {hi}]"
        )


def _sample_scale(num_envs: int, lo: float, hi: float, device: str) -> torch.Tensor:
    """Per-env uniform scale in ``[lo, hi]`` as ``(N, 1)``."""
    if lo == hi:
        return torch.full((num_envs, 1), lo, device=device)
    return torch.rand(num_envs, 1, device=device) * (hi - lo) + lo


def _tint_shaders(stage, prim_paths: tuple[str, ...], rgb: tuple[float, float, float]) -> None:
    """One-shot diffuse tint on every Shader prim under the fixture prims
    (OmniPBR ``diffuse_tint``,
    UsdPreviewSurface ``diffuseColor`` and the alternate OmniPBR export
    ``diffuse_color_constant``; a missing input is created)."""
    from pxr import Gf, Sdf, Usd, UsdShade

    tint = Gf.Vec3f(float(rgb[0]), float(rgb[1]), float(rgb[2]))
    for prim_path in prim_paths:
        for prim in Usd.PrimRange(stage.GetPrimAtPath(prim_path)):
            if prim.GetTypeName() != "Shader":
                continue
            shader = UsdShade.Shader(prim)
            for input_name in ("diffuse_tint", "diffuseColor", "diffuse_color_constant"):
                shader_input = shader.GetInput(input_name)
                if not shader_input:
                    shader_input = shader.CreateInput(input_name, Sdf.ValueTypeNames.Color3f)
                shader_input.Set(tint)


class FixtureSim(Protocol):
    """The simulator side of ``FixtureSourceNode``. Each operation serves the
    node it is given. The first reset: ``seed_scale`` → ``write_pose`` →
    ``read_sim``; later resets: ``write_pose`` → ``read_sim``; refresh:
    ``read_sim``. The node publishes the seat from the pose after each read."""

    def seed_scale(self, node: FixtureSourceNode) -> torch.Tensor:
        """The per-env authoring scale, (N, 1)."""

    def write_pose(
        self, node: FixtureSourceNode, pose: torch.Tensor, env_ids: torch.Tensor
    ) -> None:
        """Place the reset rows at ``pose`` (env frame, (n, 7) XYZW) at rest."""

    def read_sim(self, node: FixtureSourceNode) -> None:
        """Every env's board pose into ``board_pos`` / ``board_quat`` (env frame)."""


class IsaacFixture(AuthoredAfterClone):
    """``FixtureSim``'s default: the scale ``setup_scene`` drew and the node's
    own Isaac Lab write and read (kinematic root-pose writes and reads serve
    either simulator). On the stage, PhysX authors the per-env fixtures after
    cloning."""

    def seed_scale(self, node: FixtureSourceNode) -> torch.Tensor:
        return node._board_scale

    def write_pose(
        self, node: FixtureSourceNode, pose: torch.Tensor, env_ids: torch.Tensor
    ) -> None:
        node._write_pose(pose, env_ids)

    def read_sim(self, node: FixtureSourceNode) -> None:
        node._read_sim()


class NewtonFixture(AuthoredBeforeClone, IsaacFixture):
    """``FixtureSim`` on Newton: ``IsaacFixture``'s operations; on the stage, one
    scaled fixture per world authored before cloning."""


FIXTURE_SIMS = {PhysicsBackend.PHYSX: IsaacFixture, PhysicsBackend.NEWTON: NewtonFixture}


class FixtureSourceNode(IdempotentPrivilegedNode):
    """The kinematic fixture. Owns the board's sim-read
    pose (``board_pos`` / ``board_quat``, env frame), the pose it was reset to
    (``board_reset_pos``), the per-env scale baked at authoring
    (``board_scale``) and the seat derived from the live board pose and the
    cfg's fixture-frame relation: ``seated_object_pos`` (the seat translation
    scaled by the env's ``board_scale`` — the USD scale moves the hole with it),
    ``seated_object_quat`` and ``seated_insertion_axis`` (the unit insertion
    direction in the env frame; rotation and direction are scale-free).

    ``xy_offset`` (N, 2) is the scene-spawn offset added to the cfg XY at
    reset. ``table_translation``
    (N, 3) is the table's per-env translation offset, required when
    ``follow_table_translation`` and refused otherwise. The board is kinematic:
    reset writes the pose and a zero velocity, refresh re-reads the pose. The
    authoring scale, the write and the read go through ``sim_io`` (a
    ``FixtureSim``; None = the backend's, ``FIXTURE_SIMS``); the side of the
    clone the fixtures are authored on is always the env backend's. With a non-empty
    ``usd_subprim_path``, only that prim of ``usd_path`` is spawned
    (``UsdSubtreeFileCfg``).

    Board material randomization reads this node: the program
    ``VisualRandomizationNode`` takes it as its ``fixture=`` dependency and
    randomizes the shaders under ``board_prim_paths``; its
    ``randomize_board_materials`` switch without the fixture, or the fixture
    wired with the switch off, is refused at construction (no side channel).
    """

    def __init__(
        self,
        cfg: FixtureSourceNodeCfg,
        env: DexProgramEnv,
        *,
        xy_offset: Ref | None = None,
        table_translation: Ref | None = None,
        sim_io: FixtureSim | None = None,
    ) -> None:
        if cfg.follow_table_translation and table_translation is None:
            raise ValueError(
                f"{type(cfg).__name__}.follow_table_translation=True needs the "
                "table_translation input (N, 3); none was wired"
            )
        if not cfg.follow_table_translation and table_translation is not None:
            raise ValueError(
                f"{type(cfg).__name__}.follow_table_translation=False but a "
                "table_translation input was wired; it would reach nothing"
            )
        self._sim_io = resolve_sim_io(type(self).__name__, sim_io, FixtureSim, FIXTURE_SIMS, env)
        self.env = env
        self._has_xy_offset = xy_offset is not None
        self._has_table_translation = table_translation is not None
        self.xy_offset = xy_offset
        self.table_translation = table_translation
        self.board_pos = OutTensor()
        self.board_quat = OutTensor()
        self.board_reset_pos = OutTensor()
        self.board_scale = OutTensor()
        self.seated_object_pos = OutTensor()
        self.seated_object_quat = OutTensor()
        self.seated_insertion_axis = OutTensor()
        self._setup_done = False

    @functools.cached_property
    def _backend(self) -> IsaacFixture:
        """The env's backend implementation: the stage side always comes from it; an
        injected ``sim_io`` replaces only the ``FixtureSim`` operations. Resolve lazily
        so replay-only nodes do not require a live stage's physics backend."""
        return backend_sim(type(self).__name__, FixtureSim, FIXTURE_SIMS, self.env)

    @property
    def post_clone_setup(self) -> bool:
        """The side of the clone the per-env scaled prims are authored on (read by the
        env's scene setup, per instance)."""
        return self._backend.post_clone_setup

    @property
    def board(self) -> RigidObject:
        return self._board

    @property
    def board_prim_paths(self) -> tuple[str, ...]:
        """Authored prim paths, one per env — read by the visual randomizer's
        board pass at its first reset (see the class docstring); the contact
        sensors filter on ``board_prim_regex`` instead."""
        return self._board_prim_paths

    def setup_scene(self) -> None:
        """Author one kinematic, per-env scaled fixture per environment: post-clone on
        PhysX, pre-clone on Newton as one prototype per world (``clone_groups``)."""
        import isaaclab.sim as sim_utils
        from isaaclab.assets import RigidObject, RigidObjectCfg
        from isaaclab.sim.utils.stage import get_current_stage

        env = self.env
        cfg = self.cfg
        num_envs = env.num_envs

        self._board_scale = _sample_scale(
            num_envs, float(cfg.board_scale_min), float(cfg.board_scale_max), env.device
        )
        # setup_scene is not a stage: the one host read of the authoring scales.
        scales = self._board_scale[:, 0].tolist()

        # Depth-4 destinations need a defined wrapper Xform per env (the IL3
        # usd_replicate typeless-ancestor workaround the object sources use).
        for i in range(num_envs):
            sim_utils.create_prim(f"/World/envs/env_{i}/{cfg.entity_name}", "Xform")

        prim_paths = tuple(
            f"/World/envs/env_{i}/{cfg.entity_name}/{cfg.board_prim_name}" for i in range(num_envs)
        )
        stage = get_current_stage()
        for prim_path, scale in zip(prim_paths, scales, strict=True):
            spawn_kwargs = dict(
                usd_path=local_path(cfg.usd_path),
                rigid_props=RigidBodyPropertiesCfg(
                    kinematic_enabled=True,
                    disable_gravity=True,
                ),
                collision_props=CollisionPropertiesCfg(
                    collision_enabled=cfg.collision_enabled,
                    contact_offset=cfg.contact_offset,
                    rest_offset=0.0,
                ),
                scale=(scale, scale, scale),
                activate_contact_sensors=True,
            )
            if cfg.usd_subprim_path:
                # Reference only the configured fixture prim, excluding the rest of the asset.
                from dextrah.assets.usd_subtree import UsdSubtreeFileCfg

                spawn = UsdSubtreeFileCfg(source_prim_path=cfg.usd_subprim_path, **spawn_kwargs)
            else:
                spawn = sim_utils.UsdFileCfg(**spawn_kwargs)
            RigidObject(
                RigidObjectCfg(
                    prim_path=prim_path,
                    spawn=spawn,
                    init_state=RigidObjectCfg.InitialStateCfg(
                        pos=tuple(cfg.board_pos), rot=tuple(cfg.board_rot)
                    ),
                )
            )
            root_prim = stage.GetPrimAtPath(prim_path)
            if not root_prim.IsValid():
                raise ValueError(f"FixtureSourceNode: fixture prim not authored at {prim_path}")
            disable_articulation_roots(root_prim)

        regex = board_prim_regex(cfg.entity_name, cfg.board_prim_name)
        self._board = RigidObject(RigidObjectCfg(prim_path=regex, spawn=None))
        self._board_prim_paths = prim_paths
        env.scene.rigid_objects[cfg.entity_name] = self._board

        if cfg.diffuse_tint is not None:
            _tint_shaders(stage, prim_paths, cfg.diffuse_tint)

    def clone_groups(self) -> list[tuple[list[str], str]]:
        return self._backend.clone_groups(self)

    def _prototype_clone_groups(self) -> list[tuple[list[str], str]]:
        """Each env's fixture as the prototype of its own world (``AuthoredBeforeClone``)."""
        from dextrah.nodes.scene.cloning import resolve_clone_paths

        _, destination = resolve_clone_paths(
            board_prim_regex(self.cfg.entity_name, self.cfg.board_prim_name),
            self.env.scene.cloner_cfg.clone_template,
        )
        return [(list(self._board_prim_paths), destination)]

    def _ensure_setup(self) -> None:
        """First-reset allocation: the owned buffers (identity quaternions), the
        authoring scale as an output, the cfg pose and seat as device tensors."""
        if self._setup_done:
            return
        cfg = self.cfg
        num_envs = self.info.num_envs
        device = self.info.device

        self.board_pos = torch.zeros(num_envs, 3, device=device)
        self.board_quat = identity_quat_xyzw(num_envs, device)
        self.board_reset_pos = torch.zeros(num_envs, 3, device=device)
        self.board_scale = self._sim_io.seed_scale(self).clone()
        self.seated_object_pos = torch.zeros(num_envs, 3, device=device)
        self.seated_object_quat = identity_quat_xyzw(num_envs, device)
        self.seated_insertion_axis = torch.zeros(num_envs, 3, device=device)

        self._cfg_board_pos = torch.tensor(cfg.board_pos, dtype=torch.float32, device=device)
        self._cfg_board_rot = torch.tensor(cfg.board_rot, dtype=torch.float32, device=device)
        self._seat_pos_local = torch.tensor(
            cfg.seat_pos_local, dtype=torch.float32, device=device
        ).unsqueeze(0)
        self._seat_quat_local = torch.tensor(
            cfg.seat_quat_local, dtype=torch.float32, device=device
        ).unsqueeze(0)
        axis = torch.tensor(cfg.insertion_axis_local, dtype=torch.float32, device=device)
        self._insertion_axis_local = (axis / torch.linalg.vector_norm(axis)).unsqueeze(0)
        self._setup_done = True

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Place the fixture at its cfg pose plus the wired offsets and zero its
        velocity for the reset envs, then read every env's pose back and publish
        the seat.

        A tick arms this node's refresh and a completed reset cancels it for
        the whole node (``refresh_after_reset`` is off), while the write moves
        only the reset rows: on a reset step where nothing pulled the board
        channels between the tick and a partial reset, every untouched env
        would otherwise serve the previous cycle's pose and seat — the read is
        every env's live reading, the written rows included."""
        self._ensure_setup()
        device = self.info.device
        if env_ids is None:
            env_ids = torch.arange(self.info.num_envs, device=device)
        n = env_ids.shape[0]

        pose = torch.zeros(n, 7, device=device)
        pose[:, :3] = self._cfg_board_pos
        if self._has_xy_offset:
            pose[:, :2] += self.xy_offset[env_ids]
        if self._has_table_translation:
            pose[:, :3] += self.table_translation[env_ids]
        pose[:, 3:] = self._cfg_board_rot
        self.board_reset_pos[env_ids] = pose[:, :3]
        self._sim_io.write_pose(self, pose, env_ids)
        self._sim_io.read_sim(self)
        self._publish_seat()

    def _write_pose(self, pose: torch.Tensor, env_ids: torch.Tensor) -> None:
        """``IsaacFixture.write_pose``: place the kinematic board at rest in world coordinates."""
        world_pose = pose.clone()
        world_pose[:, :3] += self.env.scene.env_origins[env_ids]
        self._board.write_root_pose_to_sim_index(root_pose=world_pose, env_ids=env_ids)
        self._board.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros(env_ids.shape[0], 6, device=pose.device), env_ids=env_ids
        )

    def refresh(self) -> None:
        self._sim_io.read_sim(self)
        self._publish_seat()

    def _read_sim(self) -> None:
        """``IsaacFixture.read_sim``: every env's live world pose into the
        env-frame outputs."""
        self.board_pos.copy_(
            isaaclab_array_to_torch(self._board.data.root_pos_w) - self.env.scene.env_origins
        )
        self.board_quat.copy_(isaaclab_array_to_torch(self._board.data.root_quat_w))

    def _publish_seat(self) -> None:
        """``seated_object_pos = board_pos + R(board_quat)·(board_scale · seat_pos_local)``,
        ``seated_object_quat = board_quat ⊗ seat_quat_local``,
        ``seated_insertion_axis = R(board_quat)·insertion_axis_local`` (env frame).
        The authoring scale moves the hole with the fixture; rotation and direction
        are scale-free."""
        board_pos = self.board_pos
        board_quat = self.board_quat
        self.seated_object_pos.copy_(
            board_pos + quat_apply_xyzw(board_quat, self._seat_pos_local * self.board_scale)
        )
        self.seated_object_quat.copy_(
            quat_mul_xyzw(board_quat, self._seat_quat_local.expand_as(board_quat))
        )
        self.seated_insertion_axis.copy_(
            quat_apply_xyzw(board_quat, self._insertion_axis_local.expand_as(board_pos))
        )


@dataclass(kw_only=True)
class FixtureSourceNodeCfg(NodeCfg):
    class_type = FixtureSourceNode
    entity_name: str  # scene entity and wrapper Xform name
    board_prim_name: str  # prim under the wrapper
    usd_path: str  # fixture asset file, resolved before scene construction
    usd_subprim_path: str  # "" = the whole file, else one prim ("/World/Female")
    board_pos: tuple[float, float, float]  # env frame
    board_rot: tuple[float, float, float, float]  # XYZW
    board_scale_min: float  # 0 < min <= max
    board_scale_max: float  # dimensionless upper endpoint of the per-env scale drawn once at setup
    collision_enabled: bool  # author collision APIs for the fixture geometry
    contact_offset: float  # metres from the collision surface at which contacts begin
    follow_table_translation: bool  # True needs the table_translation input
    diffuse_tint: tuple[float, float, float] | None = None  # one-shot shader tint; None = untouched
    # The object's seat in the fixture frame — one relation for every robot's board,
    # authored at board scale 1.0 (the node scales the translation per env).
    seat_pos_local: tuple[float, float, float]
    seat_quat_local: tuple[float, float, float, float]  # XYZW
    insertion_axis_local: tuple[
        float, float, float
    ]  # non-zero; published unit-length as seated_insertion_axis

    def __post_init__(self) -> None:
        super().__post_init__()
        check_usd_subprim(self)
        check_unit_quat(self, "board_rot")
        _check_scale_range(self, "board_scale_min", "board_scale_max")
        check_unit_quat(self, "seat_quat_local")
        if not any(float(v) != 0.0 for v in self.insertion_axis_local):
            raise ValueError(
                f"{type(self).__name__}.insertion_axis_local must be a non-zero direction"
            )


class SceneSpawnOffsetsNode(IdempotentPrivilegedNode):
    """Per-env peg and board XY spawn offsets, drawn at reset. The eight bounds are the
    ADR-interpolated ``(lo, hi)`` per axis per object as 0-d device scalars.

    The initial draw uses the global RNG in order: peg x, peg y, board x, board y.
    Each value uses the closed form of CPU ``Tensor.uniform_(lo, hi)`` (``_uniform``).
    Rejection: ``rejection_sampling_max_tries`` rounds, each redrawing n fresh
    pairs from a private generator (seeded once from the run seed) and keeping
    them for the envs whose nominal-plus-offset footprints still overlap (half
    sizes plus padding, on both axes). No early exit and no host sync; the
    rounds never touch the global stream, so overlap retries cannot shift unrelated
    reset draws. Envs still overlapping after the last round
    keep their last draw and are counted in ``rejections_exhausted`` (0-d int64,
    this reset's envs). Held between resets."""

    refresh = None  # held: no sim state to re-sync

    def __init__(
        self,
        cfg: SceneSpawnOffsetsNodeCfg,
        env: DexProgramEnv,
        *,
        peg_x_lo: Ref,
        peg_x_hi: Ref,
        peg_y_lo: Ref,
        peg_y_hi: Ref,
        board_x_lo: Ref,
        board_x_hi: Ref,
        board_y_lo: Ref,
        board_y_hi: Ref,
    ) -> None:
        self.env = env
        self.peg_x_lo = peg_x_lo
        self.peg_x_hi = peg_x_hi
        self.peg_y_lo = peg_y_lo
        self.peg_y_hi = peg_y_hi
        self.board_x_lo = board_x_lo
        self.board_x_hi = board_x_hi
        self.board_y_lo = board_y_lo
        self.board_y_hi = board_y_hi
        num_envs = self.info.num_envs
        device = self.info.device
        self.peg_xy_offset = OutTensor(shape=(num_envs, 2))
        self.board_xy_offset = OutTensor(shape=(num_envs, 2))
        self.rejections_exhausted = OutTensor()
        self._peg_nominal = torch.tensor(cfg.peg_nominal_xy, dtype=torch.float32, device=device)
        self._board_nominal = torch.tensor(cfg.board_nominal_xy, dtype=torch.float32, device=device)
        peg_half = 0.5 * torch.tensor(cfg.peg_footprint_xy_size, dtype=torch.float32, device=device)
        board_half = 0.5 * torch.tensor(
            cfg.board_footprint_xy_size, dtype=torch.float32, device=device
        )
        self._separation = peg_half + board_half + float(cfg.rejection_sampling_padding)
        self._redraw_generator: torch.Generator | None = None

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        device = self.info.device
        if env_ids is None:
            env_ids = torch.arange(self.info.num_envs, device=device)
        n = env_ids.shape[0]
        if self._redraw_generator is None:
            # Derived from the run seed (torch.manual_seed) — reproducible, and
            # reading it consumes nothing from the global stream. Salted: the
            # unsalted run seed would replay the global stream, so the first
            # redraw would repeat the initial draw it is meant to replace.
            self._redraw_generator = torch.Generator(device=device)
            self._redraw_generator.manual_seed(torch.initial_seed() ^ _REDRAW_STREAM_SALT)

        peg, board = self._draw_pair(n, None)
        invalid = self._overlapping(peg, board)
        for _ in range(int(self.cfg.rejection_sampling_max_tries)):
            new_peg, new_board = self._draw_pair(n, self._redraw_generator)
            redraw = invalid.unsqueeze(-1)
            peg = torch.where(redraw, new_peg, peg)
            board = torch.where(redraw, new_board, board)
            invalid = self._overlapping(peg, board)

        self.peg_xy_offset[env_ids] = peg
        self.board_xy_offset[env_ids] = board
        self.rejections_exhausted = invalid.sum()

    def _draw_pair(
        self,
        n: int,
        generator: torch.Generator | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One draw of ``(peg_xy, board_xy)``, in order: peg x, peg y,
        board x, board y."""
        device = self.info.device
        peg = torch.stack(
            (
                _uniform(self.peg_x_lo, self.peg_x_hi, n, device, generator),
                _uniform(self.peg_y_lo, self.peg_y_hi, n, device, generator),
            ),
            dim=-1,
        )
        board = torch.stack(
            (
                _uniform(self.board_x_lo, self.board_x_hi, n, device, generator),
                _uniform(self.board_y_lo, self.board_y_hi, n, device, generator),
            ),
            dim=-1,
        )
        return peg, board

    def _overlapping(self, peg: torch.Tensor, board: torch.Tensor) -> torch.Tensor:
        """``(n,)`` bool: the two footprints at nominal-plus-offset overlap on
        both axes."""
        delta = ((self._peg_nominal + peg) - (self._board_nominal + board)).abs()
        return (delta < self._separation).all(dim=-1)


def _uniform(
    lo: torch.Tensor, hi: torch.Tensor, n: int, device: str, generator: torch.Generator | None
) -> torch.Tensor:
    """The closed form of CPU ``torch.empty(n).uniform_(lo, hi)`` from
    device-scalar bounds: ``u ~ U[0, 1)`` as the kernel's float32 draw,
    ``u·(hi - lo) + lo`` with the span in float32 and one rounding of the
    fused product-sum (accumulated in double, rounded to float32), and the
    kernel's half-open bound — a value that rounds up to ``hi`` becomes
    ``lo``. Bitwise against the kernel over 8e7 draws (torch 2.12, AVX2)."""
    u = torch.rand(n, device=device, dtype=torch.float32, generator=generator).double()
    value = (u * (hi - lo).double() + lo.double()).float()
    return torch.where(value == hi, lo, value)


@dataclass(kw_only=True)
class SceneSpawnOffsetsNodeCfg(NodeCfg):
    class_type = SceneSpawnOffsetsNode
    peg_nominal_xy: tuple[float, float]  # env frame
    board_nominal_xy: tuple[float, float]  # env frame
    peg_footprint_xy_size: tuple[float, float]  # full sizes
    board_footprint_xy_size: tuple[float, float]  # full sizes
    rejection_sampling_max_tries: int  # 0 = no rejection
    rejection_sampling_padding: float  # metres of clearance between the sampled footprints

    def __post_init__(self) -> None:
        super().__post_init__()
        if int(self.rejection_sampling_max_tries) < 0:
            raise ValueError(
                f"{type(self).__name__}.rejection_sampling_max_tries must be >= 0, "
                f"got {self.rejection_sampling_max_tries}"
            )
