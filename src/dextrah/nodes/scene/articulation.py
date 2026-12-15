"""The articulation source: the robot's joints and links, read from and written to the sim."""

from __future__ import annotations

import functools
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple, Protocol

import numpy as np
import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.assets.tree_paths import local_path
from dextrah.compat.isaaclab_cfg import ArticulationCfg
from dextrah.newton.wrench_projection import NewtonJointWrenchProjection
from dextrah.physics.backend import PhysicsBackend
from dextrah.physics.reads import isaaclab_array_to_torch, read_joint_position_limits
from dextrah.program.bases import IdempotentPrivilegedNode

from .sim_io import backend_sim, hull_mesh_colliders, live_scene_entity, resolve_sim_io

if TYPE_CHECKING:
    from isaaclab.assets import Articulation

    from dextrah.envs.dex_program_env import DexProgramEnv


class ArticulationSim(Protocol):
    """The simulator side of ``ArticulationSourceNode``. Each operation serves
    the node it is given. Reset: ``setup`` → ``read_sim`` → ``spawn`` (then the
    node zeroes the reset rows' force channels); refresh: ``read_sim``; the
    pre-physics hook: ``set_joint_targets``."""

    def setup(self, node: ArticulationSourceNode) -> None:
        """First-reset resolution and the owned buffers (idempotent)."""

    def read_sim(self, node: ArticulationSourceNode) -> None:
        """Every env's joint state and solver forces into the node's outputs."""

    def spawn(self, node: ArticulationSourceNode, env_ids: torch.Tensor | None) -> None:
        """Spawn the reset rows and seed their joint state."""

    def set_joint_targets(
        self, node: ArticulationSourceNode, q: torch.Tensor, qd: torch.Tensor | None
    ) -> None:
        """Write the actuated joints' position (and velocity) targets."""


class IsaacArticulation:
    """``ArticulationSim``'s default: the node's own Isaac Lab reads and writes. Its
    stage side (``author``, ``bind``, ``joint_position_limits``) is PhysX's: the robot
    as its asset states it, limits from the root view."""

    backend = PhysicsBackend.PHYSX

    def author(self, node: ArticulationSourceNode, robot_cfg: ArticulationCfg) -> None:
        node._author(robot_cfg)

    def bind(self, node: ArticulationSourceNode) -> None:
        node._bind()

    def joint_position_limits(
        self, robot: Articulation, device: torch.device | str
    ) -> torch.Tensor:
        return read_joint_position_limits(robot, backend=self.backend, device=device)

    def setup(self, node: ArticulationSourceNode) -> None:
        node._ensure_setup()

    def read_sim(self, node: ArticulationSourceNode) -> None:
        node._read_sim()

    def spawn(self, node: ArticulationSourceNode, env_ids: torch.Tensor | None) -> None:
        node._spawn(env_ids)

    def set_joint_targets(
        self, node: ArticulationSourceNode, q: torch.Tensor, qd: torch.Tensor | None
    ) -> None:
        node._write_joint_targets(q, qd)


class NewtonArticulation(IsaacArticulation):
    """``ArticulationSim`` on Newton: the
    joint state, spawn and targets are Isaac Lab's backend-neutral Articulation API; the
    measured joint torque projects the incoming joint wrenches of the node's
    ``JointWrenchSensor`` onto the profile's joints, in PhysX joint order. On the
    stage, the robot's mesh colliders are convex hulls and the scene holds that
    sensor beside the robot."""

    backend = PhysicsBackend.NEWTON

    def author(self, node: ArticulationSourceNode, robot_cfg: ArticulationCfg) -> None:
        hull_mesh_colliders(robot_cfg.spawn)
        node._author(robot_cfg)
        node._author_joint_wrench(robot_cfg.prim_path)

    def bind(self, node: ArticulationSourceNode) -> None:
        node._bind()
        node._bind_joint_wrench()

    def setup(self, node: ArticulationSourceNode) -> None:
        node._ensure_setup()
        node._ensure_wrench_projection()

    def read_sim(self, node: ArticulationSourceNode) -> None:
        node._read_newton_sim()


# Each sim_io protocol's default per physics backend (resolve_sim_io).
ARTICULATION_SIMS = {
    PhysicsBackend.PHYSX: IsaacArticulation,
    PhysicsBackend.NEWTON: NewtonArticulation,
}


def profile_sim_joint_indices(
    profile_joints: list[str],
    sim_joints: list[str],
    mimic_joints: Mapping[str, tuple[str, float, float]],
) -> list[int]:
    """The simulation index of each profile joint, in profile order.

    The profile's joints are the actuated joints: every simulation joint, or a subset whose
    other joints are URDF mimics of the profile's own joints (the Droid's Robotiq mimic joints
    follow PhysX's mimic constraints), so ArticulationSourceNode writes and reads these indices
    only. `mimic_joints` has the shape of RobotProfile.mimic_joints, {mimic: (parent,
    multiplier, offset)}.

    Raises:
        ValueError: a profile joint is not a simulation joint, or the profile leaves out a
            simulation joint that is not a URDF mimic of one of its own joints.
    """
    unknown = [name for name in profile_joints if name not in sim_joints]
    if unknown:
        raise ValueError(
            f"profile joints are not simulation joints: {unknown} (simulation: {sim_joints})"
        )
    # A left-out joint nothing in the profile drives would be neither written nor moved by a
    # mimic constraint, so only a mimic of a profile joint may be left out.
    omitted = [
        name
        for name in sim_joints
        if name not in profile_joints
        and (name not in mimic_joints or mimic_joints[name][0] not in profile_joints)
    ]
    if omitted:
        raise ValueError(
            f"the profile omits simulation joints {omitted} that are not URDF mimics of its own "
            "joints: ArticulationSourceNode writes only the profile's joints, so nothing would "
            "drive them"
        )
    return [sim_joints.index(name) for name in profile_joints]


class _MimicSeed(NamedTuple):
    """The simulation joints a reset seeds on their mimic constraint: the URDF mimics the
    profile leaves out, each ``parent * multiplier + offset`` of an actuated joint."""

    ids: torch.Tensor  # (M,) int32 simulation joint indices, the sim write's selector
    parent_cols: torch.Tensor  # (M,) long, the actuated column each mimic follows
    multipliers: torch.Tensor  # (M,)
    offsets: torch.Tensor  # (M,)


class ArticulationSourceNode(IdempotentPrivilegedNode):
    """The robot articulation: owns every
    sim-read robot channel — ``joint_pos``/``joint_vel`` (reset publishes
    every env's reading, then seeds the reset rows' spawn pose), the PhysX
    solver-force channels, and the ``env_origins``
    constant (set once, held). Owns the robot scene lifecycle:
    setup_scene() creates the Isaac Lab Articulation (pre-clone prototype
    at env_0), the first reset resolves joint indices/limits from the
    robot API and allocates the buffers, refresh() re-reads joint state
    and physics forces from the sim. Every sim read and write goes through
    ``sim_io`` (an ``ArticulationSim``; None = the backend's, ``ARTICULATION_SIMS``).
    Under Newton the scene also holds the robot's ``JointWrenchSensor``, the
    measured torque's source (``NewtonArticulation``).

    The profile's joints are the actuated joints, every simulation joint or a
    subset whose other joints are URDF mimics of the profile's own joints (the
    Droid's Robotiq mimic joints follow PhysX's mimic constraints). The node
    writes and reads the actuated joints only: `joint_pos`/`joint_vel` in
    profile order, and `measured_joint_torque` one column per profile joint in
    PhysX joint order on both backends."""

    post_clone_setup = False

    def __init__(
        self,
        cfg: ArticulationSourceNodeCfg,
        env: DexProgramEnv,
        *,
        spawn_pos_noise: Ref,
        spawn_vel_noise: Ref,
        sim_io: ArticulationSim | None = None,
    ) -> None:
        self._sim_io = resolve_sim_io(
            type(self).__name__, sim_io, ArticulationSim, ARTICULATION_SIMS, env
        )
        self.env = env
        self.spawn_pos_noise = spawn_pos_noise
        self.spawn_vel_noise = spawn_vel_noise
        self.joint_pos = OutTensor()
        self.joint_vel = OutTensor()
        self.measured_joint_torque = OutTensor()
        self.env_origins = OutTensor()  # constant after setup, held
        self._is_first_reset = True
        self._setup_done = False
        self._joint_wrench = None
        self._wrench_projection = None

    @property
    def robot(self) -> Articulation:
        return self._robot

    def setup_scene(self) -> None:
        """Create the Isaac Lab Articulation and register it with the scene.

        Patches the init_state of a copy of the cfg's ``robot_cfg`` (the env
        cfg's) from the profile before creating the Articulation — the profile
        is the single source of truth for robot base transform and home joint
        positions; the env cfg keeps the asset's own init_state and spawn.
        Isaac Lab's configclass ``copy()`` is
        deep. On newton_warp a robot asset that binds UDIM albedo textures
        spawns from its machine-local baked atlas, on the copy too, so the
        run's snapshot names the source asset.
        """
        env = self.env
        pcfg = self.profile.cfg

        robot_cfg = self.cfg.robot_cfg.copy()
        robot_cfg.spawn.usd_path = local_path(robot_cfg.spawn.usd_path)
        if self.cfg.renderer_type == "newton_warp":
            from dextrah.assets.newton_visuals import (
                binds_udim_albedo,
                cached_newton_visual_asset,
            )

            # Newton Warp renders one albedo texture per mesh: a robot whose meshes bind
            # UDIM-tiled albedo (Rizon-Sharpa) spawns from its baked atlas.
            if binds_udim_albedo(robot_cfg.spawn.usd_path):
                robot_cfg.spawn.usd_path = cached_newton_visual_asset(robot_cfg.spawn.usd_path)
        robot_cfg.init_state = ArticulationCfg.InitialStateCfg(
            pos=pcfg.robot_base_pos,
            rot=pcfg.robot_base_rot,
            joint_pos={name: val for name, val in zip(pcfg.joint_names, pcfg.home_position)},
        )

        # IsaacLab 3.0 ClonePlan: author the robot prototype at env_0 and
        # record the clone group. The Articulation view stays bound to the
        # regex prim_path (/World/envs/env_.*/Robot); view discovery is
        # deferred to sim.reset() after the cloner replicates the env_0
        # subtree.
        from dextrah.nodes.scene.cloning import resolve_clone_paths

        self._spawn_path, self._destination_template = resolve_clone_paths(
            robot_cfg.prim_path, env.scene.cloner_cfg.clone_template
        )
        robot_cfg.spawn.spawn_path = self._spawn_path
        self._backend.author(self, robot_cfg)

    @functools.cached_property
    def _backend(self) -> IsaacArticulation:
        """The env's backend implementation: the stage side always comes from it; an
        injected ``sim_io`` replaces only the ``ArticulationSim`` operations."""
        return backend_sim(type(self).__name__, ArticulationSim, ARTICULATION_SIMS, self.env)

    def _author(self, robot_cfg: ArticulationCfg) -> None:
        from isaaclab.assets import Articulation

        self._robot = Articulation(robot_cfg)
        self.env.robot = self._robot
        self.env.scene.articulations[self.cfg.entity_name] = self._robot

    def _author_joint_wrench(self, prim_path: str) -> None:
        """Newton exposes no projected joint forces: the measured torque is the
        incoming joint wrench, projected (``NewtonArticulation``)."""
        from isaaclab.sensors import JointWrenchSensor, JointWrenchSensorCfg

        self._joint_wrench = JointWrenchSensor(
            JointWrenchSensorCfg(
                prim_path=prim_path, update_period=0.0, convention="incoming_joint_frame"
            )
        )
        self.env.scene.sensors[self._joint_wrench_name] = self._joint_wrench

    def bind_scene(self) -> None:
        """Swap path: reuse the live Articulation (its physics views were
        resolved at sim.reset and must not be recreated), and under Newton its
        joint-wrench sensor. Joint indices and the owned buffers re-resolve on
        this graph's first reset."""
        self._backend.bind(self)

    def _bind(self) -> None:
        self._robot = live_scene_entity(
            self.env, "articulations", self.cfg.entity_name, type(self).__name__
        )
        self.env.robot = self._robot

    def _bind_joint_wrench(self) -> None:
        self._joint_wrench = live_scene_entity(
            self.env, "sensors", self._joint_wrench_name, type(self).__name__
        )

    @property
    def _joint_wrench_name(self) -> str:
        return f"{self.cfg.entity_name}_joint_wrench"

    def clone_groups(self) -> list[tuple[list[str], str]]:
        return [([self._spawn_path], self._destination_template)]

    def _ensure_setup(self) -> None:
        """First-reset resolution: joint indices/limits from the robot API
        (available after sim.reset() populated the data buffers), the
        owned state buffers, and the env_origins constant."""
        if self._setup_done:
            return
        env = self.env
        num_envs = env.num_envs
        device = env.device
        pcfg = self.profile.cfg

        # Actuated joints + home config from the profile (single source of
        # truth)
        self._actuated_joint_names = list(pcfg.joint_names)
        self._reset_robots_on_first_only = self.cfg.reset_robots_on_first_only
        self._start_joint_pos = (
            torch.tensor(list(pcfg.home_position), dtype=torch.float, device=device)
            .unsqueeze(0)
            .expand(num_envs, -1)
            .clone()
        )
        self._start_joint_vel = torch.zeros_like(self._start_joint_pos)

        # Optional per-joint reset randomization. When both bounds are set,
        # reset() samples each joint uniformly from [lower, upper] per env
        # instead of using the profile home position.
        self._joint_rand_lower = None
        self._joint_rand_upper = None
        if self.cfg.joint_rand_lower is not None and self.cfg.joint_rand_upper is not None:
            self._joint_rand_lower = torch.tensor(
                self.cfg.joint_rand_lower, dtype=torch.float, device=device
            )
            self._joint_rand_upper = torch.tensor(
                self.cfg.joint_rand_upper, dtype=torch.float, device=device
            )

        robot = self._robot
        self._actuated_indices = profile_sim_joint_indices(
            self._actuated_joint_names, list(robot.joint_names), self.profile.mimic_joints
        )
        # The torque's columns: the actuated joints in the order the backend reports
        # forces in (PhysX's), so a full profile keeps the backend's full-width order. A
        # device tensor, because a Python list index is copied to the device on every read.
        self._torque_indices = torch.tensor(
            sorted(self._actuated_indices), dtype=torch.long, device=device
        )
        # The joint selector of the sim writes, a device tensor for the same reason: Isaac Lab
        # builds a device array from a Python list on every call.
        self._actuated_ids = torch.tensor(self._actuated_indices, dtype=torch.int32, device=device)
        self._num_sim_joints = len(robot.joint_names)
        # The simulation joints the profile leaves out are URDF mimics of its joints
        # (profile_sim_joint_indices refused anything else). A reset seeds them on their
        # constraint from the parent's reseeded value: left to the simulator they keep a
        # diverged finger's state across the reset, and the compliant mimic constraints then
        # drag the reseeded parent back out of its range, so the env never recovers.
        sim_names = list(robot.joint_names)
        mimics = [
            (sim_names.index(name), *self.profile.mimic_joints[name])
            for name in sim_names
            if name not in self._actuated_joint_names
        ]
        self._mimic_seed = None
        if mimics:
            self._mimic_seed = _MimicSeed(
                ids=torch.tensor([index for index, *_ in mimics], dtype=torch.int32, device=device),
                parent_cols=torch.tensor(
                    [self._actuated_joint_names.index(parent) for _, parent, *_ in mimics],
                    dtype=torch.long,
                    device=device,
                ),
                multipliers=torch.tensor(
                    [multiplier for *_, multiplier, _ in mimics], dtype=torch.float, device=device
                ),
                offsets=torch.tensor(
                    [offset for *_, offset in mimics], dtype=torch.float, device=device
                ),
            )
        joint_pos_limits = self._backend.joint_position_limits(robot, device)
        self._joint_lower_limits = joint_pos_limits[..., 0][:, self._actuated_indices]
        self._joint_upper_limits = joint_pos_limits[..., 1][:, self._actuated_indices]

        num_actuated = len(self._actuated_joint_names)
        self.joint_pos = torch.zeros(num_envs, num_actuated, device=device)
        self.joint_vel = torch.zeros(num_envs, num_actuated, device=device)
        self.measured_joint_torque = torch.zeros(num_envs, num_actuated, device=device)

        # env_origins: constant after scene setup (never changes)
        self.env_origins = env.scene.env_origins.clone()
        self._setup_done = True

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Publish the current sim reading for every env, then seed the reset
        rows: their spawn pose, their force channels zeroed.

        A tick arms this node's refresh and a completed reset cancels it for
        the whole node (``refresh_after_reset`` is off), while the spawn
        writes only the reset rows: on a reset step where nothing pulled the
        robot channels between the tick and the reset, every untouched env
        would otherwise serve the previous cycle's joint state and torques —
        the read is their post-step reading. The registered lifts pull the
        channels in their reward wave, before the reset, so their values do
        not move; a task that does not differs on the untouched envs' reset
        step only. The force channels of the reset rows are zeroed rather
        than read: they are PhysX solver outputs a reset does not recompute,
        so the first post-reset obs sees "no forces at spawn", not
        end-of-previous-episode values (the staleness fix)."""
        self._sim_io.setup(self)
        self._sim_io.read_sim(self)
        self._sim_io.spawn(self, env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.measured_joint_torque[ids] = 0.0

    def adopt(self) -> None:
        """Swap-continuity seed: read the robot's CURRENT sim state into the
        owned buffers instead of respawning it — the world stays exactly
        where the outgoing program left it (episodes continue mid-flight
        under the new logic). Read-only by contract, hence idempotent
        across the dry cycle's two seeding passes. Through ``sim_io``, as
        reset and refresh are."""
        self._sim_io.setup(self)
        self._sim_io.read_sim(self)

    def _spawn(self, env_ids: torch.Tensor | None) -> None:
        """Randomize and write the robot spawn state to sim, seeding
        joint_pos/joint_vel — ``IsaacArticulation.spawn``."""
        import warp as wp

        robot = self._robot
        if env_ids is None:
            # IsaacLab 3.0: _ALL_INDICES is a warp int32 array.
            env_ids = wp.to_torch(robot._ALL_INDICES)

        if self._reset_robots_on_first_only and not self._is_first_reset:
            self.joint_pos[env_ids] = isaaclab_array_to_torch(robot.data.joint_pos)[env_ids][
                :, self._actuated_indices
            ]
            self.joint_vel[env_ids] = isaaclab_array_to_torch(robot.data.joint_vel)[env_ids][
                :, self._actuated_indices
            ]
            return

        start_pos = self._start_joint_pos
        start_vel = self._start_joint_vel
        actuated = self._actuated_indices

        if self._joint_rand_lower is not None:
            selected = start_pos[env_ids]
            rand_01 = torch.rand_like(selected)
            sampled = self._joint_rand_lower + rand_01 * (
                self._joint_rand_upper - self._joint_rand_lower
            )
            start_pos = start_pos.clone()
            start_pos[env_ids] = sampled

        # ADR device scalars, broadcast into the sampled tensors (no host sync).
        joint_pos_noise = self.spawn_pos_noise
        joint_vel_noise = self.spawn_vel_noise

        # One noise draw per simulation joint, in simulation order, and each actuated
        # joint takes its own: a full profile draws what it drew when the spawn wrote
        # every joint.
        sim_shape = (len(env_ids), self._num_sim_joints)
        joint_pos_deltas = 2.0 * (
            torch.rand(sim_shape, dtype=start_pos.dtype, device=start_pos.device) - 0.5
        )
        dof_pos = torch.clamp(
            joint_pos_noise * joint_pos_deltas[:, actuated] + start_pos[env_ids],
            min=self._joint_lower_limits[0],
            max=self._joint_upper_limits[0],
        )

        joint_vel_deltas = 2.0 * (
            torch.rand(sim_shape, dtype=start_vel.dtype, device=start_vel.device) - 0.5
        )
        dof_vel = joint_vel_noise * joint_vel_deltas[:, actuated] + start_vel[env_ids]

        # The actuated joints take the draw. A joint the profile omits is a mimic of one of
        # them and is seeded on its constraint, which the simulator's mimic constraint then
        # holds. Explicit position and velocity writes replace the deprecated combined API.
        actuated_ids = self._actuated_ids
        robot.write_joint_position_to_sim_index(
            position=dof_pos, joint_ids=actuated_ids, env_ids=env_ids
        )
        robot.write_joint_velocity_to_sim_index(
            velocity=dof_vel, joint_ids=actuated_ids, env_ids=env_ids
        )
        mimic = self._mimic_seed
        if mimic is not None:
            mimic_pos = dof_pos[:, mimic.parent_cols] * mimic.multipliers + mimic.offsets
            mimic_vel = dof_vel[:, mimic.parent_cols] * mimic.multipliers
            robot.write_joint_position_to_sim_index(
                position=mimic_pos, joint_ids=mimic.ids, env_ids=env_ids
            )
            robot.write_joint_velocity_to_sim_index(
                velocity=mimic_vel, joint_ids=mimic.ids, env_ids=env_ids
            )
        robot.actuators.target_command.set_position_index(
            value=dof_pos, env_ids=env_ids, joint_ids=actuated_ids
        )
        robot.actuators.target_command.set_velocity_index(
            value=dof_vel, env_ids=env_ids, joint_ids=actuated_ids
        )

        self.joint_pos[env_ids] = dof_pos
        self.joint_vel[env_ids] = dof_vel

        self._is_first_reset = False

    def refresh(self) -> None:
        self._sim_io.read_sim(self)

    def _read_sim(self) -> None:
        """Pull fresh joint state and physics forces from the Articulation —
        ``IsaacArticulation.read_sim``."""
        import warp as wp

        self._read_joint_state()
        torch.index_select(
            wp.to_torch(self._robot.root_view.get_dof_projected_joint_forces()),
            1,
            self._torque_indices,
            out=self.measured_joint_torque,
        )

    def _read_newton_sim(self) -> None:
        """The joint state and the projected incoming joint wrenches —
        ``NewtonArticulation.read_sim``."""
        self._read_joint_state()
        data = self._joint_wrench.data
        self.measured_joint_torque.copy_(
            self._wrench_projection.project(
                data.force,
                data.torque,
                num_instances=self._robot.num_instances,
                device=self.env.device,
            )
        )

    def _read_joint_state(self) -> None:
        robot = self._robot
        # IsaacLab 3.0: asset.data.* return warp arrays; wrap reads in
        # wp.to_torch and index AFTER converting.
        self.joint_pos.copy_(
            isaaclab_array_to_torch(robot.data.joint_pos)[:, self._actuated_indices]
        )
        self.joint_vel.copy_(
            isaaclab_array_to_torch(robot.data.joint_vel)[:, self._actuated_indices]
        )

    def _ensure_wrench_projection(self) -> None:
        """At the first reset, map Newton sensor bodies onto the URDF joints' child bodies
        in the PhysX joint order the measured torque uses. The URDF supplies axis signs."""
        if self._wrench_projection is not None:
            return
        from isaaclab.assets import get_articulation_name_ordering

        physx_joints = tuple(get_articulation_name_ordering(self._robot, "physx", "joint"))
        profile_joints = self.profile.cfg.joint_names
        missing = [name for name in profile_joints if name not in physx_joints]
        if missing:
            raise ValueError(
                f"{type(self).__name__}: the profile joints {missing} are not PhysX joints {physx_joints}"
            )
        joint_names = tuple(name for name in physx_joints if name in profile_joints)
        joint_map = self.profile.urdf.joint_map
        joints = [joint_map[name] for name in joint_names]
        self._wrench_projection = NewtonJointWrenchProjection.resolve(
            sensor_body_names=self._joint_wrench.body_names,
            target_joint_names=joint_names,
            joint_child_body_names=[joint.child for joint in joints],
            joint_types=[joint.joint_type for joint in joints],
            joint_axes=[joint.axis for joint in joints],
            device=self.env.device,
        )

    # Sim writes live on the node that owns the sim object.
    def set_joint_targets(self, q: torch.Tensor, qd: torch.Tensor | None = None) -> None:
        self._sim_io.set_joint_targets(self, q, qd)

    def _write_joint_targets(self, q: torch.Tensor, qd: torch.Tensor | None) -> None:
        """``IsaacArticulation.set_joint_targets``."""
        robot = self._robot
        ids = self._actuated_ids
        robot.actuators.target_command.set_position_index(value=q, joint_ids=ids)
        if qd is not None:
            robot.actuators.target_command.set_velocity_index(value=qd, joint_ids=ids)


@dataclass(kw_only=True)
class ArticulationSourceNodeCfg(NodeCfg):
    class_type = ArticulationSourceNode
    # Scene entity key used to bind the spawned articulation.
    entity_name: str = "robot"
    # True spawns the robot on the first reset only, later resets leave it in
    # place (the deploy sim's --hold-arm, written on the env cfg before the build).
    reset_robots_on_first_only: bool
    # The robot asset (the env cfg's robot_cfg); setup_scene spawns a copy at
    # the profile's base pose and home joints.
    robot_cfg: ArticulationCfg
    # The env's renderer (renderer_cfg.renderer_type, scene_renderer_type); None = a
    # headless build. On newton_warp a robot binding UDIM albedo spawns from its atlas.
    renderer_type: str | None = None
    joint_rand_lower: list[float] | None = None  # per-joint reset randomization bounds
    # Per-joint upper reset bound in radians; paired with joint_rand_lower.
    joint_rand_upper: list[float] | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if (
            self.joint_rand_lower is not None
            and self.joint_rand_upper is not None
            and np.shape(self.joint_rand_lower) != np.shape(self.joint_rand_upper)
        ):
            raise ValueError(
                "ArticulationSourceNodeCfg.joint_rand_lower/upper must match in shape."
            )
