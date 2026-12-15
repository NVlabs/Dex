"""The articulation source on a profile that lists a subset of the simulation's joints.

The Droid simulates 13 joints, its 8 profile joints plus 5 Robotiq mimic joints that PhysX's
mimic constraints drive. The node reads only the profile's joints and writes them plus, at a
reset, the mimics on their constraint (its actuated
joints), publishes ``measured_joint_torque`` with one column per profile joint in PhysX joint
order, and resolves the Newton wrench projection over the same subset. Fakes stand in for
Isaac Lab's articulation and joint-wrench sensor (no Kit), patched into Isaac Lab for the
node's real ``setup_scene``. The simulation order interleaves the mimics with the profile's
joints and puts the gripper joint before two arm joints, and the Newton cases report a PhysX
order of their own, so a node that writes full width or confuses the profile, simulation and
PhysX orders fails here. A full profile in a permuted order keeps the spawn draws and the
torque columns it had before the subset handling.
"""

from __future__ import annotations

from types import SimpleNamespace

import isaaclab.assets
import isaaclab.sensors
import pytest
import torch
import warp as wp
from dex_tensors.engine import Tick, build, external
from isaaclab.assets import ArticulationCfg

from dextrah.nodes.scene.articulation import ArticulationSourceNodeCfg, profile_sim_joint_indices
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.bases import Info

N = 4
PROFILE = [f"panda_joint{i}" for i in range(1, 8)] + ["robotiq_finger_joint"]
HOME = [0.0, 0.1, 0.0, -1.5124, 0.0, 1.5157, 0.2, 0.3]
MIMICS = [
    "robotiq_right_outer_knuckle_joint",
    "robotiq_left_inner_finger_joint",
    "robotiq_right_inner_finger_joint",
    "robotiq_left_inner_finger_knuckle_joint",
    "robotiq_right_inner_finger_knuckle_joint",
]
SIM = [
    "panda_joint1",
    "robotiq_left_inner_finger_joint",
    "panda_joint2",
    "panda_joint3",
    "robotiq_right_outer_knuckle_joint",
    "panda_joint4",
    "panda_joint5",
    "robotiq_finger_joint",
    "panda_joint6",
    "robotiq_right_inner_finger_joint",
    "panda_joint7",
    "robotiq_left_inner_finger_knuckle_joint",
    "robotiq_right_inner_finger_knuckle_joint",
]
# The Droid's URDF mimic constraints, {mimic_joint: (parent_joint, multiplier, offset)}.
MIMIC_MULTIPLIERS = [-1.0, -1.0, 1.0, 1.0, -1.0]
MIMIC_JOINTS = {
    name: ("robotiq_finger_joint", multiplier, 0.0)
    for name, multiplier in zip(MIMICS, MIMIC_MULTIPLIERS, strict=True)
}
# The profile's joints in profile order, and in simulation order (the torque's columns).
ACTUATED = [SIM.index(name) for name in PROFILE]
ACTUATED_SIM_ORDER = sorted(ACTUATED)
MIMIC_COLUMNS = [SIM.index(name) for name in MIMICS]
# The asset's joint state before any write, and the value of a never-written target.
ASSET_Q = 0.125
UNWRITTEN = float("nan")
LOWER_M, UPPER_M = -2.0, 2.0
POS_NOISE, VEL_NOISE = 0.2, 0.5


def _rows(env_ids) -> torch.Tensor | slice:
    return slice(None) if env_ids is None else torch.as_tensor(env_ids).long()


def _write(buffer: torch.Tensor, value: torch.Tensor, joint_ids, env_ids) -> None:
    """Isaac Lab's index write: ``value`` is (rows, joints) for the selected rows and joints."""
    rows = _rows(env_ids)
    if joint_ids is None:
        buffer[rows] = value
        return
    cols = torch.as_tensor(joint_ids).long()
    if isinstance(rows, slice):
        buffer[:, cols] = value
    else:
        buffer[rows.unsqueeze(1), cols] = value


class FakeArticulation:
    """Isaac Lab's Articulation for one robot: joint state, limits and solver forces from
    buffers in simulation order. A write lands in the selected rows and joints only."""

    def __init__(self, joint_names: list[str]) -> None:
        n, j = N, len(joint_names)
        self.joint_names = list(joint_names)
        self.num_instances, self.num_joints = n, j
        limits = torch.stack([torch.full((n, j), LOWER_M), torch.full((n, j), UPPER_M)], dim=-1)
        self.data = SimpleNamespace(
            joint_pos=torch.full((n, j), ASSET_Q),
            joint_vel=torch.full((n, j), ASSET_Q),
            joint_pos_limits=limits,
        )
        self.projected_joint_forces = torch.zeros(n, j)
        self.root_view = SimpleNamespace(
            get_dof_limits=lambda: wp.from_torch(limits),
            get_dof_projected_joint_forces=lambda: wp.from_torch(self.projected_joint_forces),
        )
        self._ALL_INDICES = wp.from_torch(torch.arange(n, dtype=torch.int32))
        self.target_pos = torch.full((n, j), UNWRITTEN)
        self.target_vel = torch.full((n, j), UNWRITTEN)
        self.actuators = SimpleNamespace(
            target_command=SimpleNamespace(
                set_position_index=lambda *, value, env_ids=None, joint_ids=None: _write(
                    self.target_pos, value, joint_ids, env_ids
                ),
                set_velocity_index=lambda *, value, env_ids=None, joint_ids=None: _write(
                    self.target_vel, value, joint_ids, env_ids
                ),
            )
        )

    def write_joint_position_to_sim_index(self, *, position, joint_ids=None, env_ids=None) -> None:
        _write(self.data.joint_pos, position, joint_ids, env_ids)

    def write_joint_velocity_to_sim_index(self, *, velocity, joint_ids=None, env_ids=None) -> None:
        _write(self.data.joint_vel, velocity, joint_ids, env_ids)


class FakeJointWrenchSensor:
    """Isaac Lab's JointWrenchSensor: one incoming wrench per body, bodies in sensor order."""

    def __init__(self, body_names: list[str]) -> None:
        self.body_names = list(body_names)
        shape = (N, len(body_names), 3)
        self.data = SimpleNamespace(force=torch.zeros(shape), torque=torch.zeros(shape))


def _child(joint: str) -> str:
    return f"{joint}_child"


# A full profile in a permuted simulation order, for the backends' full-profile pins.
FULL = ["j0", "j1", "j2", "j3"]
FULL_SIM = ["j2", "j0", "j3", "j1"]
FULL_HOME = [0.1, -0.2, 0.3, 1.9]
# Each URDF joint's axis, distinct per joint so a projection onto the wrong joint shows.
AXES = {
    name: tuple(
        float(v) for v in torch.nn.functional.normalize(torch.tensor([1.0, i, -0.5 * i]), dim=0)
    )
    for i, name in enumerate(SIM + FULL)
}


def _profile(joint_names: list[str], home: list[float]) -> SimpleNamespace:
    """The profile the node reads: its joints, home and base pose, URDF joints for every
    simulation joint (the Droid's URDF lists the mimics too) and the Droid's mimic constraints."""
    joint_map = {
        name: SimpleNamespace(child=_child(name), joint_type="revolute", axis=AXES[name])
        for name in SIM + FULL
    }
    return SimpleNamespace(
        cfg=SimpleNamespace(
            joint_names=list(joint_names),
            home_position=list(home),
            robot_base_pos=(0.0, 0.0, 0.0),
            robot_base_rot=(0.0, 0.0, 0.0, 1.0),
        ),
        urdf=SimpleNamespace(joint_map=joint_map),
        mimic_joints=MIMIC_JOINTS,
    )


def _rig(
    backend: PhysicsBackend,
    monkeypatch: pytest.MonkeyPatch,
    sim_joints: list[str] = SIM,
    profile_joints: list[str] = PROFILE,
    home: list[float] = HOME,
    physx_joints: list[str] | None = None,
):
    """The articulation node after its real ``setup_scene``, Isaac Lab's ``Articulation`` and
    ``JointWrenchSensor`` patched to the fakes (as ``install_recorder`` patches the
    articulation), and its spawn noise set. ``physx_joints`` is the PhysX joint order Isaac Lab
    reports, the simulation order unless stated. The sensor's bodies come in an order of their
    own, so the projection must map them by name. Returns the graph, the tick it refreshes on,
    the node, the fake robot and the fake sensor."""
    robot = FakeArticulation(sim_joints)
    sensor = FakeJointWrenchSensor(["base_link"] + [_child(name) for name in reversed(sim_joints)])
    monkeypatch.setattr(isaaclab.assets, "Articulation", lambda cfg: robot)
    monkeypatch.setattr(isaaclab.sensors, "JointWrenchSensor", lambda cfg: sensor)
    monkeypatch.setattr(
        isaaclab.assets,
        "get_articulation_name_ordering",
        lambda articulation, convention, kind: tuple(physx_joints or sim_joints),
    )
    env = SimpleNamespace(
        num_envs=N,
        device="cpu",
        physics_backend=backend,
        scene=SimpleNamespace(
            cloner_cfg=SimpleNamespace(clone_template="/World/envs/env_{}"),
            articulations={},
            sensors={},
            env_origins=torch.zeros(N, 3),
        ),
    )
    cfg = ArticulationSourceNodeCfg(
        reset_robots_on_first_only=False,
        robot_cfg=ArticulationCfg(
            prim_path="/World/envs/env_.*/Robot",
            spawn=SimpleNamespace(usd_path="droid.usd", collision_props=None),
        ),
    )
    with build(
        "articulation", profile=_profile(profile_joints, home), info=Info(N, "cpu")
    ) as graph:
        tick = Tick()
        pos_noise = external("spawn_pos_noise", shape=(), dtype=torch.float32)
        vel_noise = external("spawn_vel_noise", shape=(), dtype=torch.float32)
        node = cfg.make(
            env, refresh_on=tick.tick, spawn_pos_noise=pos_noise, spawn_vel_noise=vel_noise
        )
    pos_noise.set(torch.tensor(POS_NOISE))
    vel_noise.set(torch.tensor(VEL_NOISE))
    node.setup_scene()
    assert env.robot is robot
    return graph, tick, node, robot, sensor


def test_left_out_urdf_mimics_are_accepted() -> None:
    """The profile's 8 joints map to their simulation indices, in profile order, with the 5
    Robotiq mimics left out."""
    assert len(SIM) == 13 and len(PROFILE) == 8
    assert profile_sim_joint_indices(PROFILE, SIM, MIMIC_JOINTS) == ACTUATED


def test_left_out_non_mimic_is_refused() -> None:
    """A left-out joint with no mimic entry is refused by name: nothing would drive it."""
    mimics = {name: entry for name, entry in MIMIC_JOINTS.items() if name != MIMICS[0]}
    with pytest.raises(ValueError, match=f"omits simulation joints .*{MIMICS[0]}"):
        profile_sim_joint_indices(PROFILE, SIM, mimics)


def test_mimic_of_a_left_out_parent_is_refused() -> None:
    """A mimic of a joint the profile does not list is not driven by the profile's joints."""
    mimics = {**MIMIC_JOINTS, MIMICS[0]: ("robotiq_unlisted_joint", 1.0, 0.0)}
    with pytest.raises(ValueError, match=f"omits simulation joints .*{MIMICS[0]}"):
        profile_sim_joint_indices(PROFILE, SIM, mimics)


def _mimic_seed(robot, buffer: torch.Tensor) -> torch.Tensor:
    """The mimic columns a spawn seeds: multiplier times the master's value, in MIMICS order."""
    master = buffer[:, SIM.index("robotiq_finger_joint")]
    return torch.stack([master * multiplier for multiplier in MIMIC_MULTIPLIERS], dim=-1)


def test_partial_profile_writes_actuated_joints_and_seeds_the_mimics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spawn and joint targets land on the profile's joints. A spawn also seeds the mimic
    joints on their constraint, so a diverged finger does not survive a reset, while the mimics
    get no target, since PhysX's mimic constraints move them."""
    graph, _, node, robot, _ = _rig(PhysicsBackend.PHYSX, monkeypatch)
    torch.manual_seed(0)
    graph.reset()

    spawned = robot.data.joint_pos[:, ACTUATED]
    torch.testing.assert_close(
        robot.data.joint_pos[:, MIMIC_COLUMNS], _mimic_seed(robot, robot.data.joint_pos)
    )
    torch.testing.assert_close(
        robot.data.joint_vel[:, MIMIC_COLUMNS], _mimic_seed(robot, robot.data.joint_vel)
    )
    assert ((spawned - torch.tensor(HOME)).abs() <= POS_NOISE + 1e-6).all()
    assert not torch.equal(spawned, torch.tensor(HOME).expand(N, -1))  # the noise drew
    assert torch.equal(node.joint_pos, spawned)  # profile order
    assert torch.equal(node.joint_vel, robot.data.joint_vel[:, ACTUATED])
    assert torch.equal(robot.target_pos[:, ACTUATED], spawned)
    assert torch.isnan(robot.target_pos[:, MIMIC_COLUMNS]).all()
    assert torch.isnan(robot.target_vel[:, MIMIC_COLUMNS]).all()

    # a partial reset writes its rows only, the mimics of those rows with them
    before = robot.data.joint_pos.clone()
    graph.reset(torch.tensor([1, 3]))
    assert torch.equal(robot.data.joint_pos[[0, 2]], before[[0, 2]])
    assert not torch.equal(robot.data.joint_pos[[1, 3]][:, ACTUATED], before[[1, 3]][:, ACTUATED])
    torch.testing.assert_close(
        robot.data.joint_pos[:, MIMIC_COLUMNS], _mimic_seed(robot, robot.data.joint_pos)
    )

    q = torch.randn(N, len(PROFILE))
    qd = torch.randn(N, len(PROFILE))
    node.set_joint_targets(q, qd)
    assert torch.equal(robot.target_pos[:, ACTUATED], q)
    assert torch.equal(robot.target_vel[:, ACTUATED], qd)
    assert torch.isnan(robot.target_pos[:, MIMIC_COLUMNS]).all()


def test_partial_profile_measured_torque_is_profile_width(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One torque column per profile joint, the simulation's projected forces of the profile's
    joints in simulation order. The reset rows read zero."""
    graph, tick, node, robot, _ = _rig(PhysicsBackend.PHYSX, monkeypatch)
    graph.reset()
    assert torch.equal(node.measured_joint_torque, torch.zeros(N, len(PROFILE)))

    tick.step()
    robot.projected_joint_forces.copy_(torch.arange(N * len(SIM), dtype=torch.float32).view(N, -1))
    torque = node.measured_joint_torque
    assert torque.shape == (N, len(PROFILE))
    assert torch.equal(torque, robot.projected_joint_forces[:, ACTUATED_SIM_ORDER])


def _projected(sensor: FakeJointWrenchSensor, joints: list[str]) -> torch.Tensor:
    """Each joint's incoming torque about its URDF axis, read off its child body by name."""
    bodies = sensor.body_names
    return torch.stack(
        [
            (sensor.data.torque[:, bodies.index(_child(name))] * torch.tensor(AXES[name])).sum(-1)
            for name in joints
        ],
        dim=-1,
    )


def _step_wrenches(tick: Tick, sensor: FakeJointWrenchSensor) -> None:
    """A physics step: new incoming wrenches on every sensor body."""
    tick.step()
    generator = torch.Generator().manual_seed(3)
    sensor.data.force.copy_(torch.randn(sensor.data.force.shape, generator=generator))
    sensor.data.torque.copy_(torch.randn(sensor.data.torque.shape, generator=generator))


# The Droid's PhysX order as Isaac Lab reports it differs from the fake's simulation order: the
# arm joints and the gripper joint first, then the mimics. The profile's joints in PhysX order
# are therefore not their simulation order, which puts the gripper joint before panda_joint6.
PHYSX = PROFILE + MIMICS


def test_wrench_projection_resolves_over_actuated_subset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under Newton the measured torque projects each profile joint's incoming wrench onto
    its axis, one column per profile joint in PhysX joint order. The mimics are not
    projected."""
    graph, tick, node, _, sensor = _rig(PhysicsBackend.NEWTON, monkeypatch, physx_joints=PHYSX)
    graph.reset()
    _step_wrenches(tick, sensor)
    torque = node.measured_joint_torque
    assert torque.shape == (N, len(PROFILE))
    physx_order = [name for name in PHYSX if name in PROFILE]
    assert physx_order != [SIM[i] for i in ACTUATED_SIM_ORDER]
    torch.testing.assert_close(torque, _projected(sensor, physx_order))


def test_wrench_projection_refuses_a_profile_joint_physx_lacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    physx = [name for name in PHYSX if name != "panda_joint4"]
    graph, _, _, _, _ = _rig(PhysicsBackend.NEWTON, monkeypatch, physx_joints=physx)
    with pytest.raises(ValueError, match=r"profile joints \['panda_joint4'\] are not PhysX joints"):
        graph.reset()


def test_full_profile_keeps_the_spawn_draws_and_the_torque_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A full profile in a permuted order: the spawn draws one noise sample per simulation
    joint in simulation order, as the full-width write did, and the torque passes the
    projected forces through in simulation order."""
    graph, tick, node, robot, _ = _rig(PhysicsBackend.PHYSX, monkeypatch, FULL_SIM, FULL, FULL_HOME)
    torch.manual_seed(7)
    graph.reset()

    torch.manual_seed(7)
    actuated = [FULL_SIM.index(name) for name in FULL]
    dof_pos = POS_NOISE * 2.0 * (torch.rand(N, 4) - 0.5)
    dof_pos[:, actuated] += torch.tensor(FULL_HOME)
    dof_pos[:, actuated] = dof_pos[:, actuated].clamp(LOWER_M, UPPER_M)
    dof_vel = VEL_NOISE * 2.0 * (torch.rand(N, 4) - 0.5)
    assert torch.equal(robot.data.joint_pos, dof_pos)
    assert torch.equal(robot.data.joint_vel, dof_vel)
    assert torch.equal(node.joint_pos, dof_pos[:, actuated])

    tick.step()
    robot.projected_joint_forces.copy_(torch.arange(N * 4, dtype=torch.float32).view(N, -1))
    assert torch.equal(node.measured_joint_torque, robot.projected_joint_forces)


def test_full_profile_newton_torque_keeps_physx_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """A full profile under Newton: the torque columns are every joint in PhysX order, which
    here differs from both the profile order and the simulation order."""
    physx = ["j1", "j3", "j0", "j2"]
    graph, tick, node, _, sensor = _rig(
        PhysicsBackend.NEWTON, monkeypatch, FULL_SIM, FULL, FULL_HOME, physx_joints=physx
    )
    graph.reset()
    _step_wrenches(tick, sensor)
    torch.testing.assert_close(node.measured_joint_torque, _projected(sensor, physx))
