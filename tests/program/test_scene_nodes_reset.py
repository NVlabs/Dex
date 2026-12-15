"""The articulation source's reset publishes every env's current reading before it seeds the reset rows.

A tick arms the source's refresh and a completed ``reset()`` cancels it for the whole node
(``refresh_after_reset`` is off), while the spawn writes only the reset rows. The env runs
tick → dones → rewards → ``_reset_idx`` → obs, so on a reset step where nothing pulled the robot
channels between the tick and a partial reset, every untouched env would otherwise serve the
previous cycle's joint state and torques. The node runs its real ``setup_scene`` with Isaac Lab's
``Articulation`` class replaced by a recorder (no Kit), then its real ``reset`` and ``refresh``;
the recorder serves the joint state and solver forces from its buffers and reflects a spawn write
in them, as the live articulation's invalidated read does. The cfg under test is the one the lift
family builds for each registered task, read off its built program.

The same recorder carries the one CPU gate over a scene source's real reset wave: the task's
own program runs its dry cycle with the articulation real and every other simulator source
cut, and ``check_reset_order`` audits the reads the articulation's reset recorded.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace

import isaaclab.assets
import pytest
import torch
import warp as wp
from dex_tensors.engine import Program, Tick, build, external

from dextrah.assets.tree_paths import KUKA_ALLEGRO_USD_TREE
from dextrah.nodes.scene.articulation import ArticulationSourceNode
from dextrah.program.bases import Info
from dextrah.program.checks import check_reset_order
from tests.conftest import bind_library_trees, stand_in_pin
from tests.program.conftest import TaskCase, fake_env_for
from tests.program.cpu_boundary import apply_cpu_boundary
from tests.program.test_generic_suite import _build_case, _dry_cycle
from tests.program.test_reset_order import HELD_BINDINGS

CLONE_TEMPLATE = "/World/envs/env_{}"
# What the articulation's real reset reads from the graph: the ADR-interpolated spawn
# noise. Its refresh clock is static wiring, never a reset-stage read.
ARTICULATION_RESET_READS = frozenset(
    {"adr.robot_spawn_joint_pos_noise", "adr.robot_spawn_joint_vel_noise"}
)
# The refresh-fed channels and the setup constant, in the node's order.
CHANNELS = ("joint_pos", "joint_vel", "measured_joint_torque", "env_origins")
# The channels the read fills from the sim (``env_origins`` is the setup constant).
READ_CHANNELS = ("joint_pos", "joint_vel", "measured_joint_torque")


@contextmanager
def no_host_sync() -> Iterator[None]:
    """Forbid explicit and implicit tensor-to-host conversions during a stage."""

    def refused(self: torch.Tensor, *args, **kwargs) -> None:
        raise AssertionError("tensor-to-host synchronization")

    with pytest.MonkeyPatch.context() as patch:
        for name in ("item", "cpu", "tolist", "numpy", "__bool__", "__float__", "__int__"):
            patch.setattr(torch.Tensor, name, refused)
        yield


def _rows(env_ids: torch.Tensor | None) -> torch.Tensor | slice:
    return slice(None) if env_ids is None else env_ids


class RecordingArticulation:
    """Isaac Lab's ``Articulation`` stand-in for one robot. The USD joints are the profile's
    joints in profile order, so the node's spawn writes name every joint in order and its
    torque read passes the forces through. Serves the joint state and the solver forces
    from its buffers; a spawn write lands in ``data`` the way the live articulation's
    invalidated read does; the target writes are sinks."""

    def __init__(self, *, num_envs: int, joint_names: list[str]) -> None:
        n, j = num_envs, len(joint_names)
        self.cfg = None
        self.joint_names = list(joint_names)
        # The shape compat.isaaclab.read_joint_position_limits holds the read to.
        self.num_instances, self.num_joints = n, j
        self.data = SimpleNamespace(joint_pos=torch.zeros(n, j), joint_vel=torch.zeros(n, j))
        self.projected_joint_forces = torch.zeros(n, j)
        limits = torch.stack([torch.full((n, j), -10.0), torch.full((n, j), 10.0)], dim=-1)
        self.root_view = SimpleNamespace(
            get_dof_limits=lambda: wp.from_torch(limits),
            get_dof_projected_joint_forces=lambda: wp.from_torch(self.projected_joint_forces),
        )
        self._ALL_INDICES = wp.from_torch(torch.arange(n, dtype=torch.int32))
        self.actuators = SimpleNamespace(
            target_command=SimpleNamespace(
                set_position_index=lambda **kwargs: None, set_velocity_index=lambda **kwargs: None
            )
        )

    def construct(self, cfg) -> RecordingArticulation:
        """``Articulation(cfg)`` under the patch: keep the cfg, hand back this recorder."""
        self.cfg = cfg
        return self

    def _assert_every_joint_in_order(self, joint_ids: torch.Tensor) -> None:
        """The spawn names the joints with an int32 device tensor, and a full profile names every
        joint in order. The comparison stays on device because the stage forbids host syncs."""
        assert joint_ids.dtype == torch.int32, "an int32 device tensor, not a Python list"
        every_joint = torch.arange(self.num_joints, dtype=torch.int32, device=joint_ids.device)
        assert torch.equal(joint_ids, every_joint), "every joint, in order"

    def write_joint_position_to_sim_index(self, *, position, joint_ids=None, env_ids=None) -> None:
        self._assert_every_joint_in_order(joint_ids)
        self.data.joint_pos[_rows(env_ids)] = position

    def write_joint_velocity_to_sim_index(self, *, velocity, joint_ids=None, env_ids=None) -> None:
        self._assert_every_joint_in_order(joint_ids)
        self.data.joint_vel[_rows(env_ids)] = velocity

    def physics_step(self, *, seed: int) -> dict[str, torch.Tensor]:
        """Move every env: new joint state far from any spawn pose, new solver forces; returns
        what the read channels must now publish."""
        generator = torch.Generator().manual_seed(seed)
        for buffer, offset in (
            (self.data.joint_pos, 100.0),
            (self.data.joint_vel, 0.0),
            (self.projected_joint_forces, 0.0),
        ):
            buffer.copy_(offset + torch.randn(buffer.shape, generator=generator))
        return {
            "joint_pos": self.data.joint_pos.clone(),
            "joint_vel": self.data.joint_vel.clone(),
            "measured_joint_torque": self.projected_joint_forces.clone(),
        }


def _outputs(node: ArticulationSourceNode) -> dict[str, torch.Tensor]:
    """Pull every channel — the refresh is lazy, so the pull is the stage under the guard."""
    with no_host_sync():
        return {name: getattr(node, name).clone() for name in CHANNELS}


def install_recorder(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> RecordingArticulation:
    """Give the fake env the scene the node's real ``setup_scene`` needs and route Isaac Lab's
    ``Articulation`` to a recorder sized for the task's robot; returns the recorder."""
    n = env.num_envs
    env.scene = SimpleNamespace(
        cloner_cfg=SimpleNamespace(clone_template=CLONE_TEMPLATE),
        articulations={},
        env_origins=torch.arange(n, dtype=torch.float32).unsqueeze(1)
        * torch.tensor([[2.0, 0.0, 0.0]]),
    )
    recorder = RecordingArticulation(num_envs=n, joint_names=list(env.profile.cfg.joint_names))
    monkeypatch.setattr(isaaclab.assets, "Articulation", recorder.construct)
    return recorder


@pytest.fixture
def rig(task_case: TaskCase, monkeypatch: pytest.MonkeyPatch):
    """The task's articulation node on the recorder, after its real ``setup_scene``: the graph,
    the tick it refreshes on, the node, the recorder and the fake env."""
    bind_library_trees(
        {KUKA_ALLEGRO_USD_TREE: stand_in_pin(KUKA_ALLEGRO_USD_TREE)}, "mocked articulation spawn"
    )
    env = fake_env_for(task_case.cfg_factory())
    cfg = env.cfg.build_program(env).graph.nodes["articulation"].cfg
    n = env.num_envs
    recorder = install_recorder(env, monkeypatch)
    with build("articulation", profile=env.profile, info=Info(n, "cpu")) as graph:
        tick = Tick()
        spawn_pos_noise = external("spawn_pos_noise", shape=(), dtype=torch.float32)
        spawn_vel_noise = external("spawn_vel_noise", shape=(), dtype=torch.float32)
        node = cfg.make(
            env,
            refresh_on=tick.tick,
            spawn_pos_noise=spawn_pos_noise,
            spawn_vel_noise=spawn_vel_noise,
        )
    node.setup_scene()
    assert env.robot is recorder and env.scene.articulations[cfg.entity_name] is recorder
    assert recorder.cfg.prim_path == env.cfg.robot_cfg.prim_path
    return graph, tick, node, recorder, env


def test_partial_reset_publishes_the_current_reading_for_the_untouched_envs(rig) -> None:
    """A tick arms this node's refresh and a completed reset cancels it for the whole node, so
    on a reset step where nothing pulled the channels between the tick and the partial reset
    the untouched envs would otherwise serve the previous cycle's reading: ``reset()`` publishes
    the current reading for every env before it seeds the reset rows (red at the spawn-only
    reset: rows 1/3 stale). The reset rows publish the spawn pose the write seeded, not the
    moved reading, and zero forces though the solver's buffers hold some."""
    graph, tick, node, recorder, env = rig
    with no_host_sync():
        graph.reset()  # the first reset: setup, every env spawned
        tick.step()  # the physics step
    before = _outputs(node)
    moved = recorder.physics_step(seed=1)
    reset_ids, kept_ids = torch.tensor([0, 2]), torch.tensor([1, 3])
    for name in READ_CHANNELS:
        assert not torch.equal(before[name][kept_ids], moved[name][kept_ids]), name

    with no_host_sync():
        tick.step()  # arms the refresh; nothing pulls the channels
        graph.reset(reset_ids)  # cancels it for the whole node
    after = _outputs(node)

    for name in READ_CHANNELS:
        torch.testing.assert_close(
            after[name][kept_ids], moved[name][kept_ids], rtol=0, atol=0, msg=name
        )
    assert torch.count_nonzero(after["measured_joint_torque"][reset_ids]) == 0
    torch.testing.assert_close(
        after["joint_pos"][reset_ids], recorder.data.joint_pos[reset_ids], rtol=0, atol=0
    )
    torch.testing.assert_close(
        after["joint_vel"][reset_ids], recorder.data.joint_vel[reset_ids], rtol=0, atol=0
    )
    assert not torch.equal(after["joint_pos"][reset_ids], moved["joint_pos"][reset_ids])
    torch.testing.assert_close(after["env_origins"], env.scene.env_origins, rtol=0, atol=0)


@pytest.fixture
def audited_case_with_a_real_articulation(
    task_case: TaskCase, monkeypatch: pytest.MonkeyPatch
) -> tuple[SimpleNamespace, Program]:
    """The task's own program after its dry cycle, with the articulation real on the recorder
    (its real ``setup_scene``, ``reset``, ``refresh`` and target seams, its outputs unpinned)
    and every other simulator source cut and pinned the way the generic suite cuts it."""
    bind_library_trees(
        {KUKA_ALLEGRO_USD_TREE: stand_in_pin(KUKA_ALLEGRO_USD_TREE)}, "mocked articulation spawn"
    )
    env, program = _build_case(task_case)
    node = program.graph.nodes["articulation"]
    recorder = install_recorder(env, monkeypatch)
    node.setup_scene()
    assert env.robot is recorder
    apply_cpu_boundary(program, monkeypatch, real=(ArticulationSourceNode,))
    for key, value in task_case.cut_values(env.num_envs).items():
        if key.rpartition(".")[0] != "articulation":
            program.graph.pin(program.graph.ref(key), value)
    _dry_cycle(env, program)
    return env, program


def test_the_articulations_real_reset_wave_passes_the_reset_order_audit(
    task_case: TaskCase, audited_case_with_a_real_articulation: tuple[SimpleNamespace, Program]
) -> None:
    """The generic suite's dry cycle no-ops every simulator source's reset, so its audit never
    sees a scene source's reads. This gate runs the articulation's real reset in the task's
    own program: its reset-stage reads are on the record — the spawn noise — and resolve
    nothing re-derived onto state registered after it, with the task's held bindings
    unchanged. The other sources stay cut here: their real waves need scene stand-ins this
    suite does not have."""
    _, program = audited_case_with_a_real_articulation
    reset_reads = {
        key
        for consumer, key, stage in program.graph.observed_reads()
        if consumer == "articulation" and stage == "reset"
    }
    assert reset_reads == ARTICULATION_RESET_READS
    assert check_reset_order(program) == HELD_BINDINGS[task_case.id]
