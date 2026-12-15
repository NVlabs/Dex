"""GraphHost preserves the live world across the adopt-seeded dry cycle.

Program.setup() runs one dry cycle of the real entries between its two
seeding passes; with seed="adopt" the seeding is read-only but the entries
are the training hooks and they write the sim (joint targets from
pre_physics_step, the object wrench from apply_action). The engine cannot
preserve a world it does not own, so the host snapshots those writes before
setup and restores them after (see graph_host.snapshot_sim_targets).
"""

from types import SimpleNamespace

import pytest
import torch

wp = pytest.importorskip("warp")

from dextrah.envs.graph_host import (  # noqa: E402
    restore_sim_targets,
    setup_preserving_world,
    snapshot_sim_targets,
)


class _Proxy:
    """Isaac Lab's ProxyArray shape: the tensor behind ``.torch``."""

    def __init__(self, t):
        self.torch = t


class _TargetCommand:
    def __init__(self, n, j):
        self._pos = torch.zeros(n, j)
        self._vel = torch.zeros(n, j)
        self._eff = torch.zeros(n, j)

    position = property(lambda self: _Proxy(self._pos))
    velocity = property(lambda self: _Proxy(self._vel))
    effort = property(lambda self: _Proxy(self._eff))

    def set_position_index(self, *, value, joint_ids=None, env_ids=None, full_data=False):
        assert full_data and joint_ids is None and env_ids is None
        self._pos.copy_(value)

    def set_velocity_index(self, *, value, joint_ids=None, env_ids=None, full_data=False):
        assert full_data
        self._vel.copy_(value)

    def set_effort_index(self, *, value, joint_ids=None, env_ids=None, full_data=False):
        assert full_data
        self._eff.copy_(value)


class _Composer:
    """The five input buffers of Isaac Lab's WrenchComposer, as warp arrays."""

    def __init__(self, n, bodies):
        for name in (
            "global_force_w",
            "global_torque_w",
            "global_force_at_com_w",
            "local_force_b",
            "local_torque_b",
        ):
            setattr(self, name, wp.zeros((n, bodies), dtype=wp.vec3f, device="cpu"))


def _env(n=3, j=4):
    robot = SimpleNamespace(
        actuators=SimpleNamespace(target_command=_TargetCommand(n, j)),
        permanent_wrench_composer=_Composer(n, 2),
    )
    obj = SimpleNamespace(permanent_wrench_composer=_Composer(n, 1))
    return SimpleNamespace(
        scene=SimpleNamespace(articulations={"robot": robot}, rigid_objects={"object": obj})
    )


def _dry_cycle_writes(env):
    """What the entries do to the sim during setup(): joint targets from the
    fabric integration of a zero action, the re-rolled object wrench."""
    tc = env.scene.articulations["robot"].actuators.target_command
    tc.set_position_index(value=torch.full_like(tc._pos, 7.0), full_data=True)
    tc.set_velocity_index(value=torch.full_like(tc._vel, -1.0), full_data=True)
    comp = env.scene.rigid_objects["object"].permanent_wrench_composer
    comp.local_force_b.fill_(wp.vec3f(9.0, 9.0, 9.0))
    comp.global_torque_w.fill_(wp.vec3f(0.5, 0.0, 0.0))


def test_snapshot_then_restore_puts_the_world_back_where_the_old_program_left_it():
    env = _env()
    tc = env.scene.articulations["robot"].actuators.target_command
    tc._pos.copy_(torch.arange(12.0).view(3, 4))  # the outgoing program's last targets
    tc._vel.fill_(0.25)
    obj = env.scene.rigid_objects["object"].permanent_wrench_composer
    obj.local_force_b.fill_(wp.vec3f(1.0, 2.0, 3.0))  # its last applied wrench

    snap = snapshot_sim_targets(env)
    _dry_cycle_writes(env)
    assert float(tc._pos[0, 0]) == 7.0  # the dry cycle did write
    restore_sim_targets(env, snap)

    assert torch.equal(tc._pos, torch.arange(12.0).view(3, 4))
    assert torch.all(tc._vel == 0.25)
    assert torch.all(tc._eff == 0.0)
    assert obj.local_force_b.numpy().tolist() == [[[1.0, 2.0, 3.0]]] * 3
    assert obj.global_torque_w.numpy().tolist() == [[[0.0, 0.0, 0.0]]] * 3


def test_snapshot_is_a_copy_not_a_view():
    env = _env()
    snap = snapshot_sim_targets(env)
    _dry_cycle_writes(env)
    assert torch.all(snap["targets"]["robot"]["position"] == 0.0)
    assert snap["wrenches"]["object"]["local_force_b"].numpy().tolist() == [[[0.0, 0.0, 0.0]]] * 3


def test_articulation_wrench_buffers_and_assets_without_a_composer_are_handled():
    env = _env()
    env.scene.rigid_objects["table"] = SimpleNamespace()  # no permanent_wrench_composer
    robot_comp = env.scene.articulations["robot"].permanent_wrench_composer
    robot_comp.global_force_w.fill_(wp.vec3f(4.0, 0.0, 0.0))
    snap = snapshot_sim_targets(env)
    assert set(snap["wrenches"]) == {"robot", "object"}
    robot_comp.global_force_w.zero_()
    restore_sim_targets(env, snap)
    assert robot_comp.global_force_w.numpy()[0, 0].tolist() == [4.0, 0.0, 0.0]


def _set_outgoing_targets(env):
    """The outgoing program's last targets and applied wrench."""
    tc = env.scene.articulations["robot"].actuators.target_command
    tc._pos.copy_(torch.arange(12.0).view(3, 4))
    tc._vel.fill_(0.25)
    env.scene.rigid_objects["object"].permanent_wrench_composer.local_force_b.fill_(
        wp.vec3f(1.0, 2.0, 3.0)
    )


class _Program:
    """A program whose setup() is the dry cycle: it writes the sim like the
    real entries do, then either returns or fails (CameraSourceNode.adopt
    raising on a stereo rig, AFTER the targets were written)."""

    def __init__(self, env, fail=False):
        self.env, self.fail, self.calls = env, fail, []

    def setup(self, **kwargs):
        self.calls.append(kwargs)
        _dry_cycle_writes(self.env)
        if self.fail:
            raise RuntimeError("adopt refused: stereo rig")


def _world_is_the_outgoing_one(env):
    tc = env.scene.articulations["robot"].actuators.target_command
    obj = env.scene.rigid_objects["object"].permanent_wrench_composer
    return (
        torch.equal(tc._pos, torch.arange(12.0).view(3, 4))
        and torch.all(tc._vel == 0.25)
        and torch.all(tc._eff == 0.0)
        and obj.local_force_b.numpy().tolist() == [[[1.0, 2.0, 3.0]]] * 3
    )


def test_carry_setup_restores_the_world_on_success_and_on_failure():
    """The carry path (seed='adopt') must not disturb the world, and a
    setup that FAILS after the dry cycle wrote the sim must not either: the
    rollback puts the outgoing program back in control of the targets it
    last set."""
    env = _env()
    _set_outgoing_targets(env)
    ok = _Program(env)
    setup_preserving_world(env, ok, carry=True, seed="adopt")
    assert ok.calls == [{"seed": "adopt"}]
    assert _world_is_the_outgoing_one(env)

    bad = _Program(env, fail=True)
    with pytest.raises(RuntimeError, match="stereo rig"):
        setup_preserving_world(env, bad, carry=True, seed="adopt")
    assert _world_is_the_outgoing_one(env)  # the failed dry cycle's writes are gone


def test_reset_setup_preserves_nothing():
    """reset respawns the world: the dry cycle's writes stay (nothing to
    put back) and no snapshot is taken."""
    env = _env()
    _set_outgoing_targets(env)
    setup_preserving_world(env, _Program(env), carry=False, seed="reset")
    tc = env.scene.articulations["robot"].actuators.target_command
    assert float(tc._pos[0, 0]) == 7.0


def test_swap_routes_setup_through_the_preserving_helper():
    """Read off the source so the host cannot drift back to a bare
    program.setup() that skips the snapshot or the restore-on-failure."""
    import inspect

    from dextrah.envs import graph_host

    src = inspect.getsource(graph_host.GraphHost.swap)
    assert "setup_preserving_world(" in src
    assert 'carry=(env_state == "carry")' in src
    assert "program.setup(" not in src


def test_env_spec_guard_rejects_a_declared_cohort_size_that_differs_from_live():
    """The guard reads the spec's own declaration, before the host sizes the
    cfg to the live stage: a builder default is a launch default (accepted,
    then overwritten); an explicit "scene.num_envs" override must equal live."""
    from dextrah.envs.graph_host import GraphHost, SwapRejected, _apply_overrides

    live_cfg = SimpleNamespace(
        cameras={},
        sim=SimpleNamespace(physics=None),
        renderer_cfg=None,
        spawns_objects_per_env=lambda: False,
    )
    host = SimpleNamespace(env=SimpleNamespace(num_envs=4096, cfg=live_cfg))
    cfg = SimpleNamespace(
        scene=SimpleNamespace(num_envs=16),
        cameras={},  # builder default
        sim=SimpleNamespace(physics=None),
        renderer_cfg=None,
        physics_reset_dwell=0,
        spawns_objects_per_env=lambda: False,
    )
    GraphHost._env_spec_guard(host, cfg, {})  # not a declaration
    _apply_overrides(cfg, {"scene.num_envs": 4096})
    GraphHost._env_spec_guard(host, cfg, {"scene.num_envs": 4096})  # equal: fine
    _apply_overrides(cfg, {"scene.num_envs": 2048})
    with pytest.raises(SwapRejected, match="num_envs 2048 != live 4096"):
        GraphHost._env_spec_guard(host, cfg, {"scene.num_envs": 2048})
    live_cfg.cameras = {"left": object()}
    with pytest.raises(SwapRejected, match="camera presence"):
        GraphHost._env_spec_guard(host, cfg, {})


def test_swap_guards_before_sizing_the_cfg_to_the_live_stage():
    """Read off the source: overrides, then the guard, then the live sizing."""
    import inspect

    from dextrah.envs import graph_host

    src = inspect.getsource(graph_host.GraphHost.swap)
    i_over = src.index("_apply_overrides(cfg, overrides)")
    i_guard = src.index("self._env_spec_guard(cfg, overrides)")
    i_size = src.index("cfg.scene.num_envs = self.env.num_envs")
    assert i_over < i_guard < i_size
