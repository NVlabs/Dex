"""Deploy-mode build (DeployBuild + InertNode + pin cuts + touch).

The contract under test: the SAME builder code, run with
``build(deploy=DeployBuild(process, members))``, constructs only the member
nodes for real; every other cfg-made node (and every requires_env node)
registers as an InertNode that emits wiring refs at build and is a no-op /
loud-on-unpinned-read at run. Declared cuts are supplied with pin();
per-tick input updates are copy_ + touch(). The per-process tick literally
calls the training entry functions, so stateful sequencing matches training
by construction — verified here as bitwise parity between a full build and
the two deploy builds driven by the recorded cut streams.
"""

from dataclasses import dataclass

import pytest
import torch

from dex_tensors.engine import (
    DeployBuild,
    Feedback,
    GraphError,
    IdempotentStatefulNode,
    InertNode,
    Node,
    NodeCfg,
    OutTensor,
    ProgressiveStatefulNode,
    Tick,
    build,
    external,
    pin,
    touch,
)

CONSTRUCTED = []  # real-class construction log (inertness evidence)


class ScaleNode(Node):
    def __init__(self, cfg, *, x):
        CONSTRUCTED.append(type(self).__name__)
        self.x = x
        self.out = OutTensor()

    def compute(self):
        self.out = self.x * self.cfg.gain


@dataclass(kw_only=True)
class ScaleCfg(NodeCfg):
    class_type = ScaleNode
    gain: float


class SumNode(Node):
    """obs = a + b + c (c arrives via Feedback — the fabric readback)."""

    def __init__(self, cfg, *, a, b, c):
        CONSTRUCTED.append(type(self).__name__)
        self.a = a
        self.b = b
        self.c = c
        self.out = OutTensor()

    def compute(self):
        self.out = self.a + self.b + self.c


@dataclass(kw_only=True)
class SumCfg(NodeCfg):
    class_type = SumNode


class HoldNode(ProgressiveStatefulNode):
    """last_actions: held copy of the action, advanced by an explicit step."""

    def __init__(self, cfg, *, u):
        CONSTRUCTED.append(type(self).__name__)
        self.u = u
        self.held = OutTensor()

    def reset(self, env_ids=None):
        self.held = torch.zeros(3)

    def step(self):
        self.held = self.u


@dataclass(kw_only=True)
class HoldCfg(NodeCfg):
    class_type = HoldNode


class FilterNode(ProgressiveStatefulNode):
    """The 'fabric': q' = (1-a) q + a u."""

    def __init__(self, cfg, *, u):
        CONSTRUCTED.append(type(self).__name__)
        self.u = u
        self.q = OutTensor()

    def reset(self, env_ids=None):
        self.q = torch.zeros(3)

    def step(self):
        a = self.cfg.alpha
        self.q = (1 - a) * self.q + a * self.u


@dataclass(kw_only=True)
class FilterCfg(NodeCfg):
    class_type = FilterNode
    alpha: float


class MirrorNode(IdempotentStatefulNode):
    """The 'sim encoder' (privileged): mirrors world.q; receives the
    deployed targets through a plain method, like set_joint_targets."""

    requires_env = True

    def __init__(self, cfg, env):
        CONSTRUCTED.append(type(self).__name__)
        self.world = env
        self.q = OutTensor()

    def reset(self, env_ids=None):
        self.q = self.world.q.clone()

    def refresh(self):
        self.q = self.world.q

    def write_targets(self, v):
        self.world.targets = v


@dataclass(kw_only=True)
class MirrorCfg(NodeCfg):
    class_type = MirrorNode


class World:
    def __init__(self):
        self.q = torch.tensor([0.1, 0.2, 0.3])
        self.targets = None


class MiniTask:
    """Structure mirrors LiftTask: sensors (privileged mirror -> noise),
    policy chain (last_actions, obs, action_map), fabric chain (filt,
    down), a direct-built sim Tick, and entries that interleave explicit
    step()s with reads exactly the way the real hooks do."""

    def __init__(self, world):
        self.action = external("action", shape=(3,))
        filt_q_fb = Feedback()
        self.mirror = MirrorCfg().make(world)
        self.noise = ScaleCfg(gain=1.0).make(x=self.mirror.q)
        self.last_actions = HoldCfg().make(u=self.action)
        self.obs = SumCfg().make(
            a=self.noise.out,
            b=self.last_actions.held,
            c=filt_q_fb,
        )
        self.action_map = ScaleCfg(gain=2.0).make(x=self.action)
        self.filt = FilterCfg(alpha=0.5).make(u=self.action_map.out)
        filt_q_fb.connect(self.filt.q)
        self.down = ScaleCfg(gain=3.0).make(x=self.filt.q)
        self.sim_tick = Tick()

    # entries (the training hooks) --------------------------------------

    def pre_physics_step(self, actions):
        self.action.set(actions)
        self.last_actions.step()
        self.filt.step()
        self.mirror.write_targets(self.down.out)

    def apply_action(self):
        self.sim_tick.step()

    def get_observations(self):
        return {"obs": self.obs.out, "teacher": self.mirror.q}


POLICY = DeployBuild("policy", {"noise", "last_actions", "obs", "action_map"})
FABRIC = DeployBuild("fabric", {"filt", "down"})


def build_task(deploy=None, world=None):
    with build("mini", deploy=deploy) as g:
        task = MiniTask(world if world is not None else World())
    return g, task


def drive_full(cycles=4):
    """Reference run: full build, obs read before the step (training
    order). Returns per-cycle records of every boundary stream."""
    world = World()
    g, task = build_task(world=world)
    g.reset()
    rec = []
    for t in range(cycles):
        fabric_q_pre = task.filt.q.clone()  # obs-time readback value
        obs = task.get_observations()["obs"].clone()
        action = torch.tensor([1.0 + t, 2.0 - t, 0.5 * t])
        task.pre_physics_step(action)
        task.apply_action()
        rec.append(
            {
                "action": action,
                "obs": obs,
                "fabric_q_pre": fabric_q_pre,
                "target": task.action_map.out.clone(),
                "filt_q": task.filt.q.clone(),
                "down": task.down.out.clone(),
                "mirror_q": world.q.clone(),
            }
        )
    return rec


class TestInertConstruction:
    def test_members_real_others_inert(self):
        CONSTRUCTED.clear()
        _, task = build_task(deploy=FABRIC)
        assert CONSTRUCTED == ["FilterNode", "ScaleNode"]  # filt, down only
        assert isinstance(task.action_map, InertNode)
        assert isinstance(task.mirror, InertNode)
        assert not isinstance(task.filt, InertNode)

    def test_privileged_member_constructs_real_with_env(self):
        # the sim-process case: a requires_env node listed as a member
        # builds for real against the env the builder passes
        plan = DeployBuild("sim", {"mirror", "noise"})
        _, task = build_task(deploy=plan)
        assert not isinstance(task.mirror, InertNode)
        assert isinstance(task.filt, InertNode)

    def test_inert_keeps_assignment_name(self):
        g, _ = build_task(deploy=FABRIC)
        assert "action_map" in g.nodes
        assert isinstance(g.nodes["action_map"], InertNode)


class TestRunSemantics:
    def test_unpinned_inert_read_raises(self):
        g, task = build_task(deploy=FABRIC)
        g.reset()
        with pytest.raises(GraphError, match="inert.*pin"):
            task.pre_physics_step(torch.zeros(3))

    def test_inert_method_is_noop_and_sequences_args(self):
        g, task = build_task(deploy=FABRIC)
        tgt = torch.zeros(3)
        pin(g.ref("action_map.out"), tgt)
        g.reset()
        tgt.copy_(torch.ones(3))
        touch(g.ref("action_map.out"))
        # write_targets on the inert mirror evaluates down.out (the REAL
        # member pull) and discards it — the tick sequences through.
        task.pre_physics_step(torch.zeros(3))
        assert torch.allclose(task.filt.q, 0.5 * torch.ones(3))

    def test_touch_invalidates_pinned_memo(self):
        g, task = build_task(deploy=FABRIC)
        tgt = torch.zeros(3)
        pin(g.ref("action_map.out"), tgt)
        g.reset()
        task.pre_physics_step(torch.zeros(3))
        before = task.down.out.clone()
        tgt.copy_(torch.full((3,), 7.0))  # in-place: no cascade by itself
        task.filt.step()
        assert not torch.equal(task.filt.q, before)  # step read the pin live
        touch(g.ref("action_map.out"))  # cascade for stateless memos
        assert torch.equal(task.down.out, 3.0 * task.filt.q)


class TestParityWithFullBuild:
    def test_fabric_process_bitwise(self):
        rec = drive_full()
        g, task = build_task(deploy=FABRIC)
        tgt = torch.zeros(3)
        pin(g.ref("action_map.out"), tgt)
        g.reset()
        for r in rec:
            tgt.copy_(r["target"])
            touch(g.ref("action_map.out"))
            task.pre_physics_step(torch.zeros(3))  # dead action: no member reads it
            assert torch.equal(task.filt.q, r["filt_q"])
            assert torch.equal(task.down.out, r["down"])

    def test_policy_process_bitwise(self):
        rec = drive_full()
        g, task = build_task(deploy=POLICY)
        q = torch.zeros(3)
        fabric_q = torch.zeros(3)
        pin(g.ref("mirror.q"), q)
        pin(g.ref("filt.q"), fabric_q)
        g.reset()
        for r in rec:
            q.copy_(r["mirror_q"])
            touch(g.ref("mirror.q"))
            fabric_q.copy_(r["fabric_q_pre"])
            touch(g.ref("filt.q"))
            obs = task.obs.out.clone()  # obs BEFORE the step, as trained
            task.pre_physics_step(r["action"])
            assert torch.equal(obs, r["obs"])
            assert torch.equal(task.action_map.out, r["target"])


class TestProgramIntegration:
    def _program(self, g, task):
        return g.program(
            pre_physics_step=task.pre_physics_step,
            apply_action=task.apply_action,
            get_observations=task.get_observations,
            expected_steps={task.sim_tick: 2, task.last_actions: 1},
        )

    def test_audit_membership_filtered(self):
        g, task = build_task(deploy=FABRIC)
        program = self._program(g, task)  # inert last_actions entry skipped
        pin(g.ref("action_map.out"), torch.zeros(3))
        g.reset()
        task.pre_physics_step(torch.zeros(3))
        program.assert_cycle_complete()  # sim_tick (real non-member) ignored

    def test_setup_entry_subset(self):
        g, task = build_task(deploy=FABRIC)
        program = self._program(g, task)
        pin(g.ref("action_map.out"), torch.zeros(3))
        program.setup(
            warmup_args={"pre_physics_step": (torch.zeros(3),)}, entries=["pre_physics_step"]
        )
        # the caller's static frozen list may name non-members (the sim
        # tick is real but outside FABRIC): accepted and ignored; a name
        # that is no node at all is still rejected
        program.setup(
            warmup_args={"pre_physics_step": (torch.zeros(3),)},
            entries=["pre_physics_step"],
            allow_frozen=["Tick"],
        )
        with pytest.raises(GraphError, match="allow_frozen"):
            program.setup(
                warmup_args={"pre_physics_step": (torch.zeros(3),)},
                entries=["pre_physics_step"],
                allow_frozen=["nope"],
            )
        # full-entry setup also runs: get_observations' entry-level reads of
        # inert outputs yield InertValue sentinels (dead data) — but any
        # real USE of one raises with the cut message
        returns = program.setup(warmup_args={"pre_physics_step": (torch.zeros(3),)})
        from dex_tensors.engine import InertValue

        # dead values ABSORB host ops (dict packing, arithmetic, torch
        # calls) so every hook can run as dead code...
        sentinel = returns["get_observations"]["teacher"]
        assert isinstance(sentinel, InertValue)
        assert isinstance(sentinel + 1, InertValue)
        assert isinstance(sentinel.float().mean(), InertValue)
        assert isinstance(torch.cat([torch.zeros(2), sentinel]), InertValue)
        # ...but control flow on a dead value stays loud
        with pytest.raises(GraphError, match="inert"):
            bool(sentinel)
        # never-referenced attrs are sentinels too (uniform dead data)
        assert isinstance(returns["get_observations"]["obs"], InertValue)

    def test_full_build_audit_unchanged(self):
        g, task = build_task()
        program = self._program(g, task)
        g.reset()
        task.pre_physics_step(torch.zeros(3))
        from dex_tensors.engine import AuditError

        with pytest.raises(AuditError):  # sim_tick expected 2, stepped 0
            program.assert_cycle_complete()
