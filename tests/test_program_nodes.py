"""Engine-node math against independent formulas.

Every expectation below is a formula evaluated in the test on the same
inputs — including RNG-exact checks for the
noise node (same seed, same draw order).
"""

from types import SimpleNamespace

import pytest
import torch
from dex_tensors.engine import AuditError, Tick, build, external

from dextrah.tasks.nodes.actions import LastActionsNodeCfg, RelativeActionTargetsNodeCfg
from dextrah.tasks.nodes.episode import EpisodeStateNodeCfg, TimeInSuccessNodeCfg
from dextrah.tasks.nodes.randomization import NoiseNodeCfg
from dextrah.tasks.nodes.rewards import (
    ExpRewardNodeCfg,
    QuadPenaltyNodeCfg,
    RewardAggregatorNodeCfg,
    TrueObjectiveNodeCfg,
)
from dextrah.tasks.nodes.scalar import BoolAndNodeCfg
from dextrah.tasks.nodes.success import (
    InSuccessRegionNodeCfg,
    NonFiniteStateNodeCfg,
    ObjectStateNodeCfg,
    OutOfBoundsNodeCfg,
    SuccessTruncatedNodeCfg,
    TerminationAggregatorNodeCfg,
)

N = 4


class MockEnv:
    def __init__(self, num_envs=N, max_episode_length=10):
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
        self.max_episode_length = max_episode_length


class Info:
    num_envs = N
    device = "cpu"


class TestNoise:
    def test_matches_reference_formula_rng_exact(self):
        with build("g"):
            sig = external("sig", shape=(N, 3))
            bias = external("bias", shape=(N, 3))
            width = external("width", shape=(N, 3))
            noise = NoiseNodeCfg(mode="additive").make(signal=sig, bias=bias, width=width)
        sig.set(torch.randn(N, 3))
        bias.set(torch.full((N, 3), 0.1))
        width.set(torch.full((N, 3), 0.05))
        torch.manual_seed(7)
        got = noise.out.clone()
        torch.manual_seed(7)
        expected = sig.read() + bias.read() + width.read() * 2.0 * (torch.rand(N, 3) - 0.5)
        assert torch.equal(got, expected)


class TestObjectState:
    def test_env_relative_pose(self):
        with build("g"):
            root_pos = external("root_pos", shape=(N, 3))
            root_quat = external("root_quat", shape=(N, 4))
            root_vel = external("root_vel", shape=(N, 6))
            origins = external("origins", shape=(N, 3))
            node = ObjectStateNodeCfg(robot_height=0.5).make(
                object_root_pos=root_pos,
                object_root_quat=root_quat,
                object_root_vel=root_vel,
                env_origins=origins,
            )
        root_pos.set(torch.ones(N, 3))
        origins.set(torch.full((N, 3), 0.25))
        root_quat.set(torch.randn(N, 4))
        root_vel.set(torch.randn(N, 6))
        expected = torch.full((N, 3), 0.75)
        expected[:, 2] -= 0.5
        assert torch.equal(node.object_pos, expected)
        assert torch.equal(node.object_rot, root_quat.read())
        assert torch.equal(node.object_vel, root_vel.read())


class TestSuccessChain:
    def _graph(self, dt=0.1, timeout=0.25, tol=0.1):
        with build("g", info=Info()) as g:
            err = external("err", shape=(N,))
            flag = InSuccessRegionNodeCfg(goal_tolerance=tol).make(error=err)
            dwell = TimeInSuccessNodeCfg(dt=dt).make(in_region=flag.in_success_region)
            trunc = SuccessTruncatedNodeCfg(success_timeout=timeout).make(
                time_in_success=dwell.time_in_success
            )
        return g, err, flag, dwell, trunc

    def test_accumulate_and_truncate(self):
        g, err, flag, dwell, trunc = self._graph()
        err.set(torch.tensor([0.05, 0.05, 0.5, 0.05]))
        g.reset()
        assert torch.equal(flag.in_success_region, torch.tensor([True, True, False, True]))
        for _ in range(2):
            dwell.step()
        assert torch.allclose(dwell.time_in_success, torch.tensor([0.2, 0.2, 0.0, 0.2]))
        assert not trunc.success_truncated.any()
        dwell.step()
        assert torch.equal(trunc.success_truncated, torch.tensor([True, True, False, True]))

    def test_leaving_region_zeroes_dwell(self):
        g, err, flag, dwell, trunc = self._graph()
        err.set(torch.full((N,), 0.05))
        g.reset()
        dwell.step()
        err.set(torch.full((N,), 0.5))  # leaves the region
        dwell.step()
        assert torch.equal(dwell.time_in_success, torch.zeros(N))

    def test_partial_reset(self):
        g, err, flag, dwell, trunc = self._graph()
        err.set(torch.full((N,), 0.05))
        g.reset()
        dwell.step()
        g.reset(env_ids=torch.tensor([0, 1]))
        assert torch.allclose(dwell.time_in_success, torch.tensor([0.0, 0.0, 0.1, 0.1]))


class TestEpisodeState:
    def test_mirrors_env_counter_via_tick(self):
        env = MockEnv(max_episode_length=3)
        with build("g"):
            tick = Tick()
            ep = EpisodeStateNodeCfg().make(env, refresh_on=tick.tick)
        ep._dx.graph.reset()
        assert torch.equal(ep.episode_step_count, torch.zeros(N, dtype=torch.long))
        env.episode_length_buf += 2  # the env advances its counter
        assert ep.episode_timeout.eq(False).all()  # no tick yet: memo
        tick.step()
        assert torch.equal(ep.episode_step_count, torch.full((N,), 2, dtype=torch.long))
        assert ep.episode_timeout.all()  # 2 >= max(3) - 1


class TestTerminations:
    def test_out_of_bounds_aabb(self):
        with build("g"):
            pos = external("pos", shape=(N, 3))
            oob = OutOfBoundsNodeCfg(x_min=-1.0, x_max=1.0, y_min=-1.0, y_max=1.0, z_min=0.1).make(
                object_pos=pos
            )
        p = torch.tensor(
            [
                [0.0, 0.0, 0.5],  # in
                [2.0, 0.0, 0.5],  # x out
                [0.0, -2.0, 0.5],  # y out
                [0.0, 0.0, 0.0],
            ]
        )  # too low
        pos.set(p)
        assert torch.equal(oob.out_of_bounds, torch.tensor([False, True, True, True]))

    def test_aggregator(self):
        with build("g"):
            oob = external("oob", shape=(N,), dtype=torch.bool)
            timeout = external("timeout", shape=(N,), dtype=torch.bool)
            succ = external("succ", shape=(N,), dtype=torch.bool)
            agg = TerminationAggregatorNodeCfg(truncate_on_success=True).make(
                out_of_bounds=oob, episode_timeout=timeout, success_truncated=succ
            )
        oob.set(torch.tensor([True, False, False, False]))
        timeout.set(torch.tensor([False, True, False, False]))
        succ.set(torch.tensor([False, False, True, False]))
        assert torch.equal(agg.terminated, torch.tensor([True, False, False, False]))
        assert torch.equal(agg.truncated, torch.tensor([False, True, True, False]))

    def test_non_finite_state_flags_each_kind_in_any_input(self):
        with build("g"):
            joints = external("joints", shape=(N, 3))
            pose = external("pose", shape=(N, 2, 2))
            node = NonFiniteStateNodeCfg().make(states=[joints, pose])
        q = torch.zeros(N, 3)
        q[1, 2] = float("nan")
        x = torch.zeros(N, 2, 2)
        x[2, 1, 0] = float("inf")
        x[3, 0, 1] = float("-inf")
        joints.set(q)
        pose.set(x)
        assert torch.equal(node.non_finite, torch.tensor([False, True, True, True]))

    def test_non_finite_world_terminates_where_bounds_cannot_see_it(self):
        """A NaN position passes every bounds comparison, so only the non-finite flag ends it."""
        with build("g"):
            pos = external("pos", shape=(N, 3))
            timeout = external("timeout", shape=(N,), dtype=torch.bool)
            oob = OutOfBoundsNodeCfg(x_min=-1.0, x_max=1.0, y_min=-1.0, y_max=1.0, z_min=0.1).make(
                object_pos=pos
            )
            lost = NonFiniteStateNodeCfg().make(states=[pos])
            agg = TerminationAggregatorNodeCfg(truncate_on_success=False).make(
                out_of_bounds=oob.out_of_bounds, episode_timeout=timeout, non_finite=lost.non_finite
            )
        p = torch.tensor([[0.0, 0.0, 0.5], [0.0, 0.0, 0.5], [2.0, 0.0, 0.5], [0.0, 0.0, 0.5]])
        p[1] = float("nan")
        pos.set(p)
        timeout.set(torch.zeros(N, dtype=torch.bool))
        assert not oob.out_of_bounds[1]
        assert torch.equal(agg.terminated, torch.tensor([False, True, True, False]))
        assert not agg.truncated.any()


class TestRewards:
    def test_exp_reward_plain_and_reduced(self):
        with build("g"):
            err = external("err", shape=(N, 5))
            w = external("w", shape=(1,))
            s = external("s", shape=(1,))
            plain = ExpRewardNodeCfg().make(error=err, weight=w, sharpness=s, name="plain")
            reduced = ExpRewardNodeCfg(reduce="max", reduce_slice=3).make(
                error=err, weight=w, sharpness=s, name="reduced"
            )
        e = torch.rand(N, 5)
        err.set(e)
        w.set(torch.tensor([2.0]))
        s.set(torch.tensor([3.0]))
        assert torch.allclose(plain.out, 2.0 * torch.exp(-3.0 * e))
        expected = 2.0 * torch.exp(-3.0 * e[:, :3].max(dim=-1).values)
        assert torch.allclose(reduced.out, expected)

    def test_quad_penalty(self):
        env = MockEnv()
        target = (0.3, 0.3)
        with build("g", info=Info()):
            q = external("q", shape=(N, 5))
            w = external("w", shape=(1,))
            pen = QuadPenaltyNodeCfg(hand_slice=(3, 5), target_q=target).make(
                env, joint_pos=q, weight=w
            )
        qv = torch.rand(N, 5)
        q.set(qv)
        w.set(torch.tensor([0.5]))
        dist = (qv[:, 3:5] - torch.tensor(target)).norm(p=2, dim=-1)
        assert torch.allclose(pen.out, -0.5 * dist**2)

    def test_aggregator_terms_minus_penalties(self):
        with build("g"):
            a = external("a", shape=(N,))
            b = external("b", shape=(N,))
            c = external("c", shape=(N,))
            agg = RewardAggregatorNodeCfg().make(terms=[a, b], penalties=[c])
        a.set(torch.ones(N))
        b.set(torch.full((N,), 2.0))
        c.set(torch.full((N,), 0.5))
        assert torch.allclose(agg.total_reward, torch.full((N,), 2.5))

    def test_aggregator_pays_nothing_for_a_non_finite_world(self):
        with build("g"):
            a = external("a", shape=(N,))
            c = external("c", shape=(N,))
            lost = external("lost", shape=(N,), dtype=torch.bool)
            agg = RewardAggregatorNodeCfg().make(terms=[a], penalties=[c], non_finite=lost)
        term = torch.tensor([1.0, float("nan"), 3.0, 4.0])
        penalty = torch.tensor([0.5, 0.5, float("inf"), 0.5])
        a.set(term)
        c.set(penalty)
        lost.set(torch.tensor([False, True, True, False]))
        assert torch.equal(agg.total_reward, torch.tensor([0.5, 0.0, 0.0, 3.5]))

    def test_true_objective_branches(self):
        with build("g"):
            lvl = external("lvl", shape=(1,))
            succ = external("succ", shape=(N,), dtype=torch.bool)
            rew = external("rew", shape=(N,))
            obj = TrueObjectiveNodeCfg(max_adr_level=49.0).make(
                adr_level=lvl, in_success_region=succ, total_reward=rew
            )
        succ.set(torch.tensor([True, True, False, False]))
        rew.set(torch.full((N,), 10.0))
        lvl.set(torch.zeros(1))
        assert torch.allclose(obj.true_objective, torch.full((N,), 0.5))
        lvl.set(torch.tensor([12.0]))
        assert torch.allclose(obj.true_objective, torch.full((N,), 12.0))
        lvl.set(torch.tensor([50.0]))
        expected = 1e-3 * 10.0 + 50.0 + 50.0 * 0.5
        assert torch.allclose(obj.true_objective, torch.full((N,), expected))
        assert torch.allclose(obj.true_objective_mean, torch.tensor(expected))


class TestActionChain:
    def test_last_actions_steps_then_partial_reset_zeroes(self):
        # progressive: step() captures a_t for everyone; a partial
        # reset then zeroes only the reset envs — non-reset envs keep a_t
        with build("g") as g:
            act = external("act", shape=(N, 3))
            last = LastActionsNodeCfg().make(action=act)
        g.reset()
        assert torch.equal(last.last_actions, torch.zeros(N, 3))
        act.set(torch.full((N, 3), 0.7))
        last.step()
        assert torch.equal(last.last_actions, torch.full((N, 3), 0.7))
        g.reset(torch.tensor([0]))
        assert torch.equal(last.last_actions[0], torch.zeros(3))
        assert torch.equal(last.last_actions[1], torch.full((3,), 0.7))

    def test_last_actions_state_carry_round_trip(self):
        # swap continuity: last_actions is a policy obs —
        # the reset(None) swap fallback zeroed it every push
        with build("g") as g:
            act = external("act", shape=(N, 3))
            last = LastActionsNodeCfg().make(action=act)
        g.reset()
        act.set(torch.full((N, 3), 0.7))
        last.step()
        blob = last.get_state()
        with build("g2") as g2:
            act2 = external("act", shape=(N, 3))
            fresh = LastActionsNodeCfg().make(action=act2)
        g2.reset()  # swap fallback path
        assert torch.equal(fresh.last_actions, torch.zeros(N, 3))
        fresh.set_state(blob)
        assert torch.equal(fresh.last_actions, torch.full((N, 3), 0.7))

    def test_last_actions_carry_shape_mismatch_raises(self):
        # one rule for every carry restore (fail loud): another cohort's blob is not this graph's state
        with build("g") as g:
            act = external("act", shape=(N, 3))
            last = LastActionsNodeCfg().make(action=act)
        g.reset()
        with pytest.raises(ValueError, match="LastActionsNode.set_state: shape mismatch"):
            last.set_state({"last_actions": torch.ones(N // 2, 3)})
        assert torch.equal(last.last_actions, torch.zeros(N, 3))

    def test_dwell_state_carry_round_trip(self):
        # envs mid-dwell must not restart the success timer at a push
        with build("g", info=Info()) as g:
            err = external("err", shape=(N,))
            flag = InSuccessRegionNodeCfg(goal_tolerance=0.1).make(error=err)
            dwell = TimeInSuccessNodeCfg(dt=0.1).make(in_region=flag.in_success_region)
        g.reset()
        err.set(torch.zeros(N))  # everyone in-region
        dwell.step()
        dwell.step()
        blob = dwell.get_state()
        with build("g2", info=Info()) as g2:
            err2 = external("err", shape=(N,))
            flag2 = InSuccessRegionNodeCfg(goal_tolerance=0.1).make(error=err2)
            fresh = TimeInSuccessNodeCfg(dt=0.1).make(in_region=flag2.in_success_region)
        g2.reset()
        fresh.set_state(blob)
        assert torch.allclose(fresh.time_in_success, torch.full((N,), 0.2))

    def test_relative_targets_clamp_and_split(self):
        lower = -torch.ones(5)
        upper = torch.ones(5)
        with build("g"):
            act = external("act", shape=(N, 5))
            prev = external("prev", shape=(N, 5))
            amap = RelativeActionTargetsNodeCfg(max_delta=0.5, num_arm_joints=3).make(
                action=act, prev_q=prev, lower=lower, upper=upper
            )
        prev.set(torch.full((N, 5), 0.9))
        act.set(torch.ones(N, 5))
        expected = torch.clamp(torch.full((N, 5), 0.9 + 0.5), -1.0, 1.0)
        assert torch.equal(amap.arm_target, expected[:, :3])
        assert torch.equal(amap.hand_target, expected[:, 3:])


class TestMeasurementProgram:
    """Integration: the phase-1 slice as a real program with the dry cycle."""

    def _build(self):
        env = MockEnv(max_episode_length=100)
        with build("reposing_slice", info=Info()) as g:
            err = external("err", shape=(N,))
            sim_tick = Tick()
            ep = EpisodeStateNodeCfg().make(env, refresh_on=sim_tick.tick, name="episode")
            flag = InSuccessRegionNodeCfg(goal_tolerance=0.1).make(error=err)
            dwell = TimeInSuccessNodeCfg(dt=0.1).make(
                in_region=flag.in_success_region, name="dwell"
            )
            trunc = SuccessTruncatedNodeCfg(success_timeout=0.2).make(
                time_in_success=dwell.time_in_success
            )
            oob = external("oob", shape=(N,), dtype=torch.bool)
            terms = TerminationAggregatorNodeCfg(truncate_on_success=True).make(
                out_of_bounds=oob,
                episode_timeout=ep.episode_timeout,
                success_truncated=trunc.success_truncated,
                name="terminations",
            )

        def apply_action():
            sim_tick.step()

        def get_dones():
            dwell.step()
            return terms.terminated, terms.truncated

        program = g.program(
            apply_action=apply_action, get_dones=get_dones, expected_steps={sim_tick: 2}
        )
        return env, g, program, err, dwell

    def test_dry_cycle_and_two_real_cycles(self):
        env, g, program, err, dwell = self._build()
        err.set(torch.full((N,), 0.05))
        program.setup(warmup_repeats={"apply_action": 2})
        assert torch.equal(dwell.time_in_success, torch.zeros(N))  # re-seeded

        for cycle in range(2):
            program.apply_action()
            program.apply_action()
            env.episode_length_buf += 1
            terminated, truncated = program.get_dones()
            program.assert_cycle_complete()
        assert truncated.all()  # 0.2s dwell reached at the second cycle

    def test_forgotten_tick_trips_audit(self):
        env, g, program, err, dwell = self._build()
        err.set(torch.full((N,), 0.05))
        program.setup(warmup_repeats={"apply_action": 2})
        program.get_dones()
        with pytest.raises(AuditError, match="Tick"):
            program.assert_cycle_complete()


class TestCombinators:
    def test_bool_and(self):
        with build("g", info=Info()) as g:
            a = external("a", shape=(N,), dtype=torch.bool)
            b = external("b", shape=(N,), dtype=torch.bool)
            node = BoolAndNodeCfg().make(a=a, b=b)
        a.set(torch.tensor([True, True, False, False]))
        b.set(torch.tensor([True, False, True, False]))
        g.reset()
        assert node.out.tolist() == [True, False, False, False]


def test_exp_reward_columns_and_sign():
    s = SimpleNamespace(
        dists=torch.zeros(N, 5),
        hand_w=torch.tensor(1.0),
        sharp=torch.tensor(5.0),
        weight=torch.tensor(5.0),
    )
    with build("g", info=Info()) as g:
        tips = ExpRewardNodeCfg(reduce="max", reduce_cols=(1, 2, 3)).make(
            error=s.dists, weight=s.hand_w, sharpness=s.sharp
        )
        thumb = ExpRewardNodeCfg(reduce="max", reduce_cols=(4,), sign=-1.0).make(
            error=s.dists, weight=s.weight, sharpness=s.sharp
        )
    g.reset()
    # palm (col 0) and thumb (col 4) far, fingertips at 0 / 0.1 / 0.2 -> the FARTHEST fingertip counts
    s.dists[:] = torch.tensor([[1.0, 0.0, 0.1, 0.2, 1.0]] * N)
    s.dists[1, 4] = 0.0  # env 1: thumb touching
    tips.compute()
    thumb.compute()
    assert torch.allclose(tips.out, torch.full((N,), float(torch.exp(torch.tensor(-1.0)))))
    assert thumb.out[1] == -5.0 and thumb.out[0] > -5.0 * float(torch.exp(torch.tensor(-4.9)))
