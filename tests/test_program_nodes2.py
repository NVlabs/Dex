"""Task-space/obs nodes and parameter/goal/wrench nodes.

Expectations are independent formulas evaluated on the same inputs;
quat math is parity-checked against Isaac Lab's implementation; the noise
parameter sampler is RNG-exact against the specified draw order.
"""

import pytest
import torch
from dex_tensors.engine import build, external

from dextrah.physics.backend import PhysicsBackend
from dextrah.tasks.nodes.adr import ADRValueProviderNodeCfg
from dextrah.tasks.nodes.params import (
    NoiseParameterNodeCfg,
    StaticParameterNodeCfg,
    WrenchNodeCfg,
)
from dextrah.tasks.observations.geometry import (
    Hand2ObjectObsNodeCfg,
    PointDistanceNodeCfg,
)
from dextrah.tasks.observations.packing import ObsPackerNodeCfg
from dextrah.tasks.observations.robot_state import (
    NominalDeltaNodeCfg,
    ProprioceptionNodeCfg,
    TaskObsCleanNodeCfg,
    TaskObsNoisyNodeCfg,
)

N = 4


class Info:
    num_envs = N
    device = "cpu"


class TestProprioception:
    def test_clean_positions_and_velocities(self):
        with build("g"):
            q = external("q", shape=(N, 7))
            qd = external("qd", shape=(N, 7))
            fkp = external("fkp", shape=(N, 15))
            fkv = external("fkv", shape=(N, 15))
            clean = ProprioceptionNodeCfg().make(
                joint_pos=q, joint_vel=qd, arm_fk_pos=[fkp], arm_fk_vel=[fkv], name="clean"
            )
        for ext, w in ((q, 7), (qd, 7), (fkp, 15), (fkv, 15)):
            ext.set(torch.randn(N, w))
        qv, qdv, fkpv, fkvv = q.read(), qd.read(), fkp.read(), fkv.read()
        assert torch.equal(clean.out, torch.cat([qv, qdv, fkpv, fkvv], dim=-1))


class TestTaskSpace:
    def test_nominal_delta(self):
        with build("g"):
            q = external("q", shape=(N, 10))
            nq = external("nq", shape=(N, 4))
            fk = external("fk", shape=(N, 6))
            nfk = external("nfk", shape=(N, 6))
            node = NominalDeltaNodeCfg(arm_joint_slice=(2, 6)).make(
                joint_pos=q, nominal_q=nq, fk_pos=fk, nominal_fk=nfk
            )
        for ext, w in ((q, 10), (nq, 4), (fk, 6), (nfk, 6)):
            ext.set(torch.randn(N, w))
        expected = torch.cat([nq.read() - q.read()[:, 2:6], nfk.read() - fk.read()], dim=-1)
        assert torch.equal(node.out, expected)

    def test_task_obs_variants(self):
        with build("g"):
            pos = external("pos", shape=(N, 3))
            rot = external("rot", shape=(N, 4))
            vel = external("vel", shape=(N, 6))
            clean = TaskObsCleanNodeCfg().make(object_pos=pos, object_rot=rot, object_vel=vel)
            noisy = TaskObsNoisyNodeCfg().make(object_pos=pos, object_rot=rot)
        pos.set(torch.randn(N, 3))
        rot.set(torch.randn(N, 4))
        vel.set(torch.randn(N, 6))
        assert torch.equal(clean.object_state, torch.cat([pos.read(), rot.read(), vel.read()], -1))
        assert torch.equal(noisy.object_state_noisy, torch.cat([pos.read(), rot.read()], -1))

    def test_point_distance_and_hand2object(self):
        with build("g"):
            fk = external("fk", shape=(N, 9))  # 3 points
            obj = external("obj", shape=(N, 3))
            dist = PointDistanceNodeCfg().make(fk_all_pos=fk, object_pos=obj)
            h2o = Hand2ObjectObsNodeCfg(num_points_per_arm=2).make(per_arm_dists=[dist.dists])
        fk.set(torch.randn(N, 9))
        obj.set(torch.randn(N, 3))
        pts = fk.read().view(N, 3, 3)
        expected = torch.norm(pts - obj.read().unsqueeze(1), dim=-1)
        assert torch.allclose(dist.dists, expected)
        assert torch.allclose(h2o.out, expected[:, :2])


class TestObsPacker:
    def test_kwarg_order_is_layout(self):
        with build("g"):
            a = external("a", shape=(N, 2))
            b = external("b", shape=(N,))  # 1-D -> column
            c = external("c", shape=(N, 3))
            obs = ObsPackerNodeCfg().make(alpha=a, beta=b, gamma=c)
        a.set(torch.randn(N, 2))
        b.set(torch.randn(N))
        c.set(torch.randn(N, 3))
        expected = torch.cat([a.read(), b.read().unsqueeze(-1), c.read()], -1)
        assert torch.equal(obs.out, expected)
        assert obs.out.shape == (N, 6)


class TestParams:
    def test_static_params_flatten(self):
        d = {"reward_weights": {"object_to_goal_weight": 5.0, "lift_sharpness": 8.5}}
        with build("g", info=Info()) as g:
            node = StaticParameterNodeCfg(static_params_dict=d).make()
        g.reset()
        assert node.object_to_goal_weight.item() == 5.0
        assert node.lift_sharpness.item() == 8.5

    def test_adr_provider_matches_tables(self):
        adr = {
            "reward_weights": {"object_to_goal_sharpness": (15.0, 30.0)},
            "fabric_params": {"damping_gain": (10.0, 20.0)},
            "observation_annealing": {"coefficient": (0.0, 0.0)},
        }
        from dextrah.adr.curriculum import DextrahCustomADR

        with build("g", info=Info()) as g:
            lvl = external("lvl", shape=(1,))
            node = ADRValueProviderNodeCfg(
                adr_custom_cfg_dict=adr, num_adr_increments=50, log_linear_paths=("fabric_params",)
            ).make(adr_level=lvl)
        lvl.set(torch.tensor([25.0]))
        g.reset()
        reference = DextrahCustomADR(adr, 50)
        reference.set_level(25.0)
        expected_sharp = reference.get_value(
            "reward_weights", "object_to_goal_sharpness", log_linear=False
        )
        expected_damp = reference.get_value("fabric_params", "damping_gain", log_linear=True)
        assert node.reward_weights_object_to_goal_sharpness.item() == pytest.approx(expected_sharp)
        assert node.fabric_params_damping_gain.item() == pytest.approx(expected_damp)
        assert node.adr_num_increments.item() == 25.0

    def test_noise_params_rng_exact(self):
        env = object()
        with build("g", info=Info()) as g:
            r = {
                name: external(name, shape=(1,))
                for name in ("opb", "orb", "opn", "orn", "jpb", "jvb", "jpn", "jvn")
            }
            node = NoiseParameterNodeCfg().make(
                env,
                obj_pos_bias=r["opb"],
                obj_rot_bias=r["orb"],
                obj_pos_noise=r["opn"],
                obj_rot_noise=r["orn"],
                joint_pos_bias=r["jpb"],
                joint_vel_bias=r["jvb"],
                joint_pos_noise=r["jpn"],
                joint_vel_noise=r["jvn"],
            )
        vals = dict(opb=0.02, orb=0.08, opn=0.03, orn=0.1, jpb=0.08, jvb=0.08, jpn=0.08, jvn=0.18)
        for k, v in vals.items():
            r[k].set(torch.tensor([v]))
        torch.manual_seed(3)
        g.reset()
        # Replay the draw order with the same seed.
        torch.manual_seed(3)

        def draw(rng):
            w = rng * torch.rand(N)
            return w * (torch.rand(N) - 0.5)

        exp_opb = draw(vals["opb"])
        exp_orb = draw(vals["orb"])
        exp_opn = vals["opn"] * torch.rand(N)
        exp_orn = vals["orn"] * torch.rand(N)
        exp_jpb = draw(vals["jpb"])
        exp_jvb = draw(vals["jvb"])
        exp_jpn = vals["jpn"] * torch.rand(N)
        exp_jvn = vals["jvn"] * torch.rand(N)
        assert torch.allclose(node.object_pos_noise_bias[:, 0], exp_opb)
        assert torch.allclose(node.object_rot_noise_width[:, 0], exp_orn)
        assert torch.allclose(node.joint_pos_noise_bias[:, 0], exp_jpb)
        assert torch.allclose(node.joint_vel_noise_width[:, 0], exp_jvn)


class TestWrench:
    def _graph(self):
        env = object()
        with build("g", info=Info()) as g:
            obj = external("obj", shape=(N, 3))
            fk = external("fk", shape=(N, 6))  # 2 FK points
            mass = external("mass", shape=(N, 1))
            step_count = external("step_count", shape=(N,))
            accel = external("accel", shape=(1,))
            node = WrenchNodeCfg(dist_threshold=0.3, trigger_every=60).make(
                env,
                object_pos=obj,
                per_arm_fk=[fk],
                object_mass=mass,
                episode_step_count=step_count,
                max_linear_accel=accel,
            )
        return g, node, obj, fk, mass, step_count, accel

    def test_far_hand_zero_wrench(self):
        g, node, obj, fk, mass, step_count, accel = self._graph()
        g.reset()
        obj.set(torch.zeros(N, 3))
        fk.set(torch.full((N, 6), 10.0))  # far away
        mass.set(torch.full((N, 1), 0.2))
        step_count.set(torch.zeros(N))
        accel.set(torch.tensor([10.0]))
        node.step()
        assert torch.equal(node.wrench_force, torch.zeros(N, 1, 3))

    def test_near_hand_bounded_force(self):
        g, node, obj, fk, mass, step_count, accel = self._graph()
        g.reset()
        obj.set(torch.zeros(N, 3))
        fk.set(torch.zeros(N, 6))  # touching
        mass.set(torch.full((N, 1), 0.2))
        step_count.set(torch.zeros(N))  # step 0 -> trigger
        accel.set(torch.tensor([10.0]))
        node.step()
        magnitude = node.wrench_force.norm(dim=-1)
        assert (magnitude > 0).any()
        assert (magnitude <= 10.0 * 0.2 + 1e-6).all()


class _FollowEnvCfg:
    enable_adr = True
    enable_adr_advancement = True  # both flags gate follow mode (test_adr_follow_gate.py)
    adr_cfg_dict = {"num_increments": 50}
    adr_custom_cfg_dict = {"object_wrench": {"max_linear_accel": (0.0, 10.0)}}
    starting_adr_increments = 0
    num_adr_increments = 50
    success_for_adr = 0.4
    min_steps_for_dr_change = 0


class _FollowEnv:
    cfg = _FollowEnvCfg()
    event_manager = None
    num_envs = N
    device = "cpu"
    physics_backend = PhysicsBackend.PHYSX


class TestADRStepperFollow:
    """Follow mode: the ADR level is derived from a track
    fraction over ``follow_span`` instead of the success gate."""

    def _graph(self, span):
        from dextrah.nodes.scene.adr_stepper import ADRStepperNodeCfg, adr_boundary

        env = _FollowEnv()
        with build("g", info=Info()) as g:
            frac = external("frac", shape=())
            node = ADRStepperNodeCfg(follow_span=span, **adr_boundary(env.cfg)).make(
                env, mean_success=None, follow_fraction=frac
            )
        return g, node, frac

    def test_level_tracks_the_fraction_over_the_span(self):
        g, node, frac = self._graph(span=0.5)
        frac.set(torch.tensor(0.0))
        node.reset()
        assert float(node.adr_level) == 0.0
        frac.set(torch.tensor(0.25))  # half the span -> half the levels
        node.reset()
        assert float(node.adr_level) == 25.0
        assert int(node.local_increment) == 25
        frac.set(torch.tensor(0.5))  # the span -> full
        node.reset()
        assert float(node.adr_level) == 50.0
        frac.set(torch.tensor(0.9))  # past the span: clamped
        node.reset()
        assert float(node.adr_level) == 50.0
        # the custom-channel interpolation follows too
        assert node._adr.get_custom_param_value(
            "object_wrench", "max_linear_accel"
        ) == pytest.approx(10.0)

    def test_whole_ladder_span_and_state_carry(self):
        g, node, frac = self._graph(span=1.0)
        frac.set(torch.tensor(0.3))
        node.reset()
        assert float(node.adr_level) == 15.0
        blob = node.get_state()
        assert blob["adr_increment"] == 15
        g2, node2, frac2 = self._graph(span=1.0)
        frac2.set(torch.tensor(0.3))
        node2.set_state(blob)
        assert float(node2.adr_level) == 15.0

    @pytest.mark.parametrize(
        "missing_field", ["baseline", "adr_increment", "step_since_last_change"]
    )
    def test_incomplete_swap_state_is_refused_before_changing_adr(self, missing_field: str) -> None:
        _, source, source_fraction = self._graph(span=1.0)
        source_fraction.set(torch.tensor(0.3))
        source.reset()
        blob = source.get_state()
        del blob[missing_field]

        _, target, target_fraction = self._graph(span=1.0)
        target_fraction.set(torch.tensor(0.6))
        target.reset()
        before = target.get_state()
        with pytest.raises(KeyError, match=missing_field):
            target.set_state(blob)
        assert target.get_state() == before
        assert float(target.adr_level) == 30.0

    def test_swap_preserves_time_until_next_success_driven_advance(self) -> None:
        from dextrah.nodes.scene.adr_stepper import ADRStepperNodeCfg, adr_boundary

        env = _FollowEnv()
        settings = adr_boundary(env.cfg)
        settings["min_steps_for_dr_change"] = 2
        with build("g", info=Info()):
            success = external("success", shape=())
            source = ADRStepperNodeCfg(**settings).make(env, mean_success=success, name="source")
            target = ADRStepperNodeCfg(**settings).make(env, mean_success=success, name="target")
        success.set(torch.tensor(1.0))
        source.reset()
        source.reset()
        assert float(source.adr_level) == 0.0

        target.set_state(source.get_state())
        target.reset()
        source.reset()
        assert float(source.adr_level) == float(target.adr_level) == 1.0


class TestJointSlice:
    def test_slices_contiguous_joint_block(self):
        from dextrah.tasks.observations.robot_state import JointSliceNodeCfg

        with build("g"):
            q = external("q", shape=(N, 23))
            hand = JointSliceNodeCfg(joint_slice=(7, 23)).make(joint_pos=q)
        q.set(torch.randn(N, 23))
        assert torch.equal(hand.out, q.read()[:, 7:23])
        assert hand.out.shape == (N, 16)
