"""Program node library regressions — one test per fix.

Task-fact cfg defaults are gone (construction without the value raises,
naming the cfg class and field), ADR/static scalars live on
``info.device``, the ADR fraction is the level over the curriculum length,
the per-step / per-reset paths do not sync to the host, the object sources
refresh every env's mass, the mesh source spawns its library or one
``usd_path`` and publishes its one-hot, scale and env-frame spawn position,
the table publishes its half extents and both fabric nodes build their
adapter through one helper with the sequential capture stream. Fake env
(``object()`` / ``SimpleNamespace``) and ``external`` inputs only — no
Isaac Lab.
"""

import inspect
import math
import pickle
import re
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from dex_tensors.engine import Graph, build, external

from dextrah.adr.curriculum import DextrahCustomADR
from dextrah.nodes.kinematics import ConstantsNodeCfg
from dextrah.nodes.scene.mesh_object import (
    IsaacMeshObject,
    MeshObjectSourceNode,
    MeshObjectSourceNodeCfg,
)
from dextrah.nodes.scene.primitive_object import (
    IsaacPrimitiveObject,
    PrimitiveObjectSourceNode,
)
from dextrah.nodes.scene.table import TableSourceNode, TableSourceNodeCfg
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.bases import Info
from dextrah.program.mesh_colliders import AuthoredMeshHull
from dextrah.tasks.nodes.adr import ADRFractionNodeCfg, ADRValueProviderNodeCfg
from dextrah.tasks.nodes.params import (
    NoiseParameterNodeCfg,
    StaticParameterNodeCfg,
    WrenchNodeCfg,
)
from dextrah.tasks.nodes.rewards import TrueObjectiveNodeCfg
from dextrah.tasks.nodes.success import InSuccessRegionNodeCfg
from tests.program.fakes import fake_mesh_library

N = 4


INFO = Info(N, "cpu")
# A device that is not the CPU, available on every runner: a tensor that
# lands on it can only have been placed there on purpose.
META_INFO = Info(N, "meta")


@pytest.fixture
def no_host_sync(monkeypatch):
    """Every tensor→host read raises: a graph stage that survives this
    fixture performs no host sync."""

    def boom(self, *args, **kwargs):
        raise AssertionError("host sync (.item()/.cpu()/.tolist()/.numpy())")

    for name in ("item", "cpu", "tolist", "numpy"):
        monkeypatch.setattr(torch.Tensor, name, boom)


# ── task-fact defaults are gone ─────────────────────────────────────────────


class TestRequiredCfgFields:
    """A field required only under a condition or by what is wired fails with a
    ValueError naming the cfg class and the field (every unconditionally required
    field is pinned in ``test_program_cfg_validation.REQUIRED``)."""

    def _raises_unset(self, cfg_cls: type, field: str, make: Callable[[], object]) -> None:
        with pytest.raises(ValueError, match=f"{cfg_cls.__name__}.*{field}"):
            with build("g", info=INFO):
                make()

    def test_in_success_region_goal_tolerance(self):
        def make():
            err = external("err", shape=(N,))
            InSuccessRegionNodeCfg().make(error=err)

        self._raises_unset(InSuccessRegionNodeCfg, "goal_tolerance", make)

    def test_constants_object_goal_when_produced(self):
        # produce_object_goal stays optional behaviour; the goal itself is
        # the task fact and has no default once the flag is on.
        self._raises_unset(
            ConstantsNodeCfg,
            "object_goal",
            lambda: ConstantsNodeCfg(produce_object_goal=True).make(),
        )


class TestInSuccessRegionTolerance:
    """goal_tolerance is a cfg float OR a wired tensor — exactly one."""

    def test_cfg_float(self):
        with build("g", info=INFO):
            err = external("err", shape=(N,))
            flag = InSuccessRegionNodeCfg(goal_tolerance=0.1).make(error=err)
        err.set(torch.tensor([0.05, 0.1, 0.2, 0.0]))
        assert torch.equal(flag.in_success_region, torch.tensor([True, False, False, True]))

    def test_wired_tensor(self):
        with build("g", info=INFO):
            err = external("err", shape=(N,))
            tol = external("tol", shape=(1,))
            flag = InSuccessRegionNodeCfg().make(error=err, goal_tolerance=tol)
        err.set(torch.tensor([0.05, 0.1, 0.2, 0.0]))
        tol.set(torch.tensor([0.15]))
        assert torch.equal(flag.in_success_region, torch.tensor([True, True, False, True]))
        tol.set(torch.tensor([0.01]))
        assert torch.equal(flag.in_success_region, torch.tensor([False, False, False, True]))

    def test_wired_per_env_tensor(self):
        with build("g", info=INFO):
            err = external("err", shape=(N,))
            tol = external("tol", shape=(N,))
            flag = InSuccessRegionNodeCfg().make(error=err, goal_tolerance=tol)
        err.set(torch.tensor([0.05, 0.1, 0.2, 0.0]))
        tol.set(torch.tensor([0.01, 0.2, 0.3, 0.1]))
        assert torch.equal(flag.in_success_region, torch.tensor([False, True, True, True]))
        assert flag.in_success_region.shape == (N,)

    def test_wired_column_rejected(self):
        # (N, 1) against an (N,) error would broadcast to (N, N)
        with build("g", info=INFO):
            err = external("err", shape=(N,))
            tol = external("tol", shape=(N, 1))
            flag = InSuccessRegionNodeCfg().make(error=err, goal_tolerance=tol)
        err.set(torch.zeros(N))
        tol.set(torch.full((N, 1), 0.1))
        with pytest.raises(ValueError, match=r"\(4, 1\)"):
            flag.in_success_region

    def test_both_rejected(self):
        with pytest.raises(ValueError, match="goal_tolerance"):
            with build("g", info=INFO):
                err = external("err", shape=(N,))
                tol = external("tol", shape=(1,))
                InSuccessRegionNodeCfg(goal_tolerance=0.1).make(error=err, goal_tolerance=tol)


# ── device placement and host syncs ─────────────────────────────────────────


class TestTrueObjectiveOnDevice:
    def test_branches_without_host_sync(self, no_host_sync):
        with build("g", info=INFO):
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
        lvl.set(torch.tensor([49.0]))
        assert torch.allclose(obj.true_objective, torch.full((N,), 49.0))
        lvl.set(torch.tensor([50.0]))
        expected = 1e-3 * 10.0 + 50.0 + 50.0 * 0.5
        assert torch.allclose(obj.true_objective, torch.full((N,), expected))
        assert obj.true_objective.shape == (N,)
        assert torch.allclose(obj.true_objective_mean, torch.tensor(expected))
        assert obj.true_objective_mean.shape == ()


class TestStaticParametersOnDevice:
    def test_values_on_info_device(self):
        d = {"reward_weights": {"object_to_goal_weight": 5.0, "lift_sharpness": 8.5}}
        with build("g", info=META_INFO) as g:
            node = StaticParameterNodeCfg(static_params_dict=d).make()
        g.reset()
        assert node.object_to_goal_weight.device.type == "meta"
        assert node.lift_sharpness.device.type == "meta"
        assert node.lift_sharpness.dtype == torch.float32


ADR = {
    "reward_weights": {"object_to_goal_sharpness": (2.0, 6.0)},
    "fabric_params": {"damping_gain": (10.0, 20.0)},
    "observation_annealing": {"coefficient": (0.0, 0.0)},
}


class TestADRValueProviderOnDevice:
    def _graph(self, info):
        with build("g", info=info) as g:
            lvl = external("lvl")
            node = ADRValueProviderNodeCfg(
                adr_custom_cfg_dict=ADR, num_adr_increments=50, log_linear_paths=("fabric_params",)
            ).make(adr_level=lvl)
        return g, lvl, node

    @pytest.mark.parametrize("level", [0.0, 12.5, 25.0, 50.0])
    def test_matches_custom_adr_tables(self, level):
        g, lvl, node = self._graph(INFO)
        lvl.set(torch.tensor(level))
        g.reset()
        reference = DextrahCustomADR(ADR, 50)
        reference.set_level(level)
        for group, params in ADR.items():
            for param in params:
                expected = reference.get_value(group, param, log_linear=(group == "fabric_params"))
                got = getattr(node, f"{group}_{param}")
                assert got.shape == ()
                assert float(got) == pytest.approx(expected, rel=1e-6, abs=1e-6)
        assert float(node.adr_num_increments) == level

    def test_log_linear_is_the_custom_adr_formula(self):
        g, lvl, node = self._graph(INFO)
        lvl.set(torch.tensor(25.0))
        g.reset()
        expected = math.exp(math.log(10.0) + (math.log(20.0) - math.log(10.0)) / 50 * 25.0)
        assert float(node.fabric_params_damping_gain) == pytest.approx(expected, rel=1e-6)

    def test_reset_without_host_sync(self, no_host_sync):
        g, lvl, node = self._graph(INFO)
        lvl.set(torch.tensor(25.0))
        g.reset()

    def test_outputs_on_info_device(self):
        g, lvl, node = self._graph(META_INFO)
        lvl.set(torch.tensor(25.0, device="meta"))
        g.reset()
        for group, params in ADR.items():
            for param in params:
                assert getattr(node, f"{group}_{param}").device.type == "meta"
        assert node.adr_num_increments.device.type == "meta"


class TestADRFraction:
    """The insertion goal reads the curriculum fraction ``adr_level / num_adr_increments``."""

    def test_requires_a_positive_curriculum_length(self):
        with pytest.raises(ValueError, match="num_adr_increments=0"):
            with build("g", info=INFO):
                ADRFractionNodeCfg(num_adr_increments=0).make(adr_level=external("lvl"))

    @pytest.mark.parametrize("level, fraction", [(0.0, 0.0), (25.0, 0.5), (50.0, 1.0), (60.0, 1.2)])
    def test_is_the_level_over_the_curriculum_length(self, level, fraction, no_host_sync):
        with build("g", info=INFO):
            lvl = external("lvl", shape=())
            node = ADRFractionNodeCfg(num_adr_increments=50).make(adr_level=lvl)
        lvl.set(torch.tensor(level))
        assert node.adr_fraction.shape == ()
        assert torch.equal(node.adr_fraction, torch.tensor(fraction))


class TestNoiseParametersWithoutHostSync:
    def test_reset_draws_within_each_range_without_host_sync(self, no_host_sync):
        with build("g", info=INFO) as g:
            r = {
                name: external(name, shape=(1,))
                for name in ("opb", "orb", "opn", "orn", "jpb", "jvb", "jpn", "jvn")
            }
            node = NoiseParameterNodeCfg().make(
                object(),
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
        g.reset()
        # a bias lies within half its range of zero, a width within [0, range]
        for out, key in (
            (node.object_pos_noise_bias, "opb"),
            (node.object_rot_noise_bias, "orb"),
            (node.joint_pos_noise_bias, "jpb"),
            (node.joint_vel_noise_bias, "jvb"),
        ):
            assert out.shape == (N, 1)
            assert bool((out.abs() <= vals[key] / 2).all())
        for out, key in (
            (node.object_pos_noise_width, "opn"),
            (node.object_rot_noise_width, "orn"),
            (node.joint_pos_noise_width, "jpn"),
            (node.joint_vel_noise_width, "jvn"),
        ):
            assert out.shape == (N, 1)
            assert bool(((out >= 0) & (out <= vals[key])).all())

    def test_partial_reset(self, no_host_sync):
        with build("g", info=INFO) as g:
            r = {
                name: external(name, shape=(1,))
                for name in ("opb", "orb", "opn", "orn", "jpb", "jvb", "jpn", "jvn")
            }
            node = NoiseParameterNodeCfg().make(
                object(),
                obj_pos_bias=r["opb"],
                obj_rot_bias=r["orb"],
                obj_pos_noise=r["opn"],
                obj_rot_noise=r["orn"],
                joint_pos_bias=r["jpb"],
                joint_vel_bias=r["jvb"],
                joint_pos_noise=r["jpn"],
                joint_vel_noise=r["jvn"],
            )
        for ext in r.values():
            ext.set(torch.tensor([1.0]))
        g.reset()
        before = node.joint_pos_noise_width.clone()
        g.reset(torch.tensor([1, 3]))
        after = node.joint_pos_noise_width
        assert torch.equal(after[[0, 2]], before[[0, 2]])
        assert not torch.equal(after[[1, 3]], before[[1, 3]])


class TestWrenchWithoutHostSync:
    def _graph(self):
        with build("g", info=INFO):
            obj = external("obj", shape=(N, 3))
            fk = external("fk", shape=(N, 6))  # 2 FK points
            mass = external("mass", shape=(N, 1))
            step_count = external("step_count", shape=(N,))
            accel = external("accel", shape=(1,))
            node = WrenchNodeCfg(dist_threshold=0.3, trigger_every=60).make(
                object(),
                object_pos=obj,
                per_arm_fk=[fk],
                object_mass=mass,
                episode_step_count=step_count,
                max_linear_accel=accel,
            )
        return obj, fk, mass, step_count, accel, node

    def test_step_without_host_sync(self, no_host_sync):
        obj, fk, mass, step_count, accel, node = self._graph()
        obj.set(torch.zeros(N, 3))
        fk.set(torch.zeros(N, 6))  # every hand at the object
        mass.set(torch.full((N, 1), 0.5))
        step_count.set(torch.zeros(N))  # 0 % 60 == 0: a draw step
        accel.set(torch.tensor([2.0]))
        node.reset()
        node.step()
        force = node.wrench_force
        assert force.shape == (N, 1, 3)
        # |F| = a·m with a ~ U(0, 2), m = 0.5: in (0, 1]
        norms = force.norm(dim=-1)
        assert torch.all(norms > 0.0) and torch.all(norms <= 1.0 + 1e-6)
        # torque = m·a·r with r = 0.01
        assert torch.allclose(node.wrench_torque.norm(dim=-1), norms * 0.01, atol=1e-6)

    def test_far_hands_zero_the_wrench(self, no_host_sync):
        obj, fk, mass, step_count, accel, node = self._graph()
        obj.set(torch.zeros(N, 3))
        fk.set(torch.full((N, 6), 5.0))  # far away
        mass.set(torch.full((N, 1), 0.5))
        step_count.set(torch.zeros(N))
        accel.set(torch.tensor([2.0]))
        node.reset()
        node.step()
        assert torch.equal(node.wrench_force, torch.zeros(N, 1, 3))
        assert torch.equal(node.wrench_torque, torch.zeros(N, 1, 3))


# ── scene sources and the fabric helper ─────────────────────────────────────


@pytest.mark.parametrize("source_type", [PrimitiveObjectSourceNode, MeshObjectSourceNode])
def test_mass_refresh_includes_envs_outside_partial_reset(source_type: type) -> None:
    import warp as wp

    num_envs = 3
    masses = torch.full((num_envs, 1), 0.2)
    pos = torch.zeros(num_envs, 3)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(num_envs, 1)
    vel = torch.zeros(num_envs, 6)

    def write_pose(*, root_pose: torch.Tensor, env_ids: torch.Tensor) -> None:
        pos[env_ids] = root_pose[:, :3]
        quat[env_ids] = root_pose[:, 3:]

    def write_velocity(*, root_velocity: torch.Tensor, env_ids: torch.Tensor) -> None:
        vel[env_ids] = root_velocity

    obj = SimpleNamespace(
        data=SimpleNamespace(root_pos_w=pos, root_quat_w=quat, root_vel_w=vel),
        root_view=SimpleNamespace(get_masses=lambda: wp.from_torch(masses)),
        num_instances=num_envs,
        num_bodies=1,
        write_root_link_pose_to_sim_index=write_pose,
        write_root_com_velocity_to_sim_index=write_velocity,
        write_root_pose_to_sim_index=write_pose,
        write_root_velocity_to_sim_index=write_velocity,
    )
    node = SimpleNamespace(
        env=SimpleNamespace(
            num_envs=num_envs,
            device="cpu",
            scene=SimpleNamespace(env_origins=torch.zeros(num_envs, 3)),
            table=SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.zeros(num_envs, 3))),
        ),
        _ensure_setup=lambda: None,
        _object=obj,
        _sim_io=IsaacMeshObject(),
        _backend=(
            IsaacMeshObject() if source_type is MeshObjectSourceNode else IsaacPrimitiveObject()
        ),
        _frame=None,
        _lift_base_quat=None,
        spawn_x_width=torch.tensor(0.0),
        spawn_y_width=torch.tensor(0.0),
        spawn_rotation=torch.tensor(0.0),
        _x_center=-0.5,
        _y_center=torch.zeros(num_envs),
        _height_above_table=0.1,
        _x_unit_tensor=torch.tensor([[1.0, 0.0, 0.0]]).repeat(num_envs, 1),
        _y_unit_tensor=torch.tensor([[0.0, 1.0, 0.0]]).repeat(num_envs, 1),
        object_root_pos=pos.clone(),
        object_root_quat=quat.clone(),
        object_root_vel=vel.clone(),
        object_mass=masses.clone(),
        object_reset_pos=torch.zeros(num_envs, 3),
    )
    if source_type is MeshObjectSourceNode:
        node._spawn = lambda ids: source_type._spawn(node, ids)
        # The drop spawn: no table frame, no bank, no catalog.
        node._lift_spawn = lambda state, ids: source_type._lift_spawn(node, state, ids)
        node.table_transforms = None
        node._rest_table, node._object_base_quat_xyzw = None, None
    # An ADR increment randomizes the entire physics view, then only the done
    # environments reset. Non-reset poses stay held, but every mass must refresh.
    masses.copy_(torch.tensor([[0.3], [0.4], [0.5]]))
    mass_buffer = node.object_mass
    inspect.unwrap(source_type.reset)(node, torch.tensor([1]))
    torch.testing.assert_close(node.object_mass, masses)
    assert node.object_mass is mass_buffer
    torch.testing.assert_close(node.object_root_pos[[0, 2]], torch.zeros(2, 3))


class _SetupOnlyMeshSim:
    """The source's own first-reset setup; no spawn, read or wrench (no Isaac Lab)."""

    def setup(self, node: MeshObjectSourceNode) -> None:
        node._ensure_setup()

    def spawn(self, node: MeshObjectSourceNode, env_ids: torch.Tensor | None) -> None:
        pass

    def read_sim(self, node: MeshObjectSourceNode) -> None:
        pass

    def apply_wrench(
        self,
        node: MeshObjectSourceNode,
        forces: torch.Tensor,
        torques: torch.Tensor,
    ) -> None:
        pass


def _lift_mesh_source(
    *,
    sim_io: object | None = None,
    **fields: object,
) -> tuple[Graph, MeshObjectSourceNode]:
    """A lift-spawn mesh source on CPU, short of scene setup: the four spawn-centre
    knobs and the clone-plan spawn plus ``fields``, at zero spawn widths and rotation;
    ``sim_io`` None is ``_SetupOnlyMeshSim``."""
    env = SimpleNamespace(
        cfg=SimpleNamespace(), num_envs=N, device="cpu", physics_backend=PhysicsBackend.PHYSX
    )
    profile = SimpleNamespace(active_arms=[0], cfg=SimpleNamespace(robot_base_pos=(0.0, 0.0, 0.5)))
    with build("mesh", info=INFO, profile=profile) as graph:
        noise = external("noise", shape=())
        node = MeshObjectSourceNodeCfg(
            x_center=-0.6,
            y_center=0.1,
            height_above_table=0.4,
            left_right_offset=0.0,
            usd_subprim_path="",
            spawn_objects_per_env=False,
            newton_collider=AuthoredMeshHull(),
            **fields,
        ).make(
            env,
            spawn_x_width=noise,
            spawn_y_width=noise,
            spawn_rotation=noise,
            sim_io=_SetupOnlyMeshSim() if sim_io is None else sim_io,
        )
    return graph, node


def test_mesh_source_spawns_the_one_usd_path(tmp_path: Path) -> None:
    """usd_path: that one file, so the one-hot has one column; objects_dir is never read. The
    objects_dir library is a tree's (``tests/assets/test_tree_readers.py``)."""
    peg = tmp_path / "USD" / "a_peg" / "a_peg.usd"
    peg.parent.mkdir(parents=True)
    peg.touch()
    _, node = _lift_mesh_source(usd_path=str(peg))
    assert node._resolve_object_library() == (("a_peg",), (str(peg),), None)


def test_mesh_source_usd_path_fails_loud_at_construction(tmp_path: Path) -> None:
    peg = tmp_path / "peg93.usd"
    peg.touch()
    with pytest.raises(
        ValueError, match=rf"usd_path={re.escape(repr(str(peg)))}.*objects\.dir='visdex_objects'"
    ):
        _lift_mesh_source(objects_dir="visdex_objects", usd_path=str(peg))
    missing = tmp_path / "missing.usd"
    with pytest.raises(FileNotFoundError, match=re.escape(repr(str(missing)))):
        _lift_mesh_source(usd_path=str(missing))
    _, node = _lift_mesh_source(usd_path=str(peg))
    assert node.cfg.usd_path == str(peg)


def test_mesh_source_publishes_the_scene_setup_onehot_and_scale() -> None:
    graph, node = _lift_mesh_source(objects_dir="visdex_objects")
    # What scene setup computes: three library objects round-robin, one homogeneous scale.
    onehot = torch.eye(3)[torch.arange(N) % 3]
    scale = torch.full((N, 1), 0.9)
    fake_mesh_library(node, onehot, scale)
    graph.reset()
    assert torch.equal(node.multi_object_idx_onehot, onehot)
    assert torch.equal(node.object_scale, scale)


def test_mesh_source_publishes_the_env_frame_spawn_position_of_each_reset() -> None:
    """``object_reset_pos`` is the position ``_spawn`` writes before adding the env
    origin: env frame, the reset rows only."""
    import warp as wp

    graph, node = _lift_mesh_source(objects_dir="visdex_objects", sim_io=IsaacMeshObject())
    origins = torch.arange(N * 3, dtype=torch.float32).reshape(N, 3) * 10.0
    table_top = origins + torch.tensor([0.0, 0.0, 0.2])
    world = torch.zeros(N, 13)

    def write_pose(*, root_pose: torch.Tensor, env_ids: torch.Tensor) -> None:
        world[env_ids, :7] = root_pose

    def write_velocity(*, root_velocity: torch.Tensor, env_ids: torch.Tensor) -> None:
        world[env_ids, 7:] = root_velocity

    node.env.scene = SimpleNamespace(env_origins=origins)
    node.env.table = SimpleNamespace(data=SimpleNamespace(root_pos_w=table_top))
    node._object = SimpleNamespace(
        data=SimpleNamespace(
            root_pos_w=world[:, :3], root_quat_w=world[:, 3:7], root_vel_w=world[:, 7:]
        ),
        root_view=SimpleNamespace(get_masses=lambda: wp.from_torch(torch.ones(N, 1))),
        num_instances=N,
        num_bodies=1,
        write_root_pose_to_sim_index=write_pose,
        write_root_velocity_to_sim_index=write_velocity,
    )
    fake_mesh_library(node, torch.ones(N, 1), torch.ones(N, 1))
    graph.reset()
    # The spawn centre (-0.6, 0.1) at the table's env-frame top 0.2 plus 0.4.
    spawn = torch.tensor([[-0.6, 0.1, 0.6]]).repeat(N, 1)
    torch.testing.assert_close(node.object_reset_pos, spawn)
    torch.testing.assert_close(world[:, :3], spawn + origins)
    table_top[:, 2] += 0.1
    graph.reset(torch.tensor([1]))
    spawn[1, 2] = 0.7
    torch.testing.assert_close(node.object_reset_pos, spawn)


def test_mesh_source_cfg_pickled_before_usd_path_spawns_the_library() -> None:
    """An old pickle without ``usd_path`` reads the class default, selecting the library."""
    cfg = MeshObjectSourceNodeCfg(
        usd_subprim_path="",
        x_center=-0.6,
        y_center=0.1,
        height_above_table=0.4,
        left_right_offset=0.0,
        spawn_objects_per_env=False,
        newton_collider=AuthoredMeshHull(),
    )
    del cfg.usd_path
    restored = pickle.loads(pickle.dumps(cfg))
    assert "usd_path" not in vars(restored)
    assert vars(restored) == vars(cfg)
    assert restored.usd_path is None


def test_table_publishes_half_extents_and_holds_them(monkeypatch: pytest.MonkeyPatch) -> None:
    pose = torch.tensor([[1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]]).repeat(3, 1)
    monkeypatch.setattr(TableSourceNode, "_seed_pose", lambda self: pose)
    with build("table", info=Info(3, "cpu")) as graph:
        node = TableSourceNodeCfg(
            world_yaml_name="kuka_allegro_boxes",
            table_usd="table.usd",
            max_trans=0.0,
            max_z_rotation=0.0,
        ).make(SimpleNamespace(num_envs=3, device="cpu", physics_backend=PhysicsBackend.PHYSX))
    graph.reset()
    expected = torch.tensor([[0.3625, 0.58, 0.015]]).repeat(3, 1)
    torch.testing.assert_close(node.table_half_extents, expected)
    half_extents = node.table_half_extents
    graph.reset(torch.tensor([1]))
    assert node.table_half_extents is half_extents
    torch.testing.assert_close(node.table_half_extents, expected)
    torch.testing.assert_close(node.table_transforms, pose)


@pytest.mark.parametrize("eager", [False, True])
def test_fabric_adapter_capture_stream_and_arguments(
    monkeypatch: pytest.MonkeyPatch, eager: bool
) -> None:
    from dextrah.fabric import build as fabric_build
    from dextrah.nodes import fabric as fabric_nodes

    stream, adapter, world, hand_pca = object(), object(), {}, {}
    capture = Mock(return_value=stream)
    construct = Mock(return_value=adapter)
    monkeypatch.setattr(fabric_build, "sequential_capture_stream", capture)
    monkeypatch.setattr(fabric_build, "GlobalFabricAdapter", construct)
    cfg = SimpleNamespace(
        robot_config="kuka_allegro",
        dt=0.02,
        decimation=3,
        eager=eager,
        inverse_impl="ldu",
        time_dilation=None,
    )
    node = SimpleNamespace(
        cfg=cfg,
        info=Info(3, "cpu"),
        profile=SimpleNamespace(cfg=SimpleNamespace(action_mode="pose_pca")),
        _action_mode="pose_pca",
        dt=0.02,
        _fabric_decimation=3,
        _build_world_dict=lambda *args: world,
        _build_hand_pca_configs=lambda: hand_pca,
    )
    got = fabric_nodes.FabricNode._create_fabric(node)
    assert got is adapter
    construct.assert_called_once_with(
        robot_config="kuka_allegro",
        num_envs=3,
        action_mode="pose_pca",
        dt=0.02,
        decimation=3,
        world_dict=world,
        device="cpu",
        inverse_impl="ldu",
        eager=eager,
        hand_pca_configs=hand_pca,
        capture_stream=None if eager else stream,
        time_dilation=None,
    )
    if eager:
        capture.assert_not_called()
    else:
        capture.assert_called_once_with("cpu")


def _speed_cap_fabric(arm_cap: torch.Tensor, hand_cap: torch.Tensor) -> SimpleNamespace:
    """A fabric node on a mock adapter with the given speed caps, after its program's first
    reset. Caps can be scalars or per-env vectors."""
    from dextrah.nodes.fabric import FabricNodeCfg, global_fabric_timing

    num_joints = 4
    profile = SimpleNamespace(
        num_joints=num_joints,
        cfg=SimpleNamespace(robot_base_pos=(0.0, 0.0, 0.0), action_mode="pose_pca"),
    )
    with build("fabric", profile=profile, info=INFO) as graph:
        arm = external("arm", shape=(N, 7))
        hand = external("hand", shape=(N, 5))
        damping = external("damping", shape=(1,))
        arm_scale = external("arm_scale", shape=tuple(arm_cap.shape))
        hand_scale = external("hand_scale", shape=tuple(hand_cap.shape))
        seed = external("seed", shape=(N, num_joints))
        table = external("table", shape=(N, 7))
        origins = external("origins", shape=(N, 3))
        node = FabricNodeCfg(
            robot_config="kuka_allegro",
            world_name="kuka_allegro_boxes",
            camera_collisions=None,
            eager=False,
            **global_fabric_timing(1 / 60),
        ).make(
            arm_targets=[arm],
            hand_targets=[hand],
            damping=damping,
            arm_speed_scale=arm_scale,
            hand_speed_scale=hand_scale,
            seed_from=seed,
            table_transforms=table,
            env_origins=origins,
        )
    values = [
        (arm, torch.zeros(N, 7)),
        (hand, torch.zeros(N, 5)),
        (damping, torch.tensor([30.0])),
        (hand_scale, hand_cap),
        (seed, torch.zeros(N, num_joints)),
        (table, torch.zeros(N, 7)),
        (origins, torch.zeros(N, 3)),
    ]
    values.append((arm_scale, arm_cap))
    for ext, value in values:
        ext.set(value)
    adapter = Mock(return_value=(torch.zeros(N, num_joints), torch.zeros(N, num_joints)))
    adapter.qdd = torch.zeros(N, num_joints)
    node._fabric = adapter  # injectable for tests
    program = graph.program()
    program.reset()
    return SimpleNamespace(
        program=program, node=node, adapter=adapter, arm_scale=arm_scale, hand_scale=hand_scale
    )


def _forbid_host_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(self, *args, **kwargs):
        raise AssertionError("host sync in FabricNode.step()")

    for name in ("__float__", "item", "cpu", "tolist", "numpy"):
        monkeypatch.setattr(torch.Tensor, name, boom)


def test_fabric_speed_caps_are_read_at_reset_not_in_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """The adapter's ``set_speed_scale`` takes a Python float, and the ADR
    speed caps move only when the stepper advances the level — inside a
    reset pass, before the fabric in registration order. The fabric node
    hands the adapter floats read at reset; ``step()`` never floats a
    (device) tensor."""
    rig = _speed_cap_fabric(torch.tensor([0.7]), torch.tensor([0.4]))
    node, adapter, arm_scale, hand_scale = rig.node, rig.adapter, rig.arm_scale, rig.hand_scale
    assert isinstance(adapter.default_arm_speed_scale, float)
    assert isinstance(adapter.default_hand_speed_scale, float)
    assert adapter.default_arm_speed_scale == pytest.approx(0.7)
    assert adapter.default_hand_speed_scale == pytest.approx(0.4)

    _forbid_host_sync(monkeypatch)
    node.step()
    adapter.assert_called_once()
    # the adapter floats these every step: they must already be floats
    assert isinstance(adapter.default_arm_speed_scale, float)
    assert isinstance(adapter.default_hand_speed_scale, float)
    assert torch.is_tensor(adapter.default_damping_gain)  # copy_'d on device
    monkeypatch.undo()

    # an ADR increment lands inside a reset pass (partial or full): the caps follow
    arm_scale.set(torch.tensor([0.9]))
    hand_scale.set(torch.tensor([0.6]))
    node.reset(torch.tensor([1]))
    assert adapter.default_arm_speed_scale == pytest.approx(0.9)
    assert adapter.default_hand_speed_scale == pytest.approx(0.6)


def test_fabric_per_env_speed_cap_reaches_the_adapter_as_the_device_vector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A per-env ``(N,)`` cap reaches the adapter without a host copy.
    Step does not synchronize; updating the graph input updates the held cap buffer."""
    expected = torch.linspace(0.5, 0.8, N)
    rig = _speed_cap_fabric(expected, torch.tensor([0.4]))
    draw = rig.adapter.default_arm_speed_scale
    assert torch.equal(draw, expected)
    assert draw.shape == (N,)
    assert rig.adapter.default_hand_speed_scale == pytest.approx(0.4)

    _forbid_host_sync(monkeypatch)
    rig.node.step()
    monkeypatch.undo()
    assert rig.adapter.default_arm_speed_scale is draw

    updated = torch.full((N,), 0.9)
    rig.arm_scale.set(updated)
    assert torch.equal(draw, updated)
    assert rig.adapter.default_arm_speed_scale is draw


@pytest.mark.parametrize("shape", [(N, 1), (N + 1,), (1, 1)])
def test_fabric_refuses_a_speed_cap_of_another_shape(shape: tuple[int, ...]) -> None:
    """A cap is a scalar or one value per env: anything else fails at reset, never broadcast."""
    with pytest.raises(ValueError, match=r"arm_speed_scale must be a scalar or one value per env"):
        _speed_cap_fabric(torch.full(shape, 0.5), torch.tensor([0.4]))
