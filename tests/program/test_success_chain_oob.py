"""Table-derived lift bounds and their termination behavior, without a simulator."""

import math
import subprocess
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from dex_tensors.engine import Feedback, Tick, build, external

from dextrah.compat.isaaclab_presets import resolve_presets
from dextrah.envs.kuka_allegro.lift.program_env_cfg import DextrahKukaAllegroLiftProgramEnvCfg
from dextrah.envs.program_env_cfg import RUNTIME_FIELDS
from dextrah.nodes.scene.mesh_object import MeshObjectSourceNode, MeshObjectSourceNodeCfg
from dextrah.nodes.scene.primitive_object import (
    PrimitiveObjectSourceNode,
    PrimitiveObjectSourceNodeCfg,
)
from dextrah.nodes.scene.table import nominal_table_transform
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.bases import Info
from dextrah.program.mesh_colliders import AuthoredMeshHull
from dextrah.robots.base import RobotProfile
from dextrah.tasks.success_chain import SuccessChain
from dextrah.tasks.table_workspace import (
    IDENTITY_XYZW,
    TABLE_POSE_OVERRIDE_FIELD,
    TableWorkspace,
    widest_spawn_width,
)
from tests.program.conftest import fake_env_for
from tests.program.fakes import fake_mesh_library

# Independent oracle: table center (-.5725, .088, .235), half sizes
# (.3625, .58, .015), translation +/- .05, yaw +/- 5 degrees, margin .03.
# The widest spawn box [-.8, -.3] x [-.3, .5] lies inside this table envelope.
KA_BOUNDS = dict(
    x_min=-1.0641709088518996,
    x_max=-0.08082909114810052,
    y_min=-0.6013868816392385,
    y_max=0.7773868816392384,
    z_min=0.17,
)


def test_floor_margin_tuning_preserves_xy_padding() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import math
from dextrah.tasks import table_workspace as table_workspace
table_workspace.OOB_Z_MARGIN = 0.10
from dextrah.tasks.table_workspace import IDENTITY_XYZW, TableWorkspace
workspace = TableWorkspace(
    table_center=(0.0, 0.0, 1.0),
    table_half_extents=(1.0, 2.0, 0.1),
    table_rotation_xyzw=IDENTITY_XYZW,
    table_max_trans=0.2,
    table_max_z_rotation=0.0,
    spawn_centers_xy=((3.0, -4.0),),
    spawn_widths_xy=(2.0, 4.0),
)
actual = workspace.out_of_bounds()
expected = dict(x_min=-1.23, x_max=4.03, y_min=-6.03, y_max=2.23, z_min=0.80)
assert all(math.isclose(actual[key], value, abs_tol=1e-12)
           for key, value in expected.items()), actual
""",
        ],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _ka_workspace() -> TableWorkspace:
    cfg = resolve_presets(DextrahKukaAllegroLiftProgramEnvCfg())
    spawn = cfg.adr_custom_cfg_dict["object_spawn"]
    return TableWorkspace.from_world(
        "kuka_allegro_boxes",
        table_max_trans=cfg.table.max_trans,
        table_max_z_rotation=cfg.table.max_z_rotation,
        spawn_center_xy=(cfg.spawn.x_center, cfg.spawn.y_center),
        left_right_offset=cfg.spawn.left_right_offset,
        active_arms=RobotProfile(cfg.profile_cfg).active_arms,
        spawn_widths_xy=(
            widest_spawn_width(spawn["x_width_spawn"]),
            widest_spawn_width(spawn["y_width_spawn"]),
        ),
    )


@pytest.mark.parametrize("robot_base_z", [0.0, 0.4])
@pytest.mark.parametrize("explicit_none", [False, True], ids=["absent_pose", "none_pose"])
def test_ka_table_envelope_in_object_state_frame(robot_base_z: float, explicit_none: bool) -> None:
    # ObjectStateNode removes base z from the table and object world positions alike.
    assert _ka_workspace().out_of_bounds() == pytest.approx(KA_BOUNDS, abs=1e-12)
    cfg = DextrahKukaAllegroLiftProgramEnvCfg()
    cfg.profile_cfg.robot_base_pos = (0.0, 0.0, robot_base_z)
    if explicit_none:
        cfg.table_pose_override = None
    env = fake_env_for(cfg)
    program = cfg.build_program(env)
    actual = program.graph.nodes["out_of_bounds"].cfg
    assert {key: getattr(actual, key) for key in KA_BOUNDS} == pytest.approx(KA_BOUNDS, abs=1e-12)


@pytest.mark.parametrize("robot_base_z", [0.0, 0.4])
@pytest.mark.parametrize("pose_container", ["list", "tuple"])
def test_declared_pose_moves_scene_table_and_bounds_together(
    monkeypatch: pytest.MonkeyPatch, robot_base_z: float, pose_container: str
) -> None:
    from dextrah.assets.tree_paths import SCENE_OBJECTS_TREE
    from dextrah.nodes.scene import cloning
    from tests.conftest import bind_library_trees, stand_in_pin

    bind_library_trees({SCENE_OBJECTS_TREE: stand_in_pin(SCENE_OBJECTS_TREE)}, "mocked table spawn")
    assert TABLE_POSE_OVERRIDE_FIELD in RUNTIME_FIELDS
    cfg = DextrahKukaAllegroLiftProgramEnvCfg()
    cfg.profile_cfg.robot_base_pos = (0.0, 0.0, robot_base_z)
    cfg.table.max_trans = cfg.table.max_z_rotation = 0.0
    cfg.spawn.x_center, cfg.spawn.y_center = 1.0, 2.0
    cfg.adr_custom_cfg_dict["object_spawn"]["x_width_spawn"] = (0.0, 0.0)
    cfg.adr_custom_cfg_dict["object_spawn"]["y_width_spawn"] = (0.0, 0.0)
    row = [1.0, 2.0, 0.7 + robot_base_z, 0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)]
    match pose_container:
        case "list":
            pose = [row]
        case "tuple":
            pose = (tuple(row),)
        case _:
            raise ValueError(f"Unexpected pose container: {pose_container}")
    setattr(cfg, TABLE_POSE_OVERRIDE_FIELD, pose)
    env = fake_env_for(cfg)
    program = cfg.build_program(env)
    env.scene = SimpleNamespace(
        cloner_cfg=SimpleNamespace(clone_template="/World/envs/env_{}"), rigid_objects={}
    )

    # Keep real YAML loading and declared/randomized pose selection; replace USD assets only.
    class FakeRigidObjectCfg(SimpleNamespace):
        InitialStateCfg = SimpleNamespace

    fake_sim = ModuleType("isaaclab.sim")
    fake_sim.UsdFileCfg = SimpleNamespace
    fake_assets = ModuleType("isaaclab.assets")
    fake_assets.RigidObjectCfg = FakeRigidObjectCfg
    fake_assets.RigidObject = lambda asset_cfg: SimpleNamespace(cfg=asset_cfg)
    fake_isaaclab = ModuleType("isaaclab")
    fake_isaaclab.sim, fake_isaaclab.assets = fake_sim, fake_assets
    monkeypatch.setitem(sys.modules, "isaaclab", fake_isaaclab)
    monkeypatch.setitem(sys.modules, "isaaclab.sim", fake_sim)
    monkeypatch.setitem(sys.modules, "isaaclab.assets", fake_assets)
    monkeypatch.setattr(
        cloning,
        "resolve_clone_paths",
        lambda *_: ("/World/envs/env_0/table", "/World/envs/env_{}/table"),
    )
    table = program.graph.nodes["table"]
    table.setup_scene()
    torch.testing.assert_close(
        table._table_pos_local, torch.tensor([row[:3]]).repeat(env.num_envs, 1)
    )
    torch.testing.assert_close(
        table._table_rot_xyzw, torch.tensor([row[3:]]).repeat(env.num_envs, 1)
    )
    assert table.table.cfg.init_state.pos == pytest.approx((1.0, 2.0, 0.7 + robot_base_z))
    actual = program.graph.nodes["out_of_bounds"].cfg
    expected = dict(x_min=0.39, x_max=1.61, y_min=1.6075, y_max=2.3925, z_min=0.685)
    assert {key: getattr(actual, key) for key in expected} == pytest.approx(expected)


@pytest.mark.parametrize("pose_container", ["numpy", "torch"])
def test_declared_pose_refuses_non_sequence_arrays(pose_container: str) -> None:
    row = [1.0, 2.0, 0.7, 0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)]
    if pose_container == "numpy":
        pose = np.array([row])
    elif pose_container == "torch":
        pose = torch.tensor([row])
    else:
        raise ValueError(f"Unexpected pose container: {pose_container}")
    cfg = DextrahKukaAllegroLiftProgramEnvCfg()
    setattr(cfg, TABLE_POSE_OVERRIDE_FIELD, pose)
    with pytest.raises(TypeError, match=r"TableSourceNodeCfg.declared_pose: expected .*got"):
        cfg.build_program(fake_env_for(cfg))


def test_union_includes_spawn_extending_beyond_table() -> None:
    workspace = TableWorkspace(
        table_center=(0.0, 0.0, 1.0),
        table_half_extents=(1.0, 2.0, 0.1),
        table_rotation_xyzw=IDENTITY_XYZW,
        table_max_trans=0.2,
        table_max_z_rotation=0.0,
        spawn_centers_xy=((3.0, -4.0),),
        spawn_widths_xy=(2.0, 4.0),
    )
    assert workspace.out_of_bounds() == pytest.approx(
        dict(x_min=-1.23, x_max=4.03, y_min=-6.03, y_max=2.23, z_min=0.87)
    )


def test_yaw_envelope_includes_interior_extrema() -> None:
    # A 3-4-5 rectangle reaches half extent 5 at an interior yaw, not at 90 degrees.
    workspace = TableWorkspace(
        table_center=(0.0, 0.0, 1.0),
        table_half_extents=(3.0, 4.0, 0.1),
        table_rotation_xyzw=IDENTITY_XYZW,
        table_max_trans=0.2,
        table_max_z_rotation=math.pi / 2,
        spawn_centers_xy=((0.0, 0.0),),
        spawn_widths_xy=(0.0, 0.0),
    )
    assert workspace.out_of_bounds() == pytest.approx(
        dict(x_min=-5.23, x_max=5.23, y_min=-5.23, y_max=5.23, z_min=0.87)
    )


def test_success_chain_uses_derived_box_at_each_face() -> None:
    positions = [[-0.9, 0.0, 0.75], [-0.55, 0.1, 0.18]]
    expected = [False, False]
    for key, axis, outside_direction in (
        ("x_min", 0, -1),
        ("x_max", 0, 1),
        ("y_min", 1, -1),
        ("y_max", 1, 1),
        ("z_min", 2, -1),
    ):
        for outside in (False, True):
            position = [-0.55, 0.1, 0.5]
            offset = 0.001 * outside_direction * (1 if outside else -1)
            position[axis] = KA_BOUNDS[key] + offset
            positions.append(position)
            expected.append(outside)
    count = len(positions)
    with build("success", info=Info(count, "cpu")) as graph:
        object_pos = external("object_pos", shape=(count, 3))
        error = external("error", shape=(count,))
        timeout = external("timeout", shape=(count,), dtype=torch.bool)
        chain = SuccessChain(
            error=error,
            tolerance=0.1,
            object_pos=object_pos,
            workspace=_ka_workspace(),
            step_dt=1 / 30,
            success_timeout=2.0,
            truncate_on_success=False,
            episode_timeout=timeout,
            mean_success=Feedback(),
        )
    object_pos.set(torch.tensor(positions))
    error.set(torch.ones(count))
    timeout.set(torch.zeros(count, dtype=torch.bool))
    graph.reset()
    assert torch.equal(chain.terminations.terminated, torch.tensor(expected))
    assert not chain.terminations.truncated.any()


@pytest.mark.parametrize(
    ("argument", "message"),
    [("workspace", "TableWorkspace"), ("oob", "unexpected keyword argument 'oob'")],
)
def test_hand_typed_bounds_are_refused(argument: str, message: str) -> None:
    with pytest.raises(TypeError, match=message), build("invalid", info=Info(1, "cpu")):
        SuccessChain(
            error=external("error", shape=(1,)),
            tolerance=0.1,
            object_pos=external("object_pos", shape=(1, 3)),
            step_dt=1 / 30,
            success_timeout=2.0,
            truncate_on_success=False,
            episode_timeout=external("timeout", shape=(1,), dtype=torch.bool),
            mean_success=Feedback(),
            **{argument: KA_BOUNDS},
        )


@pytest.mark.parametrize(
    "x_width_spawn", [(0.0, 4.0), (4.0, 0.0), (-4.0, 2.0), (2.0, -4.0), (-4.0, -2.0)]
)
@pytest.mark.parametrize(
    "y_width_spawn", [(0.0, 6.0), (6.0, 0.0), (-6.0, 3.0), (3.0, -6.0), (-6.0, -3.0)]
)
def test_lift_build_reads_overridden_geometry(
    x_width_spawn: tuple[float, float], y_width_spawn: tuple[float, float]
) -> None:
    cfg = DextrahKukaAllegroLiftProgramEnvCfg()
    cfg.table.max_trans = 0.0
    cfg.table.max_z_rotation = 0.0
    cfg.spawn.x_center, cfg.spawn.y_center = 2.0, -3.0
    cfg.adr_custom_cfg_dict["object_spawn"]["x_width_spawn"] = x_width_spawn
    cfg.adr_custom_cfg_dict["object_spawn"]["y_width_spawn"] = y_width_spawn
    env = fake_env_for(cfg)
    program = cfg.build_program(env)
    actual = program.graph.nodes["out_of_bounds"].cfg
    expected = dict(x_min=-0.965, x_max=4.03, y_min=-6.03, y_max=0.698, z_min=0.22)
    assert {key: getattr(actual, key) for key in expected} == pytest.approx(expected)


@pytest.mark.parametrize("use_mesh_objects", [False, True])
@pytest.mark.parametrize(("offset", "expected_y"), [(1.5, (-0.522, 2.03)), (-1.5, (-1.83, 0.698))])
def test_lift_bounds_include_arm_side_spawn_offset(
    use_mesh_objects: bool, offset: float, expected_y: tuple[float, float]
) -> None:
    cfg = DextrahKukaAllegroLiftProgramEnvCfg()
    cfg.objects.use_mesh = use_mesh_objects
    cfg.spawn.left_right_offset = offset
    cfg.table.max_trans = 0.0
    cfg.table.max_z_rotation = 0.0
    env = fake_env_for(cfg)
    assert env.profile.active_arms == [0]
    program = cfg.build_program(env)
    actual = program.graph.nodes["out_of_bounds"].cfg
    # The active arm's spawn center is .1 + offset, with widest half width .4.
    assert (actual.y_min, actual.y_max) == pytest.approx(expected_y)


class _PrimitiveSetupOnly(PrimitiveObjectSourceNode):
    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        # Replace USD-created constants and stop before simulator writes; keep setup real.
        self._multi_object_idx_onehot = torch.ones(self.env.num_envs, 1)
        self._object_scale = torch.ones(self.env.num_envs, 1)
        self._ensure_setup()


class _MeshSetupOnly(MeshObjectSourceNode):
    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        fake_mesh_library(self, torch.ones(self.env.num_envs, 1), torch.ones(self.env.num_envs, 1))
        self._ensure_setup()


@dataclass(kw_only=True)
class _MeshSetupOnlyCfg(MeshObjectSourceNodeCfg):
    class_type = _MeshSetupOnly


@dataclass(kw_only=True)
class _PrimitiveSetupOnlyCfg(PrimitiveObjectSourceNodeCfg):
    class_type = _PrimitiveSetupOnly


@pytest.mark.parametrize("use_mesh_objects", [False, True])
@pytest.mark.parametrize("active_arms", [(0,), (1,), (0, 1)])
@pytest.mark.parametrize("offset", [-1.5, 1.5])
def test_spawn_source_distribution_fits_derived_bounds(
    use_mesh_objects: bool, active_arms: tuple[int, ...], offset: float
) -> None:
    cfg = DextrahKukaAllegroLiftProgramEnvCfg()
    cfg.spawn.left_right_offset = offset
    env = SimpleNamespace(cfg=cfg, num_envs=4, device="cpu", physics_backend=PhysicsBackend.PHYSX)
    profile = SimpleNamespace(active_arms=list(active_arms))
    if use_mesh_objects:
        node_cfg = _MeshSetupOnlyCfg(
            x_center=cfg.spawn.x_center,
            y_center=cfg.spawn.y_center,
            left_right_offset=offset,
            height_above_table=cfg.spawn.height_above_table,
            usd_subprim_path="",
            spawn_objects_per_env=cfg.objects.spawn_per_env,
            newton_collider=AuthoredMeshHull(),
        )
    else:
        node_cfg = _PrimitiveSetupOnlyCfg(
            x_center=cfg.spawn.x_center,
            y_center=cfg.spawn.y_center,
            left_right_offset=offset,
            height_above_table=cfg.spawn.height_above_table,
        )
    with build("spawn_center", info=Info(4, "cpu"), profile=profile) as graph:
        tick = Tick()
        width = external("width", shape=())
        obj = node_cfg.make(
            env,
            refresh_on=tick.tick,
            spawn_x_width=width,
            spawn_y_width=width,
            spawn_rotation=width,
        )
    graph.reset()
    bounds = TableWorkspace.from_world(
        "kuka_allegro_boxes",
        table_max_trans=0.0,
        table_max_z_rotation=0.0,
        spawn_center_xy=(cfg.spawn.x_center, cfg.spawn.y_center),
        left_right_offset=offset,
        active_arms=active_arms,
        spawn_widths_xy=(0.5, 0.8),
    ).out_of_bounds()
    assert bounds["x_min"] <= obj._x_center - 0.25
    assert obj._x_center + 0.25 <= bounds["x_max"]
    assert torch.all(obj._y_center - 0.4 >= bounds["y_min"])
    assert torch.all(obj._y_center + 0.4 <= bounds["y_max"])


@pytest.mark.parametrize("robot_base_z", [0.0, 0.4])
@pytest.mark.parametrize(
    ("rotation_xyzw", "expected_xy", "expected_z"),
    [
        ((0.0, 0.0, 0.0, 1.0), (0.6075, 1.3925, 1.39, 2.61), 0.685),
        ((0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)), (0.39, 1.61, 1.6075, 2.3925), 0.685),
        (
            (0.0, math.sin(math.pi / 12), 0.0, math.cos(math.pi / 12)),
            (0.648565791128141, 1.351434208871859, 1.39, 2.61),
            0.5017403810567664,
        ),
    ],
    ids=["identity", "yaw_90", "pitch_30"],
)
def test_declared_table_pose_with_zero_jitter(
    robot_base_z: float,
    rotation_xyzw: tuple[float, float, float, float],
    expected_xy: tuple[float, float, float, float],
    expected_z: float,
) -> None:
    cfg = DextrahKukaAllegroLiftProgramEnvCfg()
    cfg.table.max_trans = 0.0
    cfg.table.max_z_rotation = 0.0
    cfg.profile_cfg.robot_base_pos = (0.0, 0.0, robot_base_z)
    cfg.spawn.x_center, cfg.spawn.y_center = 1.0, 2.0
    cfg.adr_custom_cfg_dict["object_spawn"]["x_width_spawn"] = (0.0, 0.0)
    cfg.adr_custom_cfg_dict["object_spawn"]["y_width_spawn"] = (0.0, 0.0)
    # The sim plant declares an env-local XYZW pose, including robot base height.
    # Its table source applies neither translation nor yaw jitter to that pose.
    cfg.table_pose_override = [[1.0, 2.0, 0.7 + robot_base_z, *rotation_xyzw]]
    env = fake_env_for(cfg)
    program = cfg.build_program(env)
    actual = program.graph.nodes["out_of_bounds"].cfg
    assert (actual.x_min, actual.x_max, actual.y_min, actual.y_max) == pytest.approx(expected_xy)
    # At 30-degree pitch the lowest upper corner is .7 - .3625*sin(30) + .015*cos(30).
    assert actual.z_min == pytest.approx(expected_z)


@pytest.mark.parametrize("robot_base_z", [0.0, 0.4])
def test_nominal_sim_table_preserves_training_termination_envelope(robot_base_z: float) -> None:
    cfg = DextrahKukaAllegroLiftProgramEnvCfg()
    cfg.profile_cfg.robot_base_pos = (0.0, 0.0, robot_base_z)
    cfg.table_pose_override = nominal_table_transform("kuka_allegro_boxes", robot_base_z)
    env = fake_env_for(cfg, num_envs=3)
    program = cfg.build_program(env)
    actual = program.graph.nodes["out_of_bounds"].cfg
    assert {key: getattr(actual, key) for key in KA_BOUNDS} == pytest.approx(KA_BOUNDS)
    # These positions exercise floor slack, the table-edge expansion, and lateral
    # jitter slack. Declaring the nominal table must preserve all three.
    positions = torch.tensor([[-0.55, 0.1, 0.21], [-0.9, 0.0, 0.75], [-1.0, 0.0, 0.75]])
    for name, value in {
        "object_state.object_pos": positions,
        "episode.episode_timeout": torch.zeros(3, dtype=torch.bool),
        "success_trunc.success_truncated": torch.zeros(3, dtype=torch.bool),
    }.items():
        program.graph.pin(program.graph.ref(name), value)
    terminations = program.graph.nodes["terminations"]
    assert not terminations.terminated.any()
    assert not terminations.truncated.any()


def test_tilted_declared_table_envelope_contains_translation_and_yaw_slack() -> None:
    cfg = DextrahKukaAllegroLiftProgramEnvCfg()
    cfg.spawn.x_center, cfg.spawn.y_center = 1.0, 2.0
    cfg.adr_custom_cfg_dict["object_spawn"]["x_width_spawn"] = (0.0, 0.0)
    cfg.adr_custom_cfg_dict["object_spawn"]["y_width_spawn"] = (0.0, 0.0)
    cfg.table_pose_override = [
        [1.0, 2.0, 0.7, 0.0, math.sin(math.pi / 12), 0.0, math.cos(math.pi / 12)]
    ]
    program = cfg.build_program(fake_env_for(cfg))
    actual = program.graph.nodes["out_of_bounds"].cfg
    # An independent corner oracle: pitch the table by 30 degrees, then sweep yaw.
    # Every corner must retain the 5 cm translation allowance and the 3 cm margin.
    for x, y, z, yaw in product(
        (-0.3625, 0.3625), (-0.58, 0.58), (-0.015, 0.015), (-math.pi / 36, 0.0, math.pi / 36)
    ):
        pitched_x = x * math.cos(math.pi / 6) + z * math.sin(math.pi / 6)
        world_x = 1.0 + pitched_x * math.cos(yaw) - y * math.sin(yaw)
        world_y = 2.0 + pitched_x * math.sin(yaw) + y * math.cos(yaw)
        assert actual.x_min + 0.08 - 1e-12 <= world_x <= actual.x_max - 0.08 + 1e-12
        assert actual.y_min + 0.08 - 1e-12 <= world_y <= actual.y_max - 0.08 + 1e-12
    assert actual.z_min == pytest.approx(0.4517403810567664)
