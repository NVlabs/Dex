"""CPU fake environments shared by the program lift tests and process smokes."""

from __future__ import annotations

import importlib
import math
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import torch

from dextrah.compat.isaaclab_cfg import ArticulationCfg
from dextrah.envs.program_env_cfg import (
    FixedGoalCfg,
    JointResetCfg,
    ObjectSetCfg,
    SpawnCenterCfg,
    TableCfg,
    VisualDRCfg,
)
from dextrah.physics.backend import PhysicsBackend
from dextrah.robots import ROBOT_CELLS
from dextrah.robots.cell import active_hand
from dextrah.tacmap_sensor.torch_jit_utils import tacmap_blur, tacmap_blur_kernel

if TYPE_CHECKING:
    from dex_tensors.engine import Node

    from dextrah.envs.program_env_cfg import ProgramEnvCfg
    from dextrah.nodes.contact import ContactSensorSourceNode
    from dextrah.nodes.fixture import FixtureSourceNode
    from dextrah.nodes.scene.adr_stepper import ADRStepperNode
    from dextrah.nodes.scene.articulation import ArticulationSourceNode
    from dextrah.nodes.scene.mesh_object import MeshObjectSourceNode
    from dextrah.nodes.scene.table import TableSourceNode
    from dextrah.program.obs_layout import RoleObs
    from dextrah.program.specs.insertion import InsertionSpec
    from dextrah.robots.cell import RobotCellCfg
    from dextrah.tacmap_sensor.sharpa_tacmap_cfg import SharpaTacmapCfg
    from dextrah.tasks.observations.geometry import MeshPointDistanceNode

from dextrah.nodes.camera_rig import (
    CameraStreamCfg,
    CameraStreamParentCfg,
    DepthCameraMaskCfg,
    RobotBaseCameraParentCfg,
)
from dextrah.nodes.scene.camera import CameraSourceNodeCfg
from dextrah.nodes.scene.mesh_object import MESH_OBJECT_PRIM_TEMPLATE
from dextrah.nodes.scene.sim_io import scene_renderer_type
from dextrah.program.mesh_colliders import AuthoredMeshHull
from dextrah.robots.base import RobotProfile
from dextrah.robots.kuka_allegro.profile import KUKA_ALLEGRO_PROFILE_CFG
from dextrah.sensors.camera import PinholeLens

N = 4


def patch_robot_cell(monkeypatch: pytest.MonkeyPatch, cell: RobotCellCfg) -> None:
    """Replace one indexed cell so every reader sees the same test rig."""
    module, constant = ROBOT_CELLS[cell.profile_cfg.name]
    monkeypatch.setattr(importlib.import_module(module), constant, cell)


class FakeTacmap:
    """Fixed byte maps in the sensor's flattened layout, through the sensor's own blur when its
    cfg blurs; no raycast."""

    def __init__(self, cfg: SharpaTacmapCfg) -> None:
        self.cfg = cfg
        points = np.load(cfg.points_npy)[:: cfg.resolution_step, :: cfg.resolution_step]
        self.map_height, self.map_width = points.shape[:2]
        self.data = SimpleNamespace(output={})
        self.target: SimpleNamespace | None = None
        self.reset_calls: list[torch.Tensor | None] = []

    def bind_target_object(self, obj: SimpleNamespace) -> None:
        self.target = obj

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self.reset_calls.append(env_ids)

    def load(self, maps: torch.Tensor) -> None:
        """Serve (N, H, W) uint8 maps as the real sensor's (N, H*W, 1)."""
        if maps.dtype != torch.uint8 or maps.ndim != 3:
            raise ValueError("FakeTacmap maps must be a uint8 tensor of shape (N, H, W)")
        if maps.shape[1:] != (self.map_height, self.map_width):
            raise ValueError("FakeTacmap maps must match the subsampled sensor map dimensions")
        blur = (
            tacmap_blur_kernel(self.cfg.resolution_step, device=maps.device)
            if self.cfg.blur
            else None
        )
        if blur is not None:
            maps = tacmap_blur(maps, *blur)
        self.data.output["distance_along_normal"] = maps.reshape(maps.shape[0], -1, 1)


def fake_tacmap_module() -> ModuleType:
    """Replace the Kit-only sensor import while retaining the real sensor cfg."""
    module = ModuleType("dextrah.tacmap_sensor.sharpa_tacmap")
    module.SharpaTacmap = FakeTacmap
    return module


def fixed_tactile_maps(
    num_envs: int,
    num_fingers: int,
    h: int,
    w: int,
    *,
    seed: int,
) -> torch.Tensor:
    """Seeded bytes, including full-scale readings and entire contact-free maps."""
    maps = torch.randint(
        0,
        256,
        (num_envs, num_fingers, h, w),
        dtype=torch.uint8,
        generator=torch.Generator().manual_seed(seed),
    )
    maps[:, :, 0, 0] = 255
    maps[::2, ::2] = 0
    return maps


def sensor_blurred(maps: torch.Tensor, step: int) -> torch.Tensor:
    """(N, F, H, W) uint8 maps through the TacMap sensor's Gaussian at ``step``, each finger's
    (N, H, W) maps as its own sensor blurs them (the maps themselves when ``step`` has no kernel)."""
    blur = tacmap_blur_kernel(step, device=maps.device)
    if blur is None:
        return maps
    return torch.stack(
        [tacmap_blur(maps[:, finger], *blur) for finger in range(maps.shape[1])], dim=1
    )


def tactile_bodies_without(finger: str) -> dict[str, str]:
    """The RS rig with one missing finger-body assignment."""
    from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL

    bodies = dict(active_hand(RIZON_SHARPA_CELL.profile_cfg).tactile.finger_bodies)
    del bodies[finger]
    return bodies


def rs_stereo_eye_node_cfg(
    stream: str,
    *,
    img_width: int,
    img_height: int,
    rand_rot_range_deg: float,
    rand_pos_range_m: float,
    renderer_cfg: Any,
) -> CameraSourceNodeCfg:
    """A Rizon-Sharpa stereo student's camera node, stated by hand rather than by
    ``camera_rig``: ``left`` is the cell's left eye in the robot base frame, ``right`` its
    center eye on the left one; both at their measured K (taken at 320x240) on the
    23.59 mm / 21.02 mm pinhole, RGB, upright, with a 1.9 m mask inside the 2 m far clip."""
    from dextrah.geometry.transforms import pose_xyzw_from_transform
    from dextrah.robots.rizon_sharpa.camera_intrinsics import (
        RIZON_FMB_INTRINSIC_MATRICES,
    )
    from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
    from dextrah.sensors.camera_params import camera_in_camera, fixed_camera_params

    cameras = RIZON_SHARPA_CELL.cameras
    if stream == "left":
        record = fixed_camera_params(cameras["left"])
        pos, quat_xyzw = record.pos, record.quat_xyzw
    elif stream == "right":
        pos, quat_xyzw = pose_xyzw_from_transform(
            camera_in_camera(cameras["left"], cameras["center"])
        )
    else:
        raise ValueError(f"unknown stereo stream {stream!r}")
    return CameraSourceNodeCfg(
        name=stream,
        parent_link=None,
        pos=pos,
        quat_xyzw=quat_xyzw,
        data_types=("rgb",),
        img_width=img_width,
        img_height=img_height,
        focal_length_mm=23.59,
        horizontal_aperture_mm=21.02,
        intrinsic_matrix=RIZON_FMB_INTRINSIC_MATRICES[stream],
        intrinsics_source_resolution=(320, 240),
        lens=PinholeLens(),
        depth_clip_far=2.0,
        mask_depth_threshold=1.9,
        flip="none",
        rand_rot_range_deg=rand_rot_range_deg,
        rand_pos_range_m=rand_pos_range_m,
        mount_jitter="parent_euler",
        renderer_cfg=renderer_cfg,
    )


def fake_mesh_library(
    node: MeshObjectSourceNode, onehot: torch.Tensor, scale: torch.Tensor
) -> None:
    """What scene setup leaves on a mesh source for its first reset, without a stage: the
    round-robin library ``onehot`` encodes (one name and USD path per column, no catalog) and
    the per-env ``scale``; the USD bounds its geometry constants read are the CPU stand-in
    (``conftest.mesh_usd_bounds``), and each env's prim spawned with no Newton collider
    record (``finish_spawn`` on PhysX or the hull), the collider read as the hull."""
    names = tuple(f"object_{i}" for i in range(onehot.shape[1]))
    node._object_names = names
    node._object_usd_paths = tuple(f"{name}.usd" for name in names)
    node._catalog_assets = None
    node._multi_object_idx = onehot.argmax(dim=1)
    node._multi_object_idx_onehot = onehot
    node._object_scale = scale
    node._newton_collider = AuthoredMeshHull()
    node._newton_hull_masses = {
        MESH_OBJECT_PRIM_TEMPLATE.format(i): None for i in range(onehot.shape[0])
    }
    node._authored_stage = True


def stub_program_builder(monkeypatch: pytest.MonkeyPatch, name: str, builder: Any) -> None:
    """Register ``builder`` under the program builder ``name`` for one test: a registered cfg's
    ``build_program`` resolves its family's builder by name at build time. The installed task
    package registers first, so its import cannot replace the stub."""
    from dextrah.program import registry

    registry.get_program_builder(name)
    monkeypatch.setitem(
        registry._REGISTRY,
        name,
        registry.BuilderRegistration(
            name=name, module=builder.__module__, qualname=builder.__qualname__, builder=builder
        ),
    )


def fake_contact_sensor(force_matrix: torch.Tensor) -> SimpleNamespace:
    """Expose one force matrix through the program sensor API."""
    return SimpleNamespace(
        data=SimpleNamespace(force_matrix_w=force_matrix, normal_force_matrix_w=force_matrix)
    )


_ADR = {
    "object_wrench": {"max_linear_accel": (0.0, 10.0)},
    "object_spawn": {
        "x_width_spawn": (0.0, 0.5),
        "y_width_spawn": (0.0, 0.70),
        "rotation": (0.0, 1.0),
    },
    "object_state_noise": {
        "object_pos_noise": (0.0, 0.03),
        "object_pos_bias": (0.0, 0.02),
        "object_rot_noise": (0.0, 0.1),
        "object_rot_bias": (0.0, 0.08),
    },
    "robot_spawn": {"joint_pos_noise": (0.0, 0.0), "joint_vel_noise": (0.0, 0.0)},
    "robot_state_noise": {
        "robot_joint_pos_noise": (0.0, 0.08),
        "robot_joint_pos_bias": (0.0, 0.08),
        "robot_joint_vel_noise": (0.0, 0.18),
        "robot_joint_vel_bias": (0.0, 0.08),
    },
    "reward_weights": {
        "finger_curl_reg": (0.0, 0.0),
        "object_to_goal_sharpness": (15.0, 30.0),
        "lift_weight": (0.0, 0.0),
    },
    "pd_targets": {"velocity_target_factor": (1.0, 1.0)},
    "fabric_params": {
        "damping_gain": (10.0, 20.0),
        "arm_speed_scale": (1.0, 0.3),
        "hand_speed_scale": (1.0, 1.0),
    },
    "observation_annealing": {"coefficient": (0.0, 0.0)},
    "gravity": {"z_component": (0.0, -9.81)},
}

_STATIC = {
    "reward_weights": {
        "object_to_goal_weight": 5.0,
        "lift_sharpness": 8.5,
        "hand_to_object_weight": 1.0,
        "hand_to_object_sharpness": 5.0,
    }
}


def _fake_env():
    profile = RobotProfile(KUKA_ALLEGRO_PROFILE_CFG)
    profile.load_urdf()
    cfg = SimpleNamespace(
        spawn=SpawnCenterCfg(
            x_center=-0.60, y_center=0.1, left_right_offset=0.0, height_above_table=0.4
        ),
        table=TableCfg(max_trans=0.05, max_z_rotation=math.radians(5.0)),
        reset_robots_on_first_only=False,
        # The robot asset: only the scene setup the CPU builds never run reads it.
        robot_cfg=ArticulationCfg(prim_path="/World/envs/env_.*/Robot"),
        mesh_distance_max_m=2.0,
        objects=ObjectSetCfg(
            spawn_per_env=False, dir="visdex_objects", use_mesh=False, scale_min=0.5, scale_max=1.1
        ),
        adr_custom_cfg_dict=_ADR,
        static_params_dict=_STATIC,
        num_adr_increments=50,
        physics_adr_ranges={
            "robot_physics_material": {},
            "robot_joint_stiffness_and_damping": {},
            "robot_joint_friction": {},
            "object_physics_material": {},
            "object_scale_mass": {},
        },
        # The ADR stepper's curriculum (adr_boundary); adr_cfg_dict as
        # assemble_runtime_cfg builds it from the two above.
        enable_adr=True,
        enable_adr_advancement=True,
        starting_adr_increments=0,
        success_for_adr=0.5,
        min_steps_for_dr_change=0,
        joint_reset=JointResetCfg(lower=None, upper=None),
        cameras={},
        fabric_camera_mounts=(),
        num_rerenders_on_reset=0,
        renderer_cfg=None,
        visual_dr=VisualDRCfg(
            allow_partial_newton=True,
            texture_curriculum_full_from_start=False,
            randomize_board_materials=False,
        ),
        truncate_episodes_on_success=False,
        object_rot_noise_mode="additive",
        sim=SimpleNamespace(dt=1 / 120.0, device="cpu"),
        scene=SimpleNamespace(num_envs=N),
        decimation=2,
    )
    cfg.adr_cfg_dict = {"num_increments": cfg.num_adr_increments, **cfg.physics_adr_ranges}
    return SimpleNamespace(
        cfg=cfg,
        profile=profile,
        num_envs=N,
        device="cpu",
        physics_backend=PhysicsBackend.PHYSX,
        episode_length_buf=torch.zeros(N, dtype=torch.long),
        max_episode_length=600,
    )


def _fake_lift_env(action_mode="cspace"):
    # explicit action mode: the builder branches on profile.cfg.action_mode
    # (the shared _fake_env profile carries the pose_pca default)
    env = _fake_env()
    env.profile = RobotProfile(KUKA_ALLEGRO_PROFILE_CFG.replace(action_mode=action_mode))
    env.profile.load_urdf()
    env.cfg.goal = FixedGoalCfg(tolerance=0.1, position=(-0.5, 0.0, 0.75))
    return env


def _fake_distill_env():
    env = _fake_lift_env(action_mode="pose_pca")
    # the KA stereo rig at a small render size: the cell's left and right Realsenses (pinhole
    # intrinsics, no measured K), the right eye upside down, the default reset jitter
    env.cfg.cameras = {
        "left": CameraStreamCfg(
            fabric_obstacle=True,
            camera="left",
            parent=RobotBaseCameraParentCfg(),
            pair_with=None,
            img_width=32,
            img_height=24,
            flip="none",
            data_types=("rgb",),
            depth_clip_far=2.0,
            mask=DepthCameraMaskCfg(threshold_m=1.9),
            rand_rot_range_deg=3.0,
            rand_pos_range_m=0.03,
            mount_jitter="parent_euler",
            delay_steps=(0, 0),
            delay_fraction=(0.0, 0.0),
            pair_skew_fraction=(0.0, 0.0),
        ),
        "right": CameraStreamCfg(
            fabric_obstacle=True,
            camera="right",
            parent=CameraStreamParentCfg(stream="left"),
            pair_with="left",
            img_width=32,
            img_height=24,
            flip="rotate180",
            data_types=("rgb",),
            depth_clip_far=2.0,
            mask=DepthCameraMaskCfg(threshold_m=1.9),
            rand_rot_range_deg=2.0,
            rand_pos_range_m=0.003,
            mount_jitter="parent_euler",
            delay_steps=(0, 0),
            delay_fraction=(0.0, 0.0),
            pair_skew_fraction=(0.0, 0.0),
        ),
    }
    return env


def fake_insertion_env(cell: str) -> SimpleNamespace:
    """CPU env facts for the insertion block; no registered task is involved."""
    import copy

    from dextrah.envs.renderer_cfg import DextrahRendererCfg
    from dextrah.robots.rizon_sharpa.profile import RIZON_SHARPA_PROFILE_CFG

    env = _fake_env()
    profiles = {"ka": KUKA_ALLEGRO_PROFILE_CFG, "rs": RIZON_SHARPA_PROFILE_CFG}
    env.profile = RobotProfile(profiles[cell])
    env.profile.load_urdf()
    table_jitter = {"ka": (0.0, 0.0), "rs": (0.02, math.radians(2.0))}
    trans, z_rotation = table_jitter[cell]
    env.cfg.table = TableCfg(max_trans=trans, max_z_rotation=z_rotation)
    env.cfg.adr_custom_cfg_dict = copy.deepcopy(_ADR)
    env.cfg.objects = env.cfg.objects.replace(spawn_per_env=True)
    # The cell needs a renderer: the default.
    env.cfg.renderer_cfg = DextrahRendererCfg().default
    env.scene = SimpleNamespace(
        env_origins=torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 3.0, 1.0],
                [2.0, 3.0, 1.0],
            ]
        ),
        rigid_objects={},
    )
    return env


def scene_setup(env_cfg: Any, *, objects_dir: str | None) -> dict[str, Any]:
    """The scene-setup keywords a task builder resolves off ``env_cfg`` for a
    ``LiftScene`` (``objects_dir``: the cfg's ``objects.dir``) or ``InsertionScene``
    (``objects_dir`` None: the spec's USD is the object)."""
    return dict(
        robot_cfg=env_cfg.robot_cfg,
        renderer_type=scene_renderer_type(env_cfg),
        objects_dir=objects_dir,
        spawn_objects_per_env=env_cfg.objects.spawn_per_env,
    )


def insertion_cut_values(
    cfg: ProgramEnvCfg,
    spec: InsertionSpec,
    layouts: RoleObs,
    world_yaml_name: str,
    num_envs: int,
) -> dict[str, torch.Tensor]:
    """Stand-ins for the simulator's outputs of the insertion task ``cfg`` registers, read
    off that task's cfg, spec and role layouts alone, so a case pins its own task's
    values: the robot at rest in its home pose, the table at its nominal pose, the board at
    the spec's fixture pose, the peg at rest at its nominal spawn pose, nothing in contact.
    The table's translation is read only where a body follows the table, the one-hot only
    where a role observes it."""
    from dextrah.nodes.scene.table import nominal_table_transform

    def rows(value: tuple[float, ...]) -> torch.Tensor:
        return torch.tensor(value, dtype=torch.float32).repeat(num_envs, 1)

    robot = cfg.profile_cfg
    hand = active_hand(robot)
    q = rows(tuple(robot.home_position))
    table = torch.tensor(nominal_table_transform(world_yaml_name, float(robot.robot_base_pos[2])))
    fixture, obj = spec.fixture, spec.object
    values = {
        "articulation.joint_pos": q,
        "articulation.joint_vel": torch.zeros_like(q),
        "articulation.measured_joint_torque": torch.zeros_like(q),
        "articulation.env_origins": torch.zeros(num_envs, 3),
        "table.table_transforms": table.repeat(num_envs, 1),
        "board.board_pos": rows(fixture.position_m),
        "board.board_quat": rows(fixture.quat_xyzw),
        "board.board_reset_pos": rows(fixture.position_m),
        "board.board_scale": torch.full((num_envs, 1), fixture.scale_min),
        "obj.object_root_pos": rows(obj.spawn_position_m),
        "obj.object_reset_pos": rows(obj.spawn_position_m),
        "obj.object_root_quat": rows(obj.spawn_quat_xyzw),
        "obj.object_root_vel": torch.zeros(num_envs, 6),
        "obj.object_mass": torch.ones(num_envs, 1),
        "obj.object_scale": torch.full((num_envs, 1), obj.scale_min),
        "obj.object_pc_local": torch.zeros(num_envs, 64, 3),
        "adr_stepper.adr_level": torch.tensor(0.0),
        **{
            f"contact_sensors.contact_force_{body}": torch.zeros(num_envs, 3)
            for body in hand.contacts.bodies
        },
        "contact_sensors.object_target_contact_force": torch.zeros(num_envs, 3),
        "contact_sensors.object_target_contact_scalar": torch.zeros(num_envs),
    }
    if spec.penalty.receptacle_contact_penalty_built:
        values["contact_sensors.receptacle_unwanted_contact_scalar"] = torch.zeros(num_envs)
    if spec.penalty.fingertip_force_penalty_built:  # its extras read the in-contact count
        values["contact_sensors.num_fingers_in_contact"] = torch.zeros(num_envs)
    if fixture.follow_table_translation or obj.follow_table_translation:
        values["table.table_translation"] = torch.zeros(num_envs, 3)
    if any("multi_object_idx_onehot" in layout.names for layout in layouts.roles.values()):
        values["obj.multi_object_idx_onehot"] = torch.ones(num_envs, 1)
    return values


# The TacMap maps' native side (``nodes/tactile.py``: H = W = ceil(240 / resolution_step)).
TACMAP_SIDE = 240


def insertion_student_cut_values(
    cfg: ProgramEnvCfg,
    spec: InsertionSpec,
    layouts: RoleObs,
    world_yaml_name: str,
    num_envs: int,
    *,
    tactile: bool,
) -> dict[str, torch.Tensor]:
    """``insertion_cut_values`` for an insertion student, plus what its aux labels and
    sensors read from the simulator: the per-body fingertip force magnitudes, black frames and
    empty masks from both eyes at the cfg's render size and, with ``tactile``, contact-free
    TacMap byte maps at the cfg's resolution step. Without the joint torques: no student role
    reads ``measured_joint_torque``."""
    hand = active_hand(cfg.profile_cfg)
    camera = cfg.cameras["left"]
    image = torch.zeros(num_envs, camera.img_height, camera.img_width, 3, dtype=torch.uint8)
    mask = torch.zeros(num_envs, 1, camera.img_height, camera.img_width)
    teacher_values = insertion_cut_values(cfg, spec, layouts, world_yaml_name, num_envs)
    del teacher_values["articulation.measured_joint_torque"]
    values = {
        **teacher_values,
        "contact_sensors.fingertip_contact_forces": torch.zeros(
            num_envs, len(hand.contacts.bodies)
        ),
        "left_camera.img_left_raw": image,
        "right_camera.img_right_raw": image.clone(),
        "left_camera.mask_left": mask,
        "right_camera.mask_right": mask.clone(),
    }
    if tactile:
        fingers = len(hand.tactile.finger_order)
        side = math.ceil(TACMAP_SIDE / cfg.tactile.resolution_step)
        values |= {
            "sharpa_tactile.sharpa_tactile_deform_raw": torch.zeros(
                num_envs, fingers, side, side, dtype=torch.uint8
            ),
            **{
                f"sharpa_tactile.sharpa_tactile_{name}": torch.zeros(num_envs, fingers)
                for name in ("deform_max", "deform_mean", "contact")
            },
        }
    return values


class InsertionRigidObject:
    """Simulator storage only: real insertion nodes still reset and read each pose."""

    def __init__(self) -> None:
        import warp as wp

        self.data = SimpleNamespace(
            root_pos_w=torch.zeros(N, 3),
            root_quat_w=torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(N, 1),
            root_vel_w=torch.ones(N, 6),
        )
        self.mass = torch.full((N, 1), 0.2)
        # The shape compat.isaaclab.read_rigid_body_masses holds the read to.
        self.num_instances, self.num_bodies = N, 1

        def get_masses() -> wp.array:
            return wp.from_torch(self.mass)

        self.root_view = SimpleNamespace(get_masses=get_masses)

    def write_root_pose_to_sim_index(
        self,
        *,
        root_pose: torch.Tensor,
        env_ids: torch.Tensor | None = None,
    ) -> None:
        rows = slice(None) if env_ids is None else env_ids
        self.data.root_pos_w[rows] = root_pose[:, :3]
        self.data.root_quat_w[rows] = root_pose[:, 3:]

    def write_root_velocity_to_sim_index(
        self,
        *,
        root_velocity: torch.Tensor,
        env_ids: torch.Tensor,
    ) -> None:
        self.data.root_vel_w[env_ids] = root_velocity


class SimCallRecorder:
    """Record dependency dispatch while providing distinctive CPU source values."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Node, tuple[torch.Tensor | int | None, ...]]] = []

    def record(self, name: str, node: Node, *args: torch.Tensor | int | None) -> None:
        self.calls.append((name, node, args))


class RecordingArticulationSim(SimCallRecorder):
    def setup(self, node: ArticulationSourceNode) -> None:
        self.record("setup", node)

    def read_sim(self, node: ArticulationSourceNode) -> None:
        self.record("read_sim", node)
        for name, width, value in (
            ("joint_pos", 2, 10.0),
            ("joint_vel", 2, 20.0),
            ("measured_joint_torque", 2, 30.0),
            ("env_origins", 3, 50.0),
        ):
            setattr(node, name, torch.full((N, width), value))

    def spawn(self, node: ArticulationSourceNode, env_ids: torch.Tensor | None) -> None:
        self.record("spawn", node, env_ids)
        rows = slice(None) if env_ids is None else env_ids
        node.joint_pos[rows] = 100.0
        node.joint_vel[rows] = 200.0

    def set_joint_targets(
        self,
        node: ArticulationSourceNode,
        q: torch.Tensor,
        qd: torch.Tensor | None,
    ) -> None:
        self.record("set_joint_targets", node, q, qd)


class RecordingMeshObjectSim(SimCallRecorder):
    def setup(self, node: MeshObjectSourceNode) -> None:
        self.record("setup", node)
        node.object_root_pos = torch.full((N, 3), 1.0)
        node.object_root_quat = torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(N, 1)
        node.object_root_vel = torch.full((N, 6), 2.0)
        node.object_mass = torch.full((N, 1), 3.0)

    def spawn(self, node: MeshObjectSourceNode, env_ids: torch.Tensor | None) -> None:
        self.record("spawn", node, env_ids)
        rows = slice(None) if env_ids is None else env_ids
        node.object_root_pos[rows] = 4.0

    def read_sim(self, node: MeshObjectSourceNode) -> None:
        self.record("read_sim", node)
        node.object_root_pos.fill_(5.0)

    def apply_wrench(
        self,
        node: MeshObjectSourceNode,
        forces: torch.Tensor,
        torques: torch.Tensor,
    ) -> None:
        self.record("apply_wrench", node, forces, torques)


class RecordingTableSim(SimCallRecorder):
    def __init__(self) -> None:
        super().__init__()
        self.pose = torch.arange(N * 7, dtype=torch.float32).reshape(N, 7)
        self.translation: torch.Tensor | None = torch.arange(N * 3, dtype=torch.float32).reshape(
            N, 3
        )

    def seed_pose(self, node: TableSourceNode) -> torch.Tensor:
        self.record("seed_pose", node)
        return self.pose

    def seed_translation(self, node: TableSourceNode) -> torch.Tensor | None:
        self.record("seed_translation", node)
        return self.translation


class RecordingADRSim(SimCallRecorder):
    def __init__(self) -> None:
        super().__init__()
        self.level = 7

    def setup(self, node: ADRStepperNode) -> None:
        self.record("setup", node)
        if node._setup_done:
            return
        node._adr = self
        node.local_increment = torch.tensor(self.level)
        node._global_min_increment = torch.tensor(self.level)
        node._setup_done = True

    def num_increments(self) -> int:
        return self.level

    def set_num_increments(self, increment: int) -> None:
        self.level = increment


class RecordingFixtureSim(SimCallRecorder):
    def __init__(self) -> None:
        super().__init__()
        self.pose = torch.tensor([9.0, 8.0, 7.0, 0.0, 0.0, 0.0, 1.0]).repeat(N, 1)
        self.scale = torch.tensor([[0.5], [1.0], [1.5], [2.0]])

    def seed_scale(self, node: FixtureSourceNode) -> torch.Tensor:
        self.record("seed_scale", node)
        return self.scale

    def write_pose(
        self,
        node: FixtureSourceNode,
        pose: torch.Tensor,
        env_ids: torch.Tensor,
    ) -> None:
        self.record("write_pose", node, pose, env_ids)
        self.pose[env_ids] = pose

    def read_sim(self, node: FixtureSourceNode) -> None:
        self.record("read_sim", node)
        node.board_pos = self.pose[:, :3]
        node.board_quat = self.pose[:, 3:]


class RecordingContactSim(SimCallRecorder):
    def read_sim(self, node: ContactSensorSourceNode) -> None:
        self.record("read_sim", node)
        for name, shape in (
            ("fingertip_contact_forces", (N, 1)),
            ("num_fingers_in_contact", (N,)),
            ("num_fingers_in_contact_obs", (N, 1)),
            ("contact_force_index", (N, 3)),
            ("object_target_contact_force", (N, 3)),
            ("object_target_contact_scalar", (N,)),
        ):
            setattr(node, name, torch.full(shape, 6.0))


class RecordingMeshQuery(SimCallRecorder):
    def query(
        self,
        node: MeshPointDistanceNode,
        query_points: torch.Tensor,
        transforms: torch.Tensor,
    ) -> torch.Tensor:
        self.record("query", node, query_points, transforms)
        return query_points.norm(dim=-1)


# ── reposing ─────────────────────────────────────────────────────────────────────

if TYPE_CHECKING:
    from dextrah.program.specs.reposing import ReposingSpec


def reposing_cut_values(
    cfg: ProgramEnvCfg,
    spec: ReposingSpec,
    layouts: RoleObs,
    world_yaml_name: str,
    num_envs: int,
) -> dict[str, torch.Tensor]:
    """Stand-ins for the simulator's outputs of the reposing task ``cfg`` registers, read off
    that task's cfg, spec and role layouts alone, so a case pins its own task's values:
    the robot at rest in its home pose, the table at its nominal pose, the object at rest and
    upright at the spec's spawn centre and its height over the nominal table top (the reset's
    ``table_z_rel + height_above_table``) at its smallest scale, nothing in contact.
    The keypoint offsets are the spec's cube corners where the error is a keypoint distance."""
    from dextrah.nodes.scene.table import nominal_table_transform

    def rows(value: tuple[float, ...]) -> torch.Tensor:
        return torch.tensor(value, dtype=torch.float32).repeat(num_envs, 1)

    robot = cfg.profile_cfg
    hand = active_hand(robot)
    q = rows(tuple(robot.home_position))
    table = torch.tensor(nominal_table_transform(world_yaml_name, float(robot.robot_base_pos[2])))
    spawn = spec.spawn
    (onehot_width,) = {
        part.width
        for layout in layouts.roles.values()
        for part in layout.parts
        if part.name == "multi_object_idx_onehot"
    }
    values = {
        "articulation.joint_pos": q,
        "articulation.joint_vel": torch.zeros_like(q),
        "articulation.measured_joint_torque": torch.zeros_like(q),
        "articulation.env_origins": torch.zeros(num_envs, 3),
        "table.table_transforms": table.repeat(num_envs, 1),
        "obj.object_root_pos": rows(
            (spawn.x_center_m, spawn.y_center_m, float(table[0, 2]) + spawn.height_above_table_m)
        ),
        "obj.object_root_quat": rows((0.0, 0.0, 0.0, 1.0)),
        "obj.object_root_vel": torch.zeros(num_envs, 6),
        "obj.object_mass": torch.ones(num_envs, 1),
        "obj.object_scale": torch.full((num_envs, 1), spawn.scale_min),
        "obj.multi_object_idx_onehot": torch.ones(num_envs, onehot_width),
        "obj.object_pc_local": torch.zeros(num_envs, 64, 3),
        "adr_stepper.adr_level": torch.tensor(0.0),
        **{
            f"contact_sensors.contact_force_{body}": torch.zeros(num_envs, 3)
            for body in hand.contacts.bodies
        },
    }
    if spec.fingertip_force_penalty is not None:  # its extras read the in-contact count
        values["contact_sensors.num_fingers_in_contact"] = torch.zeros(num_envs)
    if spec.error.measure == "keypoint":
        h = spec.error.keypoint_half_extent_m
        corners = [(x, y, z) for x in (-h, h) for y in (-h, h) for z in (-h, h)]
        values["obj.object_keypoint_offsets_local"] = torch.tensor(corners).repeat(num_envs, 1, 1)
    return values


def reposing_student_cut_values(
    cfg: ProgramEnvCfg,
    spec: ReposingSpec,
    layouts: RoleObs,
    world_yaml_name: str,
    num_envs: int,
    *,
    tactile: bool,
) -> dict[str, torch.Tensor]:
    """``reposing_cut_values`` for a reposing student, plus what its aux labels and sensors
    read from the simulator: the per-body fingertip force magnitudes, black frames and empty
    masks from both eyes at the cfg's render size and, with ``tactile``, contact-free TacMap
    byte maps at the cfg's resolution step. Without the joint torques: no student role reads
    them (no critic; the reposing teacher's policy has none)."""
    hand = active_hand(cfg.profile_cfg)
    camera = cfg.cameras["left"]
    image = torch.zeros(num_envs, camera.img_height, camera.img_width, 3, dtype=torch.uint8)
    mask = torch.zeros(num_envs, 1, camera.img_height, camera.img_width)
    teacher_values = reposing_cut_values(cfg, spec, layouts, world_yaml_name, num_envs)
    del teacher_values["articulation.measured_joint_torque"]
    values = {
        **teacher_values,
        "contact_sensors.fingertip_contact_forces": torch.zeros(
            num_envs, len(hand.contacts.bodies)
        ),
        "left_camera.img_left_raw": image,
        "right_camera.img_right_raw": image.clone(),
        "left_camera.mask_left": mask,
        "right_camera.mask_right": mask.clone(),
    }
    if tactile:
        fingers = len(hand.tactile.finger_order)
        side = math.ceil(TACMAP_SIDE / cfg.tactile.resolution_step)
        values |= {
            "sharpa_tactile.sharpa_tactile_deform_raw": torch.zeros(
                num_envs, fingers, side, side, dtype=torch.uint8
            ),
            **{
                f"sharpa_tactile.sharpa_tactile_{name}": torch.zeros(num_envs, fingers)
                for name in ("deform_max", "deform_mean", "contact")
            },
        }
    return values
