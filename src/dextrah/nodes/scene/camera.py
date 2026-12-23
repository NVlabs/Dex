"""The camera source: one Isaac tiled camera, its render data types, intrinsics and collision proxies."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import torch
from dex_tensors.engine import NodeCfg, OutTensor

from dextrah.compat.isaaclab_cfg import RendererCfg
from dextrah.fabric.world import (
    CameraCollisionSpecs,
    CameraPose,
    camera_mount_collision_name,
    is_camera_mount_collision,
)
from dextrah.geometry.transforms import (
    base_to_env_pose_xyzw,
    compose_transforms,
    pose_xyzw_from_transform,
    quat_mul_xyzw,
    rpy_to_quat_xyzw,
    transform_from_pose_xyzw,
)
from dextrah.physics.backend import PhysicsBackend
from dextrah.physics.reads import isaaclab_array_to_torch
from dextrah.program.bases import IdempotentPrivilegedNode
from dextrah.program.contract import depth_port, mask_port, raw_image_port
from dextrah.sensors.camera import (
    MOUNTED_CAMERA_PRIM_NAME,
    CameraLens,
    OpenCvFisheyeLens,
    PinholeLens,
    active_camera_intrinsics,
    author_rtx_camera_intrinsics,
    camera_refreshes_pose,
    checked_camera_intrinsics,
    compose_mounted_camera_transform,
    require_intrinsics_renderer,
    require_lens_intrinsics,
)
from dextrah.sensors.rtx_camera import fisheye_render_padding

from .articulation import ArticulationSourceNode
from .sim_io import live_scene_entity, resolve_sim_io

if TYPE_CHECKING:
    from isaaclab.sensors import Camera, CameraCfg

    from dextrah.envs.dex_program_env import DexProgramEnv


# ── camera geometry / naming helpers ─────────────────────────────────────────


def camera_transform_name(name: str) -> str:
    """The output carrying camera ``name``'s env-local pose (x, y, z, qx, qy, qz, qw) — the
    naming convention the Isaac-free deployment/viser consumers share
    (``dextrah.fabric.world.CAMERA_TRANSFORM_TENSORS`` spells the same names)."""
    return f"camera_{name}_transform"


def camera_collision_name(name: str) -> str:
    """The fabric collision object guarding camera ``name``'s mount."""
    return f"camera_{name}"


def camera_collision_specs(
    stream_poses: dict[str, CameraPose], mount_poses: dict[str, CameraPose]
) -> CameraCollisionSpecs:
    """One fabric collision specification per stream, keyed by its name, and one per
    unrendered cell-camera mount, keyed by its cell camera.

    Raises:
        ValueError: A stream's object name reads as a mount's, which the Isaac-free consumers
            would take for an unrendered camera.
    """
    specs: CameraCollisionSpecs = {}
    for name, pose in stream_poses.items():
        object_name = camera_collision_name(name)
        if is_camera_mount_collision(object_name):
            raise ValueError(
                f"stream {name!r}'s collision object {object_name!r} reads as a camera mount"
            )
        specs[object_name] = {"nominal_transform": pose}
    for camera, pose in mount_poses.items():
        specs[camera_mount_collision_name(camera)] = {"nominal_transform": pose}
    return specs


# Every camera's near clipping plane [m]; its far plane is the stream's ``depth_clip_far``.
NEAR_CLIP_M = 0.01

# Modalities CameraSourceNodeCfg.data_types may request. RGB is emitted raw
# (pre-preproc, ``img_{name}_raw`` BHWC uint8); depth is emitted policy-facing
# (``depth_{name}`` BCHW float meters).
_CAMERA_DATA_TYPES = ("rgb", "depth")
# How a reset may draw a camera's mount (CameraSourceNode's docstring); a stream record and
# the node cfg both refuse any other value.
MOUNT_JITTER_MODES = ("parent_euler", "env_fixed_axes")


def jittered_mount_poses(
    position: torch.Tensor,
    quat_xyzw: torch.Tensor,
    pos_range_m: float,
    rot_range_deg: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw a mount pose near each nominal one.

    Each position coordinate moves by a uniform draw in ``[-pos_range_m, pos_range_m]``, and
    the mount turns by roll, pitch and yaw about the frame's fixed axes, each uniform in
    ``[-rot_range_deg, rot_range_deg]``.

    Args:
        position: Nominal positions [m], shape (n, 3).
        quat_xyzw: The nominal orientation shared by every mount, shape (4,), in the frame
            the positions are in.
        pos_range_m: The largest move along each axis [m].
        rot_range_deg: The largest turn about each axis [deg].

    Returns:
        Positions (n, 3) and orientations (n, 4), xyzw.
    """
    count = position.shape[0]
    shift = pos_range_m * (2.0 * torch.rand(count, 3, device=position.device) - 1.0)
    turn = math.radians(rot_range_deg) * (2.0 * torch.rand(count, 3, device=position.device) - 1.0)
    jitter = rpy_to_quat_xyzw(turn[:, 0], turn[:, 1], turn[:, 2])
    return position + shift, quat_mul_xyzw(jitter, quat_xyzw.expand(count, 4))


class ImageSourceNode(IdempotentPrivilegedNode):
    """A source of rendered frames: its sensor comes from a ``CameraSim`` and each frame it
    reads costs a render.

    The env turns its capture off on the control steps whose frames no decision reads
    (``DESIGN.md``, decision observation cadence); the source then holds its last frames
    while its live geometry follows the control state.
    """

    _capture_images = True

    def set_image_capture(self, enabled: bool) -> None:
        """Read the sensor's frames on the coming steps, or hold the last ones."""
        self._capture_images = enabled


class CameraSim(Protocol):
    """The simulator side of an ``ImageSourceNode``: the sensor, made once in
    ``setup_scene``; every later pose write and frame read goes to the sensor it returns."""

    def make_sensor(self, node: ImageSourceNode, camera_cfg: CameraCfg) -> Camera: ...


class IsaacCamera:
    """The default ``CameraSim``: the sensor class the cfg names — Isaac Lab's
    ``Camera`` for a fixed camera, ``MountedCamera`` for a link-mounted one."""

    def make_sensor(self, node: ImageSourceNode, camera_cfg: CameraCfg) -> Camera:
        return camera_cfg.class_type(camera_cfg)


# Backend-neutral: Isaac Lab's camera sensor renders the stage on either simulator.
CAMERA_SIMS = {PhysicsBackend.PHYSX: IsaacCamera, PhysicsBackend.NEWTON: IsaacCamera}


def _measured_intrinsics(cfg: CameraSourceNodeCfg) -> np.ndarray:
    """``cfg``'s measured K resized to its calibrated image size (a fresh copy)."""
    return active_camera_intrinsics(
        {cfg.name: cfg.intrinsic_matrix},
        cfg.intrinsics_source_resolution,
        (cfg.img_width, cfg.img_height),
        (cfg.name,),
    )[cfg.name]


class CameraSourceNode(ImageSourceNode):
    """One Isaac tiled camera, RGB and/or depth, posed relative to one parent.

    Produces, for the camera ``cfg.name``:

    * ``img_{name}_raw`` (B, H, W, 3) uint8, render-orientation, when "rgb" is
      requested — the channels-last byte layout the C++ Realsense driver
      publishes over ZMQ; the deployable ``ImagePreprocNode`` converts it to
      BCHW float [0, 1] and applies the stream's flip in training and
      deployment alike.
    * ``depth_{name}`` (B, 1, H, W) float meters, clamped to
      ``depth_clip_far`` and flipped with ``flip`` (policy-facing), when
      "depth" is requested — consumed directly by the policy.
    * ``mask_{name}`` (1.0 = background), derived from that depth whenever
      ``mask_depth_threshold`` is not None. Depth is rendered to produce it
      even on RGB-only runs (the player-side RGB background augmentation
      consumes it), but ``depth_{name}`` exists only when "depth" is a
      policy modality.
    * ``camera_{name}_transform`` (B, 7), the env-local camera pose (XYZ +
      ROS XYZW).

    The pose parent is the mandatory ``parent`` construction dependency
    (``DESIGN.md``, camera parent contract); ``cfg.pos`` / ``cfg.quat_xyzw``
    are the nominal pose in the parent's frame:

    * ``None`` — the robot base frame: the world pose is env origin ∘ profile
      base pose ∘ local (``base_to_env_pose_xyzw``).
    * a world-parented ``CameraSourceNode`` — fixed on that camera (the right
      eye on the left): the world pose is the parent's world pose of this
      reset ∘ local. The parent resets first because it registers first (the
      graph resets stateful nodes in registration order); a camera parented
      to a camera that is not world-parented is refused.
    * the ``ArticulationSourceNode`` — riding the link ``cfg.parent_link``:
      spawned as a USD child of the link under the robot prototype (the
      articulation's clone group replicates it), jittered through
      ``MountedCamera.set_local_poses`` and its transform composed from the
      live link pose on every refresh (the sensor's own pose read lags the
      render by a frame and costs a host sync).

    Every reset jitters the mount as ``cfg.mount_jitter`` states:

    * ``"parent_euler"`` — uniform Euler ``xyz`` offsets (degrees, numpy,
      drawn first) are added to the nominal angles and a uniform translation
      (meters, torch, drawn second) to the nominal translation in the parent
      frame; the jittered local pose then composes on the parent.
    * ``"env_fixed_axes"`` — the foveated training camera's draw
      (``jittered_mount_poses``): the nominal env-local pose turns about the
      env frame's fixed axes and shifts along them. A camera fixed in the
      robot base frame only.

    Frames refresh on the sim tick. At deployment, raw frames
    come from real cameras as external graph inputs in the same formats.

    The sensor comes from ``sim_io`` (a ``CameraSim``; None = the backend's, ``CAMERA_SIMS``).

    Construction refuses a mismatched parent, a non-finite or non-positive
    ``focal_length_mm``, ``horizontal_aperture_mm`` or ``depth_clip_far``, or
    a ``mask_depth_threshold`` outside ``(0, depth_clip_far]``
    (``require_camera_ranges``): ``_read_depth`` clamps the depth to the
    clip, so a threshold above it would build and publish an all-zero mask.
    The clip and the threshold are public overrides here, so construction
    refuses the pitfall.
    """

    post_clone_setup = False  # camera prim is a template, cloned per env
    # reset() repositions the camera but never seeds frames — a refresh
    # scheduled by the substep sim_tick must survive the reset, or every
    # step that resets an env serves the previous render to ALL envs.
    refresh_after_reset = True

    def __init__(
        self,
        cfg: CameraSourceNodeCfg,
        env: DexProgramEnv,
        *,
        parent: CameraSourceNode | ArticulationSourceNode | None,
        sim_io: CameraSim | None = None,
    ) -> None:
        name = cfg.name
        if cfg.parent_link is not None:
            if not isinstance(parent, ArticulationSourceNode):
                raise ValueError(
                    f"camera {name!r} rides the link {cfg.parent_link!r}: its parent must be the "
                    f"articulation source node (got {type(parent).__name__})"
                )
        elif isinstance(parent, CameraSourceNode):
            if not parent.world_parented:
                raise ValueError(
                    f"camera {name!r} is parented to camera {parent.cfg.name!r}, which is not "
                    "world-parented; a camera's parent camera must be fixed in the robot base "
                    "frame (a camera on a moving camera is out of scope)"
                )
            if parent.cfg.mount_jitter == "env_fixed_axes":
                raise ValueError(
                    f"camera {name!r} is parented to camera {parent.cfg.name!r}, whose "
                    "'env_fixed_axes' mount keeps no world pose for a camera to compose on"
                )
        elif parent is not None:
            raise ValueError(
                f"camera {name!r}: parent must be None (the robot base frame), a world-parented "
                f"camera or the articulation with cfg.parent_link (got {type(parent).__name__})"
            )
        if cfg.mount_jitter == "env_fixed_axes" and parent is not None:
            raise ValueError(
                f"camera {name!r}: mount_jitter 'env_fixed_axes' jitters a camera fixed in the "
                "robot base frame; this camera rides a parent camera"
            )
        self.env = env
        self._parent = parent
        self._sim_io = resolve_sim_io(type(self).__name__, sim_io, CameraSim, CAMERA_SIMS, env)
        # composed at construction: a host read on the reset path would stall the device
        self._nominal_env_pose = (
            None if cfg.parent_link is not None else self._compose_nominal_env_pose(cfg)
        )
        if "rgb" in cfg.data_types:
            setattr(self, raw_image_port(name), OutTensor())
        if "depth" in cfg.data_types:
            setattr(self, depth_port(name), OutTensor())
        if cfg.mask_depth_threshold is not None:
            setattr(self, mask_port(name), OutTensor())
        setattr(self, camera_transform_name(name), OutTensor())
        # the measured K at the render size; setup_scene resolves it from the cfg
        # (None on the pinhole path, so the sensor-metadata sync has nothing to do)
        self._intrinsics: np.ndarray | None = None
        # RTX fisheye guard pixels per side (compat.rtx_camera): the sensor renders the wider
        # canvas and _read_rgb_raw crops the calibrated width back out. Known at construction,
        # so a hot swap that binds the live sensor keeps its crop.
        self._render_padding = 0
        if (
            isinstance(cfg.lens, OpenCvFisheyeLens)
            and cfg.renderer_cfg is not None  # a headless graph renders no canvas
            and cfg.renderer_cfg.renderer_type == "isaac_rtx"
        ):
            self._render_padding = fisheye_render_padding(
                _measured_intrinsics(cfg), (cfg.img_width, cfg.img_height)
            )
        # the (N, 4, 4) float64 world pose (env origin included) of a world-parented
        # camera at its last reset, which the cameras parented to it compose on
        self._world_pose: np.ndarray | None = None
        self._setup_done = False

    def reset_pose(self) -> torch.Tensor:
        """Copy the last reset pose for diagnostics, as (N, 7) XYZ metres / XYZW.

        Link-mounted cameras return their link-local pose, so arm motion cannot
        masquerade as reset jitter. Fixed cameras return their env-local pose,
        including any jitter inherited from a parent camera. Call after reset.
        """
        if not self._setup_done:
            raise RuntimeError(f"camera {self.cfg.name!r}: reset_pose requires a reset first")
        if self.cfg.parent_link is not None:
            return torch.cat((self._mount_pos, self._mount_quat_xyzw), dim=-1)
        return getattr(self, camera_transform_name(self.cfg.name)).clone()

    @property
    def world_parented(self) -> bool:
        """Whether the camera is fixed in the robot base frame (the only kind of camera
        another camera may be parented to)."""
        return self._parent is None and self.cfg.parent_link is None

    @property
    def world_pose(self) -> np.ndarray:
        """The (N, 4, 4) float64 world pose (env origin included) of a world-parented
        ``parent_euler`` camera at its last reset — what the cameras fixed on it compose on."""
        if self._world_pose is None:
            raise RuntimeError(
                f"camera {self.cfg.name!r}: no world pose — the camera is not world-parented, "
                "draws an 'env_fixed_axes' mount or has not reset yet (a parent camera resets "
                "before its children)"
            )
        return self._world_pose

    @property
    def randomized(self) -> bool:
        """Whether a reset moves the camera: its own jitter bounds, or its parent camera's.
        Direct reads: these are the exact fields reset()'s randomization consumes — a rename
        must fail here as loudly as it would there."""
        cfg = self.cfg
        own = cfg.rand_rot_range_deg != 0 or cfg.rand_pos_range_m != 0
        return own or (isinstance(self._parent, CameraSourceNode) and self._parent.randomized)

    @property
    def _sensor_key(self) -> str:
        return f"tiled_camera_{self.cfg.name}"

    def _renders_depth(self) -> bool:
        return "depth" in self.cfg.data_types or self.cfg.mask_depth_threshold is not None

    def nominal_env_pose(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """The nominal (pos, quat_xyzw) in the env-local frame of a world- or
        camera-parented camera (spawn pose and the transform before the first reset)."""
        if self._nominal_env_pose is None:
            raise RuntimeError(
                f"camera {self.cfg.name!r} rides the link {self.cfg.parent_link!r}: its pose "
                "follows the link, so it has no nominal env-local pose"
            )
        return self._nominal_env_pose

    def _compose_nominal_env_pose(
        self, cfg: CameraSourceNodeCfg
    ) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """``nominal_env_pose`` composed from the parent's (construction only)."""
        parent = self._parent
        if isinstance(parent, CameraSourceNode):
            parent_pos, parent_quat = parent.nominal_env_pose()
            return pose_xyzw_from_transform(
                compose_transforms(
                    transform_from_pose_xyzw(parent_pos, parent_quat),
                    transform_from_pose_xyzw(cfg.pos, cfg.quat_xyzw),
                )
            )
        base_pos, base_quat = self._base_pose(torch.float64, "cpu")
        pos, quat = base_to_env_pose_xyzw(
            torch.tensor(cfg.pos, dtype=torch.float64),
            torch.tensor(cfg.quat_xyzw, dtype=torch.float64),
            base_pos,
            base_quat,
        )
        return tuple(pos.tolist()), tuple(quat.tolist())

    def _base_pose(self, dtype: torch.dtype, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        """The profile's robot base pose (env-local position, XYZW) — where the robot spawns
        (``ArticulationSourceNode``) and so the frame the cell's ``robot_T_cam`` is in."""
        profile = self.env.profile.cfg
        return (
            torch.tensor(profile.robot_base_pos, dtype=dtype, device=device),
            torch.tensor(profile.robot_base_rot, dtype=dtype, device=device),
        )

    def _make_tiled_camera_cfg(
        self,
        *,
        CameraCfg: type,
        sim_utils: Any,
        prim_path: str,
        spawn_path: str,
        position: tuple[float, ...],
        quat_xyzw: tuple[float, ...],
    ) -> Any:
        cfg = self.cfg
        data_types = []
        if "rgb" in cfg.data_types:
            data_types.append("rgb")
        if self._renders_depth():
            data_types.append("depth")
        camera_cfg = CameraCfg(
            prim_path=prim_path,
            offset=CameraCfg.OffsetCfg(
                pos=tuple(position),
                rot=tuple(quat_xyzw),
                convention="ros",
            ),
            data_types=data_types,
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=cfg.focal_length_mm,
                focus_distance=400.0,
                horizontal_aperture=cfg.horizontal_aperture_mm,
                clipping_range=(NEAR_CLIP_M, cfg.depth_clip_far),
            ),
            width=cfg.img_width + 2 * self._render_padding,
            height=cfg.img_height,
            renderer_cfg=cfg.renderer_cfg,
        )
        camera_cfg.spawn.spawn_path = spawn_path
        # Newton reads the fisheye lens from the cfg, and Isaac Lab authors the same cfg on
        # the camera's prim, where OVRTX reads it; Isaac RTX takes the lens setup_scene authors.
        if isinstance(cfg.lens, OpenCvFisheyeLens) and cfg.renderer_cfg.renderer_type in (
            "newton_warp",
            "ovrtx",
        ):
            from dextrah.sensors.newton_camera import configure_calibrated_camera

            configure_calibrated_camera(camera_cfg, self._intrinsics, cfg.lens)
        return camera_cfg

    def setup_scene(self) -> None:
        """Create the camera sensor and register it with the scene.

        A world- or camera-parented camera authors its prototype at
        ``/World/envs/env_0/Camera_{name}`` at its nominal env-local pose and
        records the clone group for the IsaacLab 3.0 ClonePlan (the Camera
        view stays bound to the regex prim path). A link-mounted camera is
        authored under the env_0 robot's link — the articulation's
        ``setup_scene`` ran first (graph order), so the link prim exists; a
        link that is not a rigid body of the spawned robot is refused. Whether
        the sensor re-reads its pose before every capture is
        ``camera_refreshes_pose``'s rule for the renderer.
        """
        cfg = self.cfg
        if cfg.renderer_cfg is None:
            raise ValueError(
                f"CameraSourceNodeCfg ({cfg.name!r}): renderer_cfg=None is a headless build; "
                "sensor setup requires an explicit renderer_cfg"
            )
        import isaaclab.sim as sim_utils

        renderer_type = cfg.renderer_cfg.renderer_type
        # the measured K (checked when the cfg was built), resized to the render size —
        # None on the pinhole path; a non-RTX renderer with a pinhole K is refused in words
        # (the cfg checked a fisheye lens's renderer)
        if isinstance(cfg.lens, PinholeLens):
            require_intrinsics_renderer(cfg.intrinsic_matrix is not None, renderer_type)
        if cfg.intrinsic_matrix is not None:
            self._intrinsics = _measured_intrinsics(cfg)
            # the principal point of the guard canvas the sensor renders
            self._intrinsics[0, 2] += self._render_padding

        if cfg.parent_link is None:
            from isaaclab.sensors import CameraCfg

            spawn_path = f"/World/envs/env_0/Camera_{cfg.name}"
            position, quat_xyzw = self.nominal_env_pose()
            camera_cfg = self._make_tiled_camera_cfg(
                CameraCfg=CameraCfg,
                sim_utils=sim_utils,
                prim_path=f"/World/envs/env_.*/Camera_{cfg.name}",
                spawn_path=spawn_path,
                position=position,
                quat_xyzw=quat_xyzw,
            )
            self._clone_groups = [([spawn_path], f"/World/envs/env_{{}}/Camera_{cfg.name}")]
        else:
            from pxr import UsdPhysics

            from dextrah.sensors.mounted_camera import MountedCameraCfg

            robot_cfg = self._parent.robot.cfg
            link_path = f"{robot_cfg.spawn.spawn_path}/{cfg.parent_link}"
            link_prim = self.env.scene.stage.GetPrimAtPath(link_path)
            if not link_prim.IsValid() or not link_prim.HasAPI(UsdPhysics.RigidBodyAPI):
                raise ValueError(
                    f"camera {cfg.name!r}: {link_path!r} is not a rigid body of the spawned "
                    f"robot; the robot asset must carry the {cfg.parent_link!r} link."
                )
            prim_name = f"{MOUNTED_CAMERA_PRIM_NAME}_{cfg.name}"
            spawn_path = f"{link_path}/{prim_name}"
            camera_cfg = self._make_tiled_camera_cfg(
                CameraCfg=MountedCameraCfg,
                sim_utils=sim_utils,
                prim_path=f"{robot_cfg.prim_path}/{cfg.parent_link}/{prim_name}",
                spawn_path=spawn_path,
                position=cfg.pos,
                quat_xyzw=cfg.quat_xyzw,
            )
            # a child of the robot prototype: replicated by the articulation's group
            self._clone_groups = []
        camera_cfg.update_latest_camera_pose = camera_refreshes_pose(
            renderer_type, mounted=cfg.parent_link is not None
        )
        self._camera = self._sim_io.make_sensor(self, camera_cfg)
        if self._intrinsics is not None and renderer_type == "isaac_rtx":
            author_rtx_camera_intrinsics(
                self._camera.stage.GetPrimAtPath(spawn_path),
                self._intrinsics,
                (camera_cfg.width, camera_cfg.height),
                cfg.lens,
            )
        self.env.scene.sensors[self._sensor_key] = self._camera

    def bind_scene(self) -> None:
        """Swap path: reuse the live Camera sensor — RTX render products and
        sensor views belong to the stage. Nominal poses and frame buffers
        re-allocate on this graph's first reset."""
        self._camera = live_scene_entity(self.env, "sensors", self._sensor_key, type(self).__name__)

    def clone_groups(self) -> list[tuple[list[str], str]]:
        return self._clone_groups

    def _ensure_setup(self) -> None:
        """First-reset allocation: the nominal local pose the resets jitter,
        the world pose a world-parented camera keeps for its child cameras,
        the owned frame buffers and the transform; for a link-mounted camera
        the link's body index and the live mount pose (shared by the published
        transform and the prim write, so the two cannot disagree)."""
        from scipy.spatial.transform import Rotation as R

        if self._setup_done:
            return
        cfg = self.cfg
        name = cfg.name
        n = self.info.num_envs
        device = self.info.device
        if self._intrinsics is not None:
            # replace Isaac Lab's centred-K sensor metadata with the measured K
            # (after sensor initialization)
            tensor = isaaclab_array_to_torch(self._camera.data.intrinsic_matrices)
            tensor.copy_(
                torch.as_tensor(self._intrinsics, device=tensor.device, dtype=tensor.dtype)
            )

        # the nominal local pose: translation (torch) and XYZ Euler degrees (numpy) —
        # cfg.quat_xyzw is XYZW, scipy's native order
        self._pos_orig = torch.tensor(cfg.pos, device=device, dtype=torch.float32).unsqueeze(0)
        self._rot_eul_orig = R.from_quat(np.array(cfg.quat_xyzw)).as_euler("xyz", degrees=True)[
            None, :
        ]  # (1, 3)

        # Owned frame buffers: RGB raw BHWC uint8 (Realsense wire format), depth BCHW
        # float meters, masks BCHW.
        H, W = cfg.img_height, cfg.img_width
        if "rgb" in cfg.data_types:
            setattr(
                self,
                raw_image_port(name),
                torch.zeros(n, H, W, 3, dtype=torch.uint8, device=device),
            )
        if "depth" in cfg.data_types:
            setattr(
                self, depth_port(name), torch.zeros(n, 1, H, W, dtype=torch.float32, device=device)
            )
        if cfg.mask_depth_threshold is not None:
            setattr(self, mask_port(name), torch.zeros(n, 1, H, W, device=device))

        if cfg.parent_link is not None:
            setattr(
                self,
                camera_transform_name(name),
                torch.zeros(n, 7, dtype=torch.float32, device=device),
            )
            robot = self._parent.robot
            if cfg.parent_link not in robot.body_names:
                raise ValueError(
                    f"camera {name!r}: the articulation has no body {cfg.parent_link!r}; "
                    f"bodies: {list(robot.body_names)}."
                )
            self._body_idx = robot.body_names.index(cfg.parent_link)
            self._mount_pos = self._pos_orig.repeat(n, 1)
            self._mount_quat_xyzw = torch.tensor(
                cfg.quat_xyzw, device=device, dtype=torch.float32
            ).repeat(n, 1)
            self._setup_done = True
            return

        pos, quat = self.nominal_env_pose()
        nominal = torch.tensor((*pos, *quat), device=device, dtype=torch.float32)
        setattr(self, camera_transform_name(name), nominal.expand(n, -1).clone())
        if cfg.mount_jitter == "env_fixed_axes":
            # the pose _jitter_about_env_axes remounts about; it keeps no world pose
            self._nominal_env_pose_tensor = nominal
        elif self._parent is None:
            # the env-local base frame, and the per-env WORLD pose (4x4) reset() maintains
            # and the child cameras compose on
            self._base_pos, self._base_quat = self._base_pose(torch.float32, device)
            self._base_rot = R.from_quat(np.array(self.env.profile.cfg.robot_base_rot)).as_matrix()
            world = np.eye(4)
            world[:3, :3] = R.from_quat(np.array(quat)).as_matrix()
            self._world_pose = np.tile(world, (n, 1, 1))
            self._world_pose[:, :3, 3] = (nominal[:3] + self.env.scene.env_origins).cpu().numpy()
        self._setup_done = True

    def adopt(self) -> None:
        """Swap-continuity seed. ONLY sound for an unrandomized camera on an
        unrandomized parent: _ensure_setup seeds the owned transform and the
        pose internals to the NOMINAL pose, while the live camera prims keep
        the outgoing program's per-env RANDOMIZED poses (reset writes
        sim+buffers together; adopt writes neither) — so with pose
        randomization active, everything consuming the camera transform
        (reprojection / point-cloud geometry) would mis-project per-env
        until that env's next episode reset. Refuse loudly until a live
        pose READ-BACK (get_world_poses into the buffers AND the numpy pose
        internals) is implemented and validated on a camera venue; carry-mode
        swaps on randomized camera graphs must use env_state='reset'
        meanwhile."""
        if self.randomized:
            raise RuntimeError(
                f"CameraSourceNode.adopt() ({self.cfg.name!r}): live-pose read-back not "
                "implemented — adopt-seeding a randomized camera (or one on a randomized "
                "parent camera) would desync its transform from the live prims (silent "
                "obs-geometry corruption). Swap with env_state='reset' on this graph."
            )
        self._ensure_setup()

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Jitter the camera's mount within the cfg bounds, as ``cfg.mount_jitter`` states."""
        self._ensure_setup()
        if env_ids is None:
            return
        mount_jitter = self.cfg.mount_jitter
        if mount_jitter == "parent_euler":
            self._jitter_in_parent_frame(env_ids)
        elif mount_jitter == "env_fixed_axes":
            self._jitter_about_env_axes(env_ids)
        else:
            raise ValueError(f"camera {self.cfg.name!r}: mount_jitter {mount_jitter!r}")

    def _jitter_in_parent_frame(self, env_ids: torch.Tensor) -> None:
        """Jitter the ``env_ids`` cameras' local pose within the cfg bounds and compose it on the
        parent."""
        from scipy.spatial.transform import Rotation as R

        cfg = self.cfg
        device = self.info.device
        num_ids = len(env_ids)

        rand_rots = np.random.uniform(
            -cfg.rand_rot_range_deg, cfg.rand_rot_range_deg, size=(num_ids, 3)
        )
        local_rot = R.from_euler("xyz", rand_rots + self._rot_eul_orig, degrees=True)
        local_pos = self._pos_orig + torch.empty(num_ids, 3, device=device).uniform_(
            -cfg.rand_pos_range_m, cfg.rand_pos_range_m
        )

        if cfg.parent_link is not None:
            # XYZW end-to-end (IsaacLab 3.0): scipy as_quat() is XYZW, as the sensor expects
            local_quat = torch.tensor(local_rot.as_quat(), device=device, dtype=torch.float32)
            self._mount_pos[env_ids] = local_pos
            self._mount_quat_xyzw[env_ids] = local_quat
            self._camera.set_local_poses(local_pos, local_quat, env_ids=env_ids, convention="ros")
            return

        env_origins = self.env.scene.env_origins[env_ids]  # (k, 3)
        transform = getattr(self, camera_transform_name(cfg.name))
        if self._parent is None:
            local_quat = torch.tensor(local_rot.as_quat(), device=device, dtype=torch.float32)
            env_pos, env_quat = base_to_env_pose_xyzw(
                local_pos, local_quat, self._base_pos, self._base_quat
            )
            world_pos = env_pos + env_origins
            np_env_ids = env_ids.cpu().numpy()
            self._world_pose[np_env_ids, :3, :3] = self._base_rot @ local_rot.as_matrix()
            self._world_pose[np_env_ids, :3, 3] = world_pos.cpu().numpy()
            self._camera.set_world_poses(
                positions=world_pos, orientations=env_quat, env_ids=env_ids, convention="ros"
            )
            transform[env_ids, :3] = env_pos
            transform[env_ids, 3:] = env_quat
            return

        # on a world-parented camera, which reset these envs first (registration order)
        local = np.zeros((num_ids, 4, 4))
        local[:, :3, :3] = local_rot.as_matrix()
        local[:, :3, 3] = local_pos.cpu().numpy()
        local[:, 3, 3] = 1.0
        world = compose_transforms(self._parent.world_pose[env_ids.cpu().numpy()], local)
        world_pos = torch.tensor(world[:, :3, 3], device=device, dtype=torch.float32)
        world_quat = torch.tensor(
            R.from_matrix(world[:, :3, :3]).as_quat(), device=device, dtype=torch.float32
        )
        self._camera.set_world_poses(
            positions=world_pos, orientations=world_quat, env_ids=env_ids, convention="ros"
        )
        transform[env_ids, :3] = world_pos - env_origins
        transform[env_ids, 3:] = world_quat

    def _jitter_about_env_axes(self, env_ids: torch.Tensor) -> None:
        """Remount the ``env_ids`` cameras as the foveated training camera remounts its own:
        ``jittered_mount_poses`` about the nominal env-local pose, at each env's origin. No world
        pose is kept on the host: no camera may be parented to this one."""
        cfg = self.cfg
        env_origins = self.env.scene.env_origins[env_ids]  # (k, 3)
        transform = getattr(self, camera_transform_name(cfg.name))
        nominal = self._nominal_env_pose_tensor
        world_pos, quat = jittered_mount_poses(
            env_origins + nominal[:3], nominal[3:], cfg.rand_pos_range_m, cfg.rand_rot_range_deg
        )
        self._camera.set_world_poses(
            positions=world_pos, orientations=quat, env_ids=env_ids, convention="ros"
        )
        transform[env_ids, :3] = world_pos - env_origins
        transform[env_ids, 3:] = quat

    def refresh(self) -> None:
        """Read each requested modality; a link-mounted camera also publishes its pose.

        RGB is written raw (uint8 BHWC, render-orientation) for the preproc
        node to convert + flip downstream. Depth is written policy-facing
        (BCHW float meters, clamped, flipped) and the mask is derived from
        that same policy-facing depth. No camera reposition or extra render
        occurs.
        """
        cfg = self.cfg
        name = cfg.name
        cam = self._camera
        if self._capture_images and "rgb" in cfg.data_types:
            getattr(self, raw_image_port(name)).copy_(self._read_rgb_raw(cam))
        if self._capture_images and self._renders_depth():
            d = self._apply_flip(self._read_depth(cam), cfg.flip)
            if "depth" in cfg.data_types:
                getattr(self, depth_port(name)).copy_(d)
            if cfg.mask_depth_threshold is not None:
                # True/1.0 = background (far depth).
                getattr(self, mask_port(name)).copy_((d >= cfg.mask_depth_threshold).float())
        if cfg.parent_link is not None:
            body_pose = isaaclab_array_to_torch(self._parent.robot.data.body_link_pose_w)
            getattr(self, camera_transform_name(name)).copy_(
                compose_mounted_camera_transform(
                    body_pose[:, self._body_idx],
                    self._mount_pos,
                    self._mount_quat_xyzw,
                    self.env.scene.env_origins,
                )
            )

    def _read_rgb_raw(self, camera: Camera) -> torch.Tensor:
        """Read raw RGB from ``camera``. Returns (B, H, W, 3) uint8.

        Matches the channels-last byte layout emitted by the C++ Realsense
        driver; the preproc node owns the conversion to BCHW float [0, 1]
        and the flip. Camera outputs may be torch tensors or warp arrays
        (IsaacLab 3.0, by backend); ``isaaclab_array_to_torch`` passes torch
        through and converts warp. A fisheye sensor's RTX guard columns are
        cropped here (``_render_padding``; zero otherwise).
        """
        rgb = isaaclab_array_to_torch(camera.data.output["rgb"]).clone()
        pad = self._render_padding
        # Camera output is (B, H, W, 4) RGBA uint8 — drop alpha. Only the guard columns are
        # cut, so a live sensor of another width still fails the frame copy.
        return rgb[:, :, pad : rgb.shape[2] - pad, :3].contiguous()

    def _read_depth(self, camera: Camera) -> torch.Tensor:
        """Read depth from ``camera``. Returns (B, 1, H, W) float in meters.

        Clamps to ``depth_clip_far`` so both renderers produce the same
        distribution: RTX honors the camera's clipping_range and never emits
        depth beyond depth_clip_far, but Newton (Warp) ignores the far clip
        and emits the full geometric distance. Returned in
        render-orientation; the caller flips it to policy-facing.
        """
        depth = isaaclab_array_to_torch(camera.data.output["depth"]).clone()
        # Camera depth is (B, H, W, 1) — permute to BCHW
        depth = depth.permute(0, 3, 1, 2)
        depth.clamp_(max=float(self.cfg.depth_clip_far))
        return depth

    def _apply_flip(self, t: torch.Tensor, mode: str) -> torch.Tensor:
        """Flip a BCHW tensor: 'none' or 'rotate180' (H+W).

        Used on the depth/mask so it stays aligned with the flip the preproc
        node applies to the RGB downstream.
        """
        if mode == "none":
            return t
        if mode == "rotate180":
            return torch.flip(t, dims=(2, 3))
        raise ValueError(
            f"CameraSourceNodeCfg flip mode {mode!r} not recognized; expected 'none' or 'rotate180'."
        )


@dataclass(kw_only=True)
class CameraSourceNodeCfg(NodeCfg):
    """One camera: the robot's calibration (the cell record, through ``camera_rig``) and the
    task's render choices (``camera_rig.CameraStreamCfg``), all explicitly stated."""

    class_type = CameraSourceNode
    # the camera's stream name: its outputs img_{name}_raw / depth_{name} / mask_{name} /
    # camera_{name}_transform
    name: str
    # the robot link the camera rides (the parent is then the articulation), else None
    parent_link: str | None
    # nominal pose in the parent's frame (robot base / parent camera / link):
    # XYZ and XYZW of the ROS optical frame
    pos: tuple[float, float, float]
    # ROS optical-frame orientation relative to the declared pose parent.
    quat_xyzw: tuple[float, float, float, float]
    data_types: tuple[str, ...]  # subset of ("rgb", "depth")
    # Horizontal render resolution in pixels.
    img_width: int
    # Vertical render resolution in pixels.
    img_height: int
    # pinhole spawn intrinsics (replaced on the lens by the measured K when given)
    focal_length_mm: float
    # Horizontal film aperture for the pinhole spawn camera.
    horizontal_aperture_mm: float
    # optional measured K, OpenCV integer-centre pixels at the calibration (width, height);
    # both fields together or neither. The node resizes K to the render size, authors it on
    # the RTX lens and overwrites the sensor's K metadata; a pinhole K requires an RTX
    # renderer.
    intrinsic_matrix: tuple[tuple[float, ...], ...] | None
    # Calibration image size (width, height), in pixels, for the measured K.
    intrinsics_source_resolution: tuple[int, int] | None
    # the projection about K (the cell camera's lens); an OpenCvFisheyeLens renders RGB only,
    # on isaac_rtx or (fixed cameras) newton_warp and ovrtx
    lens: CameraLens
    depth_clip_far: float  # meters, USD far clip + depth clamp
    # Compiled from CameraStreamCfg.mask: DepthCameraMaskCfg.threshold_m passes through;
    # NoCameraMaskCfg becomes explicit None. The node consumes a scalar, not a task variant.
    # Depth >= this is background (metres), within (0, depth_clip_far]; None renders no mask
    # (and no depth unless "depth" is a policy modality).
    mask_depth_threshold: float | None
    # the camera's mounting flip, applied here to depth/mask and by the preprocessing node
    # to RGB: "none" | "rotate180"
    flip: str
    # pose randomization bounds (on reset, in the frame mount_jitter names)
    rand_rot_range_deg: float
    # Symmetric reset translation-jitter bound per axis, in the frame mount_jitter names.
    rand_pos_range_m: float
    # how a reset draws the mount within those bounds (the class docstring): "parent_euler"
    # (in the parent frame) | "env_fixed_axes" (about the env frame's fixed axes)
    mount_jitter: str
    # The env's resolved renderer; explicit None builds a headless graph, refusing sensor setup.
    renderer_cfg: RendererCfg | None

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(
                f"CameraSourceNodeCfg.name must be a non-empty str (got {self.name!r})"
            )
        if (self.intrinsic_matrix is None) != (self.intrinsics_source_resolution is None):
            raise ValueError(
                f"{type(self).__name__} ({self.name!r}): intrinsic_matrix and "
                "intrinsics_source_resolution come together (got "
                f"{'a' if self.intrinsic_matrix is not None else 'no'} K and "
                f"{'a' if self.intrinsics_source_resolution is not None else 'no'} source resolution)"
            )
        require_lens_intrinsics(self.lens, self.intrinsic_matrix, self.intrinsics_source_resolution)
        if isinstance(self.lens, OpenCvFisheyeLens):
            require_fisheye_stream(self)
        require_camera_ranges(self)
        if not self.data_types:
            raise ValueError("CameraSourceNodeCfg.data_types must be non-empty.")
        unknown = [modality for modality in self.data_types if modality not in _CAMERA_DATA_TYPES]
        if unknown:
            raise ValueError(
                f"CameraSourceNodeCfg.data_types contains unknown modalities "
                f"{unknown}; supported: {_CAMERA_DATA_TYPES}."
            )
        if self.flip not in ("none", "rotate180"):
            raise ValueError(
                f"CameraSourceNodeCfg ({self.name!r}): flip {self.flip!r} not recognized; "
                "expected 'none' or 'rotate180'"
            )
        if self.mount_jitter not in MOUNT_JITTER_MODES:
            raise ValueError(
                f"CameraSourceNodeCfg ({self.name!r}): mount_jitter {self.mount_jitter!r} not "
                f"recognized; expected one of {MOUNT_JITTER_MODES}"
            )
        if self.mount_jitter == "env_fixed_axes" and self.parent_link is not None:
            raise ValueError(
                f"CameraSourceNodeCfg ({self.name!r}): mount_jitter 'env_fixed_axes' jitters a "
                "camera fixed in the robot base frame; this camera rides the link "
                f"{self.parent_link!r}"
            )
        intrinsics = None if self.intrinsic_matrix is None else {self.name: self.intrinsic_matrix}
        checked_camera_intrinsics(
            intrinsics,
            self.intrinsics_source_resolution,
            (self.img_width, self.img_height),
            sides=(self.name,),
        )
        mounted_or_fisheye = self.parent_link is not None or isinstance(
            self.lens, OpenCvFisheyeLens
        )
        if mounted_or_fisheye and self.intrinsics_source_resolution is not None:
            # A mounted camera and a fisheye render only their measured K, resized per axis, so
            # they must retain the calibrated stream's field of view; a fixed pinhole off
            # isaac_rtx renders the centred projection at the task's size.
            sensor_width, sensor_height = self.intrinsics_source_resolution
            if abs(self.img_width / self.img_height - sensor_width / sensor_height) > 1e-6:
                raise ValueError(
                    f"Camera {self.name!r} render size {self.img_width}x{self.img_height} "
                    f"does not keep the sensor aspect ratio {sensor_width}x{sensor_height}; "
                    "the field of view would not match the real stream."
                )


def require_fisheye_stream(cfg: CameraSourceNodeCfg) -> None:
    """Refuse the fisheye streams the camera node does not render: a modality but RGB, depth
    masks, a renderer without a fisheye lens model, or a link-mounted camera off isaac_rtx."""
    if cfg.data_types != ("rgb",) or cfg.mask_depth_threshold is not None:
        raise ValueError(
            f"{type(cfg).__name__} ({cfg.name!r}): a fisheye camera renders RGB only, without "
            f"masks (got data_types={cfg.data_types!r}, "
            f"mask_depth_threshold={cfg.mask_depth_threshold!r})"
        )
    if cfg.renderer_cfg is None:
        return  # a headless graph renders nothing; sensor setup refuses it
    renderer_type = cfg.renderer_cfg.renderer_type
    if renderer_type not in ("isaac_rtx", "newton_warp", "ovrtx"):
        raise ValueError(
            f"{type(cfg).__name__} ({cfg.name!r}): a fisheye camera renders on isaac_rtx, "
            f"newton_warp or ovrtx, not {renderer_type!r}"
        )
    if renderer_type != "isaac_rtx" and cfg.parent_link is not None:
        raise ValueError(
            f"{type(cfg).__name__} ({cfg.name!r}): a {renderer_type} fisheye camera is fixed in "
            f"the cell (got parent_link={cfg.parent_link!r})"
        )


def require_camera_ranges(cfg: CameraSourceNodeCfg) -> None:
    """The range guards on every program camera: a missing, non-finite or non-positive focal
    length, aperture or far clip, or a mask threshold outside (0, depth_clip_far]. ``_read_depth``
    clamps the depth to the clip, so a threshold the clamp can never reach would build and publish
    an all-zero mask — and silently switch off that stream's background replacement; the clip and
    threshold are public overrides."""
    for name in ("focal_length_mm", "horizontal_aperture_mm", "depth_clip_far"):
        value = getattr(cfg, name)
        if value is None or not math.isfinite(value) or value <= 0:
            raise ValueError(
                f"{type(cfg).__name__}.{name} must be positive and finite (got {value!r})."
            )
    if cfg.mask_depth_threshold is not None and not (
        0.0 < cfg.mask_depth_threshold <= cfg.depth_clip_far
    ):
        raise ValueError(
            f"{type(cfg).__name__}.mask_depth_threshold must be None or within "
            f"(0, depth_clip_far={cfg.depth_clip_far}] (got {cfg.mask_depth_threshold!r})."
        )
