"""The program env's cameras: which of the robot cell's cameras a task renders, and how.

The env cfg's ``cameras`` maps each stream name (its outputs ``img_{name}_raw`` /
``depth_{name}`` / ``mask_{name}`` / ``camera_{name}_transform``) to a ``CameraStreamCfg``:
the cell camera it renders (a key of ``RobotCellCfg.cameras``), its pose parent and the task's
render choices — render size, modalities, flip, far clip, mask depth and pose jitter — all
hydra-overridable. What the cameras are (poses, intrinsics, the mount link) is not on it:
``resolve_camera_rig`` reads the frozen records (``src/dextrah/sensors/camera_params.py``) from
the cell of the task's robot at build, so the calibration has one source and no task restates
it. A record cannot be an env cfg field: the hydra entry point writes every leaf of the env cfg
back (``env_cfg.from_dict``), which a frozen record refuses.

The parent contract (``DESIGN.md``): a stream declares a robot-base, robot-link or earlier-stream
parent. An earlier stream must itself use the base frame; the child's pose is the cell's
camera-in-camera calibration, so the pair jitters together. A link parent takes its link
and mount pose from the cell. Declaration order is construction order and so reset order:
a parent resets before its children. Masks are explicitly disabled or depth-thresholded.

Timing (``dextrah.nodes.delay``): each stream states the age its frame has when the policy reads it —
``delay_steps``, ``delay_fraction`` and, on a pair's later stream, ``pair_skew_fraction``.
``pair_with`` makes a timing group: the pair shares one delay, the partner adding the skew.
``camera_delay_cfgs`` makes a group's delay ring cfg, none where every range is zero.
"""

from __future__ import annotations

import math
from dataclasses import MISSING, dataclass
from typing import TYPE_CHECKING

from dextrah.compat.isaaclab_cfg import configclass
from dextrah.fabric.world import CameraCollisionSpecs
from dextrah.geometry.transforms import (
    compose_transforms,
    pose_xyzw_from_transform,
    transform_from_pose_xyzw,
)
from dextrah.nodes.delay import CameraDelayNodeCfg, check_delay_ranges, ring_capacity
from dextrah.nodes.scene.camera import (
    MOUNT_JITTER_MODES,
    CameraSourceNode,
    CameraSourceNodeCfg,
    camera_collision_specs,
)
from dextrah.program.contract import camera_node, depth_port, mask_port, raw_image_port
from dextrah.robots import robot_cell
from dextrah.robots.cell import FixedCameraCfg, MountedCameraCfg
from dextrah.sensors.camera import CameraRecord, PinholeLens, fixed_camera_intrinsics
from dextrah.sensors.camera_params import (
    camera_in_camera,
    fixed_camera_params,
    mounted_camera_params,
)

if TYPE_CHECKING:
    from dex_tensors.engine import Tick

    from dextrah.envs.dex_program_env import DexProgramEnv
    from dextrah.envs.renderer_cfg import DextrahRendererCfg
    from dextrah.nodes.scene.articulation import ArticulationSourceNode
    from dextrah.nodes.scene.camera import CameraSim


@configclass
class RobotBaseCameraParentCfg:
    """Pose the fixed camera in the robot base frame."""


@configclass
class RobotLinkCameraParentCfg:
    """Pose the mounted camera on the link recorded by its cell calibration."""


@configclass
class CameraStreamParentCfg:
    """Pose the camera relative to an earlier fixed stream."""

    stream: str = MISSING  # Earlier stream whose reset pose this camera follows.

    def __post_init__(self) -> None:
        self.validate_config()

    def validate_config(self) -> None:
        """Validate the parent name, including changes made by config overrides."""
        if not isinstance(self.stream, str) or not self.stream:
            raise ValueError("CameraStreamParentCfg.stream must name an earlier camera stream")


@configclass
class NoCameraMaskCfg:
    """Publish no background mask; depth may still be a policy modality."""


@configclass
class DepthCameraMaskCfg:
    """Classify pixels at or beyond a depth threshold as background.

    Rig resolution passes ``threshold_m`` unchanged to the source node's scalar
    ``mask_depth_threshold``; ``NoCameraMaskCfg`` compiles to explicit ``None``.
    The node keeps no second mask record or independently tunable cutoff.
    """

    threshold_m: float = MISSING  # Depth cutoff in meters for background augmentation.

    def __post_init__(self) -> None:
        self.validate_config()

    def validate_config(self) -> None:
        """Validate the depth cutoff, including changes made by config overrides."""
        if (
            isinstance(self.threshold_m, bool)
            or not isinstance(self.threshold_m, (int, float))
            or not math.isfinite(self.threshold_m)
            or self.threshold_m <= 0
        ):
            raise ValueError("DepthCameraMaskCfg.threshold_m must be finite and positive")


@configclass
class CameraStreamCfg:
    """One camera stream: the cell camera it renders, its pose parent and its render choices.
    Every field is the task's to state."""

    # the robot cell camera key (KA "left" / "center" / "right", RS "left" / "center" / "wrist")
    camera: str = MISSING
    # Include this fixed camera's mount in Fabric collision geometry.
    fabric_obstacle: bool = MISSING
    # The declared pose frame; link names and relative poses remain cell-owned.
    parent: RobotBaseCameraParentCfg | RobotLinkCameraParentCfg | CameraStreamParentCfg = MISSING
    # capture timing, independent of pose parenting: an earlier stream, or no pair
    pair_with: str | None = MISSING
    # Horizontal render resolution in pixels.
    img_width: int = MISSING
    # Vertical render resolution in pixels.
    img_height: int = MISSING
    # what the camera renders and publishes: a subset of ("rgb", "depth")
    data_types: tuple[str, ...] = MISSING
    # the camera's mounting: "none" | "rotate180" — the KA
    # right Realsense is upside down
    flip: str = MISSING
    # meters: the USD far clip and the depth clamp
    depth_clip_far: float = MISSING
    # Explicit background-mask choice, independent of the policy's image modalities.
    mask: NoCameraMaskCfg | DepthCameraMaskCfg = MISSING
    # pose randomization bounds (on reset, in the frame mount_jitter names)
    rand_rot_range_deg: float = MISSING
    # Symmetric reset translation-jitter bound per axis, in the frame mount_jitter names.
    rand_pos_range_m: float = MISSING
    # how a reset draws the mount within those bounds (``CameraSourceNode``): "parent_euler"
    # (every fixed and mounted camera's: Euler offsets and a shift in the parent frame) |
    # "env_fixed_axes" (the foveated training camera's: roll, pitch and yaw about the env
    # frame's fixed axes and a shift along them; a base-parented stream only)
    mount_jitter: str = MISSING
    # the frame's age when the policy reads it (``dextrah.nodes.delay``): whole control steps (lo, hi)
    # and a sub-step fraction (lo, hi) in [0, 1), each drawn per env at reset; a pair's later
    # stream states its partner's values (the pair shares one delay)
    delay_steps: tuple[int, int] = MISSING
    # Sub-control-step frame-age endpoints in [0, 1), sampled per env at reset.
    delay_fraction: tuple[float, float] = MISSING
    # on a pair's later stream, the (lo, hi) probability its frame is one older than its
    # partner's each step (the eyes' capture skew, in whole frames); (0, 0) on any other stream
    pair_skew_fraction: tuple[float, float] = MISSING

    def __post_init__(self) -> None:
        self.validate_config()

    def validate_config(self) -> None:
        """Validate the variant records after construction or nested config overrides."""
        if not isinstance(
            self.parent, (RobotBaseCameraParentCfg, RobotLinkCameraParentCfg, CameraStreamParentCfg)
        ):
            raise ValueError(
                "CameraStreamCfg.parent requires an explicit base, link or stream parent"
            )
        if isinstance(self.parent, CameraStreamParentCfg):
            self.parent.validate_config()
        if self.mount_jitter not in MOUNT_JITTER_MODES:
            raise ValueError(
                f"CameraStreamCfg.mount_jitter {self.mount_jitter!r} not recognized; "
                f"expected one of {MOUNT_JITTER_MODES}"
            )
        if self.mount_jitter == "env_fixed_axes" and not isinstance(
            self.parent, RobotBaseCameraParentCfg
        ):
            raise ValueError(
                "CameraStreamCfg.mount_jitter 'env_fixed_axes' jitters a camera fixed in the "
                f"robot base frame; this stream's parent is a {type(self.parent).__name__}"
            )
        if isinstance(self.mask, DepthCameraMaskCfg):
            self.mask.validate_config()
        elif not isinstance(self.mask, NoCameraMaskCfg):
            raise ValueError("CameraStreamCfg.mask requires an explicit disabled or depth mask")


def _check_rig(
    profile_name: str,
    cameras: dict[str, CameraStreamCfg],
    cell: dict[str, FixedCameraCfg | MountedCameraCfg],
) -> None:
    """Refuse a rig the parent contract does not admit (module docstring)."""
    seen: dict[str, str] = {}
    paired: set[str] = set()
    for name, stream in cameras.items():
        # Hydra writes nested fields after construction; validate those values before resolution.
        stream.validate_config()
        camera = cell.get(stream.camera)
        if camera is None:
            raise ValueError(
                f"camera stream {name!r} names cell camera {stream.camera!r}; the "
                f"{profile_name!r} cell's cameras are {sorted(cell)}"
            )
        if not isinstance(stream.fabric_obstacle, bool):
            raise ValueError(
                f"camera stream {name!r}: fabric_obstacle must be explicitly True or False"
            )
        if stream.fabric_obstacle and isinstance(camera, MountedCameraCfg):
            raise ValueError(
                f"camera stream {name!r}: fabric_obstacle=True is invalid for a link-mounted "
                "camera; its moving mount is covered by the robot's collision geometry"
            )
        if stream.camera in seen.values():
            other = next(k for k, v in seen.items() if v == stream.camera)
            raise ValueError(
                f"camera streams {other!r} and {name!r} both render cell camera {stream.camera!r}"
            )
        if isinstance(stream.parent, RobotLinkCameraParentCfg):
            if not isinstance(camera, MountedCameraCfg):
                raise ValueError(
                    f"camera stream {name!r}: link parent requires a link-mounted camera"
                )
        elif isinstance(stream.parent, RobotBaseCameraParentCfg):
            if not isinstance(camera, FixedCameraCfg):
                raise ValueError(f"camera stream {name!r}: base parent requires a fixed camera")
        elif isinstance(stream.parent, CameraStreamParentCfg):
            parent_name = stream.parent.stream
            if isinstance(camera, MountedCameraCfg):
                raise ValueError(
                    f"camera stream {name!r} renders the link-mounted camera {stream.camera!r}, "
                    f"which rides its link {camera.parent_body!r}; its parent must be a link parent"
                )
            if parent_name not in seen:
                raise ValueError(
                    f"camera stream {name!r}: parent {parent_name!r} is not a stream declared "
                    f"before it (declared before: {list(seen)})"
                )
            parent = cameras[parent_name]
            if not isinstance(parent.parent, RobotBaseCameraParentCfg):
                raise ValueError(
                    f"camera stream {name!r}: parent {parent_name!r} is not world-parented; a "
                    "camera's parent camera is fixed in the robot base frame"
                )
            if parent.mount_jitter == "env_fixed_axes":
                raise ValueError(
                    f"camera stream {name!r}: parent {parent_name!r} draws an 'env_fixed_axes' "
                    "mount, which keeps no world pose for a camera to compose on"
                )
        if stream.pair_with is not None:
            partner = stream.pair_with
            if partner not in seen:
                raise ValueError(
                    f"camera stream {name!r}: pair_with {partner!r} must name an earlier stream"
                )
            other = cameras[partner]
            if name in paired or partner in paired:
                raise ValueError(
                    f"camera stream {name!r}: pair_with {partner!r} puts a stream in two pairs"
                )
            if (stream.img_height, stream.img_width) != (other.img_height, other.img_width):
                raise ValueError(f"camera pair {partner!r}, {name!r} has unequal render sizes")
            if "rgb" not in stream.data_types or "rgb" not in other.data_types:
                raise ValueError(f"camera pair {partner!r}, {name!r} requires RGB on both streams")
            for field in ("delay_steps", "delay_fraction"):
                if tuple(getattr(stream, field)) != tuple(getattr(other, field)):
                    raise ValueError(
                        f"camera pair {partner!r}, {name!r} shares one delay: {name!r}.{field} "
                        f"{getattr(stream, field)!r} is not {partner!r}'s {getattr(other, field)!r}"
                    )
            paired.update((partner, name))
        elif tuple(stream.pair_skew_fraction) != (0.0, 0.0):
            raise ValueError(
                f"camera stream {name!r}: pair_skew_fraction {stream.pair_skew_fraction!r} is a "
                "pair's later stream's; a stream without pair_with states (0, 0)"
            )
        seen[name] = stream.camera


@dataclass(frozen=True)
class ResolvedCameraRig:
    """One calibration resolution shared by sensing, Fabric and the exported plan."""

    streams: dict[str, CameraStreamCfg]
    source_cfgs: dict[str, CameraSourceNodeCfg]
    # Nominal XYZ / XYZW in the robot base frame, or in the named mount link.
    nominal_poses: dict[str, tuple[str | None, tuple[float, ...], tuple[float, ...]]]
    # Robot-base XYZ + XYZW of each unrendered fixed cell camera (``fabric_camera_mounts``).
    mount_poses: dict[str, tuple[float, ...]]
    renderer_cfg: DextrahRendererCfg | None

    @property
    def collision_specs(self) -> CameraCollisionSpecs | None:
        """Fixed mounts in Fabric's base frame: each stream's that includes its mount
        (``fabric_obstacle``) and each unrendered mount. None means neither streams nor
        mounts, {} no obstacles."""
        if not self.streams and not self.mount_poses:
            return None
        return camera_collision_specs(
            {
                name: (*pos, *quat)
                for name, (_, pos, quat) in self.nominal_poses.items()
                if self.streams[name].fabric_obstacle
            },
            self.mount_poses,
        )

    @property
    def fabric_kwargs(self) -> dict[str, CameraCollisionSpecs | bool | None]:
        """The fabric's camera obstacles and execution mode. The fabric adapter's private
        CUDA capture conflicts with the live RTX renderer, so only rendered streams make the
        fabric eager; a build with only unrendered mounts adds their boxes and keeps the
        captured fabric."""
        return {"camera_collisions": self.collision_specs, "eager": bool(self.streams)}

    def camera_record(self, name: str) -> CameraRecord:
        """The deployment plan's record of the RGB stream ``name``: the cell camera it renders,
        its nominal pose and the projection its source renders at its render size."""
        stream, cfg = self.streams[name], self.source_cfgs[name]
        link, pos, quat = self.nominal_poses[name]
        return CameraRecord(
            stream=name,
            cell_camera=stream.camera,
            mounted=link is not None,
            link=link,
            pos=list(pos),
            quat_xyzw=list(quat),
            height=cfg.img_height,
            width=cfg.img_width,
            intrinsic_matrix=None
            if cfg.intrinsic_matrix is None
            else [list(row) for row in cfg.intrinsic_matrix],
            intrinsics_source_resolution=None
            if cfg.intrinsics_source_resolution is None
            else list(cfg.intrinsics_source_resolution),
            focal_length_mm=cfg.focal_length_mm,
            horizontal_aperture_mm=cfg.horizontal_aperture_mm,
            **cfg.lens.record_fields(),
        )

    def make_cameras(
        self,
        env: DexProgramEnv,
        *,
        tick: Tick,
        articulation: ArticulationSourceNode | None,
        sim_io: CameraSim | None = None,
    ) -> dict[str, CameraSourceNode]:
        """Build sources in declaration/reset order from the already-resolved calibration."""
        nodes: dict[str, CameraSourceNode] = {}
        for name, cfg in self.source_cfgs.items():
            parent_cfg = self.streams[name].parent
            if isinstance(parent_cfg, RobotLinkCameraParentCfg):
                parent = articulation
            elif isinstance(parent_cfg, RobotBaseCameraParentCfg):
                parent = None
            elif isinstance(parent_cfg, CameraStreamParentCfg):
                parent = nodes[parent_cfg.stream]
            else:
                raise TypeError(f"camera stream {name!r}: invalid parent {parent_cfg!r}")
            nodes[name] = cfg.make(
                env,
                name=camera_node(name),
                refresh_on=tick.tick,
                parent=parent,
                sim_io=sim_io,
            )
        return nodes


def _mount_poses(
    profile_name: str,
    cameras: dict[str, CameraStreamCfg],
    mounts: tuple[str, ...],
    cell: dict[str, FixedCameraCfg | MountedCameraCfg],
) -> dict[str, tuple[float, ...]]:
    """The calibrated robot-base pose of each fixed cell camera in ``mounts``.

    Raises:
        ValueError: ``mounts`` is not a tuple, or names a camera twice, a camera the cell
            has no fixed camera for, or a camera a stream renders (whose ``fabric_obstacle``
            states its mount instead).
    """
    if not isinstance(mounts, tuple):
        raise ValueError(
            f"fabric_camera_mounts must be a tuple of cell camera keys (got {mounts!r})"
        )
    rendered = {stream.camera: name for name, stream in cameras.items()}
    poses = {}
    for key in mounts:
        camera = cell.get(key)
        if not isinstance(camera, FixedCameraCfg):
            fixed = sorted(k for k, v in cell.items() if isinstance(v, FixedCameraCfg))
            raise ValueError(
                f"fabric_camera_mounts names {key!r}; the {profile_name!r} cell's fixed cameras are {fixed}"
            )
        if key in rendered:
            raise ValueError(
                f"fabric_camera_mounts names {key!r}, which stream {rendered[key]!r} renders: "
                "that stream's fabric_obstacle states its mount"
            )
        if key in poses:
            raise ValueError(f"fabric_camera_mounts names {key!r} twice")
        record = fixed_camera_params(camera)
        poses[key] = (*record.pos, *record.quat_xyzw)
    return poses


def resolve_camera_rig(
    profile_name: str,
    cameras: dict[str, CameraStreamCfg],
    *,
    fabric_camera_mounts: tuple[str, ...],
    renderer_cfg: DextrahRendererCfg | None,
) -> ResolvedCameraRig:
    """Resolve source cfgs, nominal poses and unrendered mounts together from the robot cell's
    calibration.

    A parented stream's source pose is in its parent's frame. Its nominal pose composes
    the raw camera-in-camera matrix, retaining the calibration's measured rotation.
    ``fabric_camera_mounts`` are the env cfg's fixed cell cameras on the rig that no stream
    renders; each is a Fabric obstacle at its calibrated pose.
    ``renderer_cfg`` is the env's renderer, or
    None for a headless build, which refuses sensor setup; it selects a fixed pinhole camera's
    projection: the measured K on isaac_rtx, the centred
    projection on ovrtx and newton_warp (``fixed_camera_intrinsics``). A mounted camera's K stays
    isaac_rtx-only (refused at sensor setup). A fisheye lens keeps its measured K on every
    renderer; ``CameraSourceNodeCfg`` refuses the renderers that cannot project it.

    Raises:
        ValueError: the rig breaks the parent contract (module docstring), names a camera the
            cell lacks, renders one cell camera twice, a stream's cfg refuses its fields, or
            ``fabric_camera_mounts`` is not a tuple of unrendered fixed cell cameras.
    """
    if not cameras and not fabric_camera_mounts:
        return ResolvedCameraRig(cameras, {}, {}, {}, renderer_cfg)
    cell = robot_cell(profile_name).cameras
    _check_rig(profile_name, cameras, cell)
    mount_poses = _mount_poses(profile_name, cameras, fabric_camera_mounts, cell)
    cfgs: dict[str, CameraSourceNodeCfg] = {}
    poses: dict[str, tuple[str | None, tuple[float, ...], tuple[float, ...]]] = {}
    for name, stream in cameras.items():
        camera = cell[stream.camera]
        if isinstance(camera, MountedCameraCfg):
            record = mounted_camera_params(camera)
            parent_link, pos, quat = record.parent_body, record.mount_pos, record.mount_quat
            intrinsics = (record.intrinsic_matrix, record.intrinsics_source_resolution)
            poses[name] = (parent_link, pos, quat)
        elif isinstance(camera, FixedCameraCfg):
            parent_link = None
            record = fixed_camera_params(camera)
            if isinstance(stream.parent, RobotBaseCameraParentCfg):
                pos, quat = record.pos, record.quat_xyzw
                poses[name] = (None, pos, quat)
            elif isinstance(stream.parent, CameraStreamParentCfg):
                relative = camera_in_camera(cell[cameras[stream.parent.stream].camera], camera)
                pos, quat = pose_xyzw_from_transform(relative)
                _, parent_pos, parent_quat = poses[stream.parent.stream]
                nominal_pos, nominal_quat = pose_xyzw_from_transform(
                    compose_transforms(transform_from_pose_xyzw(parent_pos, parent_quat), relative)
                )
                poses[name] = (None, nominal_pos, nominal_quat)
            else:
                raise TypeError(
                    f"camera stream {name!r}: fixed camera requires a base or stream parent"
                )
            intrinsics = (record.intrinsic_matrix, record.intrinsics_source_resolution)
            if renderer_cfg is not None and isinstance(record.lens, PinholeLens):
                matrices, source = fixed_camera_intrinsics(
                    None if intrinsics[0] is None else {name: intrinsics[0]},
                    intrinsics[1],
                    renderer_type=renderer_cfg.renderer_type,
                )
                intrinsics = (None if matrices is None else matrices[name], source)
        else:
            raise TypeError(
                f"camera stream {name!r}: unsupported cell camera {type(camera).__name__}"
            )
        cfgs[name] = CameraSourceNodeCfg(
            name=name,
            parent_link=parent_link,
            pos=pos,
            quat_xyzw=quat,
            data_types=tuple(stream.data_types),
            img_width=stream.img_width,
            img_height=stream.img_height,
            focal_length_mm=record.focal_length_mm,
            horizontal_aperture_mm=record.horizontal_aperture_mm,
            lens=record.lens,
            intrinsic_matrix=intrinsics[0],
            intrinsics_source_resolution=intrinsics[1],
            depth_clip_far=stream.depth_clip_far,
            mask_depth_threshold=(
                stream.mask.threshold_m if isinstance(stream.mask, DepthCameraMaskCfg) else None
            ),
            flip=stream.flip,
            rand_rot_range_deg=stream.rand_rot_range_deg,
            rand_pos_range_m=stream.rand_pos_range_m,
            mount_jitter=stream.mount_jitter,
            renderer_cfg=renderer_cfg,
        )
    return ResolvedCameraRig(cameras, cfgs, poses, mount_poses, renderer_cfg)


def renders_rgb(cameras: dict[str, CameraStreamCfg]) -> bool:
    """Whether a declared stream renders RGB. Such a task re-draws its scene's look at reset
    (``Vision``'s visual randomization) and its rig draws no ground, so its cameras see the
    dome light there; a depth-only rig reads geometry and keeps both as they are."""
    return any("rgb" in stream.data_types for stream in cameras.values())


def stream_frames(name: str, stream: CameraStreamCfg) -> tuple[str, ...]:
    """The source outputs a stream renders per frame: raw RGB, depth and mask, as requested."""
    return (
        *((raw_image_port(name),) if "rgb" in stream.data_types else ()),
        *((depth_port(name),) if "depth" in stream.data_types else ()),
        *((mask_port(name),) if isinstance(stream.mask, DepthCameraMaskCfg) else ()),
    )


def camera_delay_cfgs(cameras: dict[str, CameraStreamCfg]) -> dict[str, CameraDelayNodeCfg]:
    """One ``CameraDelayNodeCfg`` per timing group with a nonzero range, keyed by its first
    stream, in declaration order: a stream alone, or a pair with the earlier stream as lane 0 and
    its partner as lane 1 (the partner's ``pair_skew_fraction`` its lane's range). A group
    delays each stream's raw RGB, depth and mask (the pose transform is the camera's, not the
    frame's); a group whose ranges are all zero reads its sources directly and has no entry.

    Every stream's own whole-step and fraction ranges are checked before a pair shares its
    lead's: the rig check compares the eyes by value, where ``(False, False)`` or ``(0.0, 0.0)``
    equals ``(0, 0)``."""
    groups: dict[str, list[str]] = {}
    for name, stream in cameras.items():
        check_delay_ranges(
            f"CameraStreamCfg {name!r}", tuple(stream.delay_steps), tuple(stream.delay_fraction), ()
        )
        if stream.pair_with is None:
            groups[name] = [name]
        else:
            groups[stream.pair_with].append(name)
    cfgs = {}
    for first, members in groups.items():
        channels, lanes = [], []
        for lane, name in enumerate(members):
            names = stream_frames(name, cameras[name])
            channels += names
            lanes += [lane] * len(names)
        lead = cameras[first]
        delay_steps, delay_fraction = tuple(lead.delay_steps), tuple(lead.delay_fraction)
        lane_fractions = tuple(tuple(cameras[name].pair_skew_fraction) for name in members)
        capacity = ring_capacity(
            f"CameraStreamCfg {first!r} group", delay_steps, delay_fraction, lane_fractions
        )
        if capacity == 0:
            continue
        cfgs[first] = CameraDelayNodeCfg(
            channels=tuple(channels),
            channel_lanes=tuple(lanes),
            delay_steps=delay_steps,
            delay_fraction=delay_fraction,
            lane_fractions=lane_fractions,
            capacity=capacity,
        )
    return cfgs
